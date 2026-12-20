"""Controllo qualità delle osservazioni, regole v1 (approvate da Michele il 20 dic 2026).

Principi:
- il controllo NON modifica mai un valore osservato: assegna solo
  un'etichetta (valid, suspect, invalid) con il motivo;
- le metriche principali useranno solo i dati ``valid``; i ``suspect`` entrano
  in una prova di sensibilità;
- le soglie tengono conto della risoluzione reale (temperatura e punto di
  rugiada al grado, pressione all'hPa) e stanno in settings.toml [qc];
- ogni etichetta riporta la versione delle regole.

L'etichetta è una nuova versione della riga (l'archivio non sovrascrive).
Poiché i controlli di salto e persistenza guardano anche le ore successive,
la versione etichettata è disponibile solo ``window_hours`` dopo la
disponibilità del dato originale: un backtest non vede in anticipo un
giudizio che allora non si poteva dare.

Per le PREVISIONI esiste solo ``clip_forecast``: i valori fisicamente
impossibili (pioggia lievemente negativa, nuvolosità -1/101%) si riportano al
limite fisico nella fase di confronto, contandoli; l'archivio resta intatto.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .clock import Clock
from .config import Config
from .store import Store

FLAG_ORDER = {"valid": 0, "suspect": 1, "invalid": 2}
PAIRS_DEW = ("temperature_2m", "dew_point_2m")


@dataclass
class QcSummary:
    rows_checked: int = 0
    rows_written: int = 0
    counts: dict[str, int] = field(default_factory=dict)  # "variabile:flag" -> n
    reasons: dict[str, int] = field(default_factory=dict)


def _worse(cur: pd.Series, new: str, mask: pd.Series) -> pd.Series:
    upgrade = mask & (cur.map(FLAG_ORDER) < FLAG_ORDER[new])
    return cur.where(~upgrade, new)


def _add_reason(reasons: pd.Series, mask: pd.Series, text: str) -> pd.Series:
    out = reasons.copy()
    out[mask] = np.where(out[mask] == "", text, out[mask] + "; " + text)
    return out


def check(obs: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Restituisce le osservazioni con qc_flag e qc_reason ricalcolati."""
    df = obs.copy().reset_index(drop=True)
    version = rules["version"]
    flag = pd.Series("valid", index=df.index, dtype=object)
    reason = pd.Series("", index=df.index, dtype=object)

    # 1. Limiti fisici -> invalid
    for variable, (lo, hi) in rules["limits"].items():
        m = (df["variable"] == variable) & ((df["value"] < lo) | (df["value"] > hi))
        flag = _worse(flag, "invalid", m)
        reason = _add_reason(reason, m, f"fuori limite fisico {variable} [{lo}, {hi}]")

    # Pressione di Meteostat archiviata come pressure_msl prima di sapere che è QNH.
    legacy = (df["source"] == "meteostat") & (df["variable"] == "pressure_msl")
    flag = _worse(flag, "invalid", legacy)
    reason = _add_reason(reason, legacy, "pressione Meteostat = QNH: usare pressure_qnh")

    keys = ["source", "station_id"]
    # I controlli successivi ignorano i valori già non validi (un errore
    # grossolano non deve rendere sospetti i vicini corretti).
    usable = flag != "invalid"

    # 2. Coerenza interna: punto di rugiada > temperatura + tolleranza
    tol = rules["dew_point_tolerance_c"]
    t = df[(df["variable"] == "temperature_2m") & usable].set_index(keys + ["valid_time"])["value"]
    td = df[(df["variable"] == "dew_point_2m") & usable].set_index(keys + ["valid_time"])["value"]
    both = t.to_frame("t").join(td.to_frame("td"), how="inner")
    bad_idx = both.index[both["td"] > both["t"] + tol]
    if len(bad_idx):
        idx = df.set_index(keys + ["valid_time"]).index
        m = idx.isin(bad_idx) & df["variable"].isin(PAIRS_DEW).values
        m = pd.Series(m, index=df.index)
        flag = _worse(flag, "suspect", m)
        reason = _add_reason(reason, m, f"punto di rugiada oltre la temperatura di più di {tol} °C")

    # 3. Salto tra osservazioni consecutive (al massimo 65 minuti di distanza)
    for variable, limit in rules["step_per_hour"].items():
        sub = df[(df["variable"] == variable) & usable].sort_values(keys + ["valid_time"])
        if sub.empty:
            continue
        g = sub.groupby(keys)
        dt = g["valid_time"].diff().dt.total_seconds() / 60
        dv = g["value"].diff().abs()
        jump = (dt <= 65) & (dv > limit)
        # Si segnalano entrambe le osservazioni del salto.
        prev = jump.groupby([sub[k] for k in keys]).shift(-1, fill_value=False)
        m = pd.Series(False, index=df.index)
        m[sub.index[jump | prev]] = True
        flag = _worse(flag, "suspect", m)
        reason = _add_reason(reason, m, f"salto di {variable} oltre {limit} in un'ora")

    # 4. Persistenza: valore identico per troppe ore
    for variable, spec in rules["persistence"].items():
        hours, nonzero_only = spec["hours"], spec.get("nonzero_only", False)
        sub = df[(df["variable"] == variable) & usable].sort_values(keys + ["valid_time"])
        if sub.empty:
            continue
        change = (sub["value"] != sub.groupby(keys)["value"].shift()) | (
            sub["source"] != sub["source"].shift()) | (sub["station_id"] != sub["station_id"].shift())
        run = change.cumsum()
        span = sub.groupby(run)["valid_time"].transform(lambda s: (s.max() - s.min()).total_seconds() / 3600)
        m_sub = span >= hours
        if nonzero_only:
            m_sub &= sub["value"] != 0
        m = pd.Series(False, index=df.index)
        m[sub.index[m_sub]] = True
        flag = _worse(flag, "suspect", m)
        reason = _add_reason(reason, m, f"{variable} costante per {hours} ore o più")

    # 5. Confronto tra fonti nella stessa ora. Meteostat attribuisce all'ora H
    # un METAR delle H:20 oppure delle (H-1):50 (da metà novembre 2026 usa il
    # secondo): si segnala solo se ENTRAMBI i candidati differiscono oltre la
    # soglia; il METAR segnalato è il più vicino in valore.
    xs = rules["cross_source"]
    for variable, limit in xs["limits"].items():
        a = df[(df["source"] == xs["hourly_source"]) & (df["variable"] == variable) & usable]
        b = df[(df["source"] == xs["metar_source"]) & (df["variable"] == variable) & usable]
        if a.empty or b.empty:
            continue
        candidates = []
        for minute in xs["metar_minutes"]:
            bm = b[b["valid_time"].dt.minute == minute]
            hour = bm["valid_time"].dt.floor("h") + (pd.Timedelta(hours=1) if minute >= 30 else pd.Timedelta(0))
            candidates.append(bm.assign(hour=hour))
        cand = pd.concat(candidates)
        merged = a.reset_index().merge(cand.reset_index(), left_on=["station_id", "valid_time"],
                                       right_on=["station_id", "hour"], suffixes=("_a", "_b"))
        if merged.empty:
            continue
        merged["diff"] = (merged["value_a"] - merged["value_b"]).abs()
        best = merged.loc[merged.groupby("index_a")["diff"].idxmin()]
        bad = best[best["diff"] > limit]
        m = pd.Series(False, index=df.index)
        m[bad["index_a"]] = True
        m[bad["index_b"]] = True
        flag = _worse(flag, "suspect", m)
        reason = _add_reason(reason, m, f"{variable}: Meteostat e METAR differiscono di oltre {limit}")

    df["qc_flag"] = flag
    df["qc_reason"] = (version + ": " + reason).where(reason != "", version)
    return df


def run_qc(config: Config, store: Store, clock: Clock) -> QcSummary:
    """Applica le regole a tutte le osservazioni visibili e scrive le etichette cambiate."""
    rules = config.qc
    obs = store.read("observations", clock)
    summary = QcSummary(rows_checked=len(obs))
    if obs.empty:
        return summary
    checked = check(obs, rules)
    changed = (checked["qc_flag"] != obs["qc_flag"]) | (checked["qc_reason"] != obs["qc_reason"])
    new = checked[changed].copy()
    if len(new):
        new["available_time"] = new["available_time"] + pd.Timedelta(hours=rules["window_hours"])
        new["ingested_at"] = pd.Timestamp(clock.now)
        result = store.write("observations", new[store._schema("observations").column_names])
        summary.rows_written = result.rows_written
    summary.counts = {f"{src} {var}: {flag}": int(n) for (src, var, flag), n
                      in checked.groupby(["source", "variable", "qc_flag"]).size().items()}
    reasons = checked.loc[checked["qc_flag"] != "valid", "qc_reason"].str.split("; ").explode()
    summary.reasons = reasons.str.replace(f"^{rules['version']}: ", "", regex=True).value_counts().to_dict()
    return summary


def clip_forecast(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Riporta al limite fisico i valori previsti impossibili. Restituisce anche i conteggi."""
    out = df.copy()
    counts = {}
    for variable, (lo, hi) in {"precipitation": (0.0, None), "cloud_cover": (0.0, 100.0),
                               "wind_speed_10m": (0.0, None)}.items():
        m = out["variable"] == variable
        low = m & (out["value"] < lo)
        high = m & (out["value"] > hi) if hi is not None else pd.Series(False, index=out.index)
        if low.any() or high.any():
            counts[variable] = int(low.sum() + high.sum())
        out.loc[low, "value"] = lo
        if hi is not None:
            out.loc[high, "value"] = hi
    return out, counts
