"""Previsione composita con pesi dinamici e prova sul 2025 (passo 6, P1-P8).

Il riferimento da battere è la media semplice degli stessi modelli corretti,
nelle stesse ore (P5). La versione dei pesi (livello e n0) si sceglie nei mesi
dispari e si conferma nei pari; dove non vince in modo significativo restano i
pesi uguali. Per la pioggia si pesa solo l'evento sì/no in 24 ore (P6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from . import __version__
from .backtest import (NAMES, SIGNIFICANCE, _in_half, _pct, abrupt_changes, balanced_mae, cap_dew_point, compare,
                       eligible, holm, losses, site_pairs)
from .bias import CORRECTED_VARIABLES, correct, last_update
from .clock import Clock
from .config import Config, ConfigError
from .qc import clip_forecast
from .store import Store
from .verify import Period, _observations, apply_exclusions, check_period, rain_pairs, relative_humidity
from .accumulation import window_end
from .weights import (GENERAL, SITE, _DAY_NS, best_single, candidate_name, combine, error_state, family_equal,
                      site_loss, to_ns, weight_history)

RAIN = "rain_event_24h"
DIRECTION = "wind_direction_10m"
HUMIDITY = "relative_humidity_2m"
LABELS = NAMES | {RAIN: ("Pioggia, evento in 24 h", "Brier"), DIRECTION: ("Direzione del vento", "°")}
BASE = ["variable", "model_id", "lead_day", "valid_time", "value", "observed", "loss", "obs_available",
        "forecast_available"]
REFERENCES = ("equal", "family", "best", "ecmwf")


@dataclass
class WeightsResult:
    sites: list[str]
    period: Period
    correction: dict[str, str]
    selected: dict[str, str]
    decisions: pd.DataFrame
    others: pd.DataFrame
    by_site: pd.DataFrame
    weights: pd.DataFrame
    alarms: pd.DataFrame
    alarm_limits: dict[str, float]
    coverage: dict = field(default_factory=dict)


def candidates(cfg: dict, n_sites: int) -> dict[str, tuple[str, float]]:
    """Con una sola località il livello generale coincide con quello locale."""
    levels = (GENERAL, SITE) if n_sites > 1 else (GENERAL,)
    return {candidate_name(level, n0): (level, float(n0)) for level in levels for n0 in cfg["n0"]}


# ------------------------------------------------------------------- dati
def hourly_input(config: Config, store: Store, clock: Clock, location_id: str,
                 end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Previsioni corrette di una località e, a parte, la direzione del vento originale."""
    pairs = site_pairs(config, store, clock, location_id, end, (*CORRECTED_VARIABLES, DIRECTION))
    if pairs.empty:
        return pairs, pairs
    direction = pairs[pairs["variable"] == DIRECTION]
    fixed = correct(pairs, config.backtest)
    methods = config.weights["correction"]
    fixed["final"] = fixed["raw"]
    for variable, method in methods.items():
        m = fixed["variable"] == variable
        fixed.loc[m, "final"] = fixed.loc[m, method]
    fixed = cap_dew_point(fixed, {"final": "final"})
    fixed["value"] = fixed["final"]
    fixed["loss"] = (fixed["value"] - fixed["observed"]) ** 2
    return fixed[BASE], direction


def rain_input(config: Config, store: Store, clock: Clock, location_id: str, end: pd.Timestamp) -> pd.DataFrame:
    """Evento previsto e osservato (0/1) nelle 24 ore, con gli istanti di disponibilità."""
    close = int(config.regione_umbria["day_end_utc_hour"])
    fc = store.read("forecasts", clock, where={"location_id": location_id})
    fc = fc[(fc["variable"] == "precipitation") & (fc["valid_time"] < end) & (fc["lead_hours"] >= 24)]
    obs = _observations(store, clock, location_id)
    obs = obs[(obs["variable"] == "precipitation_24h") & (obs["valid_time"] < end)]
    if fc.empty or obs.empty:
        return pd.DataFrame()
    fc, _ = clip_forecast(fc)
    fc, _ = apply_exclusions(fc, list(config.verification.get("exclude", [])))
    everything = Period(fc["valid_time"].min() - pd.Timedelta(days=2), end)
    pairs = rain_pairs(fc, obs, everything, 24, close)
    # La somma si conosce davvero solo con l'ultima corsa; per prudenza i pesi
    # sono quelli noti alla prima.
    first = (fc.assign(window_end=window_end(fc["valid_time"], 24, close),
                       lead_day=(fc["lead_hours"] // 24).astype(int))
             .groupby(["model_id", "lead_day", "window_end"], as_index=False)["available_time"].min()
             .rename(columns={"available_time": "forecast_available"}))
    known = obs[["valid_time", "available_time"]].rename(
        columns={"valid_time": "window_end", "available_time": "obs_available"})
    pairs = pairs.merge(first, on=["model_id", "lead_day", "window_end"]).merge(known, on="window_end")
    threshold = float(config.weights["rain_event_mm"])
    value = (pairs["forecast"] >= threshold).astype(float)
    observed = (pairs["observed"] >= threshold).astype(float)
    return pairs.assign(variable=RAIN, value=value, observed=observed, loss=(value - observed) ** 2)[BASE]


# --------------------------------------------------------------- composita
def _composites(parts: dict[str, pd.DataFrame], variable: str, lead: int, config: Config,
                directions: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[pd.DataFrame]]:
    """Composite di tutte le località per una grandezza e un anticipo, e i pesi usati."""
    cfg = config.weights
    emission = int(config.backtest["emission_utc_hour"])
    models = sorted(set().union(*(p["model_id"].unique() for p in parts.values())))
    families = np.array([config.model(m).family for m in models])
    column = {m: i for i, m in enumerate(models)}
    origin = min(p["valid_time"].min() for p in parts.values()).floor("D")
    last = max(p["valid_time"].max() for p in parts.values()).floor("D")
    n_days = (last - origin).days + 1
    origin_ns = origin.value if origin.unit == "ns" else origin.as_unit("ns").value
    sites, state_input = list(parts), []
    for p in parts.values():
        if variable != RAIN:  # le revisioni arrivate mesi dopo allora non si conoscevano
            limit = pd.Timedelta(days=int(config.backtest["max_obs_delay_days"]))
            p = p[p["obs_available"] - p["valid_time"] <= limit]
        state_input.append(site_loss((p["valid_time"].dt.floor("D") - origin).dt.days.to_numpy(),
                                     p["model_id"].map(column).to_numpy(), p["loss"].to_numpy(),
                                     to_ns(p["obs_available"]), n_days, len(models)))
    state = error_state(state_input, origin_ns, cfg, emission)
    options = candidates(cfg, len(sites))
    history = {name: weight_history(state, families, cfg, level, n0) for name, (level, n0) in options.items()}

    out, tables = {}, []
    updates = pd.DatetimeIndex(origin + pd.to_timedelta(np.arange(n_days), unit="D") + pd.Timedelta(hours=emission))
    for s, (site, p) in enumerate(parts.items()):
        wide = p.pivot(index="valid_time", columns="model_id", values="value").reindex(columns=models)
        info = p.groupby("valid_time").agg(observed=("observed", "first"), available=("forecast_available", "min"))
        info = info.reindex(wide.index)
        # Un solo istante di emissione per ora prevista: il più prudente tra i modelli.
        row = ((to_ns(last_update(info["available"], emission)) - origin_ns) // _DAY_NS).astype(int)
        usable = row >= 0
        row = np.maximum(row, 0)
        values = wide.to_numpy(float)
        ready = state.eligible[row, s] & ~np.isnan(values)
        keep = usable & (ready.sum(-1) >= int(cfg["min_models"]))
        if not keep.any():
            continue
        values, row, ready = values[keep], row[keep], ready[keep]
        weight = {"equal": ready.astype(float), "family": family_equal(ready, families),
                  "best": best_single(state.error[row, s], ready),
                  "ecmwf": ready * (np.array(models) == cfg["reference_model"])}
        weight |= {name: h[row, s] for name, h in history.items()}
        frame = pd.DataFrame({"variable": variable, "model_id": "composita", "lead_day": lead,
                              "valid_time": wide.index[keep], "observed": info["observed"].to_numpy()[keep]})
        out[site] = frame.assign(**{name: combine(values, w) for name, w in weight.items()})
        if variable == "wind_speed_10m" and site in directions:
            d = directions[site]
            d = d[d["lead_day"] == lead]
            angle = d.pivot(index="valid_time", columns="model_id", values="forecast")
            angle = np.deg2rad(angle.reindex(index=wide.index[keep], columns=models).to_numpy(float))
            seen = d.groupby("valid_time")["observed"].first().reindex(wide.index[keep]).to_numpy(float)
            strong = (frame["observed"] >= float(cfg["direction_min_speed"])).to_numpy() & ~np.isnan(seen)
            errors = {}
            for name, w in weight.items():
                w = np.where(np.isnan(angle), 0.0, w)
                u, v = combine(values * np.sin(angle), w), combine(values * np.cos(angle), w)
                theta = np.rad2deg(np.arctan2(u, v))
                errors[name] = np.abs((theta - seen + 180) % 360 - 180)
            out[f"{site}|direzione"] = frame.assign(variable=DIRECTION, observed=0.0, **errors)[strong]
        for name, h in history.items():
            t = pd.DataFrame(h[:, s], columns=models).assign(update=updates)
            t = t.melt(id_vars="update", var_name="model_id", value_name="weight")
            t["n_useful"] = state.n_useful[:, s].T.ravel()
            tables.append(t[t["weight"] > 0].assign(site=site, variable=variable, lead_day=lead, method=name))
    return out, tables


def add_humidity(frame: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Rugiada mai sopra la temperatura; umidità ricalcolata dalle due composite dello stesso metodo."""
    keys = ["model_id", "lead_day", "valid_time"]
    frame = cap_dew_point(frame, {m: m for m in methods})
    t = frame[frame["variable"] == "temperature_2m"]
    td = frame[frame["variable"] == "dew_point_2m"]
    if t.empty or td.empty:
        return frame
    j = t.merge(td, on=keys, suffixes=("_t", "_td"))
    rh = {c: relative_humidity(j[f"{c}_t"], j[f"{c}_td"]) for c in [*methods, "observed"]}
    return pd.concat([frame, j[keys].assign(variable=HUMIDITY, **rh)], ignore_index=True)


def loss_table(frame: pd.DataFrame, methods: list[str], site: str) -> pd.DataFrame:
    """Errore assoluto; per la pioggia il quadrato (Brier Score)."""
    parts = []
    rain = frame["variable"] == RAIN
    if (~rain).any():
        parts.append(losses(frame[~rain], methods, site))
    if rain.any():
        r = frame[rain].copy()
        for m in methods:
            r[m] = (r[m] - r["observed"]) ** 2
        parts.append(losses(r.assign(observed=0.0), methods, site))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------- scelta
def _tests(table: pd.DataFrame, methods: dict[str, str], reference: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for variable, method in methods.items():
        t = table[(table["variable"] == variable) & _in_half(table, True)]
        for lead in ("tutti", *sorted(t["lead_day"].unique())):
            part = t if lead == "tutti" else t[t["lead_day"] == lead]
            rows.append({"variable": variable, "lead": str(lead), "method": method, "reference": reference,
                         "n": int(part["n"].sum()), **compare(part, method, reference, n_boot)})
    d = pd.DataFrame(rows)
    if len(d):
        d["p_holm"] = holm(d["p"])
        d["significant"] = d["p_holm"] < SIGNIFICANCE
        d["adopted"] = d["significant"] & (d["diff"] < 0) & (d["lead"] != "tutti")
    return d


def run(config: Config, store: Store, clock: Clock, start: datetime, end: datetime,
        site_ids: list[str]) -> WeightsResult:
    period = check_period(config, start, end, allow_closed=False)
    cfg = config.weights
    known = {s["id"]: s for s in config.verification["site"]}
    missing = [s for s in site_ids if s not in known]
    if missing:
        raise ConfigError(f"Località sconosciute: {missing}")

    hourly: dict[str, pd.DataFrame] = {}
    rain: dict[str, pd.DataFrame] = {}
    directions: dict[str, pd.DataFrame] = {}
    coverage: dict[str, dict] = {}
    alarms, limits = [], {}
    for site in site_ids:
        spec = known[site]
        coverage[site] = {}
        if "hourly" in spec:
            h, d = hourly_input(config, store, clock, spec["hourly"], period.end)
            if len(h):
                a, limit = abrupt_changes(h, config.backtest, site, period.start)
                alarms.append(a)
                limits[site] = limit
                hourly[site], directions[site] = h, d
            coverage[site]["ore previste"] = len(h)
        if "rain" in spec:
            r = rain_input(config, store, clock, spec["rain"], period.end)
            if len(r):
                rain[site] = r
            coverage[site]["giorni di pioggia previsti"] = len(r)

    frames: dict[str, list[pd.DataFrame]] = {}
    tables: list[pd.DataFrame] = []
    names = list(REFERENCES)
    for source, variables in ((hourly, CORRECTED_VARIABLES), (rain, (RAIN,))):
        for variable in variables:
            selected = {s: g[g["variable"] == variable] for s, g in source.items()}
            leads = sorted(set().union(*(g["lead_day"].unique() for g in selected.values()))) if selected else []
            for lead in leads:
                parts = {s: g[g["lead_day"] == lead] for s, g in selected.items()}
                parts = {s: g for s, g in parts.items() if len(g)}
                found, used = _composites(parts, variable, int(lead), config, directions)
                tables += used
                for key, frame in found.items():
                    frame = frame[frame["valid_time"] >= period.start]
                    frames.setdefault(key.split("|")[0], []).append(frame)
                    names += [c for c in frame.columns if c.startswith("pesi_") and c not in names]
    empty = pd.DataFrame()
    alarm_table = pd.concat(alarms, ignore_index=True) if alarms else empty
    result = WeightsResult(site_ids, period, dict(cfg["correction"]), {}, empty, empty, empty, empty, alarm_table,
                           limits, coverage)
    if not any(len(f) for fs in frames.values() for f in fs):
        return result

    # Una versione mancante per una grandezza (una sola località) equivale a quella generale.
    options = [n for n in names if n.startswith("pesi_")]
    joined: dict[str, pd.DataFrame] = {}
    for site, fs in frames.items():
        f = pd.concat(fs, ignore_index=True)
        for name in options:
            general = candidate_name(GENERAL, float(name.rsplit("_", 1)[1]))
            if name not in f:
                f[name] = np.nan
            f[name] = f[name].fillna(f[general])
        joined[site] = f
    table = pd.concat([loss_table(add_humidity(f, ["equal", *options]), ["equal", *options], s)
                       for s, f in joined.items()], ignore_index=True)
    table = eligible(table, int(config.backtest["min_stratum_days"]))
    choice = table[_in_half(table, False)]
    chosen = {v: min(options, key=lambda m: balanced_mae(choice[choice["variable"] == v], m))
              for v in (*CORRECTED_VARIABLES, RAIN) if (choice["variable"] == v).any()}
    if not chosen:
        return result
    if "wind_speed_10m" in chosen and (table["variable"] == DIRECTION).any():
        chosen[DIRECTION] = chosen["wind_speed_10m"]

    # Versione scelta in una sola colonna, poi l'umidità dalle grandezze scelte.
    final_parts, reference_parts = [], []
    for site, f in joined.items():
        f = f.copy()
        f["pesi"] = np.nan
        for variable, method in chosen.items():
            m = f["variable"] == variable
            f.loc[m, "pesi"] = f.loc[m, method]
        f = f[f["pesi"].notna()]
        columns = ["pesi", *REFERENCES]
        f = add_humidity(f, columns)
        final_parts.append(loss_table(f, ["pesi", "equal"], site))
        for reference in ("family", "best", "ecmwf"):
            g = f[f[reference].notna()]
            if len(g):
                reference_parts.append(loss_table(g, ["pesi", "equal", reference], site)
                                       .rename(columns={f"{k}:{reference}": f"{k}:rif" for k in ("abs", "sum", "sq")})
                                       .assign(reference=reference))
    days, n_boot = int(config.backtest["min_stratum_days"]), int(config.backtest["n_boot"])
    final = eligible(pd.concat(final_parts, ignore_index=True), days)
    variables = [v for v in LABELS if (final["variable"] == v).any()]
    result.decisions = _tests(final, dict.fromkeys(variables, "pesi"), "equal", n_boot)
    result.selected = chosen

    rows = []
    references = pd.concat(reference_parts, ignore_index=True) if reference_parts else empty
    for reference in ("family", "best", "ecmwf"):
        t = references[references["reference"] == reference] if len(references) else references
        if t.empty:
            continue
        t = eligible(t.drop(columns="reference"), days)
        t = t[_in_half(t, True)]
        for v in variables:
            part = t[t["variable"] == v]
            if len(part):
                rows.append({"variable": v, "reference": reference, **compare(part, "pesi", "rif", n_boot),
                             "mae_equal": balanced_mae(part, "equal")})
    result.others = pd.DataFrame(rows)
    even = final[_in_half(final, True)]
    g = even.groupby(["variable", "site"], as_index=False).sum(numeric_only=True)
    result.by_site = g[["variable", "site", "n"]].assign(equal=g["abs:equal"] / g["n"], pesi=g["abs:pesi"] / g["n"])
    used = pd.concat(tables, ignore_index=True)
    used = used[(used["update"] < period.end) & (used["method"] == used["variable"].map(chosen))]
    result.weights = used.assign(config_hash=config.hash, version=__version__, memory_days=int(cfg["memory_days"]))
    return result


# --------------------------------------------------------------- rapporto
def render_markdown(res: WeightsResult, config: Config, generated: datetime) -> str:
    p = res.period
    places = ", ".join(config.location(next(s.get("hourly") or s["rain"] for s in config.verification["site"]
                                            if s["id"] == i)).name for i in res.sites)
    lines = [f"# Pesi dinamici, prova {p.start:%Y-%m-%d} - {p.end - pd.Timedelta(days=1):%Y-%m-%d}", "",
             f"Località: {places}. Generato il {generated:%Y-%m-%d %H:%M} UTC.", "",
             "Riferimento: media semplice degli stessi modelli corretti, nelle stesse ore. Versione dei pesi scelta nei",
             "mesi dispari, risultati nei mesi pari. MAE per le grandezze continue, Brier Score per la pioggia, errore",
             "angolare per la direzione. Intervalli al 95% con blocchi di 7 giorni, p con correzione di Holm.",
             "Una sola località non basta per adottare un metodo (P8).", "",
             f"Correzione del bias usata (provvisoria, dalla prova su Perugia): {res.correction}.", ""]
    if res.decisions.empty:
        return "\n".join([*lines, "Nessun dato sufficiente.", ""])
    lines += ["## Versione scelta", "", "| Grandezza | Livello | n0 |", "| --- | --- | --- |"]
    for v, name in res.selected.items():
        _, level, n0 = name.split("_")
        lines.append(f"| {LABELS[v][0]} | {level} | {n0} |")
    lines += ["", "## Pesi dinamici contro media semplice (mesi di conferma)", "",
              "Differenza negativa = i pesi sbagliano meno.", "",
              "| Grandezza | Anticipo | Casi | Media semplice | Pesi | Variazione | Differenza (95%) | p Holm | Esito |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in res.decisions.iterrows():
        verdict = "supera la prova" if r.adopted else (
            "peggiora" if r.significant and r["diff"] > 0 else
            ("migliora" if r.significant else "differenza non dimostrata"))
        lines.append(f"| {LABELS[r.variable][0]} | {r.lead} | {r.n} | {r.mae_ref:.3f} | {r.mae:.3f} | "
                     f"{_pct(r.mae, r.mae_ref)} | {r['diff']:+.4f} ({r.lo:+.4f}; {r.hi:+.4f}) | {r.p_holm:.3f} | {verdict} |")
    names = {"family": "media per famiglia", "best": "miglior modello recente",
             "ecmwf": f"solo {config.weights['reference_model']}"}
    lines += ["", "## Altri confronti (mesi di conferma, tutti gli anticipi)", "",
              "Ogni riga usa solo i casi in cui il riferimento esiste. p senza correzione per confronti multipli.", "",
              "| Grandezza | Riferimento | Errore rif. | Media semplice | Pesi | Differenza pesi - rif. (95%) | p |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in res.others.iterrows():
        lines.append(f"| {LABELS[r.variable][0]} | {names[r.reference]} | {r.mae_ref:.3f} | {r.mae_equal:.3f} | {r.mae:.3f} | "
                     f"{r['diff']:+.4f} ({r.lo:+.4f}; {r.hi:+.4f}) | {r.p:.3f} |")
    lines += ["", "## Per località (mesi di conferma)", "",
              "| Grandezza | Località | Casi | Media semplice | Pesi | Variazione |", "| --- | --- | --- | --- | --- | --- |"]
    for _, r in res.by_site.iterrows():
        lines.append(f"| {LABELS[r.variable][0]} | {r.site} | {r.n} | {r.equal:.3f} | {r.pesi:.3f} | {_pct(r.pesi, r.equal)} |")
    lines += ["", "## Peso medio per modello", "", "Media del periodo; tra parentesi minimo e massimo.", ""]
    w = res.weights[res.weights["update"] >= p.start]
    models = sorted(w["model_id"].unique())
    lines += ["| Grandezza | Anticipo | " + " | ".join(models) + " |", "| --- |" + " --- |" * (len(models) + 1)]
    for (v, lead), g in w.groupby(["variable", "lead_day"]):
        s = g.groupby("model_id")["weight"].agg(["mean", "min", "max"])
        cells = [f"{100 * s.loc[m, 'mean']:.0f}% ({100 * s.loc[m, 'min']:.0f}-{100 * s.loc[m, 'max']:.0f})"
                 if m in s.index else "-" for m in models]
        lines.append(f"| {LABELS[v][0]} | {lead} | " + " | ".join(cells) + " |")
    lines += ["", "## Possibili cambi bruschi (P7, solo segnalazione)", "",
              "Errore settimanale di ogni modello rispetto agli altri, a un giorno di anticipo. Soglia tarata sul 2024",
              f"per al massimo un avviso l'anno per località: {res.alarm_limits}.", ""]
    if res.alarms.empty:
        lines.append("Nessuno.")
    else:
        lines += ["| Località | Modello | Grandezza | Settimana | Segno |", "| --- | --- | --- | --- | --- |"]
        for _, r in res.alarms.iterrows():
            lines.append(f"| {r.site} | {r.model_id} | {NAMES[r.variable][0]} | {r.day:%Y-%m-%d} | {r.direction} |")
    lines += ["", "## Note", "", f"- Dati: {res.coverage}.",
              "- Il pluviometro di Corciano segna circa il doppio dei vicini: leggere a parte la sua riga.",
              "- Un modello ha un peso solo dopo 180 giorni verificati a quell'anticipo (P1).",
              "- L'ora di emissione delle previsioni storiche è stimata."]
    return "\n".join(lines) + "\n"
