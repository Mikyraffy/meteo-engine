"""Coppie previsione-osservazione e metriche per modello (passo 3).

Proposta approvata da Michele (20-21 dic 2026):
- previsione all'ora H contro osservazione dell'ora H; solo osservazioni
  ``valid`` (qc-v1); giorni di anticipo 0-7;
- vento del 2026 dai METAR OGIMET (bollettino usato da Meteostat per l'ora);
- pioggia: accumulo di 24 ore a Ponte Felcino, giorno dalle 23 UTC alle 23
  UTC, solo giorni con tutte le 24 ore previste;
- valori previsti impossibili riportati al limite fisico, con conteggio;
- verifica della pressione rinviata (il riferimento osservato è il QNH);
- metriche: bias, MAE, RMSE, intervalli al 95% con bootstrap a blocchi di
  7 giorni; direzione con vento >= 2 m/s; pioggia: MAE, bias, eventi >= 1 mm.

Periodi (S7): 2024 avvio, 2025 validazione, 2026 test chiuso. Il codice
rifiuta di calcolare metriche oltre ``open_until`` (settings.toml
[verification]) se non autorizzato esplicitamente: il test finale deve restare
indipendente dalle scelte di metodo.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from .clock import Clock
from .config import Config
from .qc import clip_forecast
from .store import Store

HOURLY_VARIABLES = ("temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m",
                    "wind_direction_10m")


class ClosedPeriodError(ValueError):
    """Richiesta di metriche su un periodo ancora chiuso (validazione o test)."""


@dataclass(frozen=True)
class Period:
    start: pd.Timestamp
    end: pd.Timestamp  # escluso


def check_period(config: Config, start: datetime, end: datetime, allow_closed: bool) -> Period:
    open_until = pd.Timestamp(config.verification["open_until"], tz="UTC")
    p = Period(pd.Timestamp(start), pd.Timestamp(end))
    if p.end > open_until and not allow_closed:
        raise ClosedPeriodError(
            f"Il periodo dopo {open_until:%Y-%m-%d} è chiuso (S7: 2025 validazione, 2026 test). "
            "Servono un passo approvato e l'opzione esplicita.")
    return p


# ------------------------------------------------------------------ coppie
def _observations(store: Store, clock: Clock, location_id: str) -> pd.DataFrame:
    obs = store.read("observations", clock, where={"location_id": location_id})
    return obs[obs["qc_flag"] == "valid"]


def hourly_observations(obs: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Un valore per ora e variabile: Meteostat; dove manca, il METAR che Meteostat usa per quell'ora."""
    xs = rules["cross_source"]
    hourly = obs[(obs["source"] == xs["hourly_source"]) & obs["variable"].isin(HOURLY_VARIABLES)]
    hourly = hourly[["valid_time", "variable", "value"]].assign(obs_source=xs["hourly_source"])
    metar = obs[(obs["source"] == xs["metar_source"]) & obs["variable"].isin(HOURLY_VARIABLES)]
    parts = [hourly]
    # Ordine di preferenza: H:20, poi (H-1):50 (coerente con il controllo qualità).
    for minute in xs["metar_minutes"]:
        m = metar[metar["valid_time"].dt.minute == minute]
        hour = m["valid_time"].dt.floor("h") + (pd.Timedelta(hours=1) if minute >= 30 else pd.Timedelta(0))
        parts.append(pd.DataFrame({"valid_time": hour, "variable": m["variable"], "value": m["value"],
                                   "obs_source": f"{xs['metar_source']}:{minute:02d}"}))
    allobs = pd.concat(parts, ignore_index=True)
    return allobs.drop_duplicates(subset=["valid_time", "variable"], keep="first")


def hourly_pairs(forecasts: pd.DataFrame, obs_hourly: pd.DataFrame, period: Period) -> pd.DataFrame:
    fc = forecasts[forecasts["variable"].isin(HOURLY_VARIABLES)]
    fc = fc[(fc["valid_time"] >= period.start) & (fc["valid_time"] < period.end)]
    pairs = fc.merge(obs_hourly, on=["valid_time", "variable"], how="inner", suffixes=("_fc", "_obs"))
    pairs["lead_day"] = (pairs["lead_hours"] // 24).astype(int)
    return pairs.rename(columns={"value_fc": "forecast", "value_obs": "observed"})


def rain_day_end(valid_time: pd.Series, day_end_utc_hour: int) -> pd.Series:
    """Chiusura del giorno pluviometrico a cui appartiene l'accumulo orario dell'ora H.

    Il valore dell'ora H è l'accumulo dell'ora precedente: H appartiene al
    giorno che termina alla prossima chiusura >= H.
    """
    shift = pd.Timedelta(hours=24 - day_end_utc_hour)
    return (valid_time + shift - pd.Timedelta(seconds=1)).dt.floor("D") + pd.Timedelta(hours=day_end_utc_hour)


def daily_rain_pairs(forecasts: pd.DataFrame, rain: pd.DataFrame, period: Period,
                     day_end_utc_hour: int) -> pd.DataFrame:
    """Somma delle 24 ore previste sul giorno pluviometrico, solo giorni completi."""
    fc = forecasts[forecasts["variable"] == "precipitation"].copy()
    fc["day_end"] = rain_day_end(fc["valid_time"], day_end_utc_hour)
    fc["lead_day"] = (fc["lead_hours"] // 24).astype(int)
    daily = fc.groupby(["model_id", "lead_day", "day_end"]).agg(forecast=("value", "sum"), hours=("value", "size"))
    daily = daily[daily["hours"] == 24].reset_index()
    obs = rain[["valid_time", "value"]].rename(columns={"valid_time": "day_end", "value": "observed"})
    pairs = daily.merge(obs, on="day_end", how="inner")
    pairs = pairs[(pairs["day_end"] > period.start) & (pairs["day_end"] <= period.end)]
    return pairs.assign(variable="precipitation_24h", valid_time=pairs["day_end"])


# ----------------------------------------------------------------- metriche
def apply_exclusions(forecasts: pd.DataFrame, rules: list[dict]) -> tuple[pd.DataFrame, dict]:
    """Toglie le previsioni escluse per decisione documentata (config [[verification.exclude]]).

    Ogni regola: model_id, variable, after_lead_hours (esclude lead_hours > soglia).
    I giorni pluviometrici che restano incompleti vengono poi scartati da daily_rain_pairs.
    """
    removed: dict[str, int] = {}
    for r in rules:
        mask = ((forecasts["model_id"] == r["model_id"]) & (forecasts["variable"] == r["variable"])
                & (forecasts["lead_hours"] > int(r["after_lead_hours"])))
        n = int(mask.sum())
        if n:
            key = f"{r['model_id']} {r['variable']} > {int(r['after_lead_hours'])} h"
            removed[key] = removed.get(key, 0) + n
            forecasts = forecasts[~mask]
    return forecasts, removed


def _block_bootstrap(errors: pd.Series, times: pd.Series, stat, n_boot: int, seed: int) -> tuple[float, float]:
    """Intervallo al 95% ricampionando blocchi di 7 giorni (errori vicini sono correlati)."""
    blocks = times.dt.floor("7D")
    groups = [g.to_numpy() for _, g in errors.groupby(blocks)]
    if len(groups) < 5:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        values.append(stat(np.concatenate([groups[i] for i in pick])))
    return tuple(np.percentile(values, [2.5, 97.5]))


def continuous_metrics(pairs: pd.DataFrame, n_boot: int = 500, seed: int = 20261221) -> pd.DataFrame:
    rows = []
    for (variable, model, lead), g in pairs.groupby(["variable", "model_id", "lead_day"]):
        if variable == "wind_direction_10m":
            continue
        err = g["forecast"] - g["observed"]
        mae_ci = _block_bootstrap(err.abs(), g["valid_time"], np.mean, n_boot, seed)
        rmse_ci = _block_bootstrap(err, g["valid_time"], lambda e: float(np.sqrt(np.mean(e ** 2))), n_boot, seed)
        rows.append({"variable": variable, "model_id": model, "lead_day": lead, "n": len(g),
                     "bias": err.mean(), "mae": err.abs().mean(), "rmse": float(np.sqrt((err ** 2).mean())),
                     "mae_lo": mae_ci[0], "mae_hi": mae_ci[1], "rmse_lo": rmse_ci[0], "rmse_hi": rmse_ci[1]})
    return pd.DataFrame(rows)


def direction_metrics(pairs: pd.DataFrame, speed_obs: pd.DataFrame, min_speed: float = 2.0) -> pd.DataFrame:
    d = pairs[pairs["variable"] == "wind_direction_10m"]
    if d.empty:
        return pd.DataFrame()
    strong = speed_obs[(speed_obs["variable"] == "wind_speed_10m") & (speed_obs["value"] >= min_speed)]
    d = d[d["valid_time"].isin(strong["valid_time"])]
    diff = ((d["forecast"] - d["observed"] + 180) % 360 - 180).abs()
    return (d.assign(err=diff).groupby(["model_id", "lead_day"])
            .agg(n=("err", "size"), errore_angolare_medio=("err", "mean")).reset_index())


def rain_metrics(pairs: pd.DataFrame, threshold: float = 1.0) -> pd.DataFrame:
    rows = []
    for (model, lead), g in pairs.groupby(["model_id", "lead_day"]):
        err = g["forecast"] - g["observed"]
        f, o = g["forecast"] >= threshold, g["observed"] >= threshold
        rows.append({"model_id": model, "lead_day": lead, "n": len(g), "bias": err.mean(), "mae": err.abs().mean(),
                     "freq_prevista": f.mean(), "freq_osservata": o.mean(),
                     "successi": int((f & o).sum()), "falsi_allarmi": int((f & ~o).sum()),
                     "mancati": int((~f & o).sum()), "corretti_no": int((~f & ~o).sum()),
                     "brier_si_no": float((f != o).mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- insieme
def common_sample(pairs: pd.DataFrame, time_col: str = "valid_time", min_models: int = 3) -> pd.DataFrame:
    """Restringe le coppie alle ore (o ai giorni) in cui TUTTI i modelli presenti hanno una coppia.

    Per ogni variabile e giorno di anticipo si considerano i modelli con almeno
    la metà delle coppie del modello più completo (quelli con archivi brevi o
    bucati, come UKMO nel 2024, falserebbero il campione comune e restano solo
    nella tabella completa).
    """
    out = []
    for (variable, lead), g in pairs.groupby(["variable", "lead_day"]):
        counts = g.groupby("model_id").size()
        models = counts[counts >= counts.max() / 2].index
        if len(models) < min_models:
            continue
        g = g[g["model_id"].isin(models)]
        n_models = g.groupby(time_col)["model_id"].nunique()
        times = n_models[n_models == len(models)].index
        out.append(g[g[time_col].isin(times)])
    return pd.concat(out, ignore_index=True) if out else pairs.iloc[0:0]


@dataclass
class VerificationResult:
    period: Period
    continuous: pd.DataFrame
    direction: pd.DataFrame
    rain: pd.DataFrame
    common: pd.DataFrame
    rain_common: pd.DataFrame
    clipped: dict
    obs_sources: dict
    excluded: dict


def verify(config: Config, store: Store, clock: Clock, start: datetime, end: datetime,
           allow_closed: bool = False, n_boot: int = 500) -> VerificationResult:
    period = check_period(config, start, end, allow_closed)
    vcfg = config.verification
    clipped: dict[str, int] = {}

    # Si restringe al periodo e alle variabili confrontate PRIMA di limiti ed
    # esclusioni, così i conteggi del rapporto riguardano solo ciò che si verifica.
    fc = store.read("forecasts", clock, where={"location_id": vcfg["hourly_location"]})
    fc = fc[fc["variable"].isin(HOURLY_VARIABLES)
            & (fc["valid_time"] >= period.start) & (fc["valid_time"] < period.end)]
    fc, c1 = clip_forecast(fc)
    rules = list(vcfg.get("exclude", []))
    fc, e1 = apply_exclusions(fc, rules)
    obs = _observations(store, clock, vcfg["hourly_location"])
    obs_h = hourly_observations(obs, config.qc)
    pairs = hourly_pairs(fc, obs_h, period)

    day_end_hour = int(config.regione_umbria["day_end_utc_hour"])
    rain_fc = store.read("forecasts", clock, where={"location_id": vcfg["rain_location"]})
    rain_fc = rain_fc[rain_fc["variable"] == "precipitation"]
    rain_day = rain_day_end(rain_fc["valid_time"], day_end_hour)
    rain_fc = rain_fc[(rain_day > period.start) & (rain_day <= period.end)]
    rain_fc, c2 = clip_forecast(rain_fc)
    rain_fc, e2 = apply_exclusions(rain_fc, rules)
    rain_obs = _observations(store, clock, vcfg["rain_location"])
    rain_obs = rain_obs[rain_obs["variable"] == "precipitation_24h"]
    rpairs = daily_rain_pairs(rain_fc, rain_obs, period, day_end_hour)
    for d in (c1, c2):
        for k, v in d.items():
            clipped[k] = clipped.get(k, 0) + v
    excluded: dict[str, int] = {}
    for d in (e1, e2):
        for k, v in d.items():
            excluded[k] = excluded.get(k, 0) + v

    return VerificationResult(
        period=period,
        continuous=continuous_metrics(pairs, n_boot=n_boot),
        direction=direction_metrics(pairs, obs_h),
        rain=rain_metrics(rpairs),
        common=continuous_metrics(common_sample(pairs[pairs["variable"] != "wind_direction_10m"]), n_boot=n_boot),
        rain_common=rain_metrics(common_sample(rpairs)),
        clipped=clipped,
        excluded=excluded,
        obs_sources=pairs.groupby(["variable", "obs_source"]).size().to_dict() if len(pairs) else {},
    )


def render_markdown(res: VerificationResult, generated: datetime) -> str:
    p = res.period
    lines = [f"# Verifica dei modelli a Perugia: {p.start:%Y-%m-%d} - {(p.end - pd.Timedelta(days=1)):%Y-%m-%d}", "",
             f"Generato il {generated:%Y-%m-%d %H:%M} UTC. Solo osservazioni con etichetta `valid` (qc-v1).",
             "Errore = previsto - osservato. Tra parentesi l'intervallo al 95% (bootstrap a blocchi di 7 giorni).",
             "Queste sono le prestazioni dei singoli modelli nel periodo di avvio: nessun confronto con un sistema",
             "combinato, che non esiste ancora.", ""]
    names = {"temperature_2m": "Temperatura (°C)", "wind_speed_10m": "Velocità del vento (m/s)",
             "dew_point_2m": "Punto di rugiada (°C)", "relative_humidity_2m": "Umidità relativa (%)"}
    c = res.continuous
    for variable, title in names.items():
        sub = c[c["variable"] == variable] if len(c) else c
        lines += [f"## {title}", ""]
        if sub is None or sub.empty:
            lines += ["Nessuna coppia nel periodo (osservazione o previsione non disponibile).", ""]
            continue
        lines += ["| Modello | Giorno | Coppie | Bias | MAE | RMSE |", "| --- | --- | --- | --- | --- | --- |"]
        for _, r in sub.sort_values(["lead_day", "rmse"]).iterrows():
            ci = lambda lo, hi: "" if np.isnan(lo) else f" ({lo:.2f}-{hi:.2f})"
            lines.append(f"| {r.model_id} | G{r.lead_day} | {r.n} | {r.bias:+.2f} | {r.mae:.2f}{ci(r.mae_lo, r.mae_hi)} "
                         f"| {r.rmse:.2f}{ci(r.rmse_lo, r.rmse_hi)} |")
        lines.append("")
    lines += ["## Confronto su campione comune", "",
              "Stesse ore per tutti i modelli confrontati (esclusi, per ogni anticipo, i modelli con meno",
              "della metà delle coppie del più completo). Solo qui le differenze tra modelli sono confrontabili;",
              "se gli intervalli al 95% si sovrappongono, la differenza non è dimostrata.", ""]
    cm = res.common
    if cm is None or cm.empty:
        lines += ["Campione comune non disponibile.", ""]
    else:
        for variable, title in names.items():
            sub = cm[cm["variable"] == variable]
            if sub.empty:
                continue
            lines += [f"### {title}", "", "| Giorno | Modello | Ore comuni | Bias | MAE | RMSE |",
                      "| --- | --- | --- | --- | --- | --- |"]
            for _, r in sub.sort_values(["lead_day", "rmse"]).iterrows():
                ci = "" if np.isnan(r.rmse_lo) else f" ({r.rmse_lo:.2f}-{r.rmse_hi:.2f})"
                lines.append(f"| G{r.lead_day} | {r.model_id} | {r.n} | {r.bias:+.2f} | {r.mae:.2f} | {r.rmse:.2f}{ci} |")
            lines.append("")
        rc = res.rain_common
        if rc is not None and not rc.empty:
            lines += ["### Pioggia 24 h (giorni comuni)", "", "| Giorno | Modello | Giorni | Bias | MAE | Errore sì/no |",
                      "| --- | --- | --- | --- | --- | --- |"]
            for _, r in rc.sort_values(["lead_day", "mae"]).iterrows():
                lines.append(f"| G{r.lead_day} | {r.model_id} | {r.n} | {r.bias:+.2f} | {r.mae:.2f} | {r.brier_si_no:.3f} |")
            lines.append("")
    lines += ["## Direzione del vento (vento osservato >= 2 m/s)", ""]
    if res.direction.empty:
        lines += ["Nessuna coppia.", ""]
    else:
        lines += ["| Modello | Giorno | Coppie | Errore angolare medio (°) |", "| --- | --- | --- | --- |"]
        for _, r in res.direction.sort_values(["lead_day", "errore_angolare_medio"]).iterrows():
            lines.append(f"| {r.model_id} | G{r.lead_day} | {r.n} | {r.errore_angolare_medio:.0f} |")
        lines.append("")
    lines += ["## Pioggia in 24 ore a Ponte Felcino (giorno 23-23 UTC, soglia evento 1 mm)", ""]
    if res.rain.empty:
        lines += ["Nessuna coppia.", ""]
    else:
        lines += ["| Modello | Giorno | Giorni | Bias (mm) | MAE (mm) | Eventi prev./oss. | Successi | Falsi allarmi | Mancati | Errore sì/no |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in res.rain.sort_values(["lead_day", "mae"]).iterrows():
            lines.append(f"| {r.model_id} | G{r.lead_day} | {r.n} | {r.bias:+.2f} | {r.mae:.2f} | "
                         f"{r.freq_prevista:.0%}/{r.freq_osservata:.0%} | {r.successi} | {r.falsi_allarmi} | "
                         f"{r.mancati} | {r.brier_si_no:.3f} |")
        lines.append("")
    lines += ["## Note", "",
              f"- Valori previsti riportati al limite fisico (nel periodo e nelle variabili confrontate): {res.clipped or 'nessuno'}.",
              f"- Previsioni escluse per decisione documentata (valori orari tolti nel periodo): {res.excluded or 'nessuna'}.",
              f"- Origine delle osservazioni orarie: {res.obs_sources or 'nessuna'}.",
              "- Pressione non verificata: il riferimento osservato è il QNH (verifica rinviata).",
              "- Temperatura e punto di rugiada osservati sono al grado intero: l'arrotondamento aggiunge",
              "  circa 0,3 °C all'RMSE di ogni modello."]
    return "\n".join(lines) + "\n"
