"""Prova sul 2025 della correzione del bias (passo 5, scelte B1-B6).

1. ``site_pairs`` legge le coppie di una località, con gli istanti in cui
   previsione e osservazione erano disponibili.
2. ``bias.correct`` corregge ogni previsione con le sole informazioni di allora.
3. La memoria si sceglie nei mesi dispari e si conferma nei mesi pari (B4), un
   metodo per variabile uguale per tutti i modelli (B5).
4. Un metodo passa solo se riduce il MAE in modo significativo e non peggiora in
   modo significativo nessun giorno di anticipo da 1 a 3.

Il 2024 serve solo ad avviare le stime: nessuna metrica. Il 2026 è chiuso.
Il giorno di anticipo 0 è escluso: nello storico la corsa usata spesso non era
ancora pubblicata all'ora prevista.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .bias import CORRECTED_VARIABLES, correct, ewma_name, methods
from .clock import Clock
from .config import Config, ConfigError
from .qc import clip_forecast
from .store import Store
from .verify import (Period, _observations, check_period, common_sample, derive_observations, hourly_observations,
                     relative_humidity)

STRATUM = ["site", "model_id", "lead_day"]
EARLY_LEADS = (1, 2, 3)
SIGNIFICANCE = 0.05
NAMES = {"temperature_2m": ("Temperatura", "°C"), "dew_point_2m": ("Punto di rugiada", "°C"),
         "wind_speed_10m": ("Velocità del vento", "m/s"), "pressure_msl": ("Pressione", "hPa"),
         "relative_humidity_2m": ("Umidità relativa", "%")}
SEASONS = {12: "Inverno", 1: "Inverno", 2: "Inverno", 3: "Primavera", 4: "Primavera", 5: "Primavera",
           6: "Estate", 7: "Estate", 8: "Estate", 9: "Autunno", 10: "Autunno", 11: "Autunno"}


@dataclass
class BacktestResult:
    sites: list[str]
    period: Period
    decisions: pd.DataFrame
    chosen: dict[str, str]  # variabile -> metodo adottato ("raw" = nessuna correzione)
    selected_alpha: dict[str, str]
    confirm: pd.DataFrame  # MAE, bias e RMSE per modello e anticipo, mesi pari
    seasons: pd.DataFrame
    mean_model: pd.DataFrame
    alarms: pd.DataFrame
    coverage: dict = field(default_factory=dict)


# ------------------------------------------------------------------ coppie
def site_pairs(config: Config, store: Store, clock: Clock, location_id: str, end: pd.Timestamp,
               variables: tuple[str, ...] = CORRECTED_VARIABLES) -> pd.DataFrame:
    """Coppie orarie con validità prima di ``end``; i periodi successivi non entrano nei calcoli."""
    loc = config.location(location_id)
    fc = store.read("forecasts", clock, where={"location_id": loc.id})
    fc = fc[fc["variable"].isin(variables) & (fc["valid_time"] < end) & (fc["lead_hours"] >= 24)
            & (fc["available_time"] < fc["valid_time"])]
    obs = _observations(store, clock, loc.id)
    obs = obs[obs["valid_time"] < end]
    if fc.empty or obs.empty:
        return pd.DataFrame()
    fc, _ = clip_forecast(fc)
    hourly = hourly_observations(derive_observations(obs, loc.elevation_m), config.qc)
    pairs = fc.merge(hourly.rename(columns={"available_time": "obs_available", "value": "observed"}),
                     on=["valid_time", "variable"], how="inner")
    pairs["lead_day"] = (pairs["lead_hours"] // 24).astype(int)
    pairs = pairs.rename(columns={"value": "forecast", "available_time": "forecast_available"})
    return pairs[["model_id", "variable", "lead_day", "valid_time", "forecast", "observed", "obs_available",
                  "forecast_available"]].reset_index(drop=True)


def cap_dew_point(corrected: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """Punto di rugiada mai sopra la temperatura. ``columns``: metodo rugiada -> metodo temperatura."""
    keys = ["model_id", "lead_day", "valid_time"]
    dew = corrected["variable"] == "dew_point_2m"
    temp = corrected[corrected["variable"] == "temperature_2m"].set_index(keys)
    if not dew.any() or temp.empty:
        return corrected
    index = pd.MultiIndex.from_frame(corrected.loc[dew, keys])
    out = corrected.copy()
    for dew_method, temp_method in columns.items():
        limit = temp[temp_method].reindex(index).to_numpy()
        value = out.loc[dew, dew_method].to_numpy()
        out.loc[dew, dew_method] = np.where(np.isnan(limit), value, np.minimum(value, limit))
    return out


def final_columns(corrected: pd.DataFrame, chosen: dict[str, str]) -> pd.DataFrame:
    """Colonne ``raw`` e ``final`` (metodo adottato), con l'umidità ricalcolata dai valori corretti."""
    keys = ["model_id", "lead_day", "valid_time"]
    out = corrected.copy()
    out["final"] = out["raw"]
    for variable, method in chosen.items():
        m = out["variable"] == variable
        out.loc[m, "final"] = out.loc[m, method]
    if chosen.get("dew_point_2m", "raw") != "raw" or chosen.get("temperature_2m", "raw") != "raw":
        out = cap_dew_point(out, {"final": "final"})
    t = out[out["variable"] == "temperature_2m"]
    td = out[out["variable"] == "dew_point_2m"]
    both = t.merge(td, on=keys, suffixes=("_t", "_td"))
    rh = both[keys].assign(variable="relative_humidity_2m",
                           raw=relative_humidity(both["raw_t"], both["raw_td"]),
                           final=relative_humidity(both["final_t"], both["final_td"]),
                           observed=relative_humidity(both["observed_t"], both["observed_td"]))
    return pd.concat([out[[*keys, "variable", "raw", "final", "observed"]], rh], ignore_index=True)


# ---------------------------------------------------------------- perdite
def losses(pairs: pd.DataFrame, columns: list[str], site: str) -> pd.DataFrame:
    """Somme per strato e giorno: bastano per MAE, bias, RMSE e ricampionamento."""
    day = pairs["valid_time"].dt.floor("D")
    base = pairs[["variable", "model_id", "lead_day"]].assign(site=site, day=day)
    out = None
    for c in columns:
        err = pairs[c] - pairs["observed"]
        part = base.assign(**{f"abs:{c}": err.abs(), f"sum:{c}": err, f"sq:{c}": err ** 2})
        if out is None:
            out = part.assign(n=1)
        else:
            out[[f"abs:{c}", f"sum:{c}", f"sq:{c}"]] = part[[f"abs:{c}", f"sum:{c}", f"sq:{c}"]]
    return out.groupby(["variable", *STRATUM, "day"], as_index=False).sum()


def _in_half(table: pd.DataFrame, even: bool) -> pd.Series:
    return (table["day"].dt.month % 2 == 0) == even


def eligible(table: pd.DataFrame, min_days: int) -> pd.DataFrame:
    """Strati con abbastanza giorni sia nei mesi di scelta sia in quelli di conferma."""
    keys = ["variable", *STRATUM]
    days = table.assign(even=_in_half(table, True)).groupby([*keys, "even"])["day"].nunique().unstack(fill_value=0)
    for half in (True, False):
        if half not in days:
            days[half] = 0
    good = days[(days[True] >= min_days) & (days[False] >= min_days)].index
    return table[pd.MultiIndex.from_frame(table[keys]).isin(good)]


def balanced_mae(table: pd.DataFrame, method: str) -> float:
    """Media dei MAE degli strati: ogni modello, anticipo e località pesa uguale."""
    g = table.groupby(STRATUM)[[f"abs:{method}", "n"]].sum()
    return float((g[f"abs:{method}"] / g["n"]).mean())


def compare(table: pd.DataFrame, method: str, reference: str, n_boot: int, seed: int = 20261224) -> dict:
    """MAE(metodo) - MAE(riferimento) con bootstrap a blocchi di 7 giorni comuni a tutti gli strati."""
    t = table.assign(diff=table[f"abs:{method}"] - table[f"abs:{reference}"], block=table["day"].dt.floor("7D"))
    diff = t.pivot_table(index="block", columns=STRATUM, values="diff", aggfunc="sum", fill_value=0.0).to_numpy(float)
    n = t.pivot_table(index="block", columns=STRATUM, values="n", aggfunc="sum", fill_value=0).to_numpy(float)
    result = {"mae": balanced_mae(table, method), "mae_ref": balanced_mae(table, reference),
              "diff": float((diff.sum(0) / n.sum(0)).mean()), "lo": np.nan, "hi": np.nan, "p": np.nan}
    if len(diff) < 5:
        return result
    rng = np.random.default_rng(seed)
    # Quante volte ogni blocco entra in ciascun ricampionamento.
    weight = rng.multinomial(len(diff), np.full(len(diff), 1 / len(diff)), size=n_boot).astype(float)
    total = weight @ n
    ratio = np.divide(weight @ diff, total, out=np.full_like(total, np.nan), where=total > 0)
    boot = np.nanmean(ratio, axis=1)
    result["lo"], result["hi"] = np.percentile(boot, [2.5, 97.5])
    tail = min((boot <= 0).sum(), (boot >= 0).sum())
    result["p"] = min(1.0, 2 * (tail + 1) / (n_boot + 1))
    return result


def holm(p: pd.Series) -> pd.Series:
    """Correzione di Holm; i confronti non calcolabili non sono mai significativi."""
    q = p.fillna(1.0).sort_values()
    m = len(q)
    adjusted = np.maximum.accumulate(q.to_numpy() * (m - np.arange(m))) if m else q.to_numpy()
    return pd.Series(np.minimum(adjusted, 1.0), index=q.index).reindex(p.index)


# ----------------------------------------------------------------- scelta
def decide(table: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict[str, str], dict[str, str]]:
    """Sceglie nei mesi dispari e conferma nei mesi pari, una decisione per variabile."""
    n_boot = int(cfg["n_boot"])
    variables = [v for v in CORRECTED_VARIABLES if (table["variable"] == v).any()]
    alphas, rows = {}, []
    for v in variables:
        t = table[table["variable"] == v]
        choice, confirm = t[_in_half(t, False)], t[_in_half(t, True)]
        alphas[v] = min((ewma_name(a) for a in cfg["alphas"]), key=lambda m: balanced_mae(choice, m))
        for method, reference in ((alphas[v], "raw"), ("regression", "raw"), ("regression", alphas[v])):
            rows.append({"variable": v, "method": method, "reference": reference, "lead": "1-7",
                         **compare(confirm, method, reference, n_boot)})
            for lead in EARLY_LEADS:
                part = confirm[confirm["lead_day"] == lead]
                if len(part):
                    rows.append({"variable": v, "method": method, "reference": reference, "lead": str(lead),
                                 **compare(part, method, reference, n_boot)})
    if not rows:
        return pd.DataFrame(), {}, {}
    d = pd.DataFrame(rows)
    d["p_holm"] = holm(d["p"])
    d["significant"] = d["p_holm"] < SIGNIFICANCE

    def passes(v: str, method: str, reference: str) -> bool:
        s = d[(d["variable"] == v) & (d["method"] == method) & (d["reference"] == reference)]
        overall = s[s["lead"] == "1-7"].iloc[0]
        worse = (s["lead"] != "1-7") & s["significant"] & (s["diff"] > 0)
        return bool(overall["significant"] and overall["diff"] < 0 and not worse.any())

    chosen = {}
    for v in variables:
        chosen[v] = alphas[v] if passes(v, alphas[v], "raw") else "raw"
        if passes(v, "regression", chosen[v]):
            chosen[v] = "regression"
    return d, chosen, alphas


def humidity_guard(final_table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """L'umidità non si sceglie: si controlla che le correzioni di T e rugiada non la peggiorino."""
    t = final_table[(final_table["variable"] == "relative_humidity_2m") & _in_half(final_table, True)]
    rows = []
    for lead in ("1-7", *EARLY_LEADS):
        part = t if lead == "1-7" else t[t["lead_day"] == lead]
        if len(part):
            rows.append({"variable": "relative_humidity_2m", "method": "final", "reference": "raw", "lead": str(lead),
                         **compare(part, "final", "raw", int(cfg["n_boot"]))})
    d = pd.DataFrame(rows)
    if len(d):
        d["p_holm"] = holm(d["p"])
        d["significant"] = d["p_holm"] < SIGNIFICANCE
    return d


# ---------------------------------------------------------------- rapporti
def _summary(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = table.groupby(keys, as_index=False).sum(numeric_only=True)
    out = g[keys].assign(n=g["n"])
    for c in ("raw", "final"):
        out[f"bias_{c}"] = g[f"sum:{c}"] / g["n"]
        out[f"mae_{c}"] = g[f"abs:{c}"] / g["n"]
        out[f"rmse_{c}"] = np.sqrt(g[f"sq:{c}"] / g["n"])
    return out


def mean_of_models(final: pd.DataFrame, site: str) -> pd.DataFrame:
    """Media semplice dei modelli, prima e dopo, solo nelle ore in cui ci sono tutti."""
    common = common_sample(final)
    if common.empty:
        return pd.DataFrame()
    mean = common.groupby(["variable", "lead_day", "valid_time"], as_index=False)[["raw", "final", "observed"]].mean()
    return losses(mean.assign(model_id="media"), ["raw", "final"], site)


def _relative_weekly_errors(values: pd.DataFrame) -> pd.DataFrame:
    """Errore medio settimanale di ogni modello meno quello degli altri, in deviazioni standard passate.

    Il confronto con gli altri modelli toglie gli errori comuni (tempo difficile,
    osservazioni sbagliate); la settimana riduce la correlazione tra i giorni.
    """
    one = values[(values["lead_day"] == 1) & values["variable"].isin(CORRECTED_VARIABLES)]
    one = one.assign(error=one["value"] - one["observed"])
    out = []
    for variable, g in one.groupby("variable"):
        wide = g.pivot(index="valid_time", columns="model_id", values="error")
        total, n = wide.sum(axis=1), wide.notna().sum(axis=1)
        others = wide.rsub(total, axis=0).div((n - 1).where(n > 1), axis=0)
        weekly = (wide - others).groupby(wide.index.floor("7D")).mean()
        z = weekly / weekly.expanding(8).std().shift(1)
        out.append(z.stack().rename("z").reset_index().set_axis(["day", "model_id", "z"], axis=1)
                   .assign(variable=variable))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["day", "model_id", "z", "variable"])


def _cusum(z: pd.DataFrame, slack: float, limit: float) -> list[dict]:
    rows = []
    for (variable, model), g in z.sort_values("day").groupby(["variable", "model_id"]):
        up = down = 0.0
        for day, value in zip(g["day"], g["z"]):
            up, down = max(0.0, up + value - slack), max(0.0, down - value - slack)
            if max(up, down) > limit:
                rows.append({"model_id": model, "variable": variable, "day": day, "direction":
                             "più alta degli altri" if up > down else "più bassa degli altri"})
                up = down = 0.0
    return rows


def abrupt_changes(values: pd.DataFrame, cfg: dict, site: str, start: pd.Timestamp) -> tuple[pd.DataFrame, float]:
    """Cambi bruschi di un modello rispetto agli altri (B6 e P7): segnala, non modifica nulla.

    La soglia è la più bassa che, sui dati prima di ``start``, dà al massimo
    ``cusum_alarms_per_year`` avvisi l'anno nella località (tutti i modelli insieme).
    """
    slack = float(cfg["cusum_slack"])
    z = _relative_weekly_errors(values).dropna()
    past = z[z["day"] < start]
    if past.empty:
        return pd.DataFrame(), float("nan")
    years = max(((past["day"].max() - past["day"].min()).days + 7) / 365.25, 1e-9)
    allowed = float(cfg["cusum_alarms_per_year"]) * max(years, 1.0)
    limit = float(cfg["cusum_min_threshold"])
    while len(_cusum(past, slack, limit)) > allowed:
        limit += 0.5
    # La somma riparte dall'inizio, ma si riportano solo gli avvisi del periodo.
    rows = [{"site": site, **r} for r in _cusum(z, slack, limit) if r["day"] >= start]
    return pd.DataFrame(rows), limit


def backtest(config: Config, store: Store, clock: Clock, start: datetime, end: datetime,
             site_ids: list[str]) -> BacktestResult:
    """Esegue la prova sulle località indicate; il periodo prima di ``start`` serve solo da avvio."""
    period = check_period(config, start, end, allow_closed=False)
    cfg = config.backtest
    sites = {s["id"]: s for s in config.verification["site"]}
    unknown = [s for s in site_ids if "hourly" not in sites.get(s, {})]
    if unknown:
        raise ConfigError(f"Località senza osservazioni orarie o sconosciute: {unknown}")

    def corrected(site: str) -> pd.DataFrame:
        pairs = site_pairs(config, store, clock, sites[site]["hourly"], period.end)
        if pairs.empty:
            return pairs
        out = correct(pairs, cfg)
        return cap_dew_point(out, {m: m for m in methods(cfg) if m != "raw"})

    cache: dict[str, pd.DataFrame] = {}
    tables, coverage = [], {}
    for site in site_ids:
        full = corrected(site)
        if full.empty:
            coverage[site] = {"coppie": 0}
            continue
        if len(site_ids) == 1:
            cache[site] = full
        inside = full[full["valid_time"] >= period.start]
        late = (full["obs_available"] - full["valid_time"]) > pd.Timedelta(days=int(cfg["max_obs_delay_days"]))
        coverage[site] = {"coppie": len(inside), "modelli": inside["model_id"].nunique(),
                          "osservazioni tardive": float(late.mean())}
        if len(inside):
            tables.append(losses(inside, methods(cfg), site))
    empty = pd.DataFrame()
    if not tables:
        return BacktestResult(site_ids, period, empty, {}, {}, empty, empty, empty, empty, coverage)
    table = eligible(pd.concat(tables, ignore_index=True), int(cfg["min_stratum_days"]))
    decisions, chosen, alphas = decide(table, cfg)

    finals, means, alarms = [], [], []
    for site in site_ids:
        if not coverage[site]["coppie"]:
            continue
        final = final_columns(cache[site] if site in cache else corrected(site), chosen)
        inside = final[final["valid_time"] >= period.start]
        finals.append(losses(inside, ["raw", "final"], site))
        means.append(mean_of_models(inside, site))
        found, limit = abrupt_changes(final.rename(columns={"final": "value"}), cfg, site, period.start)
        alarms.append(found)
        coverage[site]["soglia CUSUM"] = limit
    final_table = eligible(pd.concat(finals, ignore_index=True), int(cfg["min_stratum_days"]))
    decisions = pd.concat([decisions, humidity_guard(final_table, cfg)], ignore_index=True)
    even = final_table[_in_half(final_table, True)]
    seasons = final_table.assign(season=final_table["day"].dt.month.map(SEASONS))

    mean_rows = []
    mean_table = pd.concat(means, ignore_index=True)
    if len(mean_table):
        mean_even = mean_table[_in_half(mean_table, True)]
        for (variable, lead), g in mean_even.groupby(["variable", "lead_day"]):
            mean_rows.append({"variable": variable, "lead_day": lead, "n": int(g["n"].sum()),
                              **compare(g, "final", "raw", int(cfg["n_boot"]))})
    return BacktestResult(site_ids, period, decisions, chosen, alphas,
                          _summary(even, ["variable", *STRATUM]), _summary(seasons, ["variable", "season"]),
                          pd.DataFrame(mean_rows), pd.concat(alarms, ignore_index=True), coverage)


def _pct(new: float, old: float) -> str:
    return f"{100 * (new / old - 1):+.1f}%" if old else "n.d."


def render_markdown(res: BacktestResult, config: Config, generated: datetime) -> str:
    p = res.period
    places = ", ".join(config.location(next(s["hourly"] for s in config.verification["site"] if s["id"] == i)).name
                       for i in res.sites)
    lines = [f"# Correzione del bias, prova {p.start:%Y-%m-%d} - {p.end - pd.Timedelta(days=1):%Y-%m-%d}", "",
             f"Località: {places}. Generato il {generated:%Y-%m-%d %H:%M} UTC.", "",
             "Memoria scelta nei mesi dispari, risultati misurati nei mesi pari. MAE medio tra modelli, giorni di",
             "anticipo 1-7 e località, tutti con lo stesso peso. Intervalli al 95% con blocchi di 7 giorni, p con",
             "correzione di Holm. Una sola località non basta per adottare un metodo (B2).", ""]
    if res.decisions.empty:
        return "\n".join([*lines, "Nessun dato sufficiente.", ""])
    lines += ["## Esito per grandezza", "", "| Grandezza | Memoria scelta | Esito |", "| --- | --- | --- |"]
    for v, method in res.chosen.items():
        text = "nessuna correzione" if method == "raw" else f"supera la prova: {method}"
        lines.append(f"| {NAMES[v][0]} | {res.selected_alpha[v]} | {text} |")
    lines += ["", "## Confronti nei mesi di conferma", "",
              "Differenza negativa = il metodo sbaglia meno del riferimento.", "",
              "| Grandezza | Metodo | Riferimento | Anticipo | MAE rif. | MAE metodo | Differenza (95%) | p Holm | Significativa |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in res.decisions.iterrows():
        lines.append(f"| {NAMES[r.variable][0]} | {r.method} | {r.reference} | {r.lead} | {r.mae_ref:.3f} | {r.mae:.3f} | "
                     f"{r['diff']:+.3f} ({r.lo:+.3f}; {r.hi:+.3f}) | {r.p_holm:.3f} | {'sì' if r.significant else 'no'} |")
    lines += ["", "## Media semplice dei modelli, prima e dopo", "",
              "Solo ore con tutti i modelli confrontati. p senza correzione per confronti multipli.", ""]
    if res.mean_model.empty:
        lines.append("Campione comune non disponibile.")
    else:
        lines += ["| Grandezza | Anticipo | Ore | MAE prima | MAE dopo | Variazione | p |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in res.mean_model.iterrows():
            lines.append(f"| {NAMES[r.variable][0]} | {r.lead_day} | {r.n} | {r.mae_ref:.3f} | {r.mae:.3f} | "
                         f"{_pct(r.mae, r.mae_ref)} | {r.p:.3f} |")
    worse = res.confirm[res.confirm["mae_final"] > res.confirm["mae_raw"]]
    lines += ["", "## Dove peggiora", "",
              f"Strati (località, modello, anticipo) peggiorati: {len(worse)} su {len(res.confirm)}.", ""]
    for title, t, extra in (("## Dettaglio per modello (mesi di conferma)", res.confirm, STRATUM),
                            ("## Per stagione (tutto il periodo, mesi di scelta inclusi)", res.seasons, ["season"])):
        head = {"site": "Località", "model_id": "Modello", "lead_day": "Anticipo", "season": "Stagione"}
        lines += ["", title, "",
                  "| Grandezza | " + " | ".join(head[c] for c in extra)
                  + " | Coppie | Bias prima | Bias dopo | MAE prima | MAE dopo | Variazione | RMSE prima | RMSE dopo |",
                  "| --- |" + " --- |" * (len(extra) + 8)]
        for _, r in t.iterrows():
            lines.append(f"| {NAMES[r.variable][0]} | " + " | ".join(str(r[c]) for c in extra)
                         + f" | {r.n} | {r.bias_raw:+.2f} | {r.bias_final:+.2f} | {r.mae_raw:.2f} | {r.mae_final:.2f} | "
                         f"{_pct(r.mae_final, r.mae_raw)} | {r.rmse_raw:.2f} | {r.rmse_final:.2f} |")
    lines += ["", "## Possibili cambi bruschi (P7, solo segnalazione)", "",
              "Errore settimanale di ogni modello rispetto agli altri, a un giorno di anticipo.", ""]
    if res.alarms.empty:
        lines.append("Nessuno.")
    else:
        lines += ["| Località | Modello | Grandezza | Giorno | Segno |", "| --- | --- | --- | --- | --- |"]
        for _, r in res.alarms.iterrows():
            lines.append(f"| {r.site} | {r.model_id} | {NAMES[r.variable][0]} | {r.day:%Y-%m-%d} | {r.direction} |")
    lines += ["", "## Note", "", f"- Copertura: {res.coverage}.",
              "- L'ora di emissione delle previsioni storiche è stimata.",
              "- Le osservazioni arrivate dopo il limite di ritardo servono alla verifica ma non alle stime.",
              "- Ogni previsione usa l'ultimo aggiornamento delle 08 UTC non successivo alla sua pubblicazione."]
    return "\n".join(lines) + "\n"
