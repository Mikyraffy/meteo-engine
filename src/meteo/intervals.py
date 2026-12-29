"""Intervalli, probabilità di pioggia e livelli di affidabilità: prova sul 2025 (passo 7, C1-C11).

Ogni coefficiente è stimato con le sole coppie la cui osservazione era già
disponibile al momento della stima, una volta alla settimana. Finestre, confini
dei livelli e soglia di divergenza si scelgono nei mesi dispari e si
controllano nei pari. Il 2026 resta chiuso.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from .backtest import NAMES, SIGNIFICANCE, _pct, balanced_mae, compare, eligible, holm, losses
from .bias import CORRECTED_VARIABLES
from .calibration import crps, fit_emos, fit_logistic, logistic, quantile, spread_parameters
from .clock import Clock
from .composite import RAIN, _composites, hourly_input, rain_input
from .config import Config, ConfigError
from .store import Store
from .verify import Period, check_period

CLASSES = ("ALTA", "BUONA", "MODERATA", "BASSA", "MOLTO BASSA")
TRUNCATED = ("wind_speed_10m",)
RAIN_CLASS_THRESHOLD = 1.0


@dataclass
class IntervalsResult:
    sites: list[str]
    period: Period
    windows: dict[str, int]
    decisions: pd.DataFrame
    adopted: dict[str, str]
    coverage: pd.DataFrame
    rain: pd.DataFrame
    reliability: pd.DataFrame
    classes: pd.DataFrame
    class_ok: dict[str, bool]
    downgrades: pd.DataFrame
    data: dict = field(default_factory=dict)


# --------------------------------------------------------------- composite
def continuous_frame(config: Config, inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Composita di partenza e dispersione tra i modelli, una riga per ora e anticipo."""
    rows = []
    for variable in CORRECTED_VARIABLES:
        selected = {s: g[g["variable"] == variable] for s, g in inputs.items()}
        for lead in sorted(set().union(*(g["lead_day"].unique() for g in selected.values()))) if selected else []:
            parts = {s: g[g["lead_day"] == lead] for s, g in selected.items()}
            found, _ = _composites({s: g for s, g in parts.items() if len(g)}, variable, int(lead), config, {},
                                   with_weights=False)
            rows += [f.assign(site=s, center=f[config.intervals["center"]]) for s, f in found.items()]
    if not rows:
        return pd.DataFrame()
    keep = ["site", "variable", "lead_day", "valid_time", "observed", "center", "variance", "present", "update",
            "obs_available"]
    out = pd.concat([r[keep] for r in rows], ignore_index=True)
    # Osservazioni riviste mesi dopo: servono alla verifica, non alle stime.
    limit = pd.Timedelta(days=int(config.backtest["max_obs_delay_days"]))
    return out.assign(timely=out["obs_available"] - out["valid_time"] <= limit)


def rain_frame(config: Config, inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Predittori della pioggia: radice della media prevista e quota di modelli sopra ogni soglia."""
    rows = []
    leads = sorted(set().union(*(g["lead_day"].unique() for g in inputs.values()))) if inputs else []
    for lead in leads:
        parts = {s: g[g["lead_day"] == lead] for s, g in inputs.items()}
        parts = {s: g for s, g in parts.items() if len(g)}

        def combined(value, observed):
            changed = {s: g.assign(value=value(g), observed=observed(g)) for s, g in parts.items()}
            return _composites(changed, RAIN, int(lead), config, {}, with_weights=False)[0]

        amounts = combined(lambda g: g["amount"], lambda g: g["amount_observed"])
        shares = {t: combined(lambda g, t=t: (g["amount"] >= t).astype(float), lambda g: g["amount_observed"])
                  for t in config.intervals["rain_thresholds_mm"]}
        for site, f in amounts.items():
            for t, found in shares.items():
                rows.append(pd.DataFrame({
                    "site": site, "threshold": t, "lead_day": lead, "valid_time": f["valid_time"],
                    "observed": (f["observed"] >= t).astype(float), "root_mean": np.sqrt(f["equal"].clip(lower=0)),
                    "share": found[site]["equal"], "present": f["present"], "variance": f["variance"],
                    "update": f["update"], "obs_available": f["obs_available"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ------------------------------------------------------------------ stime
def _refits(updates: pd.Series, every: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Istanti di stima e, per ogni riga, l'ultima stima non successiva all'emissione."""
    times = pd.date_range(updates.min(), updates.max(), freq=f"{every}D")
    return times, times.searchsorted(pd.DatetimeIndex(updates), side="right") - 1


def calibrate_continuous(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Aggiunge centro e ampiezza per ogni finestra, con (emos) e senza (fisso) dispersione."""
    parts = []
    band = frame["valid_time"].dt.hour // int(cfg["hours_per_band"])
    for (_, variable, _, _), g in frame.groupby(["site", "variable", "lead_day", band], sort=True):
        g = g.sort_values("valid_time")
        truncated = variable in TRUNCATED
        times, row = _refits(g["update"], int(cfg["refit_days"]))
        y, center, variance = (g[c].to_numpy(float) for c in ("observed", "center", "variance"))
        known, valid = pd.DatetimeIndex(g["obs_available"]), pd.DatetimeIndex(g["valid_time"])
        day = valid.floor("D")
        timely = g["timely"].to_numpy()
        new = {}
        for window in cfg["windows_days"]:
            for name, use_spread in (("emos", True), ("fisso", False)):
                coef = np.full((len(times), 3), np.nan)
                previous = None
                for i, now in enumerate(times):
                    m = timely & (known <= now) & (valid > now - pd.Timedelta(days=int(window)))
                    if day[m].nunique() < int(cfg["min_training_days"]):
                        continue
                    previous = coef[i] = fit_emos(y[m], center[m], variance[m], truncated, use_spread, previous)
                mu, sigma = spread_parameters(coef[row], center, variance)
                new[f"mu:{name}_{window}"], new[f"sd:{name}_{window}"] = mu, sigma
        parts.append(g.assign(**new))
    out = pd.concat(parts, ignore_index=True)
    return out.assign(**{"mu:grezzo": out["center"], "sd:grezzo": np.sqrt(np.maximum(out["variance"], 1e-4))})


def calibrate_rain(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Probabilità logistica e frequenza storica nota all'emissione."""
    parts = []
    pooled = frame["threshold"] >= float(cfg["pooled_from_mm"])
    group = frame["site"].where(~pooled, "tutte")
    for _, g in frame.groupby([frame["threshold"], frame["lead_day"], group], sort=True):
        g = g.sort_values(["valid_time", "site"])
        times, row = _refits(g["update"], int(cfg["refit_days"]))
        x, y = g[["root_mean", "share"]].to_numpy(float), g["observed"].to_numpy(float)
        known, valid = pd.DatetimeIndex(g["obs_available"]), pd.DatetimeIndex(g["valid_time"])
        coef, climate = np.full((len(times), 3), np.nan), np.full(len(times), np.nan)
        previous = None
        for i, now in enumerate(times):
            m = (known <= now) & (valid > now - pd.Timedelta(days=int(cfg["rain_window_days"])))
            events = y[m].sum()
            if events < int(cfg["min_events"]) or m.sum() - events < int(cfg["min_events"]):
                continue
            previous = coef[i] = fit_logistic(y[m], x[m], float(cfg["logistic_ridge"]), previous)
            climate[i] = y[m].mean()
        parts.append(g.assign(probability=logistic(coef[row], x), climate=climate[row]))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- verifica
def _even(times: pd.Series) -> pd.Series:
    return times.dt.month % 2 == 0


def score_table(frame: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    """Punteggi già calcolati (mai negativi) nel formato di ``losses``."""
    base = frame[["variable", "lead_day", "valid_time", "site"]].assign(model_id="composita", observed=0.0, **scores)
    return pd.concat([losses(g, list(scores), s) for s, g in base.groupby("site")], ignore_index=True)


def _test(table: pd.DataFrame, method: str, reference: str, n_boot: int, **label) -> dict:
    return {**label, "method": method, "reference": reference, "n": int(table["n"].sum()),
            **compare(table, method, reference, n_boot)}


def assign_classes(uncertainty: pd.Series, limits: np.ndarray) -> np.ndarray:
    return np.searchsorted(limits, uncertainty.to_numpy(float), side="right")


def class_table(frame: pd.DataFrame, variable: str) -> tuple[pd.DataFrame, bool]:
    """Errore reale per livello nei mesi di conferma; deve crescere sempre."""
    g = frame.groupby("class").agg(n=("error", "size"), error=("error", "mean"), inside=("inside", "mean"),
                                   uncertainty=("uncertainty", "mean")).reindex(range(5))
    ok = bool(g["error"].notna().all() and (np.diff(g["error"]) > 0).all())
    return g.reset_index().assign(variable=variable, level=list(CLASSES)), ok


def downgrade_test(frame: pd.DataFrame, flag: str, n_boot: int, seed: int = 20261224) -> dict:
    """A parità di livello, i casi segnalati sbagliano di più? (C9)"""
    f = frame.assign(block=frame["valid_time"].dt.floor("7D"), key=frame["class"] * 2 + frame[flag].astype(int))
    index = sorted(f["block"].unique())
    total = f.pivot_table(index="block", columns="key", values="error", aggfunc="sum").reindex(
        index=index, columns=range(10)).fillna(0.0).to_numpy()
    n = f.pivot_table(index="block", columns="key", values="error", aggfunc="size").reindex(
        index=index, columns=range(10)).fillna(0.0).to_numpy()

    def difference(total, n):
        mean = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
        delta, weight = mean[..., 1::2] - mean[..., 0::2], n[..., 1::2]
        good = ~np.isnan(delta)
        mass = np.where(good, weight, 0).sum(-1)
        return np.divide(np.where(good, delta * weight, 0).sum(-1), mass, out=np.full(mass.shape, np.nan), where=mass > 0)

    share = float(f[flag].mean())
    out = {"share": share, "diff": float(difference(total.sum(0), n.sum(0))), "lo": np.nan, "hi": np.nan, "p": np.nan}
    if len(index) < 5 or not 0 < share < 1:
        return out
    weight = np.random.default_rng(seed).multinomial(len(index), np.full(len(index), 1 / len(index)), size=n_boot)
    boot = difference(weight @ total, weight @ n)
    boot = boot[~np.isnan(boot)]
    if len(boot) < n_boot / 2:
        return out
    out["lo"], out["hi"] = np.percentile(boot, [2.5, 97.5])
    out["p"] = min(1.0, 2 * (min((boot <= 0).sum(), (boot >= 0).sum()) + 1) / (len(boot) + 1))
    return out


def reliability_table(rain: pd.DataFrame) -> pd.DataFrame:
    r = rain[rain["threshold"] == RAIN_CLASS_THRESHOLD]
    bins = pd.cut(r["probability"], [0, .1, .3, .5, .7, .9, 1], include_lowest=True,
                  labels=["0-10%", "10-30%", "30-50%", "50-70%", "70-90%", "90-100%"])
    return r.groupby(bins, observed=True).agg(n=("observed", "size"), predicted=("probability", "mean"),
                                              frequency=("observed", "mean")).reset_index(names="bin")


def run(config: Config, store: Store, clock: Clock, start: datetime, end: datetime,
        site_ids: list[str]) -> IntervalsResult:
    period = check_period(config, start, end, allow_closed=False)
    cfg = config.intervals
    n_boot, min_days = int(config.backtest["n_boot"]), int(config.backtest["min_stratum_days"])
    known = {s["id"]: s for s in config.verification["site"]}
    missing = [s for s in site_ids if s not in known]
    if missing:
        raise ConfigError(f"Località sconosciute: {missing}")
    hourly, rain_in = {}, {}
    for site in site_ids:
        spec = known[site]
        if "hourly" in spec:
            h, _ = hourly_input(config, store, clock, spec["hourly"], period.end)
            if len(h):
                hourly[site] = h
        if "rain" in spec:
            r = rain_input(config, store, clock, spec["rain"], period.end)
            if len(r):
                rain_in[site] = r
    empty = pd.DataFrame()
    result = IntervalsResult(site_ids, period, {}, empty, {}, empty, empty, empty, empty, {}, empty)

    tests, coverage, classes, downgrades = [], [], [], []
    low, high = (1 - float(cfg["level"])) / 2, (1 + float(cfg["level"])) / 2

    def judge(frame: pd.DataFrame, variable: str) -> None:
        """Livelli e declassamenti: confini dai mesi dispari, controllo nei pari."""
        even = _even(frame["valid_time"])
        if even.all() or not even.any():
            return
        limits = np.quantile(frame.loc[~even, "uncertainty"], [.2, .4, .6, .8])
        typical = frame[~even].groupby(["site", "lead_day"])["variance"].median().rename("typical")
        frame = frame.join(typical, on=["site", "lead_day"])
        ratio = np.sqrt(frame["variance"] / frame["typical"].where(frame["typical"] > 0))
        frame = frame.assign(**{
            "class": assign_classes(frame["uncertainty"], limits),
            "modelli in disaccordo": ratio > ratio[~even].quantile(float(cfg["divergence_quantile"])),
            "mancano modelli": frame["present"] < float(cfg["min_present_share"])})
        check = frame[_even(frame["valid_time"])]
        table, ok = class_table(check, variable)
        classes.append(table)
        result.class_ok[variable] = ok
        for flag in ("modelli in disaccordo", "mancano modelli"):
            downgrades.append({"variable": variable, "flag": flag, **downgrade_test(check, flag, n_boot)})

    if hourly:
        frame = continuous_frame(config, hourly)
        if len(frame):
            full = calibrate_continuous(frame, cfg)
            inside = full[full["valid_time"] >= period.start]
            for variable in CORRECTED_VARIABLES:
                g = inside[inside["variable"] == variable]
                names = [f"{m}_{w}" for m in ("emos", "fisso") for w in cfg["windows_days"]]
                g = g[g[[f"sd:{m}" for m in names]].notna().all(axis=1)]
                if g.empty:
                    continue
                truncated = variable in TRUNCATED
                y = g["observed"].to_numpy(float)
                # Il riferimento grezzo resta gaussiano anche per il vento troncato a zero.
                scores = {m: np.maximum(crps(y, g[f"mu:{m}"].to_numpy(), g[f"sd:{m}"].to_numpy(), truncated), 0)
                          for m in (*names, "grezzo")}
                table = eligible(score_table(g, scores), min_days)
                if table.empty:
                    continue
                month_even = table["day"].dt.month % 2 == 0
                window = min(cfg["windows_days"], key=lambda w: balanced_mae(table[~month_even], f"emos_{w}"))
                result.windows[variable] = int(window)
                confirm = table[month_even]
                for method, reference in ((f"emos_{window}", "grezzo"), (f"fisso_{window}", "grezzo"),
                                          (f"emos_{window}", f"fisso_{window}")):
                    tests.append(_test(confirm, method, reference, n_boot, variable=variable))
                result.adopted[variable] = window
                result.data[variable] = g
    decisions = pd.DataFrame(tests)
    if len(decisions):
        decisions["p_holm"] = holm(decisions["p"])
        decisions["significant"] = decisions["p_holm"] < SIGNIFICANCE

    for variable, g in list(result.data.items()):
        window = result.windows[variable]
        d = decisions[decisions["variable"] == variable].set_index(["method", "reference"])
        better = lambda m, r: bool(d.loc[(m, r), "significant"] and d.loc[(m, r), "diff"] < 0)  # noqa: E731
        emos, fixed = f"emos_{window}", f"fisso_{window}"
        if better(emos, "grezzo") and better(emos, fixed):
            method = emos
        elif better(fixed, "grezzo"):
            method = fixed
        else:
            method = "nessuno"
        result.adopted[variable] = method
        shown = fixed if method == "nessuno" else method
        truncated = variable in TRUNCATED
        mu, sd = g[f"mu:{shown}"].to_numpy(), g[f"sd:{shown}"].to_numpy()
        lower, upper = quantile(low, mu, sd, truncated), quantile(high, mu, sd, truncated)
        y = g["observed"].to_numpy(float)
        g = g.assign(uncertainty=upper - lower, inside=(y >= lower) & (y <= upper),
                     error=np.abs(y - quantile(0.5, mu, sd, truncated)))
        raw_low, raw_high = (quantile(p, g["mu:grezzo"].to_numpy(), g["sd:grezzo"].to_numpy(), truncated)
                             for p in (low, high))
        g["inside_raw"] = (y >= raw_low) & (y <= raw_high)
        even = g[_even(g["valid_time"])]
        for lead, part in (("tutti", even), *((str(k), v) for k, v in even.groupby("lead_day"))):
            blocks = part.groupby(part["valid_time"].dt.floor("7D"))["inside"].agg(["sum", "size"]).to_numpy(float)
            ci = (np.nan, np.nan)
            if len(blocks) >= 5:
                w = np.random.default_rng(20261224).multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)),
                                                               size=2000)
                ci = tuple(np.percentile((w @ blocks[:, 0]) / (w @ blocks[:, 1]), [2.5, 97.5]))
            share, limits = float(part["inside"].mean()), cfg["coverage_limits"]
            coverage.append({"variable": variable, "lead": lead, "n": len(part), "inside": share, "lo": ci[0], "hi": ci[1],
                             "inside_raw": float(part["inside_raw"].mean()), "width": float(part["uncertainty"].mean()),
                             "ok": limits[0] <= share <= limits[1]})
        judge(g, variable)
        result.data[variable] = g

    rain_rows = []
    if rain_in:
        frame = rain_frame(config, rain_in)
        if len(frame):
            full = calibrate_rain(frame, cfg)
            inside = full[(full["valid_time"] > period.start) & full["probability"].notna()]
            for threshold, g in inside.groupby("threshold"):
                g = g.assign(variable=RAIN)
                y = g["observed"].to_numpy(float)
                scores = {"logistica": (g["probability"] - y) ** 2, "quota": (g["share"] - y) ** 2,
                          "frequenza": (g["climate"] - y) ** 2}
                table = eligible(score_table(g, scores), min_days)
                table = table[table["day"].dt.month % 2 == 0] if len(table) else table
                if table.empty:
                    continue
                events = int(g.loc[_even(g["valid_time"]) & (g["lead_day"] == g["lead_day"].min()), "observed"].sum())
                for reference in ("quota", "frequenza"):
                    rain_rows.append(_test(table, "logistica", reference, n_boot, threshold=threshold, events=events))
            if len(inside):
                even = inside[_even(inside["valid_time"])]
                result.reliability = reliability_table(even)
                g = inside[inside["threshold"] == RAIN_CLASS_THRESHOLD]
                if len(g):
                    p = g["probability"]
                    judge(g.assign(uncertainty=p * (1 - p), error=(p - g["observed"]) ** 2, inside=np.nan), RAIN)
                result.data[RAIN] = inside
    rain = pd.DataFrame(rain_rows)
    if len(rain):
        rain["p_holm"] = holm(rain["p"])
        rain["significant"] = rain["p_holm"] < SIGNIFICANCE
    down = pd.DataFrame(downgrades)
    if len(down):
        down["p_holm"] = holm(down["p"])
        down["keep"] = (down["p_holm"] < SIGNIFICANCE) & (down["diff"] > 0)
    result.decisions, result.rain, result.downgrades = decisions, rain, down
    result.coverage = pd.DataFrame(coverage)
    result.classes = pd.concat(classes, ignore_index=True) if classes else empty
    return result


# --------------------------------------------------------------- rapporto
def _label(variable: str) -> str:
    return "Pioggia >= 1 mm in 24 h" if variable == RAIN else NAMES[variable][0]


def render_markdown(res: IntervalsResult, config: Config, generated: datetime) -> str:
    p = res.period
    places = ", ".join(config.location(next(s.get("hourly") or s["rain"] for s in config.verification["site"]
                                            if s["id"] == i)).name for i in res.sites)
    lines = [f"# Intervalli e affidabilità, prova {p.start:%Y-%m-%d} - {p.end - pd.Timedelta(days=1):%Y-%m-%d}", "",
             f"Località: {places}. Generato il {generated:%Y-%m-%d %H:%M} UTC.", "",
             "Finestre e confini scelti nei mesi dispari, risultati nei mesi pari. Valore centrale: media semplice dei",
             "modelli corretti. Intervalli al 95% con blocchi di 7 giorni, p con correzione di Holm.",
             "Una sola località non basta per adottare un metodo.", ""]
    if res.decisions.empty and res.rain.empty:
        return "\n".join([*lines, "Nessun dato sufficiente.", ""])
    if len(res.decisions):
        lines += ["## Metodo che supera la prova", "", "| Grandezza | Finestra scelta | Metodo |", "| --- | --- | --- |"]
        text = {"emos": "ampiezza che dipende dal disaccordo tra modelli", "fisso": "ampiezza fissa dagli errori passati",
                "nessuno": "nessuno: affidabilità non determinata"}
        for v, method in res.adopted.items():
            lines.append(f"| {_label(v)} | {res.windows[v]} giorni | {text[method.split('_')[0]]} |")
        lines += ["", "## Qualità della distribuzione (CRPS, più basso è meglio)", "",
                  "`emos` usa il disaccordo tra modelli, `fisso` no, `grezzo` è il disaccordo senza calibrazione.", "",
                  "| Grandezza | Metodo | Riferimento | Casi | CRPS rif. | CRPS metodo | Variazione | Differenza (95%) | p Holm | Significativa |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in res.decisions.iterrows():
            lines.append(f"| {_label(r.variable)} | {r.method} | {r.reference} | {r.n} | {r.mae_ref:.3f} | {r.mae:.3f} | "
                         f"{_pct(r.mae, r.mae_ref)} | {r['diff']:+.4f} ({r.lo:+.4f}; {r.hi:+.4f}) | {r.p_holm:.3f} | "
                         f"{'sì' if r.significant else 'no'} |")
        limits = config.intervals["coverage_limits"]
        lines += ["", f"## Copertura dell'intervallo all'{config.intervals['level']:.0%}", "",
                  f"Deve stare tra {limits[0]:.0%} e {limits[1]:.0%}. \"Grezzo\" = intervallo ricavato dal solo disaccordo.", "",
                  "| Grandezza | Anticipo | Casi | Copertura (95%) | Grezzo | Ampiezza media | Esito |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in res.coverage.iterrows():
            lines.append(f"| {_label(r.variable)} | {r.lead} | {r.n} | {r.inside:.1%} ({r.lo:.1%}-{r.hi:.1%}) | "
                         f"{r.inside_raw:.1%} | {r.width:.2f} {NAMES[r.variable][1]} | {'ok' if r.ok else 'fuori'} |")
    lines += ["", "## Probabilità di pioggia in 24 ore (Brier Score)", ""]
    if res.rain.empty:
        lines.append("Dati insufficienti.")
    else:
        lines += ["`quota` = quota di modelli che superano la soglia; `frequenza` = frequenza storica nota.",
                  "Giorni piovosi = giorni osservati sopra soglia nei mesi di conferma.", "",
                  "| Soglia | Giorni piovosi | Riferimento | Brier rif. | Brier logistica | Variazione | Differenza (95%) | p Holm | Significativa |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for _, r in res.rain.iterrows():
            lines.append(f"| {r.threshold:g} mm | {r.events} | {r.reference} | {r.mae_ref:.4f} | {r.mae:.4f} | "
                         f"{_pct(r.mae, r.mae_ref)} | {r['diff']:+.4f} ({r.lo:+.4f}; {r.hi:+.4f}) | {r.p_holm:.3f} | "
                         f"{'sì' if r.significant else 'no'} |")
        done = set(res.rain["threshold"])
        for t in config.intervals["rain_thresholds_mm"]:
            if t not in done:
                lines.append(f"\nSoglia {t:g} mm: campione insufficiente (meno di {config.intervals['min_events']} eventi).")
        lines += ["", "Attendibilità per almeno 1 mm (tutti gli anticipi insieme):", "",
                  "| Probabilità | Casi | Media prevista | Frequenza osservata |", "| --- | --- | --- | --- |"]
        for _, r in res.reliability.iterrows():
            lines.append(f"| {r.bin} | {r.n} | {r.predicted:.0%} | {r.frequency:.0%} |")
    lines += ["", "## Livelli di affidabilità", "",
              "L'errore reale deve crescere sempre da ALTA a MOLTO BASSA (MAE; per la pioggia Brier).", "",
              "| Grandezza | " + " | ".join(CLASSES) + " | Esito |", "| --- |" + " --- |" * (len(CLASSES) + 1)]
    for v, g in res.classes.groupby("variable", sort=False):
        cells = ["-" if np.isnan(r.error) else f"{r.error:.2f} ({int(r.n)})" for _, r in g.iterrows()]
        lines.append(f"| {_label(v)} | " + " | ".join(cells) + f" | {'ok' if res.class_ok[v] else 'non determinata'} |")
    lines += ["", "Tra parentesi il numero di casi.", "", "## Declassamenti automatici (C9)", "",
              "A parità di livello, errore dei casi segnalati meno errore degli altri. Si tiene solo se è maggiore in modo",
              "significativo.", "", "| Grandezza | Condizione | Casi segnalati | Differenza (95%) | p Holm | Esito |",
              "| --- | --- | --- | --- | --- | --- |"]
    for _, r in res.downgrades.iterrows():
        lines.append(f"| {_label(r.variable)} | {r.flag} | {r.share:.1%} | {r['diff']:+.3f} ({r.lo:+.3f}; {r.hi:+.3f}) | "
                     f"{r.p_holm:.3f} | {'si tiene' if r.keep else 'non si usa'} |")
    lines += ["", "## Note", "",
              "- ALTA significa più sicura del solito per quella grandezza, non certa.",
              "- I dati non aggiornati (fonte irraggiungibile) si potranno declassare solo in esercizio, non in questa prova.",
              "- Manca il confronto con l'ensemble ufficiale di ECMWF, che non è in archivio.",
              "- La correzione del bias usata è provvisoria (prova su Perugia); l'ora di emissione è stimata.",
              "- Osservazioni di temperatura e rugiada al grado intero: allargano un poco gli intervalli."]
    text = "\n".join(lines) + "\n"
    return text.replace("+nan (+nan; +nan)", "non calcolabile").replace(" (nan%-nan%)", "")
