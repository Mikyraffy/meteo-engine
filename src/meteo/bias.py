"""Correzione del bias dei singoli modelli (passo 5, scelte S2 e B1-B6).

Per ogni modello, variabile, giorno di anticipo e ora UTC si confrontano:
- ``raw``: previsione originale;
- ``ewma_<alfa>``: media mobile esponenziale dell'errore (temperatura, punto di
  rugiada, pressione) oppure rapporto osservato/previsto (vento, con limiti);
- ``regression``: osservato = a + b·previsto, stimata sugli ultimi 45 giorni
  più ±45 giorni attorno alla stessa data dell'anno prima (B3).

Nessun dato futuro: lo stato si aggiorna una volta al giorno, all'ora di
emissione (08 UTC). Una previsione usa l'ultimo aggiornamento NON successivo
alla propria disponibilità, calcolato con le sole osservazioni già disponibili
in quel momento. Con meno di ``min_days`` giorni non si corregge nulla.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ADDITIVE = ("temperature_2m", "dew_point_2m", "pressure_msl")
CORRECTED_VARIABLES = ADDITIVE + ("wind_speed_10m",)
KEYS = ["model_id", "variable", "lead_day"]
_DAY = np.timedelta64(1, "D")


def ewma_name(alpha: float) -> str:
    return f"ewma_{alpha:g}"


def methods(cfg: dict) -> list[str]:
    return ["raw"] + [ewma_name(a) for a in cfg["alphas"]] + ["regression"]


def last_update(available: pd.Series, emission_hour: int) -> pd.Series:
    """Ultimo aggiornamento giornaliero dello stato non successivo a ``available``."""
    shift = pd.Timedelta(hours=emission_hour)
    return (available - shift).dt.floor("D") + shift


def _ns(times: pd.Series) -> np.ndarray:
    return times.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype("int64")


def _states(values: np.ndarray, valid: np.ndarray, alpha: float) -> np.ndarray:
    """Media esponenziale normalizzata dopo ogni giorno (righe); i giorni mancanti non pesano."""
    out = np.full(values.shape, np.nan)
    num, den = np.zeros(values.shape[1]), np.zeros(values.shape[1])
    filled = np.where(valid, values, 0.0)
    for d in range(len(values)):
        v = valid[d]
        num = np.where(v, (1 - alpha) * num + alpha * filled[d], num)
        den = np.where(v, (1 - alpha) * den + alpha, den)
        out[d] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return out


def _window(cum: np.ndarray, first: np.ndarray, last: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Somma delle righe first..last (incluse) da somme cumulate con una riga iniziale nulla."""
    n = len(cum) - 1
    lo, hi = np.clip(first, 0, n), np.clip(last + 1, 0, n)
    return np.where(hi > lo, cum[hi, hour] - cum[np.minimum(lo, hi), hour], 0.0)


def _correct_group(g: pd.DataFrame, variable: str, cfg: dict) -> dict[str, np.ndarray]:
    day = g["valid_time"].dt.tz_convert("UTC").dt.tz_localize(None).dt.floor("D").to_numpy().astype("datetime64[D]")
    hour = g["valid_time"].dt.hour.to_numpy()
    origin = day.min()
    row = ((day - origin) / _DAY).astype(int)
    n_days = row.max() + 1
    f, o = g["forecast"].to_numpy(float), g["observed"].to_numpy(float)

    F, O = np.full((n_days, 24), np.nan), np.full((n_days, 24), np.nan)
    avail = np.full((n_days, 24), np.iinfo("int64").min, dtype="int64")
    obs_available, valid_ns = _ns(g["obs_available"]), _ns(g["valid_time"])
    # Osservazioni arrivate o corrette molto tardi: allora non si conoscevano.
    timely = obs_available - valid_ns <= int(cfg["max_obs_delay_days"]) * 86_400 * 10**9
    F[row[timely], hour[timely]] = f[timely]
    O[row[timely], hour[timely]] = o[timely]
    avail[row[timely], hour[timely]] = obs_available[timely]
    avail = np.maximum.accumulate(avail, axis=0)
    ok = ~np.isnan(F) & ~np.isnan(O)

    # Ultimo giorno le cui osservazioni erano tutte note all'aggiornamento usato.
    update = last_update(g["forecast_available"], int(cfg["emission_utc_hour"]))
    update_ns = _ns(update)
    known = np.empty(len(g), dtype=int)
    for h in range(24):
        m = hour == h
        if m.any():
            known[m] = np.searchsorted(avail[:, h], update_ns[m], side="right") - 1
    update_row = ((update.dt.tz_localize(None).to_numpy().astype("datetime64[D]") - origin) / _DAY).astype(int)
    known = np.minimum(known, update_row)

    count = np.vstack([np.zeros(24), np.cumsum(ok, axis=0)])
    enough = (known >= 0) & (count[np.maximum(known, -1) + 1, hour] >= int(cfg["min_days"]))
    at = np.maximum(known, 0)

    out = {"raw": f}
    for alpha in cfg["alphas"]:
        if variable in ADDITIVE:
            bias = _states(F - O, ok, alpha)[at, hour]
            corrected = f - bias
        else:
            mean_f, mean_o = _states(F, ok, alpha)[at, hour], _states(O, ok, alpha)[at, hour]
            lo, hi = cfg["wind_factor_limits"]
            ratio = np.divide(mean_o, mean_f, out=np.ones_like(mean_o), where=mean_f > 0)
            corrected = f * np.clip(ratio, lo, hi)
        out[ewma_name(alpha)] = np.where(enough, corrected, f)

    sums = {}
    fill_f, fill_o = np.where(ok, F, 0.0), np.where(ok, O, 0.0)
    for name, a in (("n", ok.astype(float)), ("f", fill_f), ("o", fill_o), ("ff", fill_f ** 2), ("fo", fill_f * fill_o)):
        cum = np.vstack([np.zeros(24), np.cumsum(a, axis=0)])
        half, recent = int(cfg["regression_season_days"]), int(cfg["regression_recent_days"])
        sums[name] = (_window(cum, known - recent + 1, known, hour)
                      + _window(cum, row - 365 - half, np.minimum(row - 365 + half, known - recent), hour))
    n = sums["n"]
    safe = np.maximum(n, 1)
    var = sums["ff"] / safe - (sums["f"] / safe) ** 2
    cov = sums["fo"] / safe - sums["f"] * sums["o"] / safe ** 2
    usable = enough & (n >= int(cfg["regression_min_days"])) & (var > 1e-6)
    b = np.divide(cov, var, out=np.ones_like(var), where=var > 1e-6)
    fitted = sums["o"] / safe + b * (f - sums["f"] / safe)
    if variable not in ADDITIVE:
        fitted = np.maximum(fitted, 0.0)
    # Dati insufficienti per la regressione: vale la media mobile centrale (0,05).
    out["regression"] = np.where(usable, fitted, out[ewma_name(cfg["regression_fallback_alpha"])])
    return out


def correct(pairs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Aggiunge una colonna per metodo alle coppie di una sola località.

    ``pairs``: model_id, variable, lead_day, valid_time, forecast, observed,
    obs_available, forecast_available. Restituisce solo le variabili corrette.
    """
    parts = []
    for (_, variable, _), g in pairs[pairs["variable"].isin(CORRECTED_VARIABLES)].groupby(KEYS, sort=True):
        parts.append(g.assign(**_correct_group(g, variable, cfg)))
    if not parts:
        return pd.DataFrame(columns=[*pairs.columns, *methods(cfg)])
    return pd.concat(parts, ignore_index=True)
