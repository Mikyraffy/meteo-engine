"""Pesi dinamici dei modelli (passo 6, scelte S3, S4 e P1-P8).

Per ogni grandezza, anticipo e località il peso di un modello è inversamente
proporzionale al suo errore recente (memoria ``memory_days``), ristretto verso
il livello più generale e infine verso i pesi uguali:

    w = l * grezzo + (1 - l) * livello superiore,   l = n / (n + n0)

``n`` sono i giorni UTILI (P2): (somma a)^2 / somma a^2 con a = pesi della
memoria. Seguono il tetto alle famiglie (P4) e la variazione massima al giorno.

Nessun dato futuro: i pesi si aggiornano alle 08 UTC e usano solo i giorni le
cui osservazioni erano già tutte disponibili a quell'ora.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GENERAL, SITE = "generale", "localita"
_DAY_NS = 86_400 * 10**9


def candidate_name(level: str, n0: float) -> str:
    return f"pesi_{level}_{n0:g}"


@dataclass
class SiteLoss:
    """Perdita media giornaliera per modello e istante in cui il giorno era tutto noto."""

    loss: np.ndarray  # [giorni, modelli], NaN dove manca
    known_ns: np.ndarray  # [giorni]


@dataclass
class ErrorState:
    """Errori recenti a ogni aggiornamento: [aggiornamenti, località, modelli]."""

    error: np.ndarray
    eligible: np.ndarray
    n_useful: np.ndarray


def to_ns(times: pd.Series) -> np.ndarray:
    return times.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy().astype("datetime64[ns]").astype("int64")


def site_loss(day: np.ndarray, model: np.ndarray, loss: np.ndarray, obs_available_ns: np.ndarray,
              n_days: int, n_models: int) -> SiteLoss:
    total, count = np.zeros((n_days, n_models)), np.zeros((n_days, n_models))
    np.add.at(total, (day, model), loss)
    np.add.at(count, (day, model), 1)
    known = np.full(n_days, np.iinfo("int64").min)
    np.maximum.at(known, day, obs_available_ns)
    mean = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
    return SiteLoss(mean, known)


def error_state(sites: list[SiteLoss], origin_ns: int, cfg: dict, emission_hour: int) -> ErrorState:
    """Errore medio recente a ogni aggiornamento, con i soli giorni già noti."""
    n_days, n_models = sites[0].loss.shape
    day = np.arange(n_days)
    updates = origin_ns + day * _DAY_NS + emission_hour * 3600 * 10**9
    age = day[:, None] - day[None, :]
    decay = np.where(age >= 0, (1 - 1 / float(cfg["memory_days"])) ** np.maximum(age, 0), 0.0)
    shape = (n_days, len(sites), n_models)
    error, n_useful, count = np.full(shape, np.nan), np.zeros(shape), np.zeros(shape)
    for s, site in enumerate(sites):
        known = site.known_ns[None, :] <= updates[:, None]
        a = decay * known
        ok = (~np.isnan(site.loss)).astype(float)
        mass = a @ ok
        error[:, s] = np.divide(a @ np.nan_to_num(site.loss), mass, out=np.full_like(mass, np.nan), where=mass > 0)
        squares = (a ** 2) @ ok
        n_useful[:, s] = np.divide(mass ** 2, squares, out=np.zeros_like(mass), where=squares > 0)
        count[:, s] = known.astype(float) @ ok
    error = np.where(np.isnan(error), np.nan, np.maximum(error, float(cfg["min_error"])))
    return ErrorState(error, (count >= int(cfg["min_history_days"])) & ~np.isnan(error), n_useful)


def _normalise(w: np.ndarray) -> np.ndarray:
    total = w.sum(-1, keepdims=True)
    return np.divide(w, total, out=np.zeros_like(w), where=total > 0)


def cap_families(w: np.ndarray, families: np.ndarray, factor: float) -> np.ndarray:
    """Tetto di famiglia (P4): ``factor`` volte la quota che avrebbe col solo modello migliore."""
    names = np.unique(families)
    member = (families[:, None] == names[None, :]).astype(float)
    share = w @ member
    best = np.stack([w[..., families == f].max(-1) for f in names], axis=-1)
    limit = factor * _normalise(best)
    capped = np.zeros(share.shape, dtype=bool)
    target = share
    for _ in names:
        over = ~capped & (target > limit + 1e-12)
        if not over.any():
            break
        capped |= over
        free = np.where(capped, 0.0, share)
        room = 1.0 - np.where(capped, limit, 0.0).sum(-1, keepdims=True)
        target = np.where(capped, limit, _normalise(free) * room)
    scale = np.divide(target, share, out=np.zeros_like(share), where=share > 0)
    return w * (scale @ member.T)


def weight_history(state: ErrorState, families: np.ndarray, cfg: dict, level: str, n0: float) -> np.ndarray:
    """Pesi a ogni aggiornamento, [aggiornamenti, località, modelli]; zero per chi non ha storico (P1)."""
    ok = state.eligible
    equal = _normalise(ok.astype(float))
    inverse = np.where(ok, 1.0 / np.where(ok, state.error, 1.0), 0.0)
    useful = np.where(ok, state.n_useful, np.inf).min(-1, keepdims=True)
    useful = np.where(np.isinf(useful), 0.0, useful)

    # Livello generale: errore relativo alla media dei modelli della località,
    # così una località con errori grandi non domina le altre.
    n_ok = ok.sum(-1, keepdims=True)
    mean = np.divide(np.where(ok, state.error, 0.0).sum(-1, keepdims=True), n_ok,
                     out=np.ones(n_ok.shape), where=n_ok > 0)
    relative = np.where(ok, state.error, 0.0) / mean
    n_sites = ok.sum(1, keepdims=True)
    pooled = np.divide(relative.sum(1, keepdims=True), n_sites, out=np.full(n_sites.shape, np.inf), where=n_sites > 0)
    general = _normalise(np.where(ok, 1.0 / pooled, 0.0))
    share = useful.max(1, keepdims=True)
    share = share / (share + n0)
    target = share * general + (1 - share) * equal
    if level == SITE:
        share = useful / (useful + n0)
        target = share * _normalise(inverse) + (1 - share) * target
    target = cap_families(target, families, float(cfg["family_cap"]))

    step = float(cfg["max_daily_change"])
    out = np.zeros_like(target)
    previous = np.zeros(target.shape[1:])
    for u in range(len(target)):
        started = previous.sum(-1, keepdims=True) > 0
        # Si riduce l'intero spostamento: nessun peso supera il limite e la somma resta 1.
        delta = target[u] - previous
        largest = np.abs(delta).max(-1, keepdims=True)
        moved = previous + delta * np.minimum(1.0, step / np.maximum(largest, 1e-12))
        # Al primo avvio si parte dai pesi uguali, poi si procede a piccoli passi.
        previous = np.where(started, moved, equal[u])
        out[u] = previous
    return out


def combine(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Media pesata per riga; se un modello manca, gli altri si riproporzionano."""
    present = ~np.isnan(values)
    w = np.where(present, weights, 0.0)
    total = w.sum(-1)
    return np.divide((w * np.nan_to_num(values)).sum(-1), total, out=np.full(len(values), np.nan), where=total > 0)


def family_equal(eligible: np.ndarray, families: np.ndarray) -> np.ndarray:
    """Pesi uguali tra famiglie e, dentro ogni famiglia, tra i suoi modelli."""
    member = (families[:, None] == np.unique(families)[None, :]).astype(float)
    size = eligible.astype(float) @ member
    return _normalise(np.where(eligible, 1.0 / np.maximum(size @ member.T, 1.0), 0.0))


def best_single(error: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Tutto il peso al modello con l'errore recente più basso tra quelli presenti."""
    score = np.where(eligible, error, np.inf)
    out = np.zeros(score.shape)
    out[np.arange(len(score)), np.argmin(score, axis=-1)] = 1.0
    return np.where(np.isfinite(score), out, 0.0)
