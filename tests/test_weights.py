"""Pesi dinamici (passo 6): formula, tetto, prudenza e nessun dato futuro."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from meteo.backtest import abrupt_changes
from meteo.clock import Clock
from meteo.composite import RAIN, _composites, render_markdown, run
from meteo.verify import ClosedPeriodError
from meteo.weights import (GENERAL, SITE, SiteLoss, best_single, cap_families, combine, error_state, family_equal,
                           weight_history)

H = pd.Timedelta(hours=1)
DAY = 86_400 * 10**9
NOW = datetime(2026, 12, 24, tzinfo=UTC)
START, END = datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)


def state_of(loss, cfg, delay_days=2):
    loss = np.asarray(loss, float)
    return error_state([SiteLoss(loss, (np.arange(len(loss)) + delay_days) * DAY)], 0, cfg, 8)


def test_errore_recente_e_giorni_utili(config):
    cfg = config.weights
    rng = np.random.default_rng(1)
    loss = rng.uniform(1, 2, (800, 2))
    s = state_of(loss, cfg)
    # All'aggiornamento 300 l'ultimo giorno noto è il 298.
    a = (1 - 1 / 90) ** (300 - np.arange(299))
    assert s.error[300, 0, 0] == pytest.approx((a * loss[:299, 0]).sum() / a.sum())
    # P2: con memoria di 90 giorni i giorni utili si fermano a circa 180.
    assert s.n_useful[799, 0, 0] == pytest.approx(179, abs=1)
    assert not s.eligible[180, 0, 0] and s.eligible[181, 0, 0]  # P1: 180 giorni verificati


def test_pesi_inversi_all_errore_con_prudenza(config):
    s = state_of(np.tile([1.0, 2.0, 4.0], (900, 1)), config.weights)
    w = weight_history(s, np.array(["a", "b", "c"]), config.weights | {"family_cap": 99}, GENERAL, 60)
    lam = 179 / (179 + 60)
    raw = np.array([4, 2, 1]) / 7
    assert w[-1, 0] == pytest.approx(lam * raw + (1 - lam) / 3, abs=1e-3)
    assert w[100].sum() == 0  # prima dei 180 giorni nessun peso
    assert w[181, 0] == pytest.approx([1 / 3] * 3)  # si parte dai pesi uguali
    assert np.allclose(w[181:].sum(-1), 1)
    assert np.abs(np.diff(w[181:], axis=0)).max() <= 0.05 + 1e-9


def test_tetto_alle_famiglie():
    families = np.array(["icon"] * 3 + ["ecmwf"] * 2 + ["mf"] * 2 + ["gfs", "gem", "ukmo"])
    w = cap_families(np.full((1, 10), 0.1), families, 1.5)[0]
    assert w[:3].sum() == pytest.approx(0.25)  # esempio del piano: dal 30% al 25%
    assert w.sum() == pytest.approx(1)
    assert w[3:5].sum() < 0.25 and w[7] == pytest.approx(w[8])
    single = np.array([[0.7, 0.2, 0.1]])  # famiglie di un solo modello: nessun taglio
    assert cap_families(single, np.array(["a", "b", "c"]), 1.5) == pytest.approx(single)


def test_combinazione_e_riferimenti():
    v = np.array([[1.0, np.nan, 3.0], [np.nan] * 3])
    out = combine(v, np.array([[0.5, 0.3, 0.2]] * 2))
    assert out[0] == pytest.approx((0.5 + 0.6) / 0.7) and np.isnan(out[1])
    e = np.array([[True, True, True], [True, False, True]])
    assert family_equal(e, np.array(["a", "a", "b"])) == pytest.approx(np.array([[.25, .25, .5], [.5, 0, .5]]))
    assert best_single(np.array([[3.0, 1.0, 2.0]] * 2), e).tolist() == [[0, 1, 0], [0, 0, 1]]


def test_livello_localita_si_restringe_verso_il_generale(config):
    cfg = config.weights | {"family_cap": 99}
    known = (np.arange(900) + 2) * DAY
    a, b = np.tile([1.0, 4.0], (900, 1)), np.tile([4.0, 1.0], (900, 1))
    s = error_state([SiteLoss(a, known), SiteLoss(b, known)], 0, cfg, 8)
    fam = np.array(["x", "y"])
    general, local = (weight_history(s, fam, cfg, level, 60)[-1] for level in (GENERAL, SITE))
    assert general == pytest.approx(np.full((2, 2), 0.5))  # in media i due modelli si equivalgono
    assert 0.5 < local[0, 0] < 0.8 and local[0, 0] == pytest.approx(local[1, 1])


def hourly_part(n_days=500, seed=3, sigmas=(1.0, 2.0, 3.0), start="2024-01-01"):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=n_days * 8, freq="3h", tz="UTC")
    parts = []
    for model, sigma in zip(("icon_global", "gfs", "gem"), sigmas):
        value = rng.normal(0, sigma, len(t))
        parts.append(pd.DataFrame({"variable": "temperature_2m", "model_id": model, "lead_day": 1, "valid_time": t,
                                   "value": value, "observed": 0.0, "loss": value ** 2, "obs_available": t + 48 * H,
                                   "forecast_available": t - 20 * H}))
    return pd.concat(parts, ignore_index=True)


def test_nessun_dato_futuro(config):
    p = hourly_part()
    now = pd.Timestamp("2025-02-10 08:00", tz="UTC")
    q = p.copy()
    q.loc[q["obs_available"] > now, "loss"] *= [50.0 if m == "icon_global" else 0.1
                                                for m in q.loc[q["obs_available"] > now, "model_id"]]
    (a, _), (b, _) = (_composites({"perugia": x}, "temperature_2m", 1, config, {}) for x in (p, q))
    a, b = a["perugia"], b["perugia"]
    past = (a["valid_time"] - 20 * H <= now).to_numpy()
    cols = [c for c in a if c.startswith("pesi_")] + ["best", "equal"]
    pd.testing.assert_frame_equal(a.loc[past, cols], b.loc[past, cols])
    assert not np.allclose(a.loc[~past, cols], b.loc[~past, cols])


def test_cambio_brusco_segnalato_solo_per_il_modello_giusto(config):
    p = hourly_part(700, sigmas=(1.0, 1.0, 1.0))
    # Un errore comune a tutti (osservazione sbagliata) non è un cambio di un modello.
    common = p["valid_time"].between("2025-02-01", "2025-02-20")
    p.loc[common, "observed"] = 6.0
    start = pd.Timestamp(START)
    quiet, limit = abrupt_changes(p, config.backtest, "perugia", start)
    assert len(quiet) <= 2 and limit >= config.backtest["cusum_min_threshold"]
    p.loc[(p["model_id"] == "gfs") & (p["valid_time"] >= "2025-06-01"), "value"] += 3.0
    found, _ = abrupt_changes(p, config.backtest, "perugia", start)
    first = found[(found["model_id"] == "gfs") & (found["day"] >= "2025-05-25")]["day"].min()
    assert first <= pd.Timestamp("2025-06-15", tz="UTC")
    assert set(found.loc[(found["model_id"] == "gfs") & (found["day"] >= "2025-06-01"), "direction"]) == {
        "più alta degli altri"}


def _fill(store, sigmas):
    """Perugia: quattro modelli con rumore diverso, tre grandezze orarie, direzione e pioggia."""
    rng = np.random.default_rng(7)
    t = pd.date_range("2024-01-01", "2026-01-31 23:00", freq="3h", tz="UTC")
    wave = np.sin(np.arange(len(t)) / 465.0)
    truth = {"temperature_2m": 15 + 10 * wave, "dew_point_2m": 5 + 10 * wave,
             "wind_speed_10m": 9 + 2 * wave, "wind_direction_10m": np.full(len(t), 355.0)}
    scale = {"temperature_2m": 1.0, "dew_point_2m": 1.0, "wind_speed_10m": 0.5, "wind_direction_10m": 10.0}
    fc, obs = [], []

    def forecast(model, variable, location, times, value):
        issue = times.floor("6h") - 24 * H
        fc.append(pd.DataFrame({
            "source": "open_meteo_previous_runs", "model_id": model, "location_id": location, "issue_time": issue,
            "issue_time_exact": False, "available_time": issue + 5 * H, "valid_time": times,
            "lead_hours": (times - issue) / H, "variable": variable, "value": value, "unit": "x", "download_id": "d",
            "ingested_at": issue + 5 * H}))

    def observe(variable, location, times, value, source, delay):
        obs.append(pd.DataFrame({
            "source": source, "station_id": location, "location_id": location, "valid_time": times,
            "variable": variable, "value": value, "unit": "x", "origin": "isd_lite", "qc_flag": "valid",
            "qc_reason": "", "available_time": times + delay, "retrieved_time": times + delay, "download_id": "d",
            "ingested_at": times + delay}))

    hours = pd.date_range("2024-01-01 00:00", "2026-01-10 23:00", freq="h", tz="UTC")
    days = pd.date_range("2024-01-01 23:00", "2026-01-10 23:00", freq="D", tz="UTC")
    wet = rng.random(len(days)) < 0.3
    for model, sigma in sigmas.items():
        for variable, value in truth.items():
            noisy = value + sigma * scale[variable] * rng.normal(size=len(t))
            forecast(model, variable, "perugia", t, noisy % 360 if variable == "wind_direction_10m" else noisy)
        wrong = rng.random(len(days)) < 0.08 * sigma
        forecast(model, "precipitation", "perugia_pioggia", hours, np.repeat(np.where(wet ^ wrong, 0.5, 0.0), 24))
    for variable, value in truth.items():
        observe(variable, "perugia", t, value, "meteostat", 48 * H)
    observe("precipitation_24h", "perugia_pioggia", days, np.where(wet, 12.0, 0.0), "regione_umbria", 960 * H)
    store.write("forecasts", pd.concat(fc, ignore_index=True))
    store.write("observations", pd.concat(obs, ignore_index=True))


def test_prova_completa_modelli_diversi(config, store):
    _fill(store, {"icon_global": 0.5, "gfs": 3.0, "gem": 3.0, "ukmo": 3.0})
    res = run(config, store, Clock.at(NOW), START, END, ["perugia"])
    d = res.decisions.set_index(["variable", "lead"])
    # Un modello molto migliore degli altri: i pesi devono battere la media semplice ovunque.
    for variable in ("temperature_2m", "dew_point_2m", "wind_speed_10m", "wind_direction_10m", RAIN,
                     "relative_humidity_2m"):
        assert d.loc[(variable, "1"), "adopted"], variable
    w = res.weights
    assert w["update"].max() < pd.Timestamp(END)  # nulla del 2026
    assert w[w["update"] >= START].groupby("model_id")["weight"].mean().idxmax() == "icon_global"
    assert {"config_hash", "version", "n_useful"} <= set(w.columns)
    text = render_markdown(res, config, NOW)
    assert "supera la prova" in text and "Pioggia, evento in 24 h" in text


def test_prova_completa_modelli_equivalenti(config, store):
    _fill(store, {"icon_global": 2.0, "gfs": 2.0, "gem": 2.0, "ukmo": 2.0})
    res = run(config, store, Clock.at(NOW), START, END, ["perugia"])
    assert not res.decisions["adopted"].any()  # nessun vantaggio inventato
    assert "supera la prova" not in render_markdown(res, config, NOW)


def test_2026_chiuso_e_archivio_vuoto(config, store):
    with pytest.raises(ClosedPeriodError):
        run(config, store, Clock.at(NOW), START, datetime(2026, 2, 1, tzinfo=UTC), ["perugia"])
    res = run(config, store, Clock.at(NOW), START, END, ["perugia", "corciano"])
    assert "Nessun dato sufficiente" in render_markdown(res, config, NOW)
