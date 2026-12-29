"""Intervalli, probabilità e livelli (passo 7): formule, calibrazione, nessun dato futuro."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from meteo.calibration import crps_normal, crps_truncated, fit_emos, fit_logistic, logistic, quantile
from meteo.clock import Clock
from meteo.intervals import (CLASSES, calibrate_continuous, calibrate_rain, class_table, downgrade_test,
                             render_markdown, run)
from meteo.verify import ClosedPeriodError
from test_weights import _fill

H = pd.Timedelta(hours=1)
NOW = datetime(2026, 12, 24, tzinfo=UTC)
START, END = datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)


def _numeric_crps(cdf, y, lo, hi):
    return (integrate.quad(lambda x: cdf(x) ** 2, lo, y)[0] + integrate.quad(lambda x: (1 - cdf(x)) ** 2, y, hi)[0])


@pytest.mark.parametrize("y,mu,sigma", [(1.0, 2.0, 1.5), (0.0, 0.5, 2.0), (6.0, 3.0, 1.0), (2.0, -0.5, 1.0)])
def test_crps_uguale_all_integrale(y, mu, sigma):
    assert crps_normal(y, mu, sigma) == pytest.approx(
        _numeric_crps(stats.norm(mu, sigma).cdf, y, mu - 12 * sigma, mu + 12 * sigma), abs=1e-5)
    t = stats.truncnorm(-mu / sigma, np.inf, mu, sigma)
    assert crps_truncated(y, mu, sigma) == pytest.approx(_numeric_crps(t.cdf, y, 0, 25), abs=1e-5)
    for p in (0.1, 0.5, 0.9):
        assert quantile(p, mu, sigma, True) == pytest.approx(t.ppf(p), abs=1e-6)
        assert quantile(p, mu, sigma, False) == pytest.approx(stats.norm(mu, sigma).ppf(p))


@pytest.mark.parametrize("truncated", [False, True])
def test_emos_ritrova_i_coefficienti(truncated):
    rng = np.random.default_rng(1)
    variance = rng.uniform(0.2, 6, 20000)
    center = rng.uniform(4, 12, 20000) + (8 if truncated else 0)
    y = center + 0.5 + np.sqrt(0.8 ** 2 + 0.9 ** 2 * variance) * rng.normal(size=20000)
    a, c, d = fit_emos(y, center, variance, truncated, True)
    assert (a, c, d) == pytest.approx((0.5, 0.8, 0.9), abs=0.08)
    fixed = fit_emos(y, center, variance, truncated, False)
    assert fixed[2] == 0 and fixed[1] == pytest.approx(np.std(y - center), rel=0.06)


def test_logistica_ritrova_le_probabilita():
    rng = np.random.default_rng(2)
    x = np.column_stack([rng.uniform(0, 3, 8000), rng.uniform(0, 1, 8000)])
    true = 1 / (1 + np.exp(3 - 1.2 * x[:, 0] - 2 * x[:, 1]))
    b = fit_logistic(rng.random(8000) < true, x, 1e-4)
    assert np.abs(logistic(b, x) - true).mean() < 0.02
    # Eventi perfettamente separati: la penalità evita coefficienti infiniti.
    assert np.isfinite(fit_logistic(np.array([0, 0, 1, 1]), np.array([[0.], [0.], [1.], [1.]]), 0.01)).all()


def continuous(n_days=520, seed=4, spread_matters=True):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-07-01", periods=n_days * 4, freq="6h", tz="UTC")
    variance = rng.uniform(0.1, 5, len(t))
    sigma = np.sqrt(0.3 + variance) if spread_matters else np.full(len(t), 1.5)
    center = rng.normal(10, 3, len(t))
    return pd.DataFrame({"site": "perugia", "variable": "temperature_2m", "lead_day": 1, "valid_time": t,
                         "observed": center + sigma * rng.normal(size=len(t)), "center": center, "variance": variance,
                         "present": 1.0, "update": (t - 32 * H).floor("D") + 8 * H, "obs_available": t + 48 * H,
                         "timely": True})


def rainy(n_days=520, seed=5):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-07-01 23:00", periods=n_days, freq="D", tz="UTC")
    amount = rng.gamma(0.4, 6, n_days)
    p = 1 / (1 + np.exp(2 - 1.5 * np.sqrt(amount)))
    return pd.DataFrame({"site": "perugia", "threshold": 1.0, "lead_day": 1, "valid_time": t,
                         "observed": (rng.random(n_days) < p).astype(float), "root_mean": np.sqrt(amount),
                         "share": (amount > 1).astype(float), "present": 1.0, "variance": 1.0,
                         "update": t.floor("D") - 24 * H + 8 * H, "obs_available": t + 48 * H})


def test_copertura_corretta(config):
    f = calibrate_continuous(continuous(), config.intervals)
    f = f[f["valid_time"] >= "2025-01-01"]
    lo, hi = (quantile(p, f["mu:emos_365"], f["sd:emos_365"], False) for p in (0.1, 0.9))
    assert ((f["observed"] >= lo) & (f["observed"] <= hi)).mean() == pytest.approx(0.8, abs=0.04)


def test_nessun_dato_futuro(config):
    now = pd.Timestamp("2025-05-05 08:00", tz="UTC")
    for frame, calibrate, prefix in ((continuous(), calibrate_continuous, ("mu:emos", "sd:emos", "sd:fisso")),
                                     (rainy(), calibrate_rain, ("probability", "climate"))):
        changed = frame.copy()
        future = changed["obs_available"] > now
        changed.loc[future, "observed"] = 1 - changed.loc[future, "observed"]
        a, b = calibrate(frame, config.intervals), calibrate(changed, config.intervals)
        cols = [c for c in a if c.startswith(prefix)]
        past = (a["update"] <= now) & a[cols].notna().all(axis=1)
        assert past.sum() > 50
        pd.testing.assert_frame_equal(a.loc[past, cols], b.loc[past, cols])
        assert not np.allclose(a.loc[~past, cols].dropna(), b.loc[~past, cols].dropna())


def test_livelli_e_declassamenti():
    rng = np.random.default_rng(6)
    n = 8000
    f = pd.DataFrame({"valid_time": pd.date_range("2025-02-01", periods=n, freq="h", tz="UTC"),
                      "class": rng.integers(0, 5, n), "inside": True, "uncertainty": 1.0,
                      "utile": rng.random(n) < 0.1, "inutile": rng.random(n) < 0.1})
    f["error"] = np.abs(rng.normal(size=n)) * (1 + f["class"]) + 1.0 * f["utile"]
    table, ok = class_table(f, "temperature_2m")
    assert ok and list(table["level"]) == list(CLASSES)
    assert not class_table(f.assign(error=1.0), "temperature_2m")[1]
    useful, useless = (downgrade_test(f, flag, 500) for flag in ("utile", "inutile"))
    assert useful["diff"] == pytest.approx(1.0, abs=0.3) and useful["p"] < 0.05
    assert useless["p"] > 0.05


def test_prova_completa_dal_archivio(config, store):
    config.backtest["n_boot"] = 2000
    _fill(store, {"icon_global": 1.0, "gfs": 1.5, "gem": 1.5, "ukmo": 1.5})
    res = run(config, store, Clock.at(NOW), START, END, ["perugia"])
    whole = res.coverage[res.coverage["lead"] == "tutti"].set_index("variable")
    assert set(whole.index) == {"temperature_2m", "dew_point_2m", "wind_speed_10m", "pressure_msl"} - {"pressure_msl"}
    assert whole.loc["temperature_2m", "ok"]
    # Qui la dispersione tra modelli è solo rumore: vince l'ampiezza fissa.
    assert res.adopted["temperature_2m"].startswith("fisso")
    assert set(res.rain["threshold"]) >= {1.0}
    for g in res.data.values():
        assert g["valid_time"].max() < pd.Timestamp(END)  # nulla del 2026
    text = render_markdown(res, config, NOW)
    assert "Copertura dell'intervallo" in text and "Declassamenti" in text


def test_2026_chiuso_e_archivio_vuoto(config, store):
    with pytest.raises(ClosedPeriodError):
        run(config, store, Clock.at(NOW), START, datetime(2026, 2, 1, tzinfo=UTC), ["perugia"])
    res = run(config, store, Clock.at(NOW), START, END, ["perugia"])
    assert "Nessun dato sufficiente" in render_markdown(res, config, NOW)
