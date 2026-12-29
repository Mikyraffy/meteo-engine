"""Correzione del bias (passo 5): stime corrette e nessun dato futuro."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from meteo.backtest import backtest, cap_dew_point, compare, holm, losses, render_markdown
from meteo.bias import correct, ewma_name
from meteo.clock import Clock
from meteo.verify import ClosedPeriodError

H = pd.Timedelta(hours=1)


def make_pairs(days=120, bias=2.0, variable="temperature_2m", start="2024-01-01", noise=0.0, slope=None, hours=range(24),
               seed=1, lead=1):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=days * 24, freq="h", tz="UTC")
    t = t[t.hour.isin(list(hours))]
    truth = 15 + 8 * np.sin(np.arange(len(t)) / 37.0)
    forecast = (truth * slope if slope else truth + bias) + noise * rng.normal(size=len(t))
    return pd.DataFrame({"model_id": "icon", "variable": variable, "lead_day": lead, "valid_time": t,
                         "forecast": forecast, "observed": truth, "obs_available": t + 48 * H,
                         "forecast_available": t - 24 * lead * H})


def test_bias_costante_eliminato_dopo_30_giorni(config):
    out = correct(make_pairs(), config.backtest)
    # Primo mese: nessuna correzione.
    first = out[out["valid_time"] < "2024-01-31"]
    assert (first["ewma_0.05"] == first["raw"]).all()
    late = out[out["valid_time"] >= "2024-02-10"]
    for alpha in config.backtest["alphas"]:
        assert np.allclose(late[ewma_name(alpha)], late["observed"])


def test_media_mobile_uguale_al_calcolo_a_mano(config):
    p = make_pairs(days=60, noise=1.0, hours=[12])
    out = correct(p, config.backtest)
    i = 50
    # Emissione 24 ore prima (12 UTC): aggiornamento delle 08 UTC dello stesso giorno i-1.
    # Osservazioni note dopo 48 ore: l'ultima è quella delle 12 UTC del giorno i-4.
    err = (p["forecast"] - p["observed"]).to_numpy()[: i - 3]
    w = 0.95 ** np.arange(len(err))[::-1]
    assert out["ewma_0.05"].iloc[i] == pytest.approx(p["forecast"].iloc[i] - (w * err).sum() / w.sum())


def test_nessun_dato_futuro(config):
    """Cambiare tutto ciò che si conosce dopo un istante non cambia le correzioni fatte prima."""
    p = pd.concat([make_pairs(500, noise=1.5, lead=1), make_pairs(500, noise=1.5, lead=5, seed=2),
                   make_pairs(500, noise=1.5, variable="wind_speed_10m", seed=3)], ignore_index=True)
    now = pd.Timestamp("2025-03-10 08:00", tz="UTC")
    q = p.copy()
    future_obs, future_fc = q["obs_available"] > now, q["forecast_available"] > now
    q.loc[future_obs, "observed"] += 50.0
    q.loc[future_fc, "forecast"] -= 30.0
    a, b = correct(p, config.backtest), correct(q, config.backtest)
    past = a["forecast_available"] <= now
    cols = [ewma_name(x) for x in config.backtest["alphas"]] + ["regression"]
    pd.testing.assert_frame_equal(a.loc[past, cols], b.loc[past, cols])
    assert not np.allclose(a.loc[~past, cols], b.loc[~past, cols])


def test_osservazione_rivista_dopo_mesi_non_aggiorna_le_stime(config):
    p = make_pairs(days=80, hours=[12])
    p.loc[40, "observed"] = -500.0
    p.loc[40, "obs_available"] = pd.Timestamp("2026-12-01", tz="UTC")
    out = correct(p, config.backtest)
    ok = out.index > 45
    assert np.allclose(out.loc[ok, "ewma_0.05"], out.loc[ok, "observed"])


def test_vento_fattore_e_limiti(config):
    out = correct(make_pairs(variable="wind_speed_10m", slope=0.8), config.backtest)
    late = out[out["valid_time"] >= "2024-02-10"]
    assert np.allclose(late["ewma_0.05"], late["observed"])
    out = correct(make_pairs(variable="wind_speed_10m", slope=0.1), config.backtest)
    late = out[out["valid_time"] >= "2024-02-10"]
    assert np.allclose(late["ewma_0.05"], 2 * late["raw"])  # fattore 10 limitato a 2


def test_regressione_corregge_errori_che_crescono_con_il_valore(config):
    p = make_pairs(days=460, slope=1.3)
    out = correct(p, config.backtest)
    late = out[out["valid_time"] >= "2025-02-01"]
    assert np.allclose(late["regression"], late["observed"], atol=1e-6)
    assert (late["ewma_0.05"] - late["observed"]).abs().mean() > 0.1


def test_rugiada_non_supera_la_temperatura():
    t = pd.Timestamp("2025-01-01", tz="UTC")
    df = pd.DataFrame({"model_id": "icon", "lead_day": 1, "valid_time": [t, t, t + H],
                       "variable": ["temperature_2m", "dew_point_2m", "dew_point_2m"], "final": [5.0, 6.0, 9.0]})
    assert cap_dew_point(df, {"final": "final"})["final"].tolist() == [5.0, 5.0, 9.0]


def test_confronto_e_holm():
    p = make_pairs(days=200, bias=1.0, noise=0.2).assign(better=lambda d: d["observed"] + 0.1)
    p["raw"] = p["forecast"]
    r = compare(losses(p, ["raw", "better"], "perugia"), "better", "raw", 200)
    assert r["diff"] < 0 and r["hi"] < 0 and r["p"] < 0.05
    same = compare(losses(p, ["raw"], "perugia"), "raw", "raw", 200)
    assert same["diff"] == 0 and same["p"] == 1.0
    assert holm(pd.Series([0.01, 0.04, np.nan])).tolist() == pytest.approx([0.03, 0.08, 1.0])


def _fill_store(store, bias):
    """Due anni a Perugia, tre modelli con errore sistematico ``bias`` e rumore."""
    rng = np.random.default_rng(5)
    t = pd.date_range("2024-01-01", "2026-01-31 23:00", freq="3h", tz="UTC")
    truth = 15 + 10 * np.sin(np.arange(len(t)) / 465.0)
    fcs = []
    for model in ("icon", "gfs", "gem"):
        for variable, base in (("temperature_2m", truth), ("dew_point_2m", truth - 3)):
            issue = t - pd.Timedelta(hours=24)
            fcs.append(pd.DataFrame({
                "source": "open_meteo_previous_runs", "model_id": model, "location_id": "perugia", "issue_time": issue,
                "issue_time_exact": False, "available_time": issue + 5 * H, "valid_time": t, "lead_hours": 24.0,
                "variable": variable, "value": base + bias + rng.normal(size=len(t)), "unit": "degC",
                "download_id": "d", "ingested_at": issue + 5 * H}))
    store.write("forecasts", pd.concat(fcs, ignore_index=True))
    store.write("observations", pd.concat([pd.DataFrame({
        "source": "meteostat", "station_id": "16181", "location_id": "perugia", "valid_time": t, "variable": variable,
        "value": base, "unit": "degC", "origin": "isd_lite", "qc_flag": "valid", "qc_reason": "",
        "available_time": t + 48 * H, "retrieved_time": t + 48 * H, "download_id": "d", "ingested_at": t + 48 * H})
        for variable, base in (("temperature_2m", truth), ("dew_point_2m", truth - 3))], ignore_index=True))


NOW = datetime(2026, 12, 24, tzinfo=UTC)
START, END = datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize("bias", [2.0, 0.0])
def test_prova_completa_dal_archivio(config, store, bias):
    _fill_store(store, bias)
    res = backtest(config, store, Clock.at(NOW), START, END, ["perugia"])
    text = render_markdown(res, config, NOW)
    if bias:
        assert set(res.chosen.values()) != {"raw"} and res.chosen["temperature_2m"] != "raw"
        assert (res.confirm["mae_final"] < res.confirm["mae_raw"]).all()
        assert (res.mean_model["diff"] < 0).any()
        assert "supera la prova" in text
    else:
        # Senza errore sistematico la media mobile aggiunge solo rumore: non si adotta.
        # (La regressione qui può vincere davvero: smorza il rumore della previsione.)
        assert not res.chosen["temperature_2m"].startswith("ewma")
        # Sulla rugiada il solo limite "mai sopra la temperatura" aiuta: si guarda la temperatura.
        d = res.decisions[res.decisions["variable"] == "temperature_2m"]
        assert (d.loc[d["method"].str.startswith("ewma"), "diff"] > 0).all()
    assert res.coverage["perugia"]["coppie"] == 3 * 2 * 365 * 8  # solo 2025: né 2024 né 2026
    assert "relative_humidity_2m" in set(res.decisions["variable"])


def test_2026_resta_chiuso(config, store):
    with pytest.raises(ClosedPeriodError):
        backtest(config, store, Clock.at(NOW), START, datetime(2026, 2, 1, tzinfo=UTC), ["perugia"])


def test_archivio_vuoto(config, store):
    res = backtest(config, store, Clock.at(NOW), START, END, ["perugia"])
    assert "Nessun dato sufficiente" in render_markdown(res, config, NOW)
