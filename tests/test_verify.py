"""Coppie e metriche (passo 3): periodo chiuso, coppie orarie, pioggia 24 h."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from meteo.clock import Clock
from meteo.verify import (ClosedPeriodError, Period, apply_exclusions, check_period, continuous_metrics, daily_rain_pairs,
                          hourly_observations, hourly_pairs, rain_metrics, render_markdown, verify)

START, END = datetime(2024, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC)


def test_periodo_chiuso_rifiutato(config):
    check_period(config, START, END, allow_closed=False)
    with pytest.raises(ClosedPeriodError):
        check_period(config, START, datetime(2025, 1, 2, tzinfo=UTC), allow_closed=False)
    with pytest.raises(ClosedPeriodError):
        check_period(config, datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC), False)


def obs_rows(rows):
    df = pd.DataFrame(rows, columns=["source", "valid_time", "variable", "value"])
    df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
    return df


def test_osservazioni_orarie_preferiscono_meteostat(config):
    o = obs_rows([("meteostat", "2026-06-01 10:00", "temperature_2m", 20.0),
                  ("ogimet_metar", "2026-06-01 10:20", "temperature_2m", 21.0),
                  ("ogimet_metar", "2026-06-01 10:50", "wind_speed_10m", 3.0),   # -> ora 11
                  ("ogimet_metar", "2026-06-01 11:20", "wind_speed_10m", 5.0)])  # preferito per le 11
    h = hourly_observations(o, config.qc).set_index(["valid_time", "variable"])
    assert h.loc[(pd.Timestamp("2026-06-01 10:00", tz="UTC"), "temperature_2m"), "value"] == 20.0
    assert h.loc[(pd.Timestamp("2026-06-01 11:00", tz="UTC"), "wind_speed_10m"), "value"] == 5.0


def fc_rows(variable, values, start="2024-03-01 00:00", lead_offset=24, model="gfs"):
    t = pd.date_range(start, periods=len(values), freq="h", tz="UTC")
    return pd.DataFrame({"model_id": model, "variable": variable, "valid_time": t,
                         "lead_hours": float(lead_offset), "value": values})


def test_coppie_orarie_e_metriche():
    fc = fc_rows("temperature_2m", [10.0, 12.0, 14.0, 16.0])
    obs = pd.DataFrame({"valid_time": fc["valid_time"], "variable": "temperature_2m",
                        "value": [9.0, 12.0, 15.0, 18.0], "obs_source": "meteostat"})
    pairs = hourly_pairs(fc, obs, Period(pd.Timestamp(START), pd.Timestamp(END)))
    assert set(pairs["lead_day"]) == {1}
    m = continuous_metrics(pairs, n_boot=10).iloc[0]
    assert m["n"] == 4
    assert m["bias"] == pytest.approx((1 + 0 - 1 - 2) / 4)
    assert m["mae"] == pytest.approx(1.0)
    assert m["rmse"] == pytest.approx(np.sqrt((1 + 0 + 1 + 4) / 4))


def test_pioggia_24h_giorno_23_23():
    # 48 ore da 2024-03-01 00 UTC: il giorno che termina il 1/3 alle 23 UTC contiene le ore 00..23 del 1/3.
    values = [0.5] * 24 + [0.0] * 23
    fc = fc_rows("precipitation", values)
    rain = pd.DataFrame({"valid_time": pd.to_datetime(["2024-03-01 23:00", "2024-03-02 23:00"], utc=True),
                         "value": [10.0, 0.0]})
    pairs = daily_rain_pairs(fc, rain, Period(pd.Timestamp(START), pd.Timestamp(END)), 23)
    first = pairs.sort_values("day_end").iloc[0]
    assert first["forecast"] == pytest.approx(12.0) and first["observed"] == 10.0
    # Il 2/3 ha solo 23 ore previste (manca la 23:00): giorno incompleto, escluso.
    assert len(pairs) == 1
    m = rain_metrics(pairs).iloc[0]
    assert m["successi"] == 1 and m["falsi_allarmi"] == 0


def test_verifica_su_archivio_vuoto(config, store):
    res = verify(config, store, Clock.at(datetime(2026, 12, 21, tzinfo=UTC)), START, END, n_boot=10)
    text = render_markdown(res, datetime(2026, 12, 21, tzinfo=UTC))
    assert "Nessuna coppia" in text and "QNH" in text


def test_campione_comune():
    from meteo.verify import common_sample
    t = pd.date_range("2024-03-01", periods=4, freq="h", tz="UTC")
    rows = []
    for m in ("a", "b", "c"):
        for i, tt in enumerate(t):
            if m == "c" and i == 0:
                continue  # c manca la prima ora
            rows.append({"model_id": m, "variable": "temperature_2m", "lead_day": 1, "valid_time": tt,
                         "forecast": 1.0, "observed": 0.0})
    rows.append({"model_id": "d", "variable": "temperature_2m", "lead_day": 1, "valid_time": t[1],
                 "forecast": 1.0, "observed": 0.0})  # archivio troppo corto: escluso
    cs = common_sample(pd.DataFrame(rows))
    assert set(cs["model_id"]) == {"a", "b", "c"}
    assert cs.groupby("model_id").size().tolist() == [3, 3, 3]


def test_esclusione_pioggia_gfs_oltre_120h(config):
    fc = pd.DataFrame({"model_id": ["gfs", "gfs", "gfs", "icon"], "variable": ["precipitation"] * 3 + ["precipitation"],
                       "lead_hours": [120, 121, 150, 150], "value": [1.0] * 4})
    rules = config.verification["exclude"]
    out, removed = apply_exclusions(fc, rules)
    assert list(out["lead_hours"]) == [120, 150] and list(out["model_id"]) == ["gfs", "icon"]
    assert removed == {"gfs precipitation > 120 h": 2}
    # La temperatura GFS oltre 120 h resta.
    t = fc.assign(variable="temperature_2m")
    assert len(apply_exclusions(t, rules)[0]) == 4


def test_conteggi_solo_nel_periodo_e_sulle_variabili_confrontate(config, store):
    def rows(location, variable, valid, value):
        valid = pd.Timestamp(valid, tz="UTC")
        issue = valid - pd.Timedelta(hours=144)
        return {"source": "open_meteo_previous_runs", "model_id": "gfs", "location_id": location,
                "issue_time": issue, "issue_time_exact": False, "available_time": issue, "valid_time": valid,
                "lead_hours": 144.0, "variable": variable, "value": value, "unit": "mm", "download_id": "d",
                "ingested_at": issue}
    store.write("forecasts", pd.DataFrame([
        rows("perugia_pioggia", "precipitation", "2024-06-01 12:00", -0.1),  # contato
        rows("perugia_pioggia", "precipitation", "2024-12-31 23:00", 1.0),   # ultimo giorno pluviometrico: contato
        rows("perugia_pioggia", "precipitation", "2025-01-01 00:00", -0.1),  # giorno che chiude nel 2025: fuori
        rows("perugia_pioggia", "cloud_cover", "2024-06-01 12:00", 101.0),   # variabile non confrontata qui
        rows("perugia", "precipitation", "2024-06-01 12:00", -0.1),          # pioggia verificata solo al pluviometro
    ]))
    res = verify(config, store, Clock.at(datetime(2026, 12, 21, tzinfo=UTC)), START, END, n_boot=10)
    assert res.clipped == {"precipitation": 1}
    assert res.excluded == {"gfs precipitation > 120 h": 2}
