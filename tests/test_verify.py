"""Coppie e metriche (passo 3): periodo chiuso, coppie orarie, pioggia 24 h."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from meteo.clock import Clock
from meteo.verify import (ClosedPeriodError, Period, apply_exclusions, check_period, continuous_metrics,
                          hourly_observations, hourly_pairs, rain_metrics, rain_pairs, render_markdown, verify)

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
                         "variable": "precipitation_24h", "value": [10.0, 0.0]})
    pairs = rain_pairs(fc, rain, Period(pd.Timestamp(START), pd.Timestamp(END)), 24, 23)
    first = pairs.sort_values("window_end").iloc[0]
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


def test_umidita_da_temperatura_e_rugiada():
    from meteo.verify import relative_humidity
    assert relative_humidity(20.0, 20.0) == pytest.approx(100.0)
    assert relative_humidity(20.0, 9.3) == pytest.approx(50.0, abs=0.3)  # valore da tabelle psicrometriche
    assert relative_humidity(10.0, 11.0) == 100.0


def test_pressione_msl_da_qnh():
    from meteo.verify import msl_from_qnh
    assert msl_from_qnh(1015.0, 10.0, 0.0) == pytest.approx(1015.0)
    # In atmosfera standard QNH e pressione al livello del mare coincidono.
    assert msl_from_qnh(1013.25, 15.0 - 0.0065 * 211, 211.0) == pytest.approx(1013.25, abs=0.02)
    # Aria fredda più densa: pressione ridotta più alta del QNH; aria calda il contrario.
    assert msl_from_qnh(1015.0, -5.0, 211.0) == pytest.approx(1016.8, abs=0.1)
    assert msl_from_qnh(1015.0, 35.0, 211.0) == pytest.approx(1013.2, abs=0.1)


def test_osservazioni_derivate_stessa_fonte_e_ora():
    from meteo.verify import derive_observations
    o = obs_rows([("ogimet_metar", "2024-06-01 10:20", "temperature_2m", 20.0),
                  ("ogimet_metar", "2024-06-01 10:20", "dew_point_2m", 20.0),
                  ("ogimet_metar", "2024-06-01 10:20", "pressure_qnh", 1015.0),
                  ("meteostat", "2024-06-01 10:00", "temperature_2m", 20.0),
                  ("meteostat", "2024-06-01 10:00", "relative_humidity_2m", 55.0),  # sostituita, qui non derivabile
                  ("meteostat", "2024-06-01 10:00", "pressure_qnh", 1015.2),
                  ("meteostat", "2024-06-01 11:00", "pressure_qnh", 1015.0)])  # senza temperatura: niente riduzione
    o["origin"] = ["metar", "metar", "metar", "isd_lite", "isd_lite", "isd_lite", "metar"]
    d = derive_observations(o, 0.0)
    rh = d[d["variable"] == "relative_humidity_2m"]
    assert rh["value"].tolist() == [100.0] and rh["source"].tolist() == ["ogimet_metar"]
    msl = d[d["variable"] == "pressure_msl"].set_index("source")["value"]
    assert len(msl) == 2
    assert msl["ogimet_metar"] == pytest.approx(1015.5)  # METAR troncato: +0,5
    assert msl["meteostat"] == pytest.approx(1015.2)     # con decimali: nessuna correzione


def test_sito_senza_pluviometro_e_sito_solo_pioggia(config, store):
    clock = Clock.at(datetime(2026, 12, 21, tzinfo=UTC))
    text = render_markdown(verify(config, store, clock, START, END, site_id="venezia", n_boot=10), clock.now)
    assert "a Venezia" in text and "pioggia non verificata" in text
    res = verify(config, store, clock, START, END, site_id="corciano", n_boot=10)
    assert res.rain_station == "Corciano" and res.continuous.empty
    render_markdown(res, clock.now)


def test_verifica_completa_pressione_e_umidita(config, store):
    """Dall'archivio al risultato: le grandezze derivate arrivano alle metriche."""
    valid = pd.Timestamp("2024-06-01 10:00", tz="UTC")
    issue = valid - pd.Timedelta(hours=24)
    units = {"temperature_2m": "degC", "dew_point_2m": "degC", "pressure_msl": "hPa", "pressure_qnh": "hPa"}
    fc = pd.DataFrame([{"source": "open_meteo_previous_runs", "model_id": "gfs", "location_id": "venezia",
                        "issue_time": issue, "issue_time_exact": False, "available_time": issue, "valid_time": valid,
                        "lead_hours": 24.0, "variable": v, "value": x, "unit": units[v], "download_id": "d",
                        "ingested_at": issue}
                       for v, x in (("temperature_2m", 21.0), ("dew_point_2m", 21.0), ("pressure_msl", 1017.5))])
    store.write("forecasts", fc)
    t = valid + pd.Timedelta(minutes=20)
    obs = pd.DataFrame([{"source": "ogimet_metar", "station_id": "16105", "location_id": "venezia", "valid_time": t,
                         "variable": v, "value": x, "unit": units[v], "origin": "metar", "qc_flag": "valid",
                         "qc_reason": "", "available_time": t, "retrieved_time": t, "download_id": "d",
                         "ingested_at": t}
                        for v, x in (("temperature_2m", 20.0), ("dew_point_2m", 9.3), ("pressure_qnh", 1015.0))])
    store.write("observations", obs)
    res = verify(config, store, Clock.at(datetime(2026, 12, 21, tzinfo=UTC)), START, END, site_id="venezia", n_boot=10)
    bias = res.continuous.set_index("variable")["bias"]
    assert bias["pressure_msl"] == pytest.approx(2.0, abs=0.05)
    assert bias["relative_humidity_2m"] == pytest.approx(50.0, abs=0.3)


def test_verifica_pioggia_a_6_e_24_ore(config, store):
    """Le 6 ore entrano solo dove sono osservate, con il campione comune anche senza variabili orarie comuni."""
    hours = pd.date_range("2024-06-01 00:00", periods=24, freq="h", tz="UTC")  # giorno che chiude il 1/6 alle 23
    issue = hours - pd.Timedelta(hours=24)
    frames = [pd.DataFrame({"source": "open_meteo_previous_runs", "model_id": m, "location_id": "bolzano_pioggia",
                            "issue_time": issue, "issue_time_exact": False, "available_time": issue,
                            "valid_time": hours, "lead_hours": 24.0, "variable": "precipitation", "value": x,
                            "unit": "mm", "download_id": "d", "ingested_at": issue})
              for m, x in (("gfs", 0.5), ("icon_eu", 1.0), ("ecmwf_ifs", 0.0))]
    store.write("forecasts", pd.concat(frames, ignore_index=True))
    obs = pd.DataFrame({"valid_time": pd.to_datetime(["2024-06-01 06:00", "2024-06-01 12:00", "2024-06-01 23:00"], utc=True),
                        "variable": ["precipitation_6h", "precipitation_6h", "precipitation_24h"], "value": [3.0, 1.0, 8.0]})
    t = obs["valid_time"]
    store.write("observations", obs.assign(source="provincia_bolzano", station_id="83200MS", location_id="bolzano_pioggia",
                                           unit="mm", origin="pluviometro", qc_flag="valid", qc_reason="",
                                           available_time=t, retrieved_time=t, download_id="d", ingested_at=t))
    clock = Clock.at(datetime(2026, 12, 21, tzinfo=UTC))
    res = verify(config, store, clock, START, END, site_id="bolzano", n_boot=10)
    six, day = res.rain_6h.set_index("model_id"), res.rain.set_index("model_id")
    assert six.loc["gfs", "n"] == 2 and six.loc["gfs", "bias"] == pytest.approx(1.0)
    assert day.loc["gfs", "n"] == 1 and day.loc["gfs", "bias"] == pytest.approx(4.0)
    assert set(res.rain_6h_common["n"]) == {2} and len(res.rain_common) == 3
    text = render_markdown(res, clock.now)
    assert "## Pioggia in 6 ore" in text and "Pioggia 6 h (intervalli comuni)" in text
