from datetime import date, timedelta

import pandas as pd
import pytest

from meteo.sources import open_meteo as om

from om_fixtures import T0, payload_for


@pytest.fixture
def perugia(config):
    return config.location("perugia")


@pytest.fixture
def ifs(config):
    return config.model("ecmwf_ifs")  # cadenza 6 h, ritardo stimato 7 h


def test_richiesta_previous_runs(perugia, ifs):
    req = om.previous_runs_request(perugia, ifs, ["temperature_2m"], date(2025, 3, 1), date(2025, 3, 31))
    names = req.params["hourly"].split(",")
    assert names[0] == "temperature_2m" and names[-1] == "temperature_2m_previous_day7"
    assert len(names) == 8
    assert req.params["models"] == "ecmwf_ifs"
    assert req.params["elevation"] == "211"
    assert req.params["timezone"] == "GMT" and req.params["wind_speed_unit"] == "ms"


def test_peso_stimato_delle_chiamate(perugia, ifs):
    small = om.forecast_request(perugia, ifs, ["temperature_2m"], days=7)
    assert om.estimated_call_weight(small) == 1.0
    big = om.previous_runs_request(perugia, ifs, ["temperature_2m"] * 7, date(2025, 3, 1), date(2025, 3, 28))
    assert om.estimated_call_weight(big) == pytest.approx(5.6 * 2)


def test_ricostruzione_emissione_previous_runs(perugia, ifs):
    req = om.previous_runs_request(perugia, ifs, ["temperature_2m"], date(2025, 3, 1), date(2025, 3, 1), max_day=2)
    payload = payload_for(req, T0, 24)
    downloaded = T0 + timedelta(days=600)
    df = om.parse_response(payload, req, ifs, downloaded, "d1", ["temperature_2m"])
    assert len(df) == 24 * 3
    assert not df["issue_time_exact"].any()
    row = df[(df["valid_time"] == T0 + timedelta(hours=9)) & (df["lead_hours"] >= 48)].iloc[0]
    # 09 UTC del 1/3 con 2 giorni di anticipo -> corsa delle 06 UTC del 27/2.
    assert row["issue_time"] == T0 - timedelta(days=2) + timedelta(hours=6)
    assert row["lead_hours"] == 51
    # disponibile dopo il ritardo stimato, non al momento del download
    assert row["available_time"] == row["issue_time"] + timedelta(hours=7)
    for day in range(3):
        sub = df[(df["lead_hours"] >= 24 * day) & (df["lead_hours"] < 24 * day + 6)]
        assert len(sub) == 24


def test_valori_mancanti_non_diventano_righe(perugia, ifs):
    req = om.previous_runs_request(perugia, ifs, ["temperature_2m"], date(2025, 3, 1), date(2025, 3, 1), max_day=0)
    payload = payload_for(req, T0, 5, nulls={("temperature_2m", 2)})
    df = om.parse_response(payload, req, ifs, T0 + timedelta(days=9), "d1", ["temperature_2m"])
    assert len(df) == 4


def test_conversione_kmh(perugia, ifs):
    req = om.previous_runs_request(perugia, ifs, ["wind_speed_10m"], date(2025, 3, 1), date(2025, 3, 1), max_day=0)
    payload = payload_for(req, T0, 1, value=lambda n, h: 36.0)
    payload["hourly_units"]["wind_speed_10m"] = "km/h"
    df = om.parse_response(payload, req, ifs, T0 + timedelta(days=9), "d1", ["wind_speed_10m"])
    assert df["value"].iloc[0] == pytest.approx(10.0) and df["unit"].iloc[0] == "m/s"


@pytest.mark.parametrize("mutate, match", [
    (lambda p: p.pop("hourly"), "hourly"),
    (lambda p: p["hourly"].pop("temperature_2m"), "assenti"),
    (lambda p: p["hourly_units"].__setitem__("temperature_2m", "K"), "Unità"),
    (lambda p: p["hourly"].__setitem__("time", p["hourly"]["time"][::-1]), "ordinate"),
    (lambda p: p.update(error=True, reason="boom"), "boom"),
])
def test_formati_errati_rifiutati(perugia, ifs, mutate, match):
    req = om.previous_runs_request(perugia, ifs, ["temperature_2m"], date(2025, 3, 1), date(2025, 3, 1), max_day=0)
    payload = payload_for(req, T0, 3)
    mutate(payload)
    with pytest.raises(om.OpenMeteoFormatError, match=match):
        om.parse_response(payload, req, ifs, T0 + timedelta(days=9), "d1", ["temperature_2m"])


def test_forecast_api_emissione_e_disponibilita(perugia, ifs):
    req = om.forecast_request(perugia, ifs, ["temperature_2m"], days=1)
    downloaded = T0 + timedelta(hours=8, minutes=30)  # corsa 00 UTC pubblicata (ritardo 7 h)
    payload = payload_for(req, T0, 24)
    df = om.parse_response(payload, req, ifs, downloaded, "d1", ["temperature_2m"])
    assert set(df["issue_time"]) == {pd.Timestamp(T0)}
    assert set(df["available_time"]) == {pd.Timestamp(downloaded)}
    assert (df["lead_hours"] >= 0).all()
