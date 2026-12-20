"""Controllo qualità v1: etichette senza modificare i valori."""

from datetime import UTC, datetime, timedelta

import pandas as pd

from meteo.clock import Clock
from meteo.qc import check, clip_forecast, run_qc

T0 = pd.Timestamp("2026-06-01 00:00", tz="UTC")


def obs(rows):
    df = pd.DataFrame(rows, columns=["source", "valid_time", "variable", "value"])
    df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)
    df["station_id"] = "16181"
    df["location_id"] = "perugia"
    df["unit"] = "x"
    df["origin"] = "metar"
    df["qc_flag"] = "unchecked"
    df["qc_reason"] = ""
    df["available_time"] = df["valid_time"] + pd.Timedelta(hours=1)
    df["retrieved_time"] = df["available_time"]
    df["download_id"] = "d"
    df["ingested_at"] = df["available_time"]
    return df


def flags(df, rules):
    out = check(df, rules)
    assert (out["value"].values == df["value"].values).all()  # i valori non cambiano mai
    return out


def h(n):
    return T0 + pd.Timedelta(hours=n)


def test_limiti_fisici(config):
    out = flags(obs([("meteostat", h(0), "temperature_2m", 55.0),
                     ("meteostat", h(1), "temperature_2m", 20.0)]), config.qc)
    assert out["qc_flag"].tolist() == ["invalid", "valid"]
    assert out["qc_reason"].iloc[0].startswith("qc-v1: fuori limite")
    assert out["qc_reason"].iloc[1] == "qc-v1"


def test_rugiada_oltre_temperatura(config):
    out = flags(obs([("ogimet_metar", h(0), "temperature_2m", 10.0),
                     ("ogimet_metar", h(0), "dew_point_2m", 11.0),   # entro la tolleranza
                     ("ogimet_metar", h(1), "temperature_2m", 10.0),
                     ("ogimet_metar", h(1), "dew_point_2m", 12.0)]), config.qc)
    assert out["qc_flag"].tolist() == ["valid", "valid", "suspect", "suspect"]


def test_salto_orario(config):
    out = flags(obs([("meteostat", h(0), "temperature_2m", 30.0),
                     ("meteostat", h(1), "temperature_2m", 19.0),
                     ("meteostat", h(2), "temperature_2m", 18.0),
                     ("meteostat", h(5), "temperature_2m", 30.0)]), config.qc)  # ore lontane: nessun salto
    assert out["qc_flag"].tolist() == ["suspect", "suspect", "valid", "valid"]


def test_persistenza(config):
    rows = [("meteostat", h(i), "temperature_2m", 12.0) for i in range(25)]
    rows += [("meteostat", h(i), "wind_speed_10m", 0.0) for i in range(13)]  # calma lunga: normale
    out = flags(obs(rows), config.qc)
    assert set(out.loc[out["variable"] == "temperature_2m", "qc_flag"]) == {"suspect"}
    assert set(out.loc[out["variable"] == "wind_speed_10m", "qc_flag"]) == {"valid"}


def test_confronto_tra_fonti(config):
    out = flags(obs([("meteostat", h(10), "temperature_2m", 20.0),
                     ("ogimet_metar", h(10) + pd.Timedelta(minutes=20), "temperature_2m", 23.0),
                     ("ogimet_metar", h(10) + pd.Timedelta(minutes=50), "temperature_2m", 20.0)]), config.qc)
    assert out["qc_flag"].tolist() == ["suspect", "suspect", "valid"]


def test_confronto_con_il_metar_delle_50(config):
    # Meteostat alle 13 = METAR delle 12:50; quello delle 13:20 è già cambiato: nessun allarme.
    out = flags(obs([("meteostat", h(13), "temperature_2m", 11.0),
                     ("ogimet_metar", h(12) + pd.Timedelta(minutes=50), "temperature_2m", 11.0),
                     ("ogimet_metar", h(13) + pd.Timedelta(minutes=20), "temperature_2m", 14.0)]), config.qc)
    assert set(out["qc_flag"]) == {"valid"}


def test_pressione_meteostat_storica_non_valida(config):
    out = flags(obs([("meteostat", h(0), "pressure_msl", 1015.0),
                     ("meteostat", h(0), "pressure_qnh", 1015.0)]), config.qc)
    assert out["qc_flag"].tolist() == ["invalid", "valid"]


def test_etichette_come_nuova_versione_disponibile_dopo(config, store):
    df = obs([("meteostat", h(0), "temperature_2m", 55.0), ("meteostat", h(1), "temperature_2m", 20.0)])
    store.write("observations", df)
    later = Clock.at((T0 + pd.Timedelta(days=5)).to_pydatetime())
    s = run_qc(config, store, later)
    assert s.rows_written == 2
    soon = store.read("observations", Clock.at((h(2)).to_pydatetime()))
    assert set(soon["qc_flag"]) == {"unchecked"}  # il giudizio non era ancora noto
    now = store.read("observations", later)
    assert now.sort_values("valid_time")["qc_flag"].tolist() == ["invalid", "valid"]
    assert run_qc(config, store, later).rows_written == 0  # nessun cambiamento, nessuna riga


def test_previsioni_riportate_al_limite():
    df = pd.DataFrame({"variable": ["precipitation", "precipitation", "cloud_cover", "cloud_cover"],
                       "value": [-0.03, 1.2, 101.0, -1.0]})
    out, counts = clip_forecast(df)
    assert out["value"].tolist() == [0.0, 1.2, 100.0, 0.0]
    assert counts == {"precipitation": 1, "cloud_cover": 2}
    assert df["value"].tolist() == [-0.03, 1.2, 101.0, -1.0]  # l'originale resta intatto
