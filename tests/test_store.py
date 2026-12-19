from datetime import timedelta

import pandas as pd
import pytest

from meteo.clock import Clock
from meteo.store import StoreError

from conftest import T0, forecast_rows, observation_rows

LATER = Clock.at(T0 + timedelta(days=1))


def test_scrive_e_rilegge(store):
    result = store.write("forecasts", forecast_rows(3))
    assert result.rows_written == 3
    df = store.read("forecasts", LATER)
    assert list(df["value"]) == [10.0, 11.0, 12.0]
    assert str(df["valid_time"].dt.tz) == "UTC"


def test_colonne_non_conformi_rifiutate(store):
    df = forecast_rows(1).drop(columns=["unit"])
    with pytest.raises(StoreError, match="colonne"):
        store.write("forecasts", df)
    df = forecast_rows(1).assign(extra=1)
    with pytest.raises(StoreError, match="colonne"):
        store.write("forecasts", df)


def test_istanti_senza_fuso_rifiutati(store):
    df = forecast_rows(1)
    df["valid_time"] = df["valid_time"].dt.tz_localize(None)
    with pytest.raises(StoreError, match="fuso"):
        store.write("forecasts", df)


def test_previsione_disponibile_prima_dell_emissione_rifiutata(store):
    df = forecast_rows(1)
    df["available_time"] = df["issue_time"] - timedelta(hours=1)
    with pytest.raises(StoreError, match="emissione"):
        store.write("forecasts", df)


def test_anticipo_incoerente_rifiutato(store):
    df = forecast_rows(2)
    df.loc[1, "lead_hours"] = 5.0
    with pytest.raises(StoreError, match="lead_hours"):
        store.write("forecasts", df)


def test_flag_di_qualita_non_ammesso(store):
    with pytest.raises(StoreError, match="flag"):
        store.write("observations", observation_rows(T0, 5.0, T0 + timedelta(hours=1), flag="boh"))


def test_osservazione_disponibile_prima_della_misura_rifiutata(store):
    with pytest.raises(StoreError, match="misurata"):
        store.write("observations", observation_rows(T0, 5.0, T0 - timedelta(hours=1)))


def test_blocco_rifiutato_non_scrive_nulla(store):
    df = pd.concat([forecast_rows(1), forecast_rows(1).assign(lead_hours=9.0)])
    with pytest.raises(StoreError):
        store.write("forecasts", df)
    assert store.count("forecasts") == 0


def test_duplicati_nello_stesso_blocco_rifiutati(store):
    df = pd.concat([forecast_rows(1), forecast_rows(1)], ignore_index=True)
    with pytest.raises(StoreError, match="duplicate"):
        store.write("forecasts", df)


def test_riscrittura_identica_ignorata(store):
    store.write("forecasts", forecast_rows(3))
    again = store.write("forecasts", forecast_rows(3))
    assert again.rows_written == 0 and again.rows_skipped_existing == 3
    assert store.count("forecasts") == 3


def test_solo_aggiunte_mai_sovrascritture(store):
    first = store.write("forecasts", forecast_rows(2))
    before = {p: p.read_bytes() for p in first.files}
    store.write("forecasts", forecast_rows(2, issue=T0 + timedelta(hours=6)))
    for path, content in before.items():
        assert path.read_bytes() == content
    assert store.count("forecasts") == 4


def test_partizioni_per_modello_e_anno(store):
    result = store.write("forecasts", forecast_rows(1))
    rel = result.files[0].relative_to(store.data_dir).parts
    assert rel[:4] == ("clean", "forecasts", "model_id=ecmwf_ifs", "year=2025")


def test_filtro_per_colonna(store):
    store.write("forecasts", forecast_rows(2, model="gfs"))
    store.write("forecasts", forecast_rows(2, model="ecmwf_ifs"))
    df = store.read("forecasts", LATER, where={"model_id": "gfs"})
    assert set(df["model_id"]) == {"gfs"}
    with pytest.raises(StoreError):
        store.read("forecasts", LATER, where={"nonesiste": 1})


def test_lettura_tabella_vuota(store):
    df = store.read("observations", LATER)
    assert df.empty and "value" in df.columns
