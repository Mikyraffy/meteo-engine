"""Test anti-leakage: il motore non deve mai vedere dati futuri rispetto ad 'adesso'."""

from datetime import timedelta

import pytest

from meteo.clock import Clock
from meteo.store import StoreError

from conftest import T0, forecast_rows, observation_rows


def test_previsione_non_ancora_pubblicata_invisibile(store):
    # Corsa delle 00 UTC pubblicata alle 06 UTC.
    store.write("forecasts", forecast_rows(3, issue=T0, delay_h=6))
    assert store.read("forecasts", Clock.at(T0 + timedelta(hours=5, minutes=59))).empty
    assert len(store.read("forecasts", Clock.at(T0 + timedelta(hours=6)))) == 3


def test_osservazione_del_giorno_dopo_invisibile(store):
    valid = T0 + timedelta(days=1)
    store.write("observations", observation_rows(valid, 7.0, available=valid + timedelta(hours=1)))
    assert store.read("observations", Clock.at(T0)).empty
    assert store.read("observations", Clock.at(valid)).empty
    assert len(store.read("observations", Clock.at(valid + timedelta(hours=1)))) == 1


def test_correzione_successiva_non_retroattiva(store):
    # Un'osservazione corretta/validata due mesi dopo: il backtesting deve
    # vedere il valore com'era archiviato al momento.
    store.write("observations", observation_rows(T0, 5.0, available=T0 + timedelta(hours=1)))
    store.write("observations", observation_rows(T0, 5.8, available=T0 + timedelta(days=60)))
    allora = store.read("observations", Clock.at(T0 + timedelta(days=1)))
    oggi = store.read("observations", Clock.at(T0 + timedelta(days=61)))
    assert list(allora["value"]) == [5.0]
    assert list(oggi["value"]) == [5.8]


def test_lettura_senza_orologio_vietata(store):
    store.write("forecasts", forecast_rows(1))
    with pytest.raises(StoreError, match="orologio"):
        store.read("forecasts", None)
