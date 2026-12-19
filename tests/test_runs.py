from datetime import timedelta

import pytest

from meteo.clock import Clock
from meteo.runs import RunRegistry

from conftest import T0


def test_esecuzione_riuscita_registrata(store, config):
    registry = RunRegistry(store, config)
    with registry.run("maintenance", Clock.live()) as run_id:
        pass
    runs = store.read("runs", None)
    row = runs.set_index("run_id").loc[run_id]
    assert row["status"] == "ok"
    assert row["config_hash"] == config.hash
    assert store.count("runs") == 2  # inizio + esito


def test_esecuzione_fallita_registrata(store, config):
    registry = RunRegistry(store, config)
    with pytest.raises(RuntimeError):
        with registry.run("live", Clock.live()):
            raise RuntimeError("fonte non raggiungibile")
    row = store.read("runs", None).iloc[0]
    assert row["status"] == "failed"
    assert "fonte non raggiungibile" in row["message"]


def test_backtest_richiede_orologio_simulato(store, config):
    registry = RunRegistry(store, config)
    with pytest.raises(ValueError):
        with registry.run("backtest", Clock.live()):
            pass
    with registry.run("backtest", Clock.at(T0 + timedelta(days=3))):
        pass
    row = store.read("runs", None).iloc[0]
    assert row["simulated"] and row["now"] == T0 + timedelta(days=3)
