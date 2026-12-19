from datetime import UTC, datetime, timedelta, timezone

import pytest

from meteo.clock import Clock, ClockError


def test_rifiuta_istanti_senza_fuso_orario():
    with pytest.raises(ClockError):
        Clock.at(datetime(2025, 1, 1))


def test_converte_in_utc():
    rome = timezone(timedelta(hours=1))
    clock = Clock.at(datetime(2025, 1, 1, 9, tzinfo=rome))
    assert clock.now == datetime(2025, 1, 1, 8, tzinfo=UTC)
    assert clock.now.tzinfo == UTC


def test_live_e_simulato():
    assert not Clock.live().simulated
    assert Clock.at(datetime(2024, 6, 1, tzinfo=UTC)).simulated
