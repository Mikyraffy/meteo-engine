import json
from datetime import UTC, date, datetime, timedelta

import pytest

from meteo.clock import Clock
from meteo.ingest import CallBudget, Downloader, QuotaExhausted, import_history, update_forecasts
from meteo.sources import open_meteo as om

from om_fixtures import payload_for

NOW = datetime(2026, 12, 19, 21, tzinfo=UTC)


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self.content = json.dumps(payload).encode()


class FakeSession:
    """Risponde come Open-Meteo, costruendo il JSON dalla richiesta."""

    def __init__(self, script=None):
        self.calls = []
        self.script = list(script or [])

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        if self.script:
            kind = self.script.pop(0)
            if kind == "quota":
                return FakeResponse(429, {"error": True, "reason": "Daily API request limit exceeded."})
            if kind == "500":
                return FakeResponse(500, {"error": True, "reason": "server"})
            if kind == "bad":
                return FakeResponse(200, {"hourly": {"time": []}})
        req = om.Request(url, params, "", "", "")
        if "start_date" in params:
            start = datetime.fromisoformat(params["start_date"]).replace(tzinfo=UTC)
            hours = 24 * ((date.fromisoformat(params["end_date"]) - date.fromisoformat(params["start_date"])).days + 1)
        else:
            start, hours = NOW.replace(hour=0), 24 * int(params["forecast_days"])
        return FakeResponse(200, payload_for(req, start, hours, value=lambda n, h: 5.0))


def make_downloader(config, store, session):
    budget = CallBudget.from_config(config)
    return Downloader(store=store, raw_dir=config.data_dir / "raw", budget=budget, session=session,
                      sleep=lambda s: None, wall_clock=lambda: NOW, retry_waits=(0, 0))


def test_import_storico_e_ripresa(config, store):
    session = FakeSession()
    dl = make_downloader(config, store, session)
    clock = Clock.at(NOW)
    s = import_history(config, store, clock, dl, date(2025, 1, 1), date(2025, 2, 28),
                       location_ids=["perugia"], model_ids=["ecmwf_ifs", "gfs"])
    assert s.requests_done == 4 and s.failed == 0 and s.quarantined == 0
    assert s.rows_written > 0
    log = store.read("download_log", clock)
    assert (log["status"] == "ok").sum() == 4
    assert all(p.startswith("raw/open_meteo/") for p in log["raw_path"])
    # Seconda esecuzione: nulla da riscaricare.
    s2 = import_history(config, store, clock, dl, date(2025, 1, 1), date(2025, 2, 28),
                        location_ids=["perugia"], model_ids=["ecmwf_ifs", "gfs"])
    assert s2.requests_done == 0 and s2.requests_skipped_cached == 4
    assert len(session.calls) == 4


def test_storico_non_va_oltre_ieri(config, store):
    session = FakeSession()
    dl = make_downloader(config, store, session)
    import_history(config, store, Clock.at(NOW), dl, date(2026, 12, 1), date(2027, 1, 31), location_ids=["perugia"], model_ids=["gfs"])
    assert session.calls[-1][1]["end_date"] == "2026-12-18"


def test_quota_esaurita_interrompe_senza_perdere_il_lavoro(config, store):
    session = FakeSession(script=["ok", "quota"])
    dl = make_downloader(config, store, session)
    s = import_history(config, store, Clock.at(NOW), dl, date(2025, 1, 1), date(2025, 3, 31), location_ids=["perugia"], model_ids=["gfs"])
    assert s.stopped_for_quota and s.requests_done == 1
    log = store.read("download_log", Clock.at(NOW))
    assert set(log["status"]) == {"ok", "error"}


def test_errore_server_ritentato(config, store):
    session = FakeSession(script=["500", "ok"])
    dl = make_downloader(config, store, session)
    s = import_history(config, store, Clock.at(NOW), dl, date(2025, 1, 1), date(2025, 1, 31), location_ids=["perugia"], model_ids=["gfs"])
    assert s.requests_done == 1 and len(session.calls) == 2


def test_risposta_malformata_in_quarantena(config, store):
    session = FakeSession(script=["bad"])
    dl = make_downloader(config, store, session)
    s = import_history(config, store, Clock.at(NOW), dl, date(2025, 1, 1), date(2025, 1, 31), location_ids=["perugia"], model_ids=["gfs"])
    assert s.quarantined == 1 and s.rows_written == 0
    assert store.count("forecasts") == 0
    log = store.read("download_log", Clock.at(NOW))
    assert list(log["status"]) == ["quarantined"]


def test_budget_locale_rispetta_il_margine(tmp_path):
    b = CallBudget(path=tmp_path / "c.json", per_minute=600, per_hour=5000, per_day=10000, margin=0.2)
    now = 1_000_000.0
    b.record(7999, now)
    with pytest.raises(QuotaExhausted):
        b.check(2, now + 10)
    b2 = CallBudget(path=tmp_path / "d.json", per_minute=600, per_hour=5000, per_day=10000, margin=0.2)
    b2.record(479, now)
    assert b2.check(2, now + 1) == 60.0
    assert b2.check(2, now + 61) == 0.0


def test_update_previsioni_correnti(config, store):
    session = FakeSession()
    dl = make_downloader(config, store, session)
    s = update_forecasts(config, store, Clock.at(NOW), dl)
    assert s.requests_done == len(config.models) * len(config.active_locations)
    df = store.read("forecasts", Clock.at(NOW))
    assert (df["available_time"] == NOW).all()
    assert (df["lead_hours"] >= 0).all()
