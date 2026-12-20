from datetime import UTC, date, datetime

from meteo.clock import Clock
from meteo.report import completeness, render_markdown

from test_ingest import NOW, FakeSession, make_downloader
from meteo.ingest import import_history


def test_rapporto_completezza(config, store):
    dl = make_downloader(config, store, FakeSession())
    import_history(config, store, Clock.at(NOW), dl, date(2025, 1, 1), date(2025, 1, 31), location_ids=["perugia"], model_ids=["gfs"])
    comp = completeness(store, Clock.at(NOW), "perugia")
    temp = comp[(comp["variable"] == "temperature_2m") & (comp["lead_day"] == 1)]
    assert temp["completezza_pct"].iloc[0] == 100.0
    text = render_markdown(store, Clock.at(NOW), "perugia", NOW)
    assert "| gfs |" in text
    # I dati sintetici hanno pressione = 5 hPa: il rapporto deve segnalarla.
    assert "| gfs | pressure_msl |" in text
    assert "| gfs | temperature_2m |" not in text


def test_rapporto_vuoto(config, store):
    text = render_markdown(store, Clock.at(NOW), "perugia", NOW)
    assert "Nessuna previsione" in text


def test_completezza_su_intero_periodo_del_modello(config, store):
    """Un giorno di anticipo che inizia a metà periodo non deve risultare al 100%."""
    import pandas as pd

    base = pd.Timestamp("2025-01-01", tz="UTC")
    rows = []
    for h in range(48):  # G0 su 48 ore
        vt = base + pd.Timedelta(hours=h)
        rows.append((vt - pd.Timedelta(hours=1), vt, 1.0))
        if h >= 24:  # G1 solo nelle ultime 24 ore
            rows.append((vt - pd.Timedelta(hours=25), vt, 25.0))
    df = pd.DataFrame(
        {
            "source": "open_meteo",
            "model_id": "gfs",
            "location_id": "perugia",
            "issue_time": [r[0] for r in rows],
            "issue_time_exact": False,
            "available_time": [r[0] for r in rows],
            "valid_time": [r[1] for r in rows],
            "lead_hours": [r[2] for r in rows],
            "variable": "temperature_2m",
            "value": 10.0,
            "unit": "°C",
            "download_id": "test",
            "ingested_at": base,
        }
    )
    store.write("forecasts", df)
    comp = completeness(store, Clock.at(NOW), "perugia")
    by_day = comp.set_index("lead_day")["completezza_pct"]
    assert by_day[0] == 100.0
    assert by_day[1] == 50.0
    text = render_markdown(store, Clock.at(NOW), "perugia", NOW)
    assert "| gfs | 2025-01-01 | 2025-01-02 | 100% | 50% |" in text
    assert "## Primo giorno con dati per giorno di anticipo" in text
