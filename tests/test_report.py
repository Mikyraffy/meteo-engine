from datetime import UTC, date, datetime

from meteo.clock import Clock
from meteo.report import completeness, render_markdown

from test_ingest import NOW, FakeSession, make_downloader
from meteo.ingest import import_history


def test_rapporto_completezza(config, store):
    dl = make_downloader(config, store, FakeSession())
    import_history(config, store, Clock.at(NOW), dl, date(2025, 1, 1), date(2025, 1, 31), model_ids=["gfs"])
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
