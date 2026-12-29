"""Adattatore Meteostat: regola approvata (solo osservato, niente MOSMIX né futuro)."""

import gzip
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from meteo.clock import Clock
from meteo.ingest import FileFetcher, import_observations
from meteo.sources import meteostat as ms

NOW = datetime(2026, 12, 19, 21, tzinfo=UTC)
HEADER = ("year,month,day,hour,temp,temp_source,rhum,rhum_source,prcp,prcp_source,wdir,wdir_source,"
          "wspd,wspd_source,pres,pres_source,tsun,tsun_source,cldc,cldc_source,coco,coco_source")


def csv_gz(rows: list[str]) -> bytes:
    return gzip.compress(("\n".join([HEADER, *rows]) + "\n").encode())


def sample(year: int = 2026) -> bytes:
    return csv_gz([
        # osservata METAR
        f"{year},12,19,10,7.0,metar,80,metar,0.0,dwd_mosmix,270,metar,18.0,metar,1015,metar,,,4,metar,3,dwd_mosmix",
        # temperatura riempita con MOSMIX, vento calmo
        f"{year},12,19,11,8.4,dwd_mosmix,79,isd_lite,0.2,dwd_mosmix,0,isd_lite,0.0,isd_lite,1016,metar,,,8,dwd_mosmix,3,dwd_mosmix",
        # valore mancante
        f"{year},12,19,12,,,,,,,,,,,,,,,,,,",
        # ora futura (previsione MOSMIX)
        f"{year},12,20,12,9.0,dwd_mosmix,70,dwd_mosmix,1.0,dwd_mosmix,90,dwd_mosmix,10.0,dwd_mosmix,1010,dwd_mosmix,,,8,dwd_mosmix,7,dwd_mosmix",
    ])


def req(year: int = 2026) -> ms.Request:
    return ms.Request(station="16181", year=year, location_id="perugia")


def test_solo_osservato_e_niente_futuro():
    df, stats = ms.parse(sample(), req(), NOW, NOW, "d1", 24)
    assert set(df["origin"]) <= {"metar", "isd_lite"}
    assert stats.future_hours == 1
    assert stats.discarded_model["temperature_2m"] == 1
    assert stats.discarded_model["precipitation"] == 2
    assert (df["valid_time"] <= pd.Timestamp(NOW)).all()
    temp = df[df["variable"] == "temperature_2m"]
    assert list(temp["value"]) == [7.0]  # niente valori inventati né modellati
    assert "precipitation" not in set(df["variable"])


@pytest.mark.parametrize("origin", ["ghcnh", "dwd_poi"])
def test_nuove_origini_solo_per_le_variabili_approvate(origin):
    row = "2026,12,19,10," + ",".join(f"{v},{origin}" for v in ("7.0", "80", "0.0", "270", "18.0", "1015.3"))
    df, stats = ms.parse(csv_gz([f"{row},,,4,{origin},3,{origin}"]), req(), NOW, NOW, "d1", 24)
    assert set(df["variable"]) == {"temperature_2m", "relative_humidity_2m", "wind_speed_10m", "pressure_qnh"}
    assert set(df["origin"]) == {origin}
    assert stats.discarded_other_source == {"precipitation": 1, "wind_direction_10m": 1, "cloud_cover_oktas": 1}


def test_unita_e_calma():
    df, stats = ms.parse(sample(), req(), NOW, NOW, "d1", 24)
    wind = df[df["variable"] == "wind_speed_10m"].sort_values("valid_time")
    assert wind["value"].iloc[0] == pytest.approx(5.0)  # 18 km/h -> 5 m/s
    assert set(wind["unit"]) == {"m/s"}
    direction = df[df["variable"] == "wind_direction_10m"]
    assert len(direction) == 1 and stats.calm_direction == 1  # calma: direzione indefinita
    assert set(df.loc[df["variable"] == "cloud_cover_oktas", "unit"]) == {"okta"}


def test_disponibilita_stimata_e_flag():
    df, _ = ms.parse(sample(), req(), NOW, NOW, "d1", 24)
    assert ((df["available_time"] - df["valid_time"]) == pd.Timedelta(hours=24)).all()
    assert set(df["qc_flag"]) == {"unchecked"}


def test_colonna_sorgente_mancante_va_in_quarantena():
    body = gzip.compress(b"year,month,day,hour,temp\n2026,1,1,0,5.0\n")
    with pytest.raises(ms.MeteostatFormatError):
        ms.parse(body, req(), NOW, NOW, "d1", 24)


def test_colonne_lette_per_nome():
    cols = HEADER.split(",")
    reordered = [cols[4], cols[5], *cols[:4]]
    body = gzip.compress((",".join(reordered) + "\n7.0,metar,2026,12,19,10\n").encode())
    df, _ = ms.parse(body, req(), NOW, NOW, "d1", 24)
    assert df["value"].tolist() == [7.0]


class FakeResponse:
    def __init__(self, status, content=b""):
        self.status_code = status
        self.content = content


class FakeSession:
    def __init__(self, files):
        self.files = files
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(url)
        for year, body in self.files.items():
            if f"/{year}/" in url:
                return FakeResponse(200, body)
        return FakeResponse(404)


def make_fetcher(config, store, session, when=NOW):
    return FileFetcher(store=store, raw_dir=config.data_dir / "raw", session=session,
                       sleep=lambda s: None, wall_clock=lambda: when, retry_waits=(0,))


def test_import_e_ripresa(config, store):
    session = FakeSession({2025: sample(2025), 2026: sample(2026)})
    clock = Clock.at(NOW)
    s = import_observations(config, store, clock, make_fetcher(config, store, session), location_ids=["perugia"])
    assert s.files_downloaded == 2 and s.files_missing == 1  # 2024 assente
    assert s.rows_written > 0 and s.failed == 0
    first = s.rows_written
    # Seconda esecuzione: gli anni chiusi non si riscaricano, l'anno in corso sì,
    # ma senza duplicare valori identici.
    s2 = import_observations(config, store, clock, make_fetcher(config, store, session), location_ids=["perugia"])
    assert s2.files_skipped_cached == 2  # 2024 (404) e 2025, scaricati dopo la chiusura
    assert s2.files_downloaded == 1 and s2.rows_written == 0
    assert store.count("observations") == first


def test_revisione_disponibile_solo_dal_download(config, store):
    later = NOW + timedelta(days=30)
    import_observations(config, store, Clock.at(NOW), make_fetcher(config, store, FakeSession({2026: sample()})),
                        location_ids=["perugia"])
    revised = gzip.compress(gzip.decompress(sample()).replace(b"19,10,7.0,metar", b"19,10,6.0,isd_lite"))
    import_observations(config, store, Clock.at(later),
                        make_fetcher(config, store, FakeSession({2026: revised}), when=later),
                        location_ids=["perugia"])
    valid = datetime(2026, 12, 19, 10, tzinfo=UTC)

    def temp_at(moment):
        df = store.read("observations", Clock.at(moment), where={"variable": "temperature_2m"})
        return df.loc[df["valid_time"] == pd.Timestamp(valid), "value"].tolist()

    assert temp_at(valid + timedelta(days=2)) == [7.0]  # allora si conosceva solo il METAR
    assert temp_at(later) == [6.0]
