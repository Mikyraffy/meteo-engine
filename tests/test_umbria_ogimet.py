"""Adattatori rete Umbria (pioggia giornaliera) e OGIMET (METAR)."""

import io
import json
import zipfile
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from meteo.clock import Clock
from meteo.ingest import FileFetcher, import_metar, import_regional_rain
from meteo.sources import ogimet as og
from meteo.sources import umbria as um

NOW = datetime(2026, 12, 19, 21, tzinfo=UTC)
HEADER = ('"ID_SENSORE_DETTAGLIO","ID_TIPOLOGIA_SENSORE","STRUMENTO","TIPO_STRUMENTO","UNITA_MISURA",'
          '"ID_STAZIONE","NOME_STAZIONE","COMUNE","LATITUDINE","LONGITUDINE","ANNO","MESE","GIORNO","CUMDAY"')


def row(station, sensor_type, y, m, d, value, name="X"):
    return (f'1,"{sensor_type}","Pluviometro","Pluviometro","mm",{station},"{name}","C",43.1,12.4,'
            f'{y},{m},{d},{value}')


def zipped(lines):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("rilevazioni_precipitazioni_storico_dati_giornalieri.csv", "\n".join([HEADER, *lines]) + "\n")
    return buf.getvalue()


SAMPLE = [
    row(354200, 20207, 2024, 1, 1, 2),
    row(354200, 20207, 2024, 1, 2, 0.2),
    row(354200, 20207, 2023, 12, 31, 5),        # prima dell'anno di inizio
    row(485200, 20206, 2024, 1, 1, 2),          # Corciano: doppione identico
    row(485200, 20104, 2024, 1, 1, 2),
    row(485200, 20206, 2024, 1, 2, 0.4),        # conflitto: stesso giorno, valori diversi
    row(485200, 20104, 2024, 1, 2, 0.8),
    row(999999, 20207, 2024, 1, 1, 9),          # stazione non configurata
    row(354200, 20207, 2026, 12, 25, 1),        # futuro
]
STATIONS = {"354200": "perugia_pioggia", "485200": "corciano"}


def parse(lines=SAMPLE):
    return um.parse(zipped(lines), STATIONS, 2024, NOW, NOW, "d1", 23, 15)


def test_pioggia_giornaliera():
    df, stats = parse()
    pf = df[df["station_id"] == "354200"].sort_values("valid_time")
    assert pf["value"].tolist() == [2.0, 0.2]
    # Giorno 1/1/2024 chiuso a mezzanotte ora solare = 23 UTC del 1/1.
    assert pf["valid_time"].iloc[0] == pd.Timestamp("2024-01-01 23:00", tz="UTC")
    assert set(df["variable"]) == {"precipitation_24h"} and set(df["unit"]) == {"mm"}
    assert stats.future_days == 1
    assert "999999" not in set(df["station_id"])


def test_corciano_doppioni_e_conflitti_senza_toccare_i_valori():
    df, stats = parse()
    co = df[df["station_id"] == "485200"]
    assert co["value"].tolist() == [2.0]  # il valore resta quello del file
    assert stats.exact_duplicates == 1
    assert stats.conflicting_days == 2  # le due righe in conflitto, scartate


def test_disponibilita_meta_mese_successivo():
    df, _ = parse()
    first = df.sort_values("valid_time").iloc[0]
    assert first["available_time"] == pd.Timestamp("2024-02-15", tz="UTC")
    assert (df["available_time"] >= df["valid_time"]).all()


def test_url_da_metadati_ckan():
    meta = {"result": {"resources": [{"url": "https://x/a.csv"},
                                     {"url": "https://x/rilevazioni_precipitazioni_storico_dati_giornalieri.zip"}]}}
    assert um.resource_url(meta).endswith(".zip")
    with pytest.raises(um.UmbriaFormatError):
        um.resource_url({"result": {"resources": []}})


def test_colonne_mancanti_in_quarantena():
    with pytest.raises(um.UmbriaFormatError):
        um.parse(b"A,B\n1,2\n", STATIONS, 2024, NOW, NOW, "d1", 23, 15)


# ---------------------------------------------------------------- OGIMET
METAR_TXT = b"""LIRZ,2026,06,01,00,20,METAR LIRZ 010020Z AUTO 01005KT 9999 NCD 15/12 Q1015=
LIRZ,2026,06,01,00,50,METAR LIRZ 010050Z AUTO 06003KT 030V090 9999 NCD M01/M03 Q1015=
LIRZ,2026,06,01,01,20,METAR LIRZ 010120Z AUTO VRB02KT 9999 NCD 14/12 Q1016=
LIRZ,2026,06,01,01,50,METAR LIRZ 010150Z AUTO 00000KT 9999 NCD 14/12 Q1016 TEMPO 25015G30KT=
LIRZ,2026,06,01,02,05,SPECI LIRZ 010205Z AUTO 27020G35KT 3000 TSRA 18/15 Q1012=
LIRZ,2026,06,01,02,20,METAR LIRZ 010220Z NIL=
"""
REQ = og.Request("LIRZ", date(2026, 6, 1), date(2026, 6, 30), "perugia", "16181")


def test_decodifica_metar():
    d = og.decode("METAR LIRZ 010020Z AUTO 01005KT 9999 NCD 15/12 Q1015=")
    assert d["wind_speed_10m"] == pytest.approx(5 * 0.514444)
    assert d["wind_direction_10m"] == 10 and d["temperature_2m"] == 15 and d["dew_point_2m"] == 12
    assert d["pressure_qnh"] == 1015
    assert og.decode("METAR X 1Z M01/M03 Q0999")["temperature_2m"] == -1


def test_parse_metar():
    df, stats = og.parse(METAR_TXT, REQ, NOW, NOW, "d1", 1)
    assert stats.metar == 4 and stats.speci_skipped == 1 and stats.nil_skipped == 1
    assert stats.variable_wind == 1 and stats.calm == 1
    dirs = df[df["variable"] == "wind_direction_10m"]
    assert len(dirs) == 2  # né VRB né calma diventano una direzione
    t = df[(df["variable"] == "temperature_2m")].sort_values("valid_time")["value"].tolist()
    assert t == [15, -1, 14, 14]
    # La tendenza TEMPO non è una misura.
    wind = df[(df["variable"] == "wind_speed_10m")].sort_values("valid_time")["value"].tolist()
    assert wind[-1] == 0
    assert "pressure_msl" not in set(df["variable"])  # il QNH resta distinto
    assert set(df["origin"]) == {"metar"}


def test_risposta_html_in_quarantena():
    with pytest.raises(og.OgimetFormatError):
        og.parse(b"<html>Sorry, server busy</html>", REQ, NOW, NOW, "d1", 1)


def test_richieste_mensili():
    reqs = og.month_requests("LIRZ", "16181", "perugia", date(2026, 11, 1), NOW)
    assert [(r.start, r.end) for r in reqs] == [(date(2026, 11, 1), date(2026, 11, 30)),
                                                 (date(2026, 12, 1), date(2026, 12, 19))]
    assert reqs[0].params["begin"] == "202611010000" and reqs[0].params["end"] == "202611302359"


# ------------------------------------------------------------ import
class FakeResponse:
    def __init__(self, status, content=b""):
        self.status_code = status
        self.content = content


class FakeSession:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        for key, body in self.routes.items():
            if key in url + json.dumps(params):
                return FakeResponse(200, body)
        return FakeResponse(404)


def fetcher(config, store, session, sleeps=None):
    return FileFetcher(store=store, raw_dir=config.data_dir / "raw", session=session,
                       sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
                       wall_clock=lambda: NOW, retry_waits=(0,))


def test_import_pioggia(config, store):
    meta = json.dumps({"result": {"resources": [
        {"url": "https://dati.regione.umbria.it/x/rilevazioni_precipitazioni_storico_dati_giornalieri.zip"}]}})
    session = FakeSession({"package_show": meta.encode(), "storico_dati_giornalieri.zip": zipped(SAMPLE)})
    s = import_regional_rain(config, store, Clock.at(NOW), fetcher(config, store, session))
    assert s.rows_written == 3 and s.failed == 0
    s2 = import_regional_rain(config, store, Clock.at(NOW), fetcher(config, store, session))
    assert s2.rows_written == 0  # nessun doppione alla seconda esecuzione


def test_import_metar_con_pause_e_cache(config, store):
    sleeps = []
    session = FakeSession({"LIRZ": METAR_TXT})
    s = import_metar(config, store, Clock.at(NOW), fetcher(config, store, session, sleeps),
                     start=date(2026, 10, 1), location_ids=["perugia"])
    assert s.files_downloaded == 3 and s.rows_written > 0
    assert sleeps == [20.0, 20.0]  # pausa tra una richiesta e l'altra
    s2 = import_metar(config, store, Clock.at(NOW), fetcher(config, store, session, sleeps),
                      start=date(2026, 10, 1), location_ids=["perugia"])
    assert s2.files_skipped_cached == 2 and s2.files_downloaded == 1  # solo il mese in corso
