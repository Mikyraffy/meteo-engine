"""Pluviometri con dati sotto l'ora: orari, accumuli completi, import e verifica a 6 ore."""

import gzip
import json
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from meteo.accumulation import window_end
from meteo.clock import Clock
from meteo.ingest import FileFetcher, import_rain_networks
from meteo.sources import rain_networks as rn
from meteo.verify import Period, rain_pairs

NOW = datetime(2024, 4, 10, 12, tzinfo=UTC)


def lombardia_csv(start, periods, value="0.10", changes=None):
    rows = ["data,valore,stato"]
    for i, t in enumerate(pd.date_range(start, periods=periods, freq="10min")):
        val, stato = (changes or {}).get(i, (value, "VA"))
        rows.append(f"{t:%Y-%m-%dT%H:%M:%S}.000,{val},{stato}")
    return "\n".join(rows).encode()


def request(source=rn.LOMBARDIA):
    return rn.Request(source, "2006", "milano_pioggia", date(2024, 1, 1), date(2025, 1, 1), "pstb-pga6")


def parse(body, source=rn.LOMBARDIA):
    return rn.parse(body, request(source), NOW, NOW, "d1", 23, 1)


def values(df, variable):
    part = df[df["variable"] == variable].sort_values("valid_time")
    return dict(zip(part["valid_time"].dt.strftime("%d %H"), part["value"]))


def test_fine_intervallo():
    t = pd.Series(pd.to_datetime(["2024-03-01 23:00", "2024-03-01 23:05", "2024-03-02 06:00"], utc=True))
    assert window_end(t, 24, 23).dt.strftime("%d %H").tolist() == ["01 23", "02 23", "02 23"]
    assert window_end(t, 6, 0).dt.strftime("%d %H").tolist() == ["02 00", "02 00", "02 06"]


def test_lombardia_ora_solare_e_accumuli():
    # Il giorno solare del 1/3 (misure dalle 00:10 alle 24:00) si chiude alle 23 UTC.
    df, stats = parse(lombardia_csv("2024-03-01 00:10", 144))
    assert values(df, "precipitation_24h") == {"01 23": pytest.approx(14.4)}
    # 6 ore UTC: le prime complete finiscono alle 06, 12 e 18.
    assert values(df, "precipitation_6h") == {h: pytest.approx(3.6) for h in ("01 06", "01 12", "01 18")}
    assert stats.windows == {6: 3, 24: 1}
    assert (df["available_time"] == df["valid_time"] + pd.Timedelta(days=1)).all()


@pytest.mark.parametrize("bad", [("-9999", "VA"), ("0.10", "NA"), ("", "VA")])
def test_una_misura_mancante_annulla_gli_accumuli(bad):
    df, stats = parse(lombardia_csv("2024-03-01 00:10", 144, changes={50: bad}))
    assert values(df, "precipitation_24h") == {}
    assert set(values(df, "precipitation_6h")) == {"01 06", "01 18"}
    assert stats.discarded == 1


def test_valori_in_conflitto_scartati():
    body = lombardia_csv("2024-03-01 00:10", 144) + b"\n2024-03-01T12:00:00.000,5.00,VA"
    df, stats = parse(body)
    assert stats.conflicting == 2 and values(df, "precipitation_24h") == {}


def bolzano_json(start_utc, periods, value=0.1):
    times = pd.date_range(start_utc, periods=periods, freq="5min", tz="UTC").tz_convert("Europe/Rome")
    return json.dumps([{"DATE": f"{t:%Y-%m-%dT%H:%M:%S}{t.tzname()}", "VALUE": value} for t in times]).encode()


def test_bolzano_cambio_ora_legale():
    # 31/3/2024: alle 01 UTC si passa da CET a CEST; il giorno resta 23-23 UTC con 288 misure.
    df, _ = parse(bolzano_json("2024-03-30 23:05", 288), rn.BOLZANO)
    assert values(df, "precipitation_24h") == {"31 23": pytest.approx(28.8)}


@pytest.mark.parametrize("source,body", [
    (rn.LOMBARDIA, b"<html>errore</html>"), (rn.BOLZANO, b"<html>errore</html>"),
    (rn.PUGLIA, b"<html>errore</html>"), (rn.LAZIO, b"<html>errore</html>"),
    (rn.BOLZANO, b'{"error": "x"}'), (rn.BOLZANO, b'[{"DATE": "2024-03-01T00:00:00", "VALUE": 1}]')])
def test_formato_inatteso(source, body):
    with pytest.raises(rn.RainFormatError):
        parse(body, source)


def puglia_csv(periods=24, code="1", station="21"):
    rows = ["data_ora,id_station,precipitazione,cod_validazione_precipitazione"]
    for t in pd.date_range("2024-03-01 01:00", periods=periods, freq="h"):
        rows.append(f"{t:%Y-%m-%d %H:%M:%S},{station},0.5,{code if t.hour == 10 else 1}")
    return "\n".join(rows).encode()


def parse_as(body, source, station):
    req = rn.Request(source, station, "x", date(2024, 1, 1), date(2025, 1, 1))
    return rn.parse(body, req, NOW, NOW, "d1", 23, 60)[0]


def test_puglia_ore_solari_e_solo_codice_corretto():
    df = parse_as(puglia_csv(), rn.PUGLIA, "21")
    assert values(df, "precipitation_24h") == {"01 23": pytest.approx(12.0)}
    # Un valore ricostruito (codice 5) non è una misura: il giorno non è completo.
    assert values(parse_as(puglia_csv(code="5"), rn.PUGLIA, "21"), "precipitation_24h") == {}
    assert parse_as(puglia_csv(station="16"), rn.PUGLIA, "21").empty


def lazio_csv(missing=None):
    rows = ["cod_staz;yyyymmdd_hhii;T;Prec"]
    for staz, val in (("AL001", "    0.200"), ("AL002", "9.000")):
        for h in range(24):
            for m in ("30", "60"):
                rows.append(f"{staz};20240301_{h:02d}{m};10.0;{missing if missing and (h, m) == (5, '60') else val}")
    return "\n".join(rows).encode()


def test_lazio_minuto_60_e_disponibilita_a_fine_anno():
    df = parse_as(lazio_csv(), rn.LAZIO, "AL001")
    assert values(df, "precipitation_24h") == {"01 23": pytest.approx(9.6)}
    assert set(df["available_time"]) == {pd.Timestamp("2025-03-02", tz="UTC")}


@pytest.mark.parametrize("missing", ["-9999.9", "-9.999.900"])
def test_lazio_valori_mancanti(missing):
    df = parse_as(lazio_csv(missing), rn.LAZIO, "AL001")
    assert values(df, "precipitation_24h") == {}


ARPAE_ID = "simnbo:1134611:4449972"


def arpae_gz(start, periods, bad=None):
    lines = []
    for i, t in enumerate(pd.date_range(start, periods=periods, freq="15min")):
        rain = {"v": 0.1, "a": {"B33007": 0}} if i == bad else {"v": 0.1}
        for net, lon in (("simnbo", 1134611), ("urbane", 1134611), ("simnbo", 1100000)):
            lines.append(json.dumps({"network": net, "lon": lon, "lat": 4449972, "date": f"{t:%Y-%m-%dT%H:%M:%SZ}",
                                     "data": [{"vars": {"B01019": {"v": "x"}}},
                                              {"timerange": [1, 0, 900], "vars": {"B13011": rain}},
                                              {"timerange": [1, 0, 3600], "vars": {"B13011": {"v": 9.0}}}]}))
    return gzip.compress("\n".join(lines).encode())


def test_arpae_stazione_qualita_e_quarantena():
    # Dalle 23:15 UTC del 29/2 alle 23:00 del 1/3: 96 misure da 15 minuti di una sola stazione.
    df = parse_as(arpae_gz("2024-02-29 23:15", 96), rn.ARPAE, ARPAE_ID)
    assert values(df, "precipitation_24h") == {"01 23": pytest.approx(9.6)}
    assert values(parse_as(arpae_gz("2024-02-29 23:15", 96, bad=3), rn.ARPAE, ARPAE_ID), "precipitation_24h") == {}
    for body in (b"<html>errore</html>", arpae_gz("2024-02-29 23:15", 96)[:200], gzip.compress(b"")):
        with pytest.raises(rn.RainFormatError):
            parse_as(body, rn.ARPAE, ARPAE_ID)


def test_accumulo_a_cavallo_di_due_file():
    req = rn.Request(rn.ARPAE, ARPAE_ID, "x", date(2024, 3, 1), date(2024, 4, 1))
    first = rn.parse(arpae_gz("2024-02-29 00:00", 96), req, NOW, NOW, "d", 23, 1)[1]
    march = arpae_gz("2024-03-01 00:00", 93)  # fino alle 23:00
    alone = rn.parse(march, req, NOW, NOW, "d", 23, 1)[0]
    joined = rn.parse(march, req, NOW, NOW, "d", 23, 1, previous=first.tail)[0]
    assert values(alone, "precipitation_24h") == {}
    assert values(joined, "precipitation_24h")["01 23"] == pytest.approx(9.6)


def test_periodi_delle_richieste():
    bz = rn.requests_for(rn.BOLZANO, "83200MS", "bolzano_pioggia", 2024, NOW)
    assert [(r.start, r.end) for r in bz] == [(date(2024, 1, 1), date(2024, 4, 1)), (date(2024, 4, 1), date(2024, 7, 1))]
    # Un giorno di sovrapposizione per lato: nessun accumulo perso al confine.
    assert bz[1].params["date_from"] == "20240331" and bz[1].params["date_to"] == "20240702"
    lo = rn.requests_for(rn.LOMBARDIA, "2006", "milano_pioggia", 2024, NOW)
    assert [r.dataset for r in lo] == ["pstb-pga6", "647i-nhxk"]


class FakeResponse:
    def __init__(self, content, status=200):
        self.status_code, self.content = status, content


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(url)
        if "bz.it" in url:
            return FakeResponse(bolzano_json("2024-03-01 23:05", 288) if params["date_from"] < "20240301" else b"[]")
        if "arpalazio" in url:
            return FakeResponse(b"", 404)  # anno non ancora pubblicato
        if "arpae" in url:
            return FakeResponse(arpae_gz("2024-02-29 00:00" if "2024-02" in url else "2024-03-01 00:00", 96)
                                if "2024-02" in url or "2024-03" in url else arpae_gz("2024-01-01 12:00", 1))
        if "puglia" in url:
            return FakeResponse(puglia_csv(periods=0))
        # I due dataset lombardi danno valori diversi per lo stesso giorno: vale l'archivio.
        return FakeResponse(lombardia_csv("2024-03-01 00:10", 144, "0.10" if "pstb" in url else "0.20"))


def test_import_e_seconda_esecuzione(config, store):
    session = FakeSession()

    def run(now):
        fetcher = FileFetcher(store=store, raw_dir=config.data_dir / "raw", session=session,
                              sleep=lambda s: None, wall_clock=lambda: now)
        return import_rain_networks(config, store, Clock.at(now), fetcher, start_year=2024)

    first = run(NOW)
    assert first.failed == 0 and first.quarantined == 0 and first.rows_written == 16
    # Il giorno che chiude l'1/3 alle 23 UTC unisce i file Arpae di febbraio e marzo.
    bologna = store.read("observations", Clock.at(NOW), where={"location_id": "bologna_pioggia"})
    assert values(bologna, "precipitation_24h") == {"01 23": pytest.approx(9.6)}
    assert first.files_missing == 1
    obs = store.read("observations", Clock.at(NOW), where={"location_id": "milano_pioggia"})
    assert values(obs, "precipitation_24h") == {"01 23": pytest.approx(14.4)}
    second = run(NOW)
    assert second.rows_written == 0 and second.files_skipped_cached == 0
    # Dopo settle_days i periodi conclusi non si riscaricano più: il primo trimestre di Bolzano e i file
    # Arpae di gennaio e febbraio (marzo serve ancora per la coda di aprile).
    late = datetime(2024, 5, 20, tzinfo=UTC)
    run(late)
    assert run(late).files_skipped_cached == 3


def test_coppie_a_6_ore():
    t = pd.date_range("2024-03-01 01:00", periods=11, freq="h", tz="UTC")  # manca l'ora 12
    fc = pd.DataFrame({"model_id": "gfs", "variable": "precipitation", "valid_time": t, "lead_hours": 24.0, "value": 0.5})
    rain = pd.DataFrame({"valid_time": pd.to_datetime(["2024-03-01 06:00", "2024-03-01 12:00"], utc=True),
                         "variable": "precipitation_6h", "value": [2.0, 1.0]})
    period = Period(pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC"))
    pairs = rain_pairs(fc, rain, period, 6, 0)
    assert pairs[["forecast", "observed"]].values.tolist() == [[3.0, 2.0]]
