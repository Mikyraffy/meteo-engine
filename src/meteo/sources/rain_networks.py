"""Pluviometri regionali con dati orari o più fitti: accumuli di 6 e 24 ore.

Reti (approvate con F5 il 23 dic 2026, condizioni verificate lo stesso giorno):
- ARPA Lombardia, licenza CC0, dati.lombardia.it (Socrata): un valore ogni 10
  minuti in ora solare, riferito ai 10 minuti che finiscono all'orario
  indicato; valido solo con stato ``VA``. L'archivio (``pstb-pga6``) e i dati
  recenti (``647i-nhxk``) sono due dataset distinti con le stesse colonne;
- Provincia di Bolzano, licenza CC0, servizio meteo/v1: un valore ogni 5
  minuti, non validato dalla rete. Il servizio non dice se l'orario è l'inizio
  o la fine dell'intervallo: si ASSUME la fine (errore possibile: 5 minuti);
- ARPA Puglia, rete RRQA, licenza CC BY: valori orari in ora solare. La fonte
  non dice se l'orario è l'inizio o la fine dell'ora: è la fine, perché nei
  giorni sereni il baricentro della radiazione cade circa mezz'ora dopo il
  mezzogiorno solare. Si usa solo il codice 1 (corretto), non i ricostruiti;
- ARPA Lazio, rete micrometeorologica, licenza CC BY: valori ogni 30 minuti in
  ora solare, riferiti alla fine dell'intervallo (stesso controllo sulla
  radiazione). Un file per anno con tutte le stazioni; il minuto ``60`` è l'ora
  piena successiva. L'anno esce solo dopo la sua fine;
- Arpae Emilia-Romagna, licenza CC BY 4.0: un file JSON compresso al mese con
  tutte le stazioni, orari UTC a fine intervallo, valori ogni 15 minuti. Si
  scartano quelli che la rete segna come inaffidabili (``B33007`` = 0).

Regole:
- valori mancanti, negativi o non validi non si sostituiscono: un accumulo
  esiste solo se ci sono TUTTE le misure dell'intervallo;
- 24 ore: giorno pluviometrico che si chiude a ``day_end_utc_hour`` (23 UTC,
  come per la rete Umbria); 6 ore: 00, 06, 12 e 18 UTC (S8, F4);
- nessun accumulo si perde al confine tra due periodi: Lombardia e Bolzano si
  chiedono con un giorno in più per lato; per i file fissi (Puglia, Lazio,
  Emilia-Romagna) si aggiunge in lettura l'ultimo giorno del file precedente.
"""

from __future__ import annotations

import gzip
import io
import json
import zlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from ..accumulation import window_end

LOMBARDIA = "arpa_lombardia"
BOLZANO = "provincia_bolzano"
PUGLIA = "arpa_puglia"
LAZIO = "arpa_lazio"
ARPAE = "arpae"
SOURCES = (LOMBARDIA, BOLZANO, PUGLIA, LAZIO, ARPAE)
# File fissi senza sovrapposizione: serve la coda del periodo precedente.
FIXED_FILES = (PUGLIA, LAZIO, ARPAE)

LOMBARDIA_URL = "https://www.dati.lombardia.it/resource/{dataset}.csv"
LOMBARDIA_DATASETS = ("pstb-pga6", "647i-nhxk")  # prima l'archivio, poi i dati recenti
LOMBARDIA_MAX_ROWS = 60_000
BOLZANO_URL = "https://geoservices.buergernetz.bz.it/services/meteo/v1/timeseries"
PUGLIA_URL = "https://dati.arpa.puglia.it/Meteo/dati_rrqa.jsp"
LAZIO_URL = "https://www.arpalazio.it/documents/20124/163276/{year}_all.csv"
ARPAE_URL = "https://dati-simc.arpae.it/opendata/osservati/meteo/storico/{month:%Y-%m}.json.gz"

STEP_MINUTES = {LOMBARDIA: 10, BOLZANO: 5, PUGLIA: 60, LAZIO: 30, ARPAE: 15}
SUFFIX = {LOMBARDIA: ".csv", BOLZANO: ".json", PUGLIA: ".csv", LAZIO: ".csv",
          ARPAE: ".json.gz"}
# Mesi per richiesta: restano sotto i limiti di righe dei due servizi.
MONTHS_PER_REQUEST = {LOMBARDIA: 12, BOLZANO: 3, PUGLIA: 12, LAZIO: 12, ARPAE: 1}
SOLAR_TIME = "Etc/GMT-1"  # ora solare italiana = UTC+1
UTC_OFFSET = {"CET": "+01:00", "CEST": "+02:00"}
UNIT = "mm"


class RainFormatError(ValueError):
    """Risposta che non rispetta il formato atteso: va in quarantena."""


@dataclass(frozen=True)
class Request:
    source: str
    station_id: str
    location_id: str
    start: date  # primo giorno del periodo
    end: date  # primo giorno del periodo successivo
    dataset: str = ""

    @property
    def url(self) -> str:
        return {LOMBARDIA: LOMBARDIA_URL.format(dataset=self.dataset), BOLZANO: BOLZANO_URL, PUGLIA: PUGLIA_URL,
                LAZIO: LAZIO_URL.format(year=self.start.year), ARPAE: ARPAE_URL.format(month=self.start)}[self.source]

    @property
    def params(self) -> dict[str, str]:
        if self.source in (LAZIO, ARPAE):
            return {}
        if self.source == PUGLIA:
            return {"id_station": self.station_id, "year": str(self.start.year)}
        first, last = self.start - timedelta(days=1), self.end + timedelta(days=1)
        if self.source == LOMBARDIA:
            return {"$select": "data,valore,stato", "$order": "data", "$limit": str(LOMBARDIA_MAX_ROWS),
                    "$where": f"idsensore='{self.station_id}' AND data>='{first}' AND data<'{last}'"}
        return {"station_code": self.station_id, "sensor_code": "N", "output_format": "JSON",
                "date_from": f"{first:%Y%m%d}", "date_to": f"{last:%Y%m%d}"}

    def key(self) -> tuple:
        return (self.url, tuple(sorted(self.params.items())))


@dataclass
class ParseStats:
    rows: int = 0
    discarded: int = 0  # mancanti, negativi o non validi secondo la rete
    conflicting: int = 0  # stesso istante con valori diversi: scartati
    windows: dict[int, int] = field(default_factory=dict)  # ore -> accumuli completi
    tail: pd.DataFrame | None = None  # misure dell'ultimo giorno, per il periodo successivo


def requests_for(source: str, station_id: str, location_id: str, start_year: int, now: datetime) -> list[Request]:
    """Richieste per periodi fissi dall'inizio di ``start_year`` a oggi."""
    months = MONTHS_PER_REQUEST[source]
    datasets = LOMBARDIA_DATASETS if source == LOMBARDIA else ("",)
    out = []
    start = date(start_year, 1, 1)
    while start <= now.date():
        month = start.month - 1 + months
        end = date(start.year + month // 12, month % 12 + 1, 1)
        out += [Request(source, station_id, location_id, start, end, d) for d in datasets]
        start = end
    return out


def _read_lombardia(body: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(body), dtype=str)
    except (ValueError, UnicodeDecodeError) as exc:
        raise RainFormatError(f"File illeggibile: {exc}") from exc
    if not {"data", "valore", "stato"} <= set(df.columns):
        raise RainFormatError(f"Colonne inattese: {list(df.columns)[:5]}")
    if len(df) >= LOMBARDIA_MAX_ROWS:
        raise RainFormatError("Risposta troncata al limite di righe")
    value = pd.to_numeric(df["valore"], errors="coerce").where(df["stato"] == "VA")
    try:
        time = pd.to_datetime(df["data"], format="ISO8601").dt.tz_localize(SOLAR_TIME)
    except (ValueError, AttributeError) as exc:
        raise RainFormatError(f"Orari illeggibili: {exc}") from exc
    return pd.DataFrame({"time": time.dt.tz_convert("UTC"), "value": value})


def _read_bolzano(body: bytes) -> pd.DataFrame:
    try:
        rows = json.loads(body)
        text = pd.Series([r["DATE"] for r in rows], dtype=str)
        value = pd.to_numeric(pd.Series([r["VALUE"] for r in rows], dtype=object), errors="coerce")
        parts = text.str.extract(r"^(.{19})(CEST|CET)$")
        time = pd.to_datetime(parts[0] + parts[1].map(UTC_OFFSET), format="ISO8601", utc=True)
    except (ValueError, KeyError, TypeError) as exc:
        raise RainFormatError(f"Risposta illeggibile: {exc}") from exc
    if time.isna().any():
        raise RainFormatError("Orari senza fuso riconosciuto")
    return pd.DataFrame({"time": time, "value": value.astype(float)})


def _read_puglia(body: bytes, station_id: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(body), dtype=str)
        columns = {"data_ora", "id_station", "precipitazione", "cod_validazione_precipitazione"}
        if not columns <= set(df.columns):
            raise RainFormatError(f"Colonne inattese: {list(df.columns)[:5]}")
        df = df[df["id_station"] == station_id]
        time = pd.to_datetime(df["data_ora"], format="%Y-%m-%d %H:%M:%S").dt.tz_localize(SOLAR_TIME)
    except RainFormatError:
        raise
    except ValueError as exc:
        raise RainFormatError(f"File illeggibile: {exc}") from exc
    value = pd.to_numeric(df["precipitazione"], errors="coerce").where(df["cod_validazione_precipitazione"] == "1")
    return pd.DataFrame({"time": time.dt.tz_convert("UTC"), "value": value})


def _read_lazio(body: bytes, station_id: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(body), dtype=str, sep=";", encoding="latin-1")
        if not {"cod_staz", "yyyymmdd_hhii", "Prec"} <= set(df.columns):
            raise RainFormatError(f"Colonne inattese: {list(df.columns)[:5]}")
        df = df[df["cod_staz"].str.strip() == station_id]
        parts = df["yyyymmdd_hhii"].str.strip().str.extract(r"^(\d{8})_(\d{2})(\d{2})$")
        if parts.isna().any().any():
            raise RainFormatError("Orari illeggibili")
        time = (pd.to_datetime(parts[0], format="%Y%m%d") + pd.to_timedelta(parts[1].astype(int), unit="h")
                + pd.to_timedelta(parts[2].astype(int), unit="min")).dt.tz_localize(SOLAR_TIME)
    except RainFormatError:
        raise
    except ValueError as exc:
        raise RainFormatError(f"File illeggibile: {exc}") from exc
    # I mancanti (-9999.9, anche scritto "-9.999.900") diventano negativi o vuoti: scartati dopo.
    return pd.DataFrame({"time": time.dt.tz_convert("UTC"), "value": pd.to_numeric(df["Prec"], errors="coerce")})


def _read_arpae(body: bytes, station_id: str) -> pd.DataFrame:
    """``station_id``: rete:longitudine:latitudine, come nel file (gradi per 100000)."""
    network, lon, lat = station_id.split(":")
    # Un file mensile ha centinaia di migliaia di righe: si decodificano solo quelle della stazione.
    marker = f'"lon": {lon}, "lat": {lat},'.encode()
    times, values, lines = [], [], 0
    try:
        with gzip.open(io.BytesIO(body)) as fh:
            for line in fh:
                lines += 1
                if marker not in line:
                    continue
                record = json.loads(line)
                if record["network"] != network:
                    continue
                for block in record["data"]:
                    if block.get("timerange") == [1, 0, 900] and "B13011" in block["vars"]:
                        rain = block["vars"]["B13011"]
                        reliable = (rain.get("a") or {}).get("B33007") != 0
                        times.append(record["date"])
                        values.append(rain["v"] if reliable else None)
        time = pd.to_datetime(pd.Series(times, dtype=str), format="ISO8601", utc=True)
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RainFormatError(f"File illeggibile: {exc}") from exc
    if not lines:
        raise RainFormatError("File vuoto")
    return pd.DataFrame({"time": time, "value": pd.to_numeric(pd.Series(values, dtype=object)).astype(float)})


def _read(body: bytes, request: Request) -> pd.DataFrame:
    if request.source == LOMBARDIA:
        return _read_lombardia(body)
    if request.source == BOLZANO:
        return _read_bolzano(body)
    if request.source == PUGLIA:
        return _read_puglia(body, request.station_id)
    if request.source == ARPAE:
        return _read_arpae(body, request.station_id)
    return _read_lazio(body, request.station_id)


def accumulate(series: pd.DataFrame, step_minutes: int, hours: int, close_utc_hour: int) -> pd.DataFrame:
    """Somme su ``hours`` ore; solo intervalli con tutte le misure previste."""
    end = window_end(series["time"], hours, close_utc_hour)
    totals = series.groupby(end)["value"].agg(["sum", "size"])
    totals = totals[totals["size"] == hours * 60 // step_minutes]
    return pd.DataFrame({"valid_time": totals.index, "value": totals["sum"].round(3).to_numpy()})


def parse(body: bytes, request: Request, now: datetime, retrieved: datetime, download_id: str,
          day_end_utc_hour: int, availability_days: float,
          previous: pd.DataFrame | None = None) -> tuple[pd.DataFrame, ParseStats]:
    raw = _read(body, request)
    stats = ParseStats(rows=len(raw))
    if len(raw):
        stats.tail = raw[raw["time"] > raw["time"].max() - pd.Timedelta(days=1)]
    if previous is not None:
        raw = pd.concat([previous, raw], ignore_index=True)
    step = STEP_MINUTES[request.source]
    good = raw[(raw["value"] >= 0) & (raw["time"] == raw["time"].dt.floor(f"{step}min"))
               & (raw["time"] <= pd.Timestamp(now))]
    stats.discarded = len(raw) - len(good)  # comprese quelle della coda
    good = good.drop_duplicates()
    conflict = good.duplicated("time", keep=False)
    stats.conflicting = int(conflict.sum())
    good = good[~conflict]

    parts = []
    for hours, close in ((6, 0), (24, day_end_utc_hour)):
        totals = accumulate(good, step, hours, close)
        stats.windows[hours] = len(totals)
        parts.append(totals.assign(variable=f"precipitation_{hours}h"))
    out = pd.concat(parts, ignore_index=True)
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True)
    # L'archivio annuale del Lazio si conosce solo dopo la fine dell'anno.
    known_from = pd.Timestamp(request.end, tz="UTC") if request.source == LAZIO else out["valid_time"]
    out = out.assign(source=request.source, station_id=request.station_id, location_id=request.location_id,
                     unit=UNIT, origin="pluviometro", qc_flag="unchecked", qc_reason="",
                     available_time=known_from + pd.Timedelta(days=availability_days),
                     retrieved_time=pd.Timestamp(retrieved), download_id=download_id,
                     ingested_at=pd.Timestamp(retrieved))
    return out, stats
