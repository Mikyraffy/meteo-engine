"""Adattatore rete regionale Umbria: pioggia giornaliera dai pluviometri.

Fonte: Servizio Idrografico della Regione Umbria, open data CKAN su
dati.regione.umbria.it, licenza CC BY. Dataset ``sir_precipitazioni_storico``
(ZIP con un CSV, dal 1916; contiene anche l'anno in corso).

Decisione approvata da Michele (20 dic 2026): la pioggia si verifica sugli
accumuli di 24 ore con questa rete; le 6 ore (S8) restano sospese finché non
ci sono dati orari ufficiali, che non si ricavano dai giornalieri.

Limiti dichiarati:
- l'ora di chiusura del giorno pluviometrico NON è documentata. Si assume la
  mezzanotte dell'ora solare italiana (``day_end_utc_hour`` = 23 UTC in
  settings.toml), da confermare con la Regione;
- i dati sono pubblicati con settimane di ritardo: la disponibilità è stimata
  al giorno ``publication_day`` del mese successivo;
- le righe identiche ripetute (es. stazione 485200 Corciano, due tipologie di
  sensore con gli stessi valori) si contano una volta sola; i valori non si
  toccano (decisione di Michele sul pluviometro di Corciano).
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

SOURCE = "regione_umbria"
CKAN_API = "https://dati.regione.umbria.it/api/3/action/package_show"
PACKAGE_HISTORY = "sir_precipitazioni_storico"
RESOURCE_SUFFIX = "rilevazioni_precipitazioni_storico_dati_giornalieri.zip"
VARIABLE = "precipitation_24h"
UNIT = "mm"
REQUIRED = ("ID_STAZIONE", "ANNO", "MESE", "GIORNO", "CUMDAY", "UNITA_MISURA")


class UmbriaFormatError(ValueError):
    """File che non rispetta il formato atteso: va in quarantena."""


@dataclass(frozen=True)
class PackageRequest:
    package: str = PACKAGE_HISTORY
    source: str = SOURCE

    @property
    def url(self) -> str:
        return CKAN_API

    @property
    def params(self) -> dict[str, str]:
        return {"id": self.package}

    def key(self) -> tuple:
        return (self.url, tuple(sorted(self.params.items())))


@dataclass(frozen=True)
class FileRequest:
    url: str
    source: str = SOURCE

    @property
    def params(self) -> dict[str, str]:
        return {}

    def key(self) -> tuple:
        return (self.url, ())


@dataclass
class ParseStats:
    rows_selected: int = 0
    exact_duplicates: int = 0
    conflicting_days: int = 0  # stesso giorno e stazione con valori diversi: scartati
    future_days: int = 0
    wrong_unit: int = 0
    per_station: dict[str, int] = field(default_factory=dict)


def resource_url(package_json: dict) -> str:
    """Ricava l'URL del file storico dai metadati CKAN (non fissato nel codice)."""
    try:
        resources = package_json["result"]["resources"]
    except (KeyError, TypeError) as exc:
        raise UmbriaFormatError("Metadati CKAN senza elenco delle risorse") from exc
    for res in resources:
        if str(res.get("url", "")).endswith(RESOURCE_SUFFIX):
            return res["url"]
    raise UmbriaFormatError(f"Risorsa {RESOURCE_SUFFIX} non trovata nel pacchetto")


def read_daily(body: bytes, station_ids: set[str]) -> pd.DataFrame:
    """Legge lo ZIP (o il CSV) e tiene solo le stazioni richieste."""
    try:
        if body[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(body)) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if len(names) != 1:
                    raise UmbriaFormatError(f"Lo ZIP dovrebbe contenere un CSV, trovati: {names}")
                raw = zf.read(names[0])
        else:
            raw = body
        chunks = []
        for chunk in pd.read_csv(io.BytesIO(raw), dtype=str, chunksize=200_000, encoding="utf-8"):
            missing = [c for c in REQUIRED if c not in chunk.columns]
            if missing:
                raise UmbriaFormatError(f"Colonne mancanti: {missing}")
            chunks.append(chunk[chunk["ID_STAZIONE"].str.strip().isin(station_ids)])
    except (zipfile.BadZipFile, ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        if isinstance(exc, UmbriaFormatError):
            raise
        raise UmbriaFormatError(f"File illeggibile: {exc}") from exc
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=list(REQUIRED))


def available_time(day_end: pd.Series, publication_day: int) -> pd.Series:
    """Stima: dati di un mese pubblicati il giorno ``publication_day`` del mese successivo."""
    month_start = day_end.dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    nxt = (month_start + pd.offsets.MonthBegin(1)) + pd.Timedelta(days=publication_day - 1)
    return nxt.dt.tz_localize("UTC")


def parse(body: bytes, station_to_location: dict[str, str], start_year: int, now: datetime,
          retrieved: datetime, download_id: str, day_end_utc_hour: int,
          publication_day: int) -> tuple[pd.DataFrame, ParseStats]:
    df = read_daily(body, set(station_to_location))
    stats = ParseStats(rows_selected=len(df))
    if df.empty:
        return _empty(), stats
    unit_ok = df["UNITA_MISURA"].str.strip() == "mm"
    stats.wrong_unit = int((~unit_ok).sum())
    df = df[unit_ok].copy()
    df["station_id"] = df["ID_STAZIONE"].str.strip()
    for col in ("ANNO", "MESE", "GIORNO"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["value"] = pd.to_numeric(df["CUMDAY"], errors="coerce")
    df = df.dropna(subset=["ANNO", "MESE", "GIORNO", "value"])
    df = df[df["ANNO"] >= start_year]

    # Righe identiche (stessa stazione, giorno e valore): una sola.
    before = len(df)
    df = df.drop_duplicates(subset=["station_id", "ANNO", "MESE", "GIORNO", "value"])
    stats.exact_duplicates = before - len(df)
    # Stesso giorno con valori diversi: non si sceglie a caso, si scarta.
    counts = df.groupby(["station_id", "ANNO", "MESE", "GIORNO"])["value"].transform("size")
    stats.conflicting_days = int((counts > 1).sum())
    df = df[counts == 1]

    day = pd.to_datetime(dict(year=df["ANNO"].astype(int), month=df["MESE"].astype(int),
                              day=df["GIORNO"].astype(int)), errors="coerce", utc=True)
    df = df[day.notna()]
    day = day[day.notna()]
    # Fine dell'accumulo: il giorno D si chiude alle day_end_utc_hour del giorno D
    # (23 UTC = mezzanotte ora solare italiana: il giorno va dalle 23 UTC di D-1).
    valid = day + pd.Timedelta(hours=day_end_utc_hour)
    future = valid > pd.Timestamp(now)
    stats.future_days = int(future.sum())
    df, valid = df[~future], valid[~future]

    out = pd.DataFrame({
        "source": SOURCE,
        "station_id": df["station_id"].values,
        "location_id": df["station_id"].map(station_to_location).values,
        "valid_time": valid.reset_index(drop=True),
        "variable": VARIABLE,
        "value": df["value"].astype(float).values,
        "unit": UNIT,
        "origin": "pluviometro",
        "qc_flag": "unchecked",
        "qc_reason": "",
    })
    out["available_time"] = available_time(out["valid_time"], publication_day)
    out["retrieved_time"] = pd.Timestamp(retrieved)
    out["download_id"] = download_id
    out["ingested_at"] = pd.Timestamp(retrieved)
    stats.per_station = out.groupby("station_id").size().to_dict()
    return out, stats


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["source", "station_id", "location_id", "valid_time", "variable", "value",
                                 "unit", "origin", "qc_flag", "qc_reason", "available_time",
                                 "retrieved_time", "download_id", "ingested_at"])
