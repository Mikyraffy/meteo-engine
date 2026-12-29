"""Adattatore Meteostat: osservazioni orarie per stazione (decisione D3).

File: ``https://data.meteostat.net/hourly/{anno}/{stazione}.csv.gz``, uno per
stazione e anno, senza chiave. Licenza CC BY 4.0: attribuzione obbligatoria
("Fonte: Meteostat e i suoi fornitori di dati").

Il dataset non è versionato: le colonne si leggono per nome, mai per posizione.
Ogni variabile ha una colonna ``<var>_source`` con l'origine del valore.

Regola approvata da Michele (20 dic 2026): entrano solo i valori osservati
(``isd_lite``, ``metar``). I valori ``dwd_mosmix`` sono previsioni del modello
statistico MOSMIX del DWD usate da Meteostat per riempire i buchi: vengono
scartati, come ogni ora successiva ad "adesso".

Decisione F7 (24 dic 2026): ``ghcnh`` e ``dwd_poi`` entrano solo per temperatura,
umidità, velocità del vento e pressione, dove concordano con i METAR in almeno
il 98,6% delle ore. Restano escluse per la direzione del vento (accordo minore),
la pioggia (``dwd_poi`` segna sempre 0,0) e la nuvolosità (non verificabile).

Disponibilità: Meteostat pubblica i dati orari entro circa 24 ore. Per lo
storico l'istante di disponibilità è quindi STIMATO come ora di validità +
``availability_delay_hours`` (settings.toml): serve a non usare in un
backtest osservazioni che a quell'istante non si sarebbero potute conoscere.
"""

from __future__ import annotations

import gzip
import io
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import pandas as pd

SOURCE = "meteostat"
URL_TEMPLATE = "https://data.meteostat.net/hourly/{year}/{station}.csv.gz"
OBSERVED_SOURCES = frozenset({"isd_lite", "metar"})
# Origini ammesse solo per le colonne in cui concordano con i METAR (F7).
F7_SOURCES = frozenset({"ghcnh", "dwd_poi"})
F7_COLUMNS = frozenset({"temp", "rhum", "wspd", "pres"})
# Versione della lettura: cambia quando cambia il modo di interpretare i file,
# così gli anni già scaricati vengono riletti (2: pres -> pressure_qnh;
# 3: origini ghcnh e dwd_poi).
ADAPTER_VERSION = 3

# colonna Meteostat -> (variabile interna, unità interna, fattore)
VARIABLES = {
    "temp": ("temperature_2m", "degC", 1.0),
    "rhum": ("relative_humidity_2m", "%", 1.0),
    "prcp": ("precipitation", "mm", 1.0),
    "wspd": ("wind_speed_10m", "m/s", 1 / 3.6),  # Meteostat: km/h
    "wdir": ("wind_direction_10m", "deg", 1.0),
    # A Perugia è il QNH del METAR (coincide con OGIMET nel 99,5% delle ore),
    # non la pressione al livello del mare dei modelli.
    "pres": ("pressure_qnh", "hPa", 1.0),
    "cldc": ("cloud_cover_oktas", "okta", 1.0),  # ottavi: nessuna conversione arbitraria
}
TIME_COLUMNS = ("year", "month", "day", "hour")


class MeteostatFormatError(ValueError):
    """File che non rispetta il formato atteso: va in quarantena."""


@dataclass(frozen=True)
class Request:
    station: str
    year: int
    location_id: str
    source: str = SOURCE

    @property
    def url(self) -> str:
        return URL_TEMPLATE.format(year=self.year, station=self.station)

    @property
    def params(self) -> dict[str, str]:
        return {}

    def key(self) -> tuple:
        return (self.url, (("adapter_version", str(ADAPTER_VERSION)),))


@dataclass
class ParseStats:
    rows_in_file: int = 0
    future_hours: int = 0
    discarded_model: dict[str, int] = field(default_factory=dict)  # variabile -> valori MOSMIX scartati
    discarded_other_source: dict[str, int] = field(default_factory=dict)
    calm_direction: int = 0


def read_csv(body: bytes) -> pd.DataFrame:
    try:
        raw = gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body
        df = pd.read_csv(io.BytesIO(raw))
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise MeteostatFormatError(f"CSV illeggibile: {exc}") from exc
    missing = [c for c in TIME_COLUMNS if c not in df.columns]
    if missing:
        raise MeteostatFormatError(f"Colonne del tempo mancanti: {missing}")
    if not any(c in df.columns for c in VARIABLES):
        raise MeteostatFormatError("Nessuna variabile riconosciuta nel file")
    return df


def parse(body: bytes, request: Request, now: datetime, retrieved: datetime, download_id: str,
          availability_delay_hours: float) -> tuple[pd.DataFrame, ParseStats]:
    """Converte un file Meteostat in righe della tabella ``observations``.

    Valori mancanti, valori modellati e ore future non diventano righe.
    """
    df = read_csv(body)
    stats = ParseStats(rows_in_file=len(df))
    valid = pd.to_datetime(
        df[list(TIME_COLUMNS)].astype(int).rename(columns=dict(zip(TIME_COLUMNS, ("year", "month", "day", "hour")))),
        utc=True,
    )
    future = valid > pd.Timestamp(now)
    stats.future_hours = int(future.sum())

    calm = pd.Series(False, index=df.index)
    if "wspd" in df.columns and "wdir" in df.columns:
        calm = (df["wspd"] == 0) & (df["wdir"] == 0)

    frames = []
    for col, (variable, unit, factor) in VARIABLES.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        src_col = f"{col}_source"
        if src_col not in df.columns:
            raise MeteostatFormatError(f"Colonna {src_col} mancante: impossibile distinguere osservato e modellato")
        src = df[src_col].astype("string")
        present = values.notna() & ~future
        admitted = OBSERVED_SOURCES | F7_SOURCES if col in F7_COLUMNS else OBSERVED_SOURCES
        observed = src.isin(admitted).fillna(False)
        n_model = int((present & (src == "dwd_mosmix")).sum())
        n_other = int((present & ~observed & (src != "dwd_mosmix").fillna(True)).sum())
        if n_model:
            stats.discarded_model[variable] = n_model
        if n_other:
            stats.discarded_other_source[variable] = n_other
        keep = present & observed
        if col == "wdir":
            # Calma: direzione indefinita, non un vento da nord.
            stats.calm_direction = int((keep & calm).sum())
            keep &= ~calm
        if not keep.any():
            continue
        frames.append(pd.DataFrame({
            "valid_time": valid[keep].reset_index(drop=True),
            "variable": variable,
            "value": values[keep].astype(float).reset_index(drop=True) * factor,
            "unit": unit,
            "origin": src[keep].astype(str).reset_index(drop=True),
        }))

    if not frames:
        return _empty(), stats
    out = pd.concat(frames, ignore_index=True)
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True)
    out["source"] = SOURCE
    out["station_id"] = request.station
    out["location_id"] = request.location_id
    out["qc_flag"] = "unchecked"  # le regole di controllo qualità arrivano dopo l'approvazione
    out["qc_reason"] = ""
    out["available_time"] = out["valid_time"] + pd.Timedelta(hours=availability_delay_hours)
    out["retrieved_time"] = pd.Timestamp(retrieved)
    out["download_id"] = download_id
    out["ingested_at"] = pd.Timestamp(retrieved)
    return out, stats


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["source", "station_id", "location_id", "valid_time", "variable", "value",
                                 "unit", "origin", "qc_flag", "qc_reason", "available_time", "retrieved_time",
                                 "download_id", "ingested_at"])


def years_to_fetch(start_year: int, now: datetime) -> list[int]:
    return list(range(start_year, now.year + 1))


def is_complete_year(year: int, now: datetime, availability_delay_hours: float) -> bool:
    """Un anno è chiuso quando anche le sue ultime ore sono state pubblicate."""
    end = datetime(year + 1, 1, 1, tzinfo=now.tzinfo) + timedelta(hours=availability_delay_hours)
    return now >= end
