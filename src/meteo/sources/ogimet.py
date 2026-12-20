"""Adattatore OGIMET: bollettini METAR di una stazione aeroportuale.

Decisione approvata da Michele (20 dic 2026): seconda fonte per vento, punto
di rugiada e controllo della pressione dove Meteostat è incompleto (2026).

Condizioni d'uso: OGIMET è un singolo server a banda limitata e chiede di non
scaricare grandi quantità; le tabelle si usano citando OGIMET con un link; i
bollettini sono di proprietà dell'Aeronautica Militare (Risoluzione OMM 40).
Quindi: una richiesta al mese, pause lunghe tra le richieste, cache locale.

Formato della risposta: ``ICAO,AAAA,MM,GG,hh,mm,TESTO`` (il testo non contiene
virgole). Si decodificano solo i METAR (non gli SPECI): vento medio e
direzione, temperatura e punto di rugiada (°C interi), QNH.

Il QNH NON è la pressione ridotta al livello del mare dei modelli: viene
archiviato come variabile distinta ``pressure_qnh`` e serve solo al controllo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

SOURCE = "ogimet_metar"
URL = "https://www.ogimet.com/cgi-bin/getmetar"
KT_TO_MS = 0.514444
WIND_RE = re.compile(r"^(?P<dir>\d{3}|VRB)(?P<spd>\d{2,3})(?:G(?P<gust>\d{2,3}))?(?P<unit>KT|MPS)$")
TEMP_RE = re.compile(r"^(?P<t>M?\d{2})/(?P<td>M?\d{2})?$")
QNH_RE = re.compile(r"^Q(?P<q>\d{4})$")


class OgimetFormatError(ValueError):
    """Risposta che non rispetta il formato atteso: va in quarantena."""


@dataclass(frozen=True)
class Request:
    icao: str
    start: date
    end: date
    location_id: str
    station_id: str
    source: str = SOURCE

    @property
    def url(self) -> str:
        return URL

    @property
    def params(self) -> dict[str, str]:
        return {"icao": self.icao, "begin": f"{self.start:%Y%m%d}0000", "end": f"{self.end:%Y%m%d}2359"}

    def key(self) -> tuple:
        return (self.url, tuple(sorted(self.params.items())))


@dataclass
class ParseStats:
    lines: int = 0
    metar: int = 0
    speci_skipped: int = 0
    nil_skipped: int = 0
    undecoded: int = 0
    variable_wind: int = 0
    calm: int = 0
    future: int = 0
    per_variable: dict[str, int] = field(default_factory=dict)


def _temp(token: str) -> float:
    return -float(token[1:]) if token.startswith("M") else float(token)


def decode(text: str) -> dict[str, float]:
    """Decodifica un METAR; restituisce solo i campi letti con certezza."""
    tokens = text.replace("=", " ").split()
    out: dict[str, float] = {}
    for tok in tokens:
        if tok in ("RMK", "TEMPO", "BECMG", "NOSIG"):
            break  # da qui in poi: osservazioni accessorie o tendenze, non misure
        if "wind_speed_10m" not in out and (m := WIND_RE.match(tok)):
            factor = KT_TO_MS if m["unit"] == "KT" else 1.0
            out["wind_speed_10m"] = int(m["spd"]) * factor
            if m["dir"] != "VRB" and int(m["spd"]) > 0:
                out["wind_direction_10m"] = float(int(m["dir"]))
            out["_vrb"] = float(m["dir"] == "VRB")
        elif "temperature_2m" not in out and (m := TEMP_RE.match(tok)):
            out["temperature_2m"] = _temp(m["t"])
            if m["td"]:
                out["dew_point_2m"] = _temp(m["td"])
        elif "pressure_qnh" not in out and (m := QNH_RE.match(tok)):
            out["pressure_qnh"] = float(m["q"])
    return out


UNITS = {"wind_speed_10m": "m/s", "wind_direction_10m": "deg", "temperature_2m": "degC",
         "dew_point_2m": "degC", "pressure_qnh": "hPa"}


def parse(body: bytes, request: Request, now: datetime, retrieved: datetime, download_id: str,
          availability_delay_hours: float) -> tuple[pd.DataFrame, ParseStats]:
    try:
        text = body.decode("ascii", errors="replace")
    except Exception as exc:  # pragma: no cover
        raise OgimetFormatError(str(exc)) from exc
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    stats = ParseStats(lines=len(lines))
    rows = []
    for ln in lines:
        parts = ln.split(",", 6)
        if len(parts) != 7 or parts[0] != request.icao:
            if "<" in ln or "error" in ln.lower() or "sorry" in ln.lower():
                raise OgimetFormatError(f"Risposta non valida: {ln[:80]}")
            stats.undecoded += 1
            continue
        icao, y, mo, d, h, mi, report = parts
        report = report.strip()
        if report.startswith("SPECI"):
            stats.speci_skipped += 1
            continue
        if not report.startswith("METAR") or " NIL" in report:
            stats.nil_skipped += 1
            continue
        try:
            valid = datetime(int(y), int(mo), int(d), int(h), int(mi), tzinfo=now.tzinfo)
        except ValueError:
            stats.undecoded += 1
            continue
        if valid > now:
            stats.future += 1
            continue
        values = decode(report)
        if not any(k in values for k in UNITS):
            stats.undecoded += 1
            continue
        stats.metar += 1
        if values.pop("_vrb", 0.0):
            stats.variable_wind += 1
        if values.get("wind_speed_10m") == 0:
            stats.calm += 1
        for var, val in values.items():
            rows.append((valid, var, val))
    if lines and not rows and stats.undecoded == len(lines):
        raise OgimetFormatError("Nessun bollettino decodificabile")
    if not rows:
        return _empty(), stats
    out = pd.DataFrame(rows, columns=["valid_time", "variable", "value"])
    out["valid_time"] = pd.to_datetime(out["valid_time"], utc=True)
    # Due bollettini nello stesso minuto (es. correzioni): vince l'ultimo letto.
    out = out.drop_duplicates(subset=["valid_time", "variable"], keep="last")
    out["source"] = SOURCE
    out["station_id"] = request.station_id
    out["location_id"] = request.location_id
    out["unit"] = out["variable"].map(UNITS)
    out["origin"] = "metar"
    out["qc_flag"] = "unchecked"
    out["qc_reason"] = ""
    out["available_time"] = out["valid_time"] + pd.Timedelta(hours=availability_delay_hours)
    out["retrieved_time"] = pd.Timestamp(retrieved)
    out["download_id"] = download_id
    out["ingested_at"] = pd.Timestamp(retrieved)
    stats.per_variable = out.groupby("variable").size().to_dict()
    return out, stats


def month_requests(icao: str, station_id: str, location_id: str, start: date, now: datetime) -> list[Request]:
    reqs = []
    cur = start.replace(day=1)
    last = now.date()
    while cur <= last:
        nxt = (cur + timedelta(days=32)).replace(day=1)
        reqs.append(Request(icao, cur, min(nxt - timedelta(days=1), last), location_id, station_id))
        cur = nxt
    return reqs


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["source", "station_id", "location_id", "valid_time", "variable", "value",
                                 "unit", "origin", "qc_flag", "qc_reason", "available_time",
                                 "retrieved_time", "download_id", "ingested_at"])
