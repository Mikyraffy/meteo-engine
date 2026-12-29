"""Adattatore Open-Meteo: costruzione delle richieste e lettura delle risposte.

Servizi usati (Fase 1; gli ultimi due per l'archivio quotidiano, Q1-Q9):
- Previous Runs API: valori previsti con 0..7 giorni di anticipo, archiviati
  da gennaio 2024 per la maggior parte dei modelli. Fonte del backtesting.
- Forecast API: l'ultima corsa disponibile, riserva dell'archivio quotidiano.
- Single Runs API: una corsa precisa, con ora di emissione esatta.
- Ensemble API: media, dispersione e membri dell'ensemble, anch'essi per corsa.

Una richiesta riguarda un solo modello, così le chiavi della risposta non
hanno suffissi di modello e un modello mancante non blocca gli altri.

Ora di emissione: Open-Meteo non la dichiara nella risposta. Viene
ricostruita dalla cadenza delle corse del modello (stima in models.toml) e le
righe sono marcate ``issue_time_exact = False``:
- Previous Runs, giorno N: la corsa usata per l'ora di validità v è l'ultima
  con inizio <= v - 24·N ore; l'anticipo cade quindi in [24·N, 24·N + cadenza).
- Forecast API: ultima corsa con inizio <= ora di download - ritardo di
  pubblicazione stimato.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from ..config import Location, Model

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
METADATA_URL = "https://api.open-meteo.com/data/{domain}/static/meta.json"
SOURCE_SINGLE_RUNS = "open_meteo_single_runs"
SOURCE_ENSEMBLE = "open_meteo_ensemble"
SOURCE_PREVIOUS_RUNS = "open_meteo_previous_runs"
SOURCE_FORECAST = "open_meteo_forecast"
MAX_PREVIOUS_DAY = 7

# Unità restituite da Open-Meteo -> unità interne (SI dove possibile).
UNIT_MAP = {
    "°C": ("degC", 1.0),
    "mm": ("mm", 1.0),
    "m/s": ("m/s", 1.0),
    "km/h": ("m/s", 1 / 3.6),
    "°": ("deg", 1.0),
    "hPa": ("hPa", 1.0),
    "%": ("%", 1.0),
}


class OpenMeteoFormatError(ValueError):
    """Risposta che non rispetta il formato atteso: va in quarantena."""


@dataclass(frozen=True)
class Request:
    url: str
    params: dict[str, str]
    source: str
    model_id: str
    location_id: str
    # Membri dell'ensemble: Open-Meteo conta ognuno come una variabile in più.
    members: int = 1

    def key(self) -> tuple:
        return (self.url, tuple(sorted(self.params.items())))


def _base_params(location: Location, model: Model) -> dict[str, str]:
    if location.latitude is None or location.longitude is None or location.elevation_m is None:
        raise ValueError(f"Località {location.id} senza coordinate o quota")
    return {
        "latitude": f"{location.latitude:.4f}",
        "longitude": f"{location.longitude:.4f}",
        # Quota della stazione (S1): Open-Meteo corregge la temperatura in base a questa.
        "elevation": f"{location.elevation_m:.0f}",
        "models": model.open_meteo_id,
        "timezone": "GMT",
        "timeformat": "unixtime",
        "wind_speed_unit": "ms",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
    }


def previous_runs_request(location: Location, model: Model, variables: list[str],
                          start: date, end: date, max_day: int = MAX_PREVIOUS_DAY) -> Request:
    hourly = [v if n == 0 else f"{v}_previous_day{n}" for v in variables for n in range(max_day + 1)]
    params = _base_params(location, model) | {
        "hourly": ",".join(hourly),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }
    return Request(PREVIOUS_RUNS_URL, params, SOURCE_PREVIOUS_RUNS, model.id, location.id)


def forecast_request(location: Location, model: Model, variables: list[str], days: int = 8) -> Request:
    params = _base_params(location, model) | {
        "hourly": ",".join(variables),
        "forecast_days": str(days),
    }
    return Request(FORECAST_URL, params, SOURCE_FORECAST, model.id, location.id)


def single_run_request(location: Location, model: Model, variables: list[str], run: datetime,
                       days: int = 8) -> Request:
    params = _base_params(location, model) | {
        "hourly": ",".join(variables),
        "run": run.strftime("%Y-%m-%dT%H:%M"),
        "forecast_days": str(days),
    }
    return Request(SINGLE_RUNS_URL, params, SOURCE_SINGLE_RUNS, model.id, location.id)


def ensemble_request(location: Location, model: Model, hourly: list[str], run: datetime,
                     members: int = 1, days: int = 8) -> Request:
    params = _base_params(location, model) | {
        "hourly": ",".join(hourly),
        "run": run.strftime("%Y-%m-%dT%H:%M"),
        "forecast_days": str(days),
    }
    return Request(ENSEMBLE_URL, params, SOURCE_ENSEMBLE, model.id, location.id, members)


def estimated_call_weight(request: Request) -> float:
    """Stima del costo della richiesta nel conteggio di Open-Meteo.

    Open-Meteo conta come più chiamate le richieste con oltre 10 variabili o
    oltre 2 settimane di dati. La formula esatta non è pubblicata nella pagina
    dei termini: questa è una stima prudente (per eccesso).
    """
    n_vars = len(request.params["hourly"].split(",")) * request.members
    if "start_date" in request.params:
        days = (date.fromisoformat(request.params["end_date"])
                - date.fromisoformat(request.params["start_date"])).days + 1
    else:
        days = int(request.params.get("forecast_days", "7"))
    return max(1.0, n_vars / 10) * max(1.0, days / 14)


def _floor_to_interval(times: pd.Series, hours: int) -> pd.Series:
    return times.dt.floor(f"{hours}h")


def _split_variable(name: str) -> tuple[str, int]:
    marker = "_previous_day"
    if marker in name:
        base, day = name.rsplit(marker, 1)
        return base, int(day)
    return name, 0


def parse_response(payload: dict, request: Request, model: Model,
                   downloaded_at: datetime, download_id: str, variables: list[str]) -> pd.DataFrame:
    """Converte una risposta JSON in righe della tabella ``forecasts``.

    I valori mancanti (null) non diventano righe: non si inventano dati.
    """
    if payload.get("error"):
        raise OpenMeteoFormatError(f"Errore dalla fonte: {payload.get('reason')}")
    hourly = payload.get("hourly")
    units = payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict) or "time" not in hourly:
        raise OpenMeteoFormatError("Risposta senza blocco 'hourly' o 'hourly_units'")

    expected = request.params["hourly"].split(",")
    missing = [v for v in expected if v not in hourly]
    if missing:
        raise OpenMeteoFormatError(f"Variabili assenti nella risposta: {missing[:5]}")

    times = pd.to_datetime(pd.Series(hourly["time"], dtype="int64"), unit="s", utc=True)
    if times.duplicated().any() or not times.is_monotonic_increasing:
        raise OpenMeteoFormatError("Ore duplicate o non ordinate")

    downloaded_at = pd.Timestamp(downloaded_at).tz_convert("UTC")
    frames = []
    for name in expected:
        base, day = _split_variable(name)
        if base not in variables:
            raise OpenMeteoFormatError(f"Variabile inattesa: {name}")
        unit_raw = units.get(name)
        if unit_raw not in UNIT_MAP:
            raise OpenMeteoFormatError(f"Unità non riconosciuta per {name}: {unit_raw!r}")
        unit, factor = UNIT_MAP[unit_raw]
        values = pd.Series(hourly[name], dtype="float64") * factor
        if len(values) != len(times):
            raise OpenMeteoFormatError(f"Lunghezza incoerente per {name}")

        frame = pd.DataFrame({"valid_time": times, "value": values, "variable": base, "unit": unit})
        frame = frame[frame["value"].notna()]

        if request.source == SOURCE_PREVIOUS_RUNS:
            shifted = frame["valid_time"] - pd.Timedelta(hours=24 * day)
            issue = _floor_to_interval(shifted, model.run_interval_hours)
        else:
            latest = (downloaded_at - pd.Timedelta(hours=model.publication_delay_hours)).floor(
                f"{model.run_interval_hours}h")
            issue = pd.Series(latest, index=frame.index)
            frame = frame[frame["valid_time"] >= latest]
            issue = issue.loc[frame.index]
        frame = frame.assign(issue_time=issue)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["lead_hours"] = (df["valid_time"] - df["issue_time"]).dt.total_seconds() / 3600

    if request.source == SOURCE_PREVIOUS_RUNS:
        estimated = df["issue_time"] + pd.Timedelta(hours=model.publication_delay_hours)
        # Mai più tardi del download reale (vincolo fisico) né prima dell'emissione.
        df["available_time"] = estimated.where(estimated <= downloaded_at, downloaded_at)
    else:
        df["available_time"] = downloaded_at

    df["source"] = request.source
    df["model_id"] = model.id
    df["location_id"] = request.location_id
    df["issue_time_exact"] = False
    df["download_id"] = download_id
    df["ingested_at"] = downloaded_at
    for col in ("issue_time", "available_time", "valid_time", "ingested_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def _split_member(name: str) -> tuple[str, str]:
    """``precipitation_member07`` -> (precipitation, 07); ``..._spread`` -> (..., spread)."""
    base, marker, member = name.rpartition("_member")
    if marker and member.isdigit():
        return base, f"{int(member):02d}"
    if name.endswith("_spread"):
        return name.removesuffix("_spread"), "spread"
    return name, ""


def parse_run(payload: dict, request: Request, issue_time: datetime, issue_exact: bool,
              available_time: datetime, available_exact: bool, downloaded_at: datetime,
              download_id: str) -> pd.DataFrame:
    """Righe della tabella ``forecast_runs`` da una risposta che riguarda una sola corsa.

    Senza etichetta di membro il valore è il controllo ("00") se si sono
    chiesti i membri, la media ("mean") se si è chiesta la dispersione.
    """
    if payload.get("error"):
        raise OpenMeteoFormatError(f"Errore dalla fonte: {payload.get('reason')}")
    hourly, units = payload.get("hourly"), payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict) or "time" not in hourly:
        raise OpenMeteoFormatError("Risposta senza blocco 'hourly' o 'hourly_units'")
    asked = request.params["hourly"].split(",")
    missing = [v for v in asked if v not in hourly]
    if missing:
        raise OpenMeteoFormatError(f"Variabili assenti nella risposta: {missing[:5]}")
    names = [n for n in hourly if n != "time"]
    unlabelled = ""
    if request.source == SOURCE_ENSEMBLE:
        unlabelled = "00" if request.members > 1 else "mean"
        if request.members > 1 and len(names) != len(asked) * request.members:
            raise OpenMeteoFormatError(f"Membri attesi {request.members}, serie ricevute {len(names)}")

    times = pd.to_datetime(pd.Series(hourly["time"], dtype="int64"), unit="s", utc=True)
    if times.duplicated().any() or not times.is_monotonic_increasing:
        raise OpenMeteoFormatError("Ore duplicate o non ordinate")
    frames = []
    for name in names:
        variable, member = _split_member(name)
        if name not in asked and variable not in asked:
            raise OpenMeteoFormatError(f"Variabile inattesa: {name}")
        unit_raw = units.get(name)
        # La dispersione di una temperatura può essere espressa in kelvin: stessa ampiezza.
        if member == "spread" and unit_raw == "K":
            unit_raw = "°C"
        if unit_raw not in UNIT_MAP:
            raise OpenMeteoFormatError(f"Unità non riconosciuta per {name}: {unit_raw!r}")
        if len(hourly[name]) != len(times):
            raise OpenMeteoFormatError(f"Lunghezza incoerente per {name}")
        unit, factor = UNIT_MAP[unit_raw]
        frames.append(pd.DataFrame({
            "valid_time": times, "value": pd.Series(hourly[name], dtype="float64") * factor,
            "variable": variable, "unit": unit, "member": member or unlabelled}))
    df = pd.concat(frames, ignore_index=True)
    issue = pd.Timestamp(issue_time).tz_convert("UTC")
    df = df[df["value"].notna() & (df["valid_time"] >= issue)].reset_index(drop=True)
    downloaded = pd.Timestamp(downloaded_at).tz_convert("UTC")
    return df.assign(
        source=request.source, model_id=request.model_id, location_id=request.location_id,
        issue_time=issue, issue_time_exact=issue_exact,
        available_time=pd.Timestamp(available_time).tz_convert("UTC"), available_exact=available_exact,
        lead_hours=(df["valid_time"] - issue).dt.total_seconds() / 3600,
        download_id=download_id, ingested_at=downloaded)
