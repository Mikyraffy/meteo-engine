"""Risposte Open-Meteo SINTETICHE costruite secondo il formato documentato.

Non sono dati reali: servono solo a verificare la lettura del formato.
Andranno affiancate da risposte reali registrate al primo download vero.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

UNITS = {
    "temperature_2m": "°C", "dew_point_2m": "°C", "precipitation": "mm",
    "wind_speed_10m": "m/s", "wind_direction_10m": "°", "pressure_msl": "hPa", "cloud_cover": "%",
}


def payload_for(request, start: datetime, hours: int, value=lambda name, h: 10.0 + h, nulls=()):
    names = request.params["hourly"].split(",")
    times = [int((start + timedelta(hours=h)).timestamp()) for h in range(hours)]
    hourly = {"time": times}
    units = {"time": "unixtime"}
    for name in names:
        base = name.split("_previous_day")[0]
        hourly[name] = [None if (name, h) in nulls else value(name, h) for h in range(hours)]
        units[name] = UNITS[base]
    return {"latitude": 43.1, "longitude": 12.5, "elevation": 211.0, "utc_offset_seconds": 0,
            "timezone": "GMT", "hourly_units": units, "hourly": hourly}


T0 = datetime(2025, 3, 1, tzinfo=UTC)
