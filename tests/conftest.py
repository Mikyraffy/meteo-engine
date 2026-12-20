"""Strumenti comuni ai test: un progetto temporaneo con la configurazione reale."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from meteo.config import load_config
from meteo.store import Store

PROJECT_ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2025, 3, 1, 0, tzinfo=UTC)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    shutil.copytree(PROJECT_ROOT / "config", tmp_path / "config")
    return tmp_path


@pytest.fixture
def config(project: Path):
    return load_config(project)


@pytest.fixture
def store(config) -> Store:
    return Store(config.data_dir)


def forecast_rows(n: int = 3, issue: datetime = T0, delay_h: float = 6, value: float = 10.0,
                  model: str = "ecmwf_ifs") -> pd.DataFrame:
    """Previsioni sintetiche: n ore a partire dall'emissione."""
    rows = []
    for h in range(n):
        rows.append({
            "source": "open_meteo",
            "model_id": model,
            "location_id": "perugia",
            "issue_time": issue,
            "issue_time_exact": True,
            "available_time": issue + timedelta(hours=delay_h),
            "valid_time": issue + timedelta(hours=h),
            "lead_hours": float(h),
            "variable": "temperature_2m",
            "value": value + h,
            "unit": "degC",
            "download_id": "d1",
            "ingested_at": issue + timedelta(hours=delay_h),
        })
    return _utc(pd.DataFrame(rows))


def observation_rows(valid: datetime, value: float, available: datetime, flag: str = "valid") -> pd.DataFrame:
    df = pd.DataFrame([{
        "source": "meteostat",
        "station_id": "LIRZ",
        "location_id": "perugia",
        "valid_time": valid,
        "variable": "temperature_2m",
        "value": value,
        "unit": "degC",
        "origin": "metar",
        "qc_flag": flag,
        "qc_reason": "",
        "available_time": available,
        "retrieved_time": available,
        "download_id": "d2",
        "ingested_at": available,
    }])
    return _utc(df)


def _utc(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if col.endswith("_time") or col in ("ingested_at",):
            if not col.endswith("_exact"):
                df[col] = pd.to_datetime(df[col], utc=True)
    return df
