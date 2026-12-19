"""Acquisizione: download con cache, limiti di chiamate, ripresa e log.

Ogni risposta grezza viene salvata così com'è in ``data/raw/`` con la sua
impronta SHA-256 e una riga in ``download_log``; solo dopo viene normalizzata
e scritta in ``forecasts``. Una risposta malformata va in quarantena: resta
nel grezzo e nel log, ma non entra nel database.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from .clock import Clock
from .config import Config
from .sources import open_meteo as om
from .store import Store

log = logging.getLogger(__name__)

RETRY_WAITS_SECONDS = (60, 120, 240, 480, 960)  # 1, 2, 4, 8, 16 minuti (Fase 3)


class QuotaExhausted(RuntimeError):
    """Limite di chiamate raggiunto: interrompere e riprendere più tardi."""


class DownloadFailed(RuntimeError):
    """La fonte non ha risposto correttamente dopo tutti i tentativi."""


# --------------------------------------------------------------------- quota
@dataclass
class CallBudget:
    """Contatore locale delle chiamate a Open-Meteo, con margine di sicurezza."""

    path: Path
    per_minute: float
    per_hour: float
    per_day: float
    margin: float
    calls: list[tuple[float, float]] = field(default_factory=list)  # (epoch, peso)

    @classmethod
    def from_config(cls, config: Config) -> CallBudget:
        om_cfg = config.open_meteo
        budget = cls(
            path=config.data_dir / "state" / "open_meteo_calls.json",
            per_minute=om_cfg["max_calls_per_minute"],
            per_hour=om_cfg["max_calls_per_hour"],
            per_day=om_cfg["max_calls_per_day"],
            margin=om_cfg["safety_margin"],
        )
        if budget.path.exists():
            budget.calls = [tuple(c) for c in json.loads(budget.path.read_text())]
        return budget

    def _used(self, now: float, seconds: float) -> float:
        return sum(w for t, w in self.calls if now - t < seconds)

    def check(self, weight: float, now: float) -> float:
        """Restituisce i secondi da attendere (0 se si può chiamare subito).

        Solleva QuotaExhausted se il limite orario o giornaliero è esaurito.
        """
        k = 1 - self.margin
        if self._used(now, 86400) + weight > self.per_day * k:
            raise QuotaExhausted("Limite giornaliero di Open-Meteo raggiunto (con margine del 20%)")
        if self._used(now, 3600) + weight > self.per_hour * k:
            raise QuotaExhausted("Limite orario di Open-Meteo raggiunto (con margine del 20%)")
        if self._used(now, 60) + weight > self.per_minute * k:
            return 60.0
        return 0.0

    def record(self, weight: float, now: float) -> None:
        self.calls = [(t, w) for t, w in self.calls if now - t < 86400] + [(now, weight)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.calls))


# ------------------------------------------------------------------ download
def request_hash(request: om.Request) -> str:
    return hashlib.sha256(json.dumps(request.key(), sort_keys=True).encode()).hexdigest()


@dataclass
class Downloader:
    store: Store
    raw_dir: Path
    budget: CallBudget
    session: requests.Session = field(default_factory=requests.Session)
    sleep: Callable[[float], None] = time.sleep
    wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    retry_waits: tuple[float, ...] = RETRY_WAITS_SECONDS

    def _log(self, row: dict) -> None:
        frame = pd.DataFrame([row])
        for col in ("started_at", "finished_at"):
            frame[col] = pd.to_datetime(frame[col], utc=True)
        frame["http_status"] = frame["http_status"].astype("Int32")
        frame["rows"] = frame["rows"].astype("Int64")
        self.store.write("download_log", frame)

    def fetch(self, request: om.Request) -> tuple[dict, str, datetime]:
        """Scarica, salva il grezzo e registra il download. Restituisce (json, id, ora)."""
        weight = om.estimated_call_weight(request)
        while (wait := self.budget.check(weight, self.wall_clock().timestamp())) > 0:
            self.sleep(wait)

        download_id = uuid.uuid4().hex
        started = self.wall_clock()
        last_error = ""
        for attempt, wait in enumerate((0, *self.retry_waits)):
            if wait:
                self.sleep(wait)
            self.budget.record(weight, self.wall_clock().timestamp())
            try:
                response = self.session.get(request.url, params=request.params, timeout=120)
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            body = response.content
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            reason = (payload or {}).get("reason", "") if isinstance(payload, dict) else ""
            if response.status_code == 429 or "limit exceeded" in reason.lower():
                self._log_failure(download_id, request, started, response.status_code, f"quota: {reason}")
                raise QuotaExhausted(f"Open-Meteo: {reason or 'troppe richieste'}")
            if response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                continue
            finished = self.wall_clock()
            raw_path, sha = self._save_raw(download_id, body, finished)
            if response.status_code != 200 or not isinstance(payload, dict):
                self._log_row(download_id, request, started, finished, "error",
                              response.status_code, 0, sha, raw_path, reason or "risposta non valida")
                raise DownloadFailed(f"HTTP {response.status_code}: {reason}")
            self._pending = (download_id, request, started, finished, response.status_code, sha, raw_path)
            return payload, download_id, finished

        self._log_failure(download_id, request, started, None, last_error)
        raise DownloadFailed(f"Fonte non raggiungibile dopo {len(self.retry_waits) + 1} tentativi: {last_error}")

    def complete(self, status: str, rows: int, message: str = "") -> None:
        """Chiude il download in corso nel log, dopo la normalizzazione."""
        download_id, request, started, finished, http, sha, raw_path = self._pending
        self._log_row(download_id, request, started, finished, status, http, rows, sha, raw_path, message)
        self._pending = None

    def _save_raw(self, download_id: str, body: bytes, when: datetime) -> tuple[str, str]:
        folder = self.raw_dir / "open_meteo" / when.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{download_id}.json"
        path.write_bytes(body)
        return path.relative_to(self.raw_dir.parent).as_posix(), hashlib.sha256(body).hexdigest()

    def _log_failure(self, download_id, request, started, http, message) -> None:
        self._log_row(download_id, request, started, self.wall_clock(), "error", http, 0, "", "", message)

    def _log_row(self, download_id, request, started, finished, status, http, rows, sha, raw_path, message):
        self._log({
            "download_id": download_id,
            "source": request.source,
            "request_hash": request_hash(request),
            "request": json.dumps({"url": request.url, "params": request.params}, sort_keys=True),
            "started_at": started,
            "finished_at": finished,
            "status": status,
            "http_status": http,
            "rows": rows,
            "raw_sha256": sha,
            "raw_path": raw_path,
            "message": message,
        })


# --------------------------------------------------------------- operations
@dataclass
class IngestSummary:
    requests_done: int = 0
    requests_skipped_cached: int = 0
    rows_written: int = 0
    quarantined: int = 0
    failed: int = 0
    stopped_for_quota: bool = False
    messages: list[str] = field(default_factory=list)


def _month_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks = []
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        chunks.append((cur, min(end, nxt - timedelta(days=1))))
        cur = nxt
    return chunks


def _done_hashes(store: Store, clock: Clock) -> set[str]:
    logdf = store.read("download_log", clock)
    return set(logdf.loc[logdf["status"] == "ok", "request_hash"])


def _ingest_one(downloader: Downloader, store: Store, request: om.Request, model, variables,
                summary: IngestSummary) -> None:
    try:
        payload, download_id, finished = downloader.fetch(request)
    except DownloadFailed as exc:
        summary.failed += 1
        summary.messages.append(f"{request.model_id}: {exc}")
        return
    summary.requests_done += 1
    try:
        df = om.parse_response(payload, request, model, finished, download_id, variables)
    except om.OpenMeteoFormatError as exc:
        downloader.complete("quarantined", 0, str(exc))
        summary.quarantined += 1
        summary.messages.append(f"{request.model_id}: in quarantena: {exc}")
        return
    result = store.write("forecasts", df[store._schema("forecasts").column_names]) if len(df) else None
    written = result.rows_written if result else 0
    downloader.complete("ok", written)
    summary.rows_written += written


def import_history(config: Config, store: Store, clock: Clock, downloader: Downloader,
                   start: date, end: date, location_ids: list[str] | None = None,
                   model_ids: list[str] | None = None) -> IngestSummary:
    """Importa lo storico Previous Runs a blocchi mensili, riprendendo da dove si era fermato."""
    end = min(end, (clock.now - timedelta(days=1)).date())
    locations = [config.location(i) for i in location_ids] if location_ids else list(config.active_locations)
    models = [config.model(i) for i in model_ids] if model_ids else list(config.models)
    variables = list(config.parameters)
    done = _done_hashes(store, clock)
    summary = IngestSummary()
    for loc in locations:
        for model in models:
            for a, b in _month_chunks(start, end):
                request = om.previous_runs_request(loc, model, variables, a, b)
                if request_hash(request) in done:
                    summary.requests_skipped_cached += 1
                    continue
                try:
                    _ingest_one(downloader, store, request, model, variables, summary)
                except QuotaExhausted as exc:
                    summary.stopped_for_quota = True
                    summary.messages.append(str(exc))
                    return summary
    return summary


def update_forecasts(config: Config, store: Store, clock: Clock, downloader: Downloader) -> IngestSummary:
    """Scarica l'ultima corsa di ogni modello per le località attive."""
    variables = list(config.parameters)
    summary = IngestSummary()
    for loc in config.active_locations:
        for model in config.models:
            request = om.forecast_request(loc, model, variables)
            try:
                _ingest_one(downloader, store, request, model, variables, summary)
            except QuotaExhausted as exc:
                summary.stopped_for_quota = True
                summary.messages.append(str(exc))
                return summary
    return summary
