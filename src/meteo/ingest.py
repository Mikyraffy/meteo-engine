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
from .sources import meteostat as ms
from .sources import ogimet as og
from .sources import rain_networks as rn
from .sources import umbria as um
from .sources import open_meteo as om
from .store import Store

log = logging.getLogger(__name__)

RETRY_WAITS_SECONDS = (60, 120, 240, 480, 960)  # 1, 2, 4, 8, 16 minuti (Fase 3)


class QuotaExhausted(RuntimeError):
    """Limite di chiamate raggiunto: interrompere e riprendere più tardi."""


class DownloadFailed(RuntimeError):
    """La fonte non ha risposto correttamente dopo tutti i tentativi."""


class SourceUnreachable(DownloadFailed):
    """La fonte non risponde (rete o server): inutile insistere con altre richieste."""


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

    def _log(self, *rows: dict) -> None:
        frame = pd.DataFrame(rows)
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
        raise SourceUnreachable(f"Fonte non raggiungibile dopo {len(self.retry_waits) + 1} tentativi: {last_error}")

    def complete(self, status: str, rows: int, message: str = "") -> None:
        """Chiude il download in corso nel log, dopo la normalizzazione."""
        download_id, request, started, finished, http, sha, raw_path = self._pending
        self._log_row(download_id, request, started, finished, status, http, rows, sha, raw_path, message)
        self._pending = None

    def hold(self) -> tuple:
        """Mette da parte il download in corso: si registra poi con ``complete_many``."""
        pending, self._pending = self._pending, None
        return pending

    def complete_many(self, held: list[tuple], status: str, rows: list[int], message: str = "") -> None:
        """Registra insieme più download, con un solo file di log."""
        if held:
            self._log(*(self._row(download_id, request, started, finished, status, http, n, sha, raw_path, message)
                        for (download_id, request, started, finished, http, sha, raw_path), n
                        in zip(held, rows, strict=True)))

    def _save_raw(self, download_id: str, body: bytes, when: datetime) -> tuple[str, str]:
        folder = self.raw_dir / "open_meteo" / when.strftime("%Y-%m-%d")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{download_id}.json"
        path.write_bytes(body)
        return path.relative_to(self.raw_dir.parent).as_posix(), hashlib.sha256(body).hexdigest()

    def _log_failure(self, download_id, request, started, http, message) -> None:
        self._log_row(download_id, request, started, self.wall_clock(), "error", http, 0, "", "", message)

    def _log_row(self, *fields) -> None:
        self._log(self._row(*fields))

    @staticmethod
    def _row(download_id, request, started, finished, status, http, rows, sha, raw_path, message) -> dict:
        return {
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
        }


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
    done = _done_hashes(store, clock)
    summary = IngestSummary()
    for loc in locations:
        variables = config.variables_for(loc)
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


# -------------------------------------------------------------- observations
@dataclass
class ObservationSummary:
    files_downloaded: int = 0
    files_skipped_cached: int = 0
    files_missing: int = 0
    rows_written: int = 0
    quarantined: int = 0
    failed: int = 0
    future_hours: int = 0
    discarded_model: dict[str, int] = field(default_factory=dict)
    discarded_other_source: dict[str, int] = field(default_factory=dict)
    calm_direction: int = 0
    messages: list[str] = field(default_factory=list)


def _add_counts(target: dict[str, int], extra: dict[str, int]) -> None:
    for k, v in extra.items():
        target[k] = target.get(k, 0) + v


@dataclass
class FileFetcher:
    """Scarica file interi (non JSON), salva il grezzo e registra il download."""

    store: Store
    raw_dir: Path
    session: requests.Session = field(default_factory=requests.Session)
    sleep: Callable[[float], None] = time.sleep
    wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    retry_waits: tuple[float, ...] = RETRY_WAITS_SECONDS

    def fetch(self, request, suffix: str) -> tuple[bytes | None, str, datetime, int | None]:
        """Restituisce (contenuto, id, ora, stato HTTP). Contenuto None se la fonte risponde 404."""
        download_id = uuid.uuid4().hex
        started = self.wall_clock()
        last_error = ""
        for wait in (0, *self.retry_waits):
            if wait:
                self.sleep(wait)
            try:
                response = self.session.get(request.url, params=request.params, timeout=120)
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                continue
            finished = self.wall_clock()
            if response.status_code == 404:
                self._pending = (download_id, request, started, finished, 404, "", "")
                return None, download_id, finished, 404
            if response.status_code != 200:
                self._log_row(download_id, request, started, finished, "error", response.status_code,
                              0, "", "", f"HTTP {response.status_code}")
                raise DownloadFailed(f"HTTP {response.status_code}")
            body = response.content
            folder = self.raw_dir / request.source / finished.strftime("%Y-%m-%d")
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{download_id}{suffix}"
            path.write_bytes(body)
            raw_path = path.relative_to(self.raw_dir.parent).as_posix()
            self._pending = (download_id, request, started, finished, 200,
                             hashlib.sha256(body).hexdigest(), raw_path)
            return body, download_id, finished, 200
        self._log_row(download_id, request, started, self.wall_clock(), "error", None, 0, "", "", last_error)
        raise DownloadFailed(f"Fonte non raggiungibile dopo {len(self.retry_waits) + 1} tentativi: {last_error}")

    def complete(self, status: str, rows: int, message: str = "") -> None:
        download_id, request, started, finished, http, sha, raw_path = self._pending
        self._log_row(download_id, request, started, finished, status, http, rows, sha, raw_path, message)
        self._pending = None

    def _log_row(self, download_id, request, started, finished, status, http, rows, sha, raw_path, message):
        frame = pd.DataFrame([{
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
        }])
        for col in ("started_at", "finished_at"):
            frame[col] = pd.to_datetime(frame[col], utc=True)
        frame["http_status"] = frame["http_status"].astype("Int32")
        frame["rows"] = frame["rows"].astype("Int64")
        self.store.write("download_log", frame)


def _only_new_or_revised(store: Store, clock: Clock, df: pd.DataFrame, source: str = ms.SOURCE) -> pd.DataFrame:
    """Tiene le righe nuove e quelle con valore cambiato rispetto all'archivio.

    Una revisione (es. ISD che sostituisce il METAR della stessa ora) si poteva
    conoscere solo da quando è stata scaricata: la sua disponibilità è quindi
    l'ora di download, non quella stimata. Così un backtest non vede in
    anticipo correzioni arrivate dopo.
    """
    if df.empty:
        return df
    if df["station_id"].nunique() > 1:
        return pd.concat([_only_new_or_revised(store, clock, part, source)
                          for _, part in df.groupby("station_id")], ignore_index=True)
    station = df["station_id"].iloc[0]
    # Tutte le versioni più recenti, a prescindere dalla disponibilità: serve
    # solo a riconoscere i doppioni, non entra in nessun calcolo.
    horizon = Clock.at(max(clock.now, df["available_time"].max().to_pydatetime()))
    old = store.read("observations", horizon, where={"source": source, "station_id": station})
    if old.empty:
        return df
    key = ["valid_time", "variable"]
    merged = df.merge(old[key + ["value", "origin"]], on=key, how="left", suffixes=("", "_old"))
    unchanged = (merged["value"] == merged["value_old"]) & (merged["origin"] == merged["origin_old"])
    revised = merged["value_old"].notna() & ~unchanged
    merged.loc[revised, "available_time"] = merged.loc[revised, ["available_time", "retrieved_time"]].max(axis=1)
    return merged.loc[~unchanged, df.columns].reset_index(drop=True)


def import_observations(config: Config, store: Store, clock: Clock, fetcher: FileFetcher,
                        start_year: int | None = None,
                        location_ids: list[str] | None = None) -> ObservationSummary:
    """Importa le osservazioni Meteostat, un file per stazione e anno.

    Gli anni chiusi già scaricati non si riscaricano; l'anno in corso sì,
    perché Meteostat lo aggiorna ogni giorno (le nuove righe sono nuove
    versioni, mai sovrascritture).
    """
    ms_cfg = config.meteostat
    delay = float(ms_cfg["availability_delay_hours"])
    start_year = start_year or int(ms_cfg["start_year"])
    locations = [config.location(i) for i in location_ids] if location_ids else list(config.active_locations)
    logdf = store.read("download_log", clock)
    ok = logdf[logdf["status"] == "ok"]
    last_ok = ok.groupby("request_hash")["finished_at"].max().to_dict() if len(ok) else {}
    columns = store._schema("observations").column_names
    summary = ObservationSummary()
    for loc in locations:
        if loc.station_source != ms.SOURCE:
            continue
        if not loc.station_id:
            summary.messages.append(f"{loc.id}: station_id Meteostat mancante in locations.toml")
            continue
        for year in ms.years_to_fetch(start_year, clock.now):
            request = ms.Request(station=loc.station_id, year=year, location_id=loc.id)
            # Un anno si salta solo se è stato scaricato DOPO la sua chiusura.
            fetched = last_ok.get(request_hash(request))
            if fetched is not None and ms.is_complete_year(year, fetched.to_pydatetime(), delay):
                summary.files_skipped_cached += 1
                continue
            try:
                body, download_id, finished, http = fetcher.fetch(request, ".csv.gz")
            except DownloadFailed as exc:
                summary.failed += 1
                summary.messages.append(f"{loc.id} {year}: {exc}")
                continue
            if body is None:
                fetcher.complete("ok", 0, "nessun dato per questo anno (404)")
                summary.files_missing += 1
                continue
            summary.files_downloaded += 1
            try:
                df, stats = ms.parse(body, request, clock.now, finished, download_id, delay)
            except ms.MeteostatFormatError as exc:
                fetcher.complete("quarantined", 0, str(exc))
                summary.quarantined += 1
                summary.messages.append(f"{loc.id} {year}: in quarantena: {exc}")
                continue
            df = _only_new_or_revised(store, clock, df)
            written = store.write("observations", df[columns]).rows_written if len(df) else 0
            note = (f"scartati MOSMIX {sum(stats.discarded_model.values())}, "
                    f"ore future {stats.future_hours}")
            fetcher.complete("ok", written, note)
            summary.rows_written += written
            summary.future_hours += stats.future_hours
            summary.calm_direction += stats.calm_direction
            _add_counts(summary.discarded_model, stats.discarded_model)
            _add_counts(summary.discarded_other_source, stats.discarded_other_source)
    return summary


def _last_ok_downloads(store: Store, clock: Clock) -> dict:
    logdf = store.read("download_log", clock)
    ok = logdf[logdf["status"] == "ok"]
    return ok.groupby("request_hash")["finished_at"].max().to_dict() if len(ok) else {}


def import_regional_rain(config: Config, store: Store, clock: Clock, fetcher: FileFetcher,
                         start_year: int | None = None) -> ObservationSummary:
    """Pioggia giornaliera della rete Umbria per le stazioni configurate.

    Si scarica il file storico completo (contiene anche l'anno in corso) e si
    tengono solo le stazioni di ``locations.toml`` con station_source
    ``regione_umbria``, attive o no: le osservazioni non costano richieste ai
    modelli e servono anche ai confronti tra stazioni vicine.
    """
    cfg = config.regione_umbria
    start_year = start_year or int(cfg["start_year"])
    stations = {loc.station_id: loc.id for loc in config.locations
                if loc.station_source == um.SOURCE and loc.station_id}
    summary = ObservationSummary()
    if not stations:
        summary.messages.append("Nessuna stazione della rete Umbria configurata")
        return summary
    try:
        meta, _, _, _ = fetcher.fetch(um.PackageRequest(), ".json")
        fetcher.complete("ok", 0, "metadati CKAN")
        url = um.resource_url(json.loads(meta or b"{}"))
        body, download_id, finished, _ = fetcher.fetch(um.FileRequest(url), ".zip")
    except (DownloadFailed, um.UmbriaFormatError, ValueError) as exc:
        summary.failed += 1
        summary.messages.append(f"rete Umbria: {exc}")
        return summary
    if body is None:
        fetcher.complete("error", 0, "file storico non trovato (404)")
        summary.failed += 1
        return summary
    summary.files_downloaded += 1
    try:
        df, stats = um.parse(body, stations, start_year, clock.now, finished, download_id,
                             int(cfg["day_end_utc_hour"]), int(cfg["publication_day"]))
    except um.UmbriaFormatError as exc:
        fetcher.complete("quarantined", 0, str(exc))
        summary.quarantined += 1
        summary.messages.append(f"rete Umbria: in quarantena: {exc}")
        return summary
    df = _only_new_or_revised(store, clock, df, um.SOURCE)
    columns = store._schema("observations").column_names
    written = store.write("observations", df[columns]).rows_written if len(df) else 0
    note = (f"doppioni identici {stats.exact_duplicates}, giorni in conflitto {stats.conflicting_days}, "
            f"unità errate {stats.wrong_unit}, giorni letti per stazione {stats.per_station}")
    fetcher.complete("ok", written, note)
    summary.rows_written += written
    summary.messages.append(note)
    return summary


def import_rain_networks(config: Config, store: Store, clock: Clock, fetcher: FileFetcher,
                         start_year: int | None = None) -> ObservationSummary:
    """Pioggia a 6 e 24 ore dalle reti con dati orari o più fitti (Milano, Bolzano, Bari, Roma, Bologna)."""
    cfg = config.rain_networks
    start_year = start_year or int(cfg["start_year"])
    settle = timedelta(days=int(cfg["settle_days"]))
    last_ok = _last_ok_downloads(store, clock)
    columns = store._schema("observations").column_names
    summary = ObservationSummary()
    for loc in config.locations:
        if loc.station_source not in rn.SOURCES or not loc.station_id:
            continue
        seen: set = set()  # accumuli già letti in questa esecuzione: vale il primo (archivio)
        requests_ = rn.requests_for(loc.station_source, loc.station_id, loc.id, start_year, clock.now)

        def settled(request: rn.Request) -> bool:
            fetched = last_ok.get(request_hash(request))
            closed_at = datetime.combine(request.end, datetime.min.time(), UTC) + settle
            return fetched is not None and fetched.to_pydatetime() >= closed_at

        todo = [i for i, request in enumerate(requests_) if not settled(request)]
        if loc.station_source in rn.FIXED_FILES:
            # Serve anche il file precedente, per gli accumuli a cavallo dei due.
            todo = sorted(set(todo) | {i - 1 for i in todo if i > 0})
        summary.files_skipped_cached += len(requests_) - len(todo)
        tails: dict[int, pd.DataFrame | None] = {}
        for i in todo:
            request = requests_[i]
            label = f"{loc.id} {request.start:%Y-%m} {request.dataset}".strip()
            try:
                body, download_id, finished, _ = fetcher.fetch(request, rn.SUFFIX[request.source])
            except DownloadFailed as exc:
                summary.failed += 1
                summary.messages.append(f"{label}: {exc}")
                continue
            if body is None:
                # Non si segna "ok": un anno del Lazio può uscire più tardi e va richiesto di nuovo.
                fetcher.complete("error", 0, "risorsa non trovata (404)")
                if request.source == rn.LAZIO:
                    summary.files_missing += 1
                else:
                    summary.failed += 1
                summary.messages.append(f"{label}: risorsa non trovata (404)")
                continue
            summary.files_downloaded += 1
            try:
                df, stats = rn.parse(body, request, clock.now, finished, download_id,
                                     int(config.regione_umbria["day_end_utc_hour"]),
                                     float(cfg["availability_days"][request.source]),
                                     previous=tails.get(i - 1))
            except rn.RainFormatError as exc:
                fetcher.complete("quarantined", 0, str(exc))
                summary.quarantined += 1
                summary.messages.append(f"{label}: in quarantena: {exc}")
                continue
            if request.source in rn.FIXED_FILES:
                tails[i] = stats.tail
            keys = list(zip(df["variable"], df["valid_time"]))
            df = df[[k not in seen for k in keys]]
            seen.update(keys)
            df = _only_new_or_revised(store, clock, df, request.source)
            written = store.write("observations", df[columns]).rows_written if len(df) else 0
            note = (f"misure {stats.rows}, scartate {stats.discarded}, in conflitto {stats.conflicting}, "
                    f"accumuli completi 6 h {stats.windows[6]}, 24 h {stats.windows[24]}")
            fetcher.complete("ok", written, note)
            summary.rows_written += written
            summary.messages.append(f"{label}: {note}")
    return summary


def import_metar(config: Config, store: Store, clock: Clock, fetcher: FileFetcher,
                 start: date | None = None, location_ids: list[str] | None = None) -> ObservationSummary:
    """METAR da OGIMET, un mese per richiesta, con pause lunghe tra le richieste."""
    cfg = config.ogimet
    start = start or date.fromisoformat(cfg["start_date"])
    pause = float(cfg["pause_seconds"])
    delay = float(cfg["availability_delay_hours"])
    last_ok = _last_ok_downloads(store, clock)
    columns = store._schema("observations").column_names
    summary = ObservationSummary()
    first_request = True
    for loc_id in location_ids or cfg["locations"]:
        loc = config.location(loc_id)
        if not loc.station_icao:
            summary.messages.append(f"{loc.id}: codice ICAO mancante")
            continue
        for request in og.month_requests(loc.station_icao, loc.station_id or loc.station_icao, loc.id,
                                         start, clock.now):
            fetched = last_ok.get(request_hash(request))
            month_closed_at = datetime.combine(request.end + timedelta(days=1), datetime.min.time(), UTC)
            if fetched is not None and fetched.to_pydatetime() >= month_closed_at:
                summary.files_skipped_cached += 1
                continue
            if not first_request:
                fetcher.sleep(pause)  # rispetto per un server a banda limitata
            first_request = False
            try:
                body, download_id, finished, _ = fetcher.fetch(request, ".txt")
            except DownloadFailed as exc:
                summary.failed += 1
                summary.messages.append(f"{loc.id} {request.start:%Y-%m}: {exc}")
                continue
            if body is None:
                fetcher.complete("ok", 0, "nessun dato (404)")
                summary.files_missing += 1
                continue
            summary.files_downloaded += 1
            try:
                df, stats = og.parse(body, request, clock.now, finished, download_id, delay)
            except og.OgimetFormatError as exc:
                fetcher.complete("quarantined", 0, str(exc))
                summary.quarantined += 1
                summary.messages.append(f"{loc.id} {request.start:%Y-%m}: in quarantena: {exc}")
                continue
            df = _only_new_or_revised(store, clock, df, og.SOURCE)
            written = store.write("observations", df[columns]).rows_written if len(df) else 0
            note = (f"METAR {stats.metar}, SPECI saltati {stats.speci_skipped}, NIL {stats.nil_skipped}, "
                    f"non decodificati {stats.undecoded}")
            fetcher.complete("ok", written, note)
            summary.rows_written += written
            summary.calm_direction += stats.calm
    return summary
