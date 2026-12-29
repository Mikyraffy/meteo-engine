"""Archivio quotidiano delle previsioni (Q1-Q9, approvato il 2026-12-27).

A ogni avvio confronta le corse attese con quelle già salvate e scarica solo
le mancanti: un PC spento per qualche giorno recupera da solo. Ogni corsa ha la
sua ora di emissione esatta; l'ora di pubblicazione è marcata come letta dalla
fonte oppure stimata.

Qui non si calcolano errori: le osservazioni non vengono mai lette.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import requests

from .clock import Clock
from .config import Config, Location, Model
from .ingest import (Downloader, DownloadFailed, IngestSummary, QuotaExhausted, SourceUnreachable,
                     request_hash)
from .sources import open_meteo as om
from .store import Store

log = logging.getLogger(__name__)

# Risposta di Open-Meteo quando il dominio del modello non arriva fino al punto.
NOT_COVERED = "No data is available for this location"


@dataclass(frozen=True)
class Stream:
    """Una serie da archiviare: un modello, oppure l'ensemble."""

    id: str
    run_hours: tuple[int, ...]
    delay_hours: float
    metadata: tuple[str, ...]
    model: Model | None  # None per l'ensemble
    fallback: bool = False


@dataclass(frozen=True)
class RunState:
    """Una corsa attesa e il punto a cui è il suo archivio."""

    stream: Stream
    issue_time: datetime
    points: int
    saved: int
    refused: bool  # la fonte l'ha rifiutata almeno una volta
    uncovered: int = 0  # richieste per punti fuori dal dominio del modello

    @property
    def complete(self) -> bool:
        # Se nessun punto ha dati manca la corsa, non la copertura: si richiede ancora.
        return self.saved > 0 and self.saved + self.uncovered == self.points


def streams(config: Config) -> list[Stream]:
    cfg = config.archive
    hours = tuple(cfg["run_hours"])
    out = [Stream(m.id, hours, m.publication_delay_hours, tuple(cfg["metadata"][m.id]), m,
                  m.id in cfg["fallback_models"]) for m in config.models]
    ens = cfg["ensemble"]
    out.append(Stream(ens["id"], tuple(ens["run_hours"]), ens["publication_delay_hours"],
                      tuple(ens["metadata"]), None))
    return out


def _ensemble_model(config: Config, open_meteo_id: str) -> Model:
    ens = config.archive["ensemble"]
    return Model(id=ens["id"], name="ECMWF ENS", centre="ECMWF", family="ecmwf",
                 open_meteo_id=open_meteo_id, id_verified=False,
                 run_interval_hours=ens["run_interval_hours"],
                 publication_delay_hours=ens["publication_delay_hours"])


def run_requests(config: Config, stream: Stream, run: datetime,
                 locations: list[Location] | None = None) -> list[om.Request]:
    """Tutte le richieste che compongono una corsa."""
    cfg = config.archive
    days = cfg["forecast_days"]
    out = []
    for loc in locations or config.active_locations:
        variables = config.variables_for(loc)
        if stream.model is not None:
            if stream.fallback:
                # ``run`` non fa parte della richiesta: distingue le corse solo nel registro.
                out.append(om.forecast_request(loc, stream.model, variables, days))
            else:
                out.append(om.single_run_request(loc, stream.model, variables, run, days))
            continue
        ens = cfg["ensemble"]
        spread = [f"{v}_spread" for v in variables if v not in ens["spread_excluded"]]
        out.append(om.ensemble_request(loc, _ensemble_model(config, ens["mean_model"]),
                                       variables + spread, run, days=days))
        members = [v for v in variables if v in ens["member_variables"]]
        if members:
            out.append(om.ensemble_request(loc, _ensemble_model(config, ens["members_model"]),
                                           members, run, ens["members"], days))
    return out


# ----------------------------------------------------- ora vera di pubblicazione
def read_metadata(config: Config, store: Store, clock: Clock, session: requests.Session) -> dict[str, tuple]:
    """Ultima corsa pubblicata di ogni serie: {id: (emissione, pubblicazione)}.

    Le letture riuscite si salvano in ``run_availability``. Queste richieste non
    contano nel limite di Open-Meteo. Se una lettura fallisce, si usano le stime.
    """
    latest: dict[str, tuple] = {}
    for stream in streams(config):
        found = []
        for domain in stream.metadata:
            try:
                response = session.get(om.METADATA_URL.format(domain=domain), params={}, timeout=30)
                meta = response.json() if response.status_code == 200 else {}
                found.append(tuple(datetime.fromtimestamp(int(meta[k]), UTC) for k in (
                    "last_run_initialisation_time", "last_run_availability_time")))
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                log.warning("Metadati di %s non letti: %s", domain, exc)
        issues = {issue for issue, _ in found}
        # Con più file la corsa vale solo se la dichiarano tutti.
        if len(found) != len(stream.metadata) or len(issues) != 1:
            continue
        issue, published = issues.pop(), max(p for _, p in found)
        if issue <= published <= clock.now:
            latest[stream.id] = (issue, published)
    known = published_times(store, clock)
    new = [{"model_id": k, "issue_time": i, "published_time": p, "observed_at": clock.now}
           for k, (i, p) in latest.items() if (k, i) not in known]
    if new:
        frame = pd.DataFrame(new)
        for col in ("issue_time", "published_time", "observed_at"):
            frame[col] = pd.to_datetime(frame[col], utc=True)
        store.write("run_availability", frame)
    return latest


def published_times(store: Store, clock: Clock) -> dict[tuple[str, datetime], datetime]:
    df = store.read("run_availability", clock)
    return {(r.model_id, r.issue_time.to_pydatetime()): r.published_time.to_pydatetime()
            for r in df.itertuples()}


# ------------------------------------------------------------- corse mancanti
def _start(config: Config) -> datetime:
    return datetime.fromisoformat(str(config.archive["start"])).replace(tzinfo=UTC)


def _fallback_hash(request: om.Request, run: datetime) -> str:
    params = request.params | {"run": run.strftime("%Y-%m-%dT%H:%M")}
    return request_hash(replace(request, params=params))


def _hash(stream: Stream, request: om.Request, run: datetime) -> str:
    return _fallback_hash(request, run) if stream.fallback else request_hash(request)


def _saved_and_uncovered(store: Store, clock: Clock) -> tuple[set[str], set[str]]:
    """Richieste riuscite e richieste rifiutate perché il modello non copre il punto."""
    logdf = store.read("download_log", clock)
    done = set(logdf.loc[logdf["status"] == "ok", "request_hash"])
    outside = (logdf["status"] == "error") & logdf["message"].fillna("").str.contains(NOT_COVERED, regex=False)
    return done, set(logdf.loc[outside, "request_hash"]) - done


def run_states(config: Config, store: Store, clock: Clock,
               latest: dict[str, tuple] | None = None) -> list[RunState]:
    """Corse che dovrebbero essere già pubblicate, dalla più recente."""
    logdf = store.read("download_log", clock)
    done, uncovered = _saved_and_uncovered(store, clock)
    refused = set(logdf.loc[(logdf["status"] == "quarantined") | (
        (logdf["status"] == "error") & logdf["http_status"].between(400, 428)), "request_hash"])
    settle = timedelta(minutes=config.archive["settle_minutes"])
    out = []
    for stream in streams(config):
        for day in pd.date_range(_start(config).date(), clock.now.date(), freq="D", tz="UTC"):
            for hour in stream.run_hours:
                run = (day + pd.Timedelta(hours=hour)).to_pydatetime().astimezone(UTC)
                if latest and stream.id in latest:
                    issue, published = latest[stream.id]
                    ready = run < issue or (run == issue and clock.now >= published + settle)
                else:
                    ready = clock.now >= run + timedelta(hours=stream.delay_hours) + settle
                if not ready:
                    continue
                hashes = [_hash(stream, r, run) for r in run_requests(config, stream, run)]
                out.append(RunState(stream, run, len(hashes), sum(h in done for h in hashes),
                                    any(h in refused - uncovered for h in hashes),
                                    sum(h in uncovered for h in hashes)))
    return sorted(out, key=lambda s: (s.issue_time, s.stream.id), reverse=True)


def _availability(stream: Stream, run: datetime, known: dict, finished: datetime) -> tuple[datetime, bool]:
    if (stream.id, run) in known:
        return known[(stream.id, run)], True
    # Stima, mai successiva al momento in cui il dato era già nelle nostre mani.
    return min(run + timedelta(hours=stream.delay_hours), finished), False


def _save_run(store: Store, downloader: Downloader, stream: Stream, run: datetime,
              requests_: list[om.Request], done: set[str], known: dict, summary: IngestSummary) -> None:
    """Scarica una corsa e la scrive in un solo blocco, anche se si interrompe a metà.

    Un punto senza dati non ferma gli altri se la corsa esiste, cioè se almeno un
    punto li ha, oppure se la fonte dice che il modello non copre quel punto.
    """
    exists = any(_hash(stream, r, run) in done for r in requests_)
    frames: list[pd.DataFrame] = []
    held: list[tuple] = []
    try:
        for request in requests_:
            if _hash(stream, request, run) in done:
                summary.requests_skipped_cached += 1
                continue
            try:
                payload, download_id, finished = downloader.fetch(request)
            except SourceUnreachable:
                raise
            except DownloadFailed as exc:
                if NOT_COVERED in str(exc):
                    log.info("%s %s: %s non coperta dal modello", stream.id, run, request.location_id)
                    continue
                # Corsa non presente alla fonte: inutile chiedere gli altri punti.
                summary.failed += 1
                summary.messages.append(f"{stream.id} {run:%Y-%m-%d %H} UTC: {exc}")
                if exists:
                    continue
                return
            summary.requests_done += 1
            available, exact = _availability(stream, run, known, finished)
            try:
                df = om.parse_run(payload, request, run, not stream.fallback, available, exact,
                                  finished, download_id)
                if df.empty:
                    raise om.OpenMeteoFormatError("nessun valore per questa corsa")
            except om.OpenMeteoFormatError as exc:
                downloader.complete("quarantined", 0, str(exc))
                summary.quarantined += 1
                summary.messages.append(f"{stream.id} {run:%Y-%m-%d %H} UTC: in quarantena: {exc}")
                if exists:
                    continue
                return
            exists = True
            pending = downloader.hold()
            if stream.fallback:
                params = request.params | {"run": run.strftime("%Y-%m-%dT%H:%M")}
                pending = (pending[0], replace(request, params=params), *pending[2:])
            held.append(pending)
            frames.append(df)
    finally:
        if frames:
            result = store.write("forecast_runs", pd.concat(frames, ignore_index=True)[
                store._schema("forecast_runs").column_names])
            downloader.complete_many(held, "ok", [len(f) for f in frames])
            summary.rows_written += result.rows_written


def update_archive(config: Config, store: Store, clock: Clock, downloader: Downloader) -> IngestSummary:
    """Scarica le corse mancanti, dalla più recente alla più vecchia."""
    summary = IngestSummary()
    latest = read_metadata(config, store, clock, downloader.session)
    known = published_times(store, clock)
    done, uncovered = _saved_and_uncovered(store, clock)
    oldest_retry = clock.now - timedelta(days=config.archive["give_up_days"])
    for state in run_states(config, store, clock, latest):
        if state.complete or (state.refused and state.issue_time < oldest_retry):
            continue
        if state.stream.fallback and latest.get(state.stream.id, (None,))[0] != state.issue_time:
            continue  # la riserva dà solo l'ultima corsa: quelle vecchie non si recuperano
        try:
            _save_run(store, downloader, state.stream, state.issue_time,
                      run_requests(config, state.stream, state.issue_time),
                      done | uncovered if state.saved else done, known, summary)
        except QuotaExhausted as exc:
            summary.stopped_for_quota = True
            summary.messages.append(str(exc))
            break
        except SourceUnreachable as exc:
            summary.failed += 1
            summary.messages.append(str(exc))
            break
    return summary


# ------------------------------------------------------------------- rapporto
def render_archive(config: Config, store: Store, clock: Clock, last_backup: datetime | None) -> str:
    states = run_states(config, store, clock)
    known = published_times(store, clock)
    lines = ["# Archivio quotidiano delle previsioni", "",
             f"Aggiornato al {clock.now:%Y-%m-%d %H:%M} UTC. Corse dal {config.archive['start']}.", ""]
    if last_backup is None:
        lines.append("**Backup: mai eseguito.**")
    else:
        days = (clock.now - last_backup).days
        late = days >= config.archive["backup_reminder_days"]
        text = f"Backup: ultimo il {last_backup:%Y-%m-%d}, {days} giorni fa."
        lines.append(f"**{text} Da rifare.**" if late else text)
    lines += ["", "| Serie | Corse attese | Complete | Incomplete | Assenti | Ora di pubblicazione letta |",
              "| --- | --- | --- | --- | --- | --- |"]
    holes = []
    for stream in streams(config):
        mine = [s for s in states if s.stream.id == stream.id]
        complete = [s for s in mine if s.complete]
        partial = [s for s in mine if s.saved and not s.complete]
        absent = [s for s in mine if s.saved == 0]
        measured = sum((stream.id, s.issue_time) in known for s in complete)
        holes += partial + absent
        lines.append(f"| `{stream.id}` | {len(mine)} | {len(complete)} | {len(partial)} | {len(absent)} "
                     f"| {measured} su {len(complete)} |")
    outside = {s.stream.id: s.uncovered for s in reversed(states) if s.complete and s.uncovered}
    if outside:
        lines += ["", "Richieste per punti fuori dal dominio del modello, nell'ultima corsa completa: "
                  + ", ".join(f"`{k}` {n}" for k, n in sorted(outside.items())) + "."]
    if holes:
        lines += ["", "## Corse mancanti o incomplete", ""]
        lines += [f"- `{s.stream.id}` {s.issue_time:%Y-%m-%d %H} UTC: {s.saved} richieste su {s.points}"
                  + (", rifiutata dalla fonte" if s.refused else "") for s in holes[:50]]
        if len(holes) > 50:
            lines.append(f"- e altre {len(holes) - 50}")
    return "\n".join(lines) + "\n"


# --------------------------------------- controllo delle ore di emissione stimate
def import_sample(config: Config, store: Store, clock: Clock, downloader: Downloader,
                  location_id: str, start: datetime, end: datetime) -> IngestSummary:
    """Singole corse di un periodo passato, per una sola località (Q8)."""
    summary = IngestSummary()
    logdf = store.read("download_log", clock)
    done = set(logdf.loc[logdf["status"] == "ok", "request_hash"])
    known = published_times(store, clock)
    location = [config.location(location_id)]
    for stream in streams(config):
        if stream.model is None or stream.fallback:
            continue
        for day in pd.date_range(start, end, freq="D", inclusive="left"):
            for hour in stream.run_hours:
                run = (day + pd.Timedelta(hours=hour)).to_pydatetime().astimezone(UTC)
                try:
                    _save_run(store, downloader, stream, run,
                              run_requests(config, stream, run, location), done, known, summary)
                except (QuotaExhausted, SourceUnreachable) as exc:
                    summary.stopped_for_quota = isinstance(exc, QuotaExhausted)
                    summary.failed += not summary.stopped_for_quota
                    summary.messages.append(str(exc))
                    return summary
    return summary


def issue_time_check(config: Config, store: Store, clock: Clock, location_id: str,
                     start: datetime, end: datetime, tolerance: float = 0.051) -> pd.DataFrame:
    """Lo storico usa davvero la corsa che abbiamo stimato?

    Confronta ogni valore dello storico con lo stesso valore nella corsa stimata
    e in quelle di 12 ore prima e dopo. Contano solo i casi in cui le tre corse
    danno valori distinguibili. Previsioni contro previsioni: nessuna osservazione.
    """
    where = {"location_id": location_id, "variable": "temperature_2m"}
    runs = store.read("forecast_runs", clock, where=where | {"source": om.SOURCE_SINGLE_RUNS})
    history = store.read("forecasts", clock, where=where | {"source": om.SOURCE_PREVIOUS_RUNS})
    history = history[(history["issue_time"] >= start) & (history["issue_time"] < end)
                      & (history["lead_hours"] >= 24)]
    values = runs.set_index(["model_id", "issue_time", "valid_time"])["value"]
    base = history[["model_id", "issue_time", "valid_time", "value"]].copy()
    for name, shift in (("stimata", 0), ("precedente", -12), ("successiva", 12)):
        keys = pd.MultiIndex.from_arrays([
            base["model_id"], base["issue_time"] + pd.Timedelta(hours=shift), base["valid_time"]])
        base[name] = values.reindex(keys).to_numpy() if len(values) else np.nan
    base = base.dropna()
    candidates = ["stimata", "precedente", "successiva"]
    # Se due corse coincidono non si può dire quale sia stata usata.
    clear = pd.Series(True, index=base.index)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        clear &= (base[candidates[a]] - base[candidates[b]]).abs() > 2 * tolerance
    base = base[clear]
    for name in candidates:
        base[name] = (base[name] - base["value"]).abs() <= tolerance
    base["nessuna"] = ~base[candidates].any(axis=1)
    out = base.groupby("model_id")[[*candidates, "nessuna"]].mean() * 100
    out.insert(0, "casi", base.groupby("model_id").size())
    return out.reindex([m.id for m in config.models]).rename_axis("model_id").reset_index()


def render_issue_check(table: pd.DataFrame, location_id: str, start: datetime, end: datetime) -> str:
    lines = ["# Controllo delle ore di emissione stimate", "",
             f"Località `{location_id}`, corse dal {start:%Y-%m-%d} al {end:%Y-%m-%d} (escluso), temperatura.",
             "Quota dei valori dello storico uguali alla corsa stimata, a quella di 12 ore prima o di 12 ore "
             "dopo. Solo corse delle 00 e 12 UTC. Nessuna osservazione usata.", "",
             "| Modello | Casi | Corsa stimata | 12 ore prima | 12 ore dopo | Nessuna delle tre |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in table.itertuples():
        if pd.isna(r.casi):
            lines.append(f"| `{r.model_id}` | 0 | non verificabile | | | |")
        else:
            lines.append(f"| `{r.model_id}` | {int(r.casi)} | {r.stimata:.1f}% | {r.precedente:.1f}% "
                         f"| {r.successiva:.1f}% | {r.nessuna:.1f}% |")
    return "\n".join(lines) + "\n"
