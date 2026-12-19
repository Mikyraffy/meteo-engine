"""Registro delle esecuzioni (tabella ``runs``).

Ogni esecuzione registra tipo, istante "adesso", versione del motore, impronta
della configurazione e commit del codice: con questi dati e l'archivio grezzo
ogni risultato si può rigenerare (Fase 3, "Versioni e ricostruibilità").
"""

from __future__ import annotations

import subprocess
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from . import __version__
from .clock import Clock
from .config import Config
from .store import Store

RUN_KINDS = {"live", "backtest", "import", "maintenance"}


def git_commit(root: Path) -> str:
    """Commit corrente; aggiunge '+modifiche' se ci sono file non salvati."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "sconosciuto"
    return f"{head}+modifiche" if dirty else head


class RunRegistry:
    def __init__(self, store: Store, config: Config):
        self.store = store
        self.config = config

    def _record(self, run_id: str, kind: str, clock: Clock, commit: str, status: str, message: str) -> None:
        row = {
            "run_id": run_id,
            "kind": kind,
            "now": clock.now,
            "simulated": clock.simulated,
            "engine_version": __version__,
            "config_hash": self.config.hash,
            "git_commit": commit,
            "status": status,
            "message": message,
            "recorded_at": datetime.now(UTC),
        }
        frame = pd.DataFrame([row])
        for col in ("now", "recorded_at"):
            frame[col] = pd.to_datetime(frame[col], utc=True)
        self.store.write("runs", frame)

    @contextmanager
    def run(self, kind: str, clock: Clock):
        """Registra inizio ed esito di un'esecuzione; in caso di errore lo annota e lo rilancia."""
        if kind not in RUN_KINDS:
            raise ValueError(f"Tipo di esecuzione non ammesso: {kind}")
        if kind == "backtest" and not clock.simulated:
            raise ValueError("Un backtest deve usare un orologio simulato")
        run_id = uuid.uuid4().hex
        commit = git_commit(self.config.root)
        self._record(run_id, kind, clock, commit, "started", "")
        try:
            yield run_id
        except BaseException as exc:
            self._record(run_id, kind, clock, commit, "failed", f"{type(exc).__name__}: {exc}")
            raise
        self._record(run_id, kind, clock, commit, "ok", "")
