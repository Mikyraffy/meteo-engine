"""Backup dell'archivio su disco esterno (A6 e Q7) e blocco tra download.

I file dell'archivio non cambiano mai, quindi il backup copia solo quelli
nuovi. Ogni copia si rilegge e si confronta con l'originale (SHA-256). Un file
già presente nel backup non viene mai sovrascritto né cancellato.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

FOLDERS = ("raw", "clean", "derived", "meta")


class BackupError(RuntimeError):
    """Backup non eseguibile: nulla è stato modificato nell'archivio."""


class ArchiveBusy(RuntimeError):
    """Un altro download è in corso."""


@dataclass
class BackupSummary:
    copied: int = 0
    bytes_copied: int = 0
    already_there: int = 0
    different: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _state_file(data_dir: Path) -> Path:
    return data_dir / "state" / "last_backup.json"


def last_backup(data_dir: Path) -> datetime | None:
    path = _state_file(data_dir)
    return datetime.fromisoformat(json.loads(path.read_text())["finished_at"]) if path.exists() else None


def backup(data_dir: Path, target: Path, now: datetime, check_all: bool = False) -> BackupSummary:
    """Copia i file nuovi in ``target``; con ``check_all`` rilegge anche quelli già copiati."""
    data_dir, target = data_dir.resolve(), target.resolve()
    if target == data_dir or data_dir in target.parents or target in data_dir.parents:
        raise BackupError("La cartella del backup deve stare fuori da quella dei dati")
    if not target.parent.is_dir():
        raise BackupError(f"Cartella non trovata: {target.parent}. Il disco esterno è collegato?")
    if not data_dir.is_dir():
        raise BackupError(f"Cartella dei dati non trovata: {data_dir}")
    summary = BackupSummary()
    for folder in FOLDERS:
        for source in sorted((data_dir / folder).rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(data_dir)
            copy = target / relative
            if copy.exists():
                same = copy.stat().st_size == source.stat().st_size
                if same and check_all:
                    same = _sha256(copy) == _sha256(source)
                if same:
                    summary.already_there += 1
                else:
                    summary.different.append(relative.as_posix())
                continue
            copy.parent.mkdir(parents=True, exist_ok=True)
            # Nome provvisorio: un'interruzione non lascia copie a metà.
            partial = copy.with_name(copy.name + ".parziale")
            shutil.copyfile(source, partial)
            if _sha256(partial) != _sha256(source):
                partial.unlink()
                raise BackupError(f"Copia non identica all'originale: {relative.as_posix()}")
            os.replace(partial, copy)
            summary.copied += 1
            summary.bytes_copied += source.stat().st_size
    if not summary.different:
        state = _state_file(data_dir)
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"finished_at": now.isoformat(), "target": str(target)}))
    return summary


@contextmanager
def exclusive(data_dir: Path):
    """Un solo download alla volta. Il blocco cade da solo se il programma si chiude."""
    path = data_dir / "state" / "download.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ArchiveBusy("Un altro download è in corso: riprovare quando è finito") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
