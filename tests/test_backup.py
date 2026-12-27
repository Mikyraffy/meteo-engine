"""Backup su disco esterno e blocco tra download."""

from datetime import UTC, datetime

import pytest

from meteo.backup import ArchiveBusy, BackupError, backup, exclusive, last_backup

NOW = datetime(2026, 12, 30, 12, tzinfo=UTC)


@pytest.fixture
def data(tmp_path):
    for name in ("raw/a.json", "clean/forecasts/b.parquet", "state/open_meteo_calls.json"):
        path = tmp_path / "data" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    (tmp_path / "disco").mkdir()
    return tmp_path / "data"


def test_copia_solo_i_file_nuovi(data, tmp_path):
    target = tmp_path / "disco" / "meteo"
    assert last_backup(data) is None
    first = backup(data, target, NOW)
    assert first.copied == 2 and (target / "raw/a.json").read_text() == "raw/a.json"
    assert not (target / "state").exists()
    (data / "raw/c.json").write_text("nuovo")
    second = backup(data, target, NOW)
    assert (second.copied, second.already_there) == (1, 2)
    assert last_backup(data) == NOW


def test_copia_rovinata_segnalata_e_non_toccata(data, tmp_path):
    target = tmp_path / "disco" / "meteo"
    backup(data, target, NOW)
    (target / "raw/a.json").write_text("raw/X.json")  # stessa lunghezza
    later = NOW.replace(day=31)
    assert backup(data, target, NOW).different == []
    s = backup(data, target, later, check_all=True)
    assert s.different == ["raw/a.json"] and (target / "raw/a.json").read_text() == "raw/X.json"
    assert last_backup(data) == NOW  # un backup con differenze non conta come riuscito


def test_destinazioni_rifiutate(data, tmp_path):
    with pytest.raises(BackupError, match="disco esterno è collegato"):
        backup(data, tmp_path / "assente" / "meteo", NOW)
    for wrong in (data, data / "copia", data.parent):
        with pytest.raises(BackupError, match="fuori"):
            backup(data, wrong, NOW)


def test_un_solo_download_alla_volta(data):
    with exclusive(data):
        with pytest.raises(ArchiveBusy):
            with exclusive(data):
                pass
    with exclusive(data):
        pass
