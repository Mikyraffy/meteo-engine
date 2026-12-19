"""Riga di comando: ``meteo <comando>``.

Al passo 1 sono disponibili solo i comandi di servizio. I comandi
``update``, ``verify``, ``import-history`` e ``backtest`` arrivano ai passi
successivi.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .clock import Clock
from .config import ConfigError, load_config
from .runs import RunRegistry
from .schema import TABLES
from .store import Store


def _project_root(arg: str | None) -> Path:
    return Path(arg).resolve() if arg else Path.cwd()


def cmd_check(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    with RunRegistry(store, config).run("maintenance", Clock.live()):
        print(f"Motore meteo {__version__}")
        print(f"Configurazione: {config.hash[:12]}")
        print(f"Dati in: {config.data_dir}")
        print(f"Località: {len(config.locations)} configurate, {len(config.active_locations)} attive")
        for loc in config.locations:
            stato = "attiva" if loc.active else "non attiva"
            verifica = "verificata" if loc.verified else "da verificare"
            print(f"  - {loc.name}: {stato}, stazione {verifica}")
        print(f"Modelli: {len(config.models)}")
        print("Righe archiviate:")
        for name in TABLES:
            print(f"  - {name}: {store.count(name)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="meteo", description="Motore meteo multi-modello")
    parser.add_argument("--root", help="Cartella del progetto (predefinita: quella corrente)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Controlla configurazione e archivio").set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"Errore di configurazione: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
