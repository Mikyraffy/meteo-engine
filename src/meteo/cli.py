"""Riga di comando: ``meteo <comando>``.

Comandi disponibili: ``check``, ``import-history``, ``import-observations``,
``import-rain``, ``import-metar``, ``qc``, ``verify``, ``backtest``, ``weights``,
``intervals``, ``update``,
``report``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .backtest import backtest
from .backtest import render_markdown as render_backtest
from .clock import Clock
from .composite import render_markdown as render_weights
from .composite import run as run_weights
from .config import ConfigError, load_config
from datetime import UTC, date, datetime

from .ingest import (CallBudget, Downloader, FileFetcher, import_history, import_metar, import_observations,
                     import_rain_networks, import_regional_rain, update_forecasts)
from .intervals import render_markdown as render_intervals
from .intervals import run as run_intervals
from .qc import run_qc
from .verify import ClosedPeriodError, site_ids, verify
from .verify import render_markdown as render_verification
from .report import render_markdown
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


def _downloader(config, store) -> Downloader:
    return Downloader(store=store, raw_dir=config.data_dir / "raw", budget=CallBudget.from_config(config))


def _print_summary(summary) -> None:
    print(f"Richieste eseguite: {summary.requests_done}, già scaricate: {summary.requests_skipped_cached}")
    print(f"Righe scritte: {summary.rows_written}, in quarantena: {summary.quarantined}, fallite: {summary.failed}")
    for msg in summary.messages:
        print(f"  - {msg}")
    if summary.stopped_for_quota:
        print("Interrotto per il limite di chiamate: rilanciare più tardi, riprende da dove si è fermato.")


def cmd_import_history(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    with RunRegistry(store, config).run("import", clock):
        summary = import_history(
            config, store, clock, _downloader(config, store),
            start=date.fromisoformat(args.start), end=date.fromisoformat(args.end),
            location_ids=args.location or None, model_ids=args.model or None,
        )
    _print_summary(summary)
    return 3 if summary.stopped_for_quota else 0


def cmd_import_observations(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    with RunRegistry(store, config).run("import", clock):
        s = import_observations(
            config, store, clock, FileFetcher(store=store, raw_dir=config.data_dir / "raw"),
            start_year=args.start_year, location_ids=args.location or None,
        )
    print(f"File scaricati: {s.files_downloaded}, già aggiornati: {s.files_skipped_cached}, "
          f"anni senza dati: {s.files_missing}")
    print(f"Righe scritte: {s.rows_written}, in quarantena: {s.quarantined}, falliti: {s.failed}")
    print(f"Scartati perché modellati (MOSMIX): {s.discarded_model or 'nessuno'}")
    if s.discarded_other_source:
        print(f"Scartati per origine sconosciuta: {s.discarded_other_source}")
    print(f"Ore future scartate: {s.future_hours}; direzioni di calma omesse: {s.calm_direction}")
    for msg in s.messages:
        print(f"  - {msg}")
    return 1 if s.failed else 0


def _run_obs_import(args, func, **kwargs) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    fetcher = FileFetcher(store=store, raw_dir=config.data_dir / "raw")
    fetcher.session.headers["User-Agent"] = f"meteo-engine/{__version__} (uso personale non commerciale)"
    with RunRegistry(store, config).run("import", clock):
        s = func(config, store, clock, fetcher, **kwargs)
    print(f"File scaricati: {s.files_downloaded}, già aggiornati: {s.files_skipped_cached}, "
          f"senza dati: {s.files_missing}")
    print(f"Righe scritte: {s.rows_written}, in quarantena: {s.quarantined}, falliti: {s.failed}")
    for msg in s.messages:
        print(f"  - {msg}")
    return 1 if s.failed else 0


def cmd_import_rain(args) -> int:
    print("Rete Umbria")
    umbria = _run_obs_import(args, import_regional_rain, start_year=args.start_year)
    print("Reti con dati orari o più fitti")
    return max(umbria, _run_obs_import(args, import_rain_networks, start_year=args.start_year))


def cmd_import_metar(args) -> int:
    start = date.fromisoformat(args.start) if args.start else None
    return _run_obs_import(args, import_metar, start=start, location_ids=args.location or None)


def cmd_qc(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    with RunRegistry(store, config).run("maintenance", clock):
        s = run_qc(config, store, clock)
    print(f"Regole: {config.qc['version']}. Osservazioni controllate: {s.rows_checked}, "
          f"etichette nuove o cambiate: {s.rows_written}")
    for key, n in sorted(s.counts.items()):
        print(f"  - {key}: {n}")
    if s.reasons:
        print("Motivi (sospetti e non validi):")
        for text, n in s.reasons.items():
            print(f"  - {text}: {n}")
    return 0


def cmd_verify(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
    try:
        with RunRegistry(store, config).run("maintenance", clock):
            results = [verify(config, store, clock, start, end, site_id=site)
                       for site in (args.site or site_ids(config))]
    except ClosedPeriodError as exc:
        print(f"Rifiutato: {exc}", file=sys.stderr)
        return 4
    out_dir = config.root / "reports"
    out_dir.mkdir(exist_ok=True)
    for res in results:
        path = out_dir / f"verifica-{res.site_id}-{start:%Y%m%d}-{end:%Y%m%d}.md"
        path.write_text(render_verification(res, datetime.now(UTC)), encoding="utf-8")
        print(f"Rapporto scritto: {path}")
    return 0


def cmd_backtest(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.at(datetime.now(UTC))
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
    try:
        with RunRegistry(store, config).run("backtest", clock):
            res = backtest(config, store, clock, start, end, args.site)
    except ClosedPeriodError as exc:
        print(f"Rifiutato: {exc}", file=sys.stderr)
        return 4
    out_dir = config.root / "reports"
    out_dir.mkdir(exist_ok=True)
    name = args.site[0] if len(args.site) == 1 else f"{len(args.site)}-localita"
    path = out_dir / f"bias-{name}-{start:%Y%m%d}-{end:%Y%m%d}.md"
    path.write_text(render_backtest(res, config, datetime.now(UTC)), encoding="utf-8")
    print(f"Rapporto scritto: {path}")
    return 0


def cmd_weights(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.at(datetime.now(UTC))
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
    try:
        with RunRegistry(store, config).run("backtest", clock):
            res = run_weights(config, store, clock, start, end, args.site)
    except ClosedPeriodError as exc:
        print(f"Rifiutato: {exc}", file=sys.stderr)
        return 4
    out_dir = config.root / "reports"
    out_dir.mkdir(exist_ok=True)
    name = args.site[0] if len(args.site) == 1 else f"{len(args.site)}-localita"
    path = out_dir / f"pesi-{name}-{start:%Y%m%d}-{end:%Y%m%d}.md"
    path.write_text(render_weights(res, config, datetime.now(UTC)), encoding="utf-8")
    print(f"Rapporto scritto: {path}")
    if len(res.weights):
        res.weights.to_parquet(path.with_suffix(".parquet"), index=False)
        print(f"Pesi salvati: {path.with_suffix('.parquet')}")
    return 0


def cmd_intervals(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.at(datetime.now(UTC))
    start = datetime.fromisoformat(args.start).replace(tzinfo=UTC)
    end = datetime.fromisoformat(args.end).replace(tzinfo=UTC)
    try:
        with RunRegistry(store, config).run("backtest", clock):
            res = run_intervals(config, store, clock, start, end, args.site)
    except ClosedPeriodError as exc:
        print(f"Rifiutato: {exc}", file=sys.stderr)
        return 4
    out_dir = config.root / "reports"
    out_dir.mkdir(exist_ok=True)
    name = args.site[0] if len(args.site) == 1 else f"{len(args.site)}-localita"
    path = out_dir / f"intervalli-{name}-{start:%Y%m%d}-{end:%Y%m%d}.md"
    path.write_text(render_intervals(res, config, datetime.now(UTC)), encoding="utf-8")
    print(f"Rapporto scritto: {path}")
    return 0


def cmd_update(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    with RunRegistry(store, config).run("live", clock):
        summary = update_forecasts(config, store, clock, _downloader(config, store))
    _print_summary(summary)
    return 3 if summary.stopped_for_quota else 0


def cmd_report(args) -> int:
    config = load_config(_project_root(args.root))
    store = Store(config.data_dir)
    clock = Clock.live()
    out_dir = config.root / "reports"
    out_dir.mkdir(exist_ok=True)
    for loc in ([config.location(args.location)] if args.location else config.active_locations):
        text = render_markdown(store, clock, loc.id, datetime.now(UTC))
        path = out_dir / f"completezza-{loc.id}.md"
        path.write_text(text, encoding="utf-8")
        print(f"Rapporto scritto: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="meteo", description="Motore meteo multi-modello")
    parser.add_argument("--root", help="Cartella del progetto (predefinita: quella corrente)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Controlla configurazione e archivio").set_defaults(func=cmd_check)

    imp = sub.add_parser("import-history", help="Importa lo storico delle previsioni (Previous Runs)")
    imp.add_argument("--start", default="2024-01-01")
    imp.add_argument("--end", default=date.today().isoformat())
    imp.add_argument("--location", action="append", help="Id località (ripetibile); predefinite: quelle attive")
    imp.add_argument("--model", action="append", help="Id modello (ripetibile); predefiniti: tutti")
    imp.set_defaults(func=cmd_import_history)

    obs = sub.add_parser("import-observations", help="Importa le osservazioni Meteostat")
    obs.add_argument("--start-year", type=int)
    obs.add_argument("--location", action="append")
    obs.set_defaults(func=cmd_import_observations)

    rain = sub.add_parser("import-rain", help="Importa la pioggia delle reti regionali")
    rain.add_argument("--start-year", type=int)
    rain.set_defaults(func=cmd_import_rain)

    met = sub.add_parser("import-metar", help="Importa i METAR da OGIMET (una richiesta al mese, con pause)")
    met.add_argument("--start", help="Data di inizio AAAA-MM-GG (predefinita: settings.toml)")
    met.add_argument("--location", action="append", help="Id località (ripetibile); predefinite: settings.toml")
    met.set_defaults(func=cmd_import_metar)

    sub.add_parser("qc", help="Controllo qualità delle osservazioni (regole in settings.toml)").set_defaults(func=cmd_qc)

    ver = sub.add_parser("verify", help="Metriche dei modelli contro le osservazioni (solo periodi aperti)")
    ver.add_argument("--start", default="2024-01-01")
    ver.add_argument("--end", default="2025-01-01", help="Esclusa")
    ver.add_argument("--site", action="append", help="Sito di verifica (ripetibile); predefiniti: tutti")
    ver.set_defaults(func=cmd_verify)

    back = sub.add_parser("backtest", help="Prova della correzione del bias (passo 5, solo 2025)")
    back.add_argument("--start", default="2025-01-01", help="Inizio delle metriche; prima solo avvio")
    back.add_argument("--end", default="2026-01-01", help="Esclusa")
    back.add_argument("--site", action="append", required=True, help="Sito con osservazioni orarie (ripetibile)")
    back.set_defaults(func=cmd_backtest)

    wei = sub.add_parser("weights", help="Prova dei pesi dinamici (passo 6, solo 2025)")
    wei.add_argument("--start", default="2025-01-01", help="Inizio delle metriche; prima solo avvio")
    wei.add_argument("--end", default="2026-01-01", help="Esclusa")
    wei.add_argument("--site", action="append", required=True, help="Sito di verifica (ripetibile)")
    wei.set_defaults(func=cmd_weights)

    itv = sub.add_parser("intervals", help="Prova di intervalli e affidabilità (passo 7, solo 2025)")
    itv.add_argument("--start", default="2025-01-01", help="Inizio delle metriche; prima solo avvio")
    itv.add_argument("--end", default="2026-01-01", help="Esclusa")
    itv.add_argument("--site", action="append", required=True, help="Sito di verifica (ripetibile)")
    itv.set_defaults(func=cmd_intervals)

    sub.add_parser("update", help="Scarica l'ultima corsa dei modelli").set_defaults(func=cmd_update)

    rep = sub.add_parser("report", help="Rapporto di completezza delle previsioni")
    rep.add_argument("--location")
    rep.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"Errore di configurazione: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
