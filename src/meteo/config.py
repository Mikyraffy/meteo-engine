"""Lettura e validazione della configurazione (cartella ``config/``).

La configurazione è l'unica fonte di località, modelli e parametri. La sua
impronta (hash) viene registrata a ogni esecuzione, così ogni previsione si può
ricondurre esattamente alla configurazione che l'ha prodotta.
"""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_FILES = ("settings.toml", "locations.toml", "models.toml")


class ConfigError(ValueError):
    """Configurazione mancante o incoerente."""


@dataclass(frozen=True)
class Location:
    id: str
    name: str
    station_source: str
    active: bool
    verified: bool
    latitude: float | None = None
    longitude: float | None = None
    elevation_m: float | None = None
    station_name: str | None = None
    station_icao: str | None = None
    # Identificativo della stazione presso la fonte delle osservazioni.
    station_id: str | None = None
    notes: str | None = None
    # Variabili da scaricare per questo punto; assenti = tutti i parametri attivi.
    variables: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    centre: str
    family: str
    open_meteo_id: str
    id_verified: bool
    run_interval_hours: int
    publication_delay_hours: float


@dataclass(frozen=True)
class Config:
    root: Path
    data_dir: Path
    parameters: tuple[str, ...]
    locations: tuple[Location, ...]
    models: tuple[Model, ...]
    open_meteo: dict = field(default_factory=dict)
    meteostat: dict = field(default_factory=dict)
    regione_umbria: dict = field(default_factory=dict)
    rain_networks: dict = field(default_factory=dict)
    ogimet: dict = field(default_factory=dict)
    qc: dict = field(default_factory=dict)
    verification: dict = field(default_factory=dict)
    backtest: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)
    intervals: dict = field(default_factory=dict)
    archive: dict = field(default_factory=dict)
    hash: str = ""

    def model(self, model_id: str) -> Model:
        for m in self.models:
            if m.id == model_id:
                return m
        raise ConfigError(f"Modello sconosciuto: {model_id}")

    def location(self, location_id: str) -> Location:
        for loc in self.locations:
            if loc.id == location_id:
                return loc
        raise ConfigError(f"Località sconosciuta: {location_id}")

    def variables_for(self, location: Location) -> list[str]:
        """Parametri da scaricare per la località, nell'ordine di ``parameters``."""
        if location.variables is None:
            return list(self.parameters)
        return [v for v in self.parameters if v in location.variables]

    @property
    def active_locations(self) -> tuple[Location, ...]:
        return tuple(loc for loc in self.locations if loc.active)


def config_hash(config_dir: Path) -> str:
    """Impronta SHA-256 dei file di configurazione, in ordine fisso."""
    digest = hashlib.sha256()
    for name in CONFIG_FILES:
        digest.update(name.encode())
        digest.update((config_dir / name).read_bytes())
    return digest.hexdigest()


def _read(config_dir: Path, name: str) -> dict:
    path = config_dir / name
    if not path.exists():
        raise ConfigError(f"File di configurazione mancante: {path}")
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _check_unique(items, what: str) -> None:
    seen = set()
    for item in items:
        if item.id in seen:
            raise ConfigError(f"{what} duplicato: {item.id}")
        seen.add(item.id)


def _build_location(raw: dict) -> Location:
    try:
        raw = dict(raw)
        if "variables" in raw:
            raw["variables"] = tuple(raw["variables"])
        loc = Location(**raw)
    except TypeError as exc:
        raise ConfigError(f"Località non valida {raw.get('id')!r}: {exc}") from exc
    if loc.active and None in (loc.latitude, loc.longitude, loc.elevation_m):
        # Una località attiva deve avere coordinate e quota della stazione (S1).
        raise ConfigError(
            f"La località attiva {loc.id!r} deve avere latitudine, longitudine e quota"
        )
    if loc.latitude is not None and not -90 <= loc.latitude <= 90:
        raise ConfigError(f"Latitudine fuori intervallo per {loc.id!r}")
    if loc.longitude is not None and not -180 <= loc.longitude <= 180:
        raise ConfigError(f"Longitudine fuori intervallo per {loc.id!r}")
    return loc


def load_config(root: Path | str) -> Config:
    """Carica la configurazione dalla cartella ``<root>/config``."""
    root = Path(root).resolve()
    config_dir = root / "config"
    settings = _read(config_dir, "settings.toml")
    locations = tuple(_build_location(r) for r in _read(config_dir, "locations.toml").get("location", []))
    try:
        models = tuple(Model(**r) for r in _read(config_dir, "models.toml").get("model", []))
    except TypeError as exc:
        raise ConfigError(f"Modello non valido: {exc}") from exc

    _check_unique(locations, "Località")
    _check_unique(models, "Modello")
    if not locations:
        raise ConfigError("Nessuna località configurata")
    if not models:
        raise ConfigError("Nessun modello configurato")

    parameters = tuple(settings["parameters"]["enabled"])
    for loc in locations:
        unknown = set(loc.variables or ()) - set(parameters)
        if unknown or loc.variables == ():
            raise ConfigError(f"Variabili non valide per {loc.id!r}: {sorted(unknown) or 'elenco vuoto'}")
    verification = dict(settings.get("verification", {}))
    location_ids = {loc.id for loc in locations}
    for site in verification.get("site", []):
        points = {site[k] for k in ("hourly", "rain") if k in site}
        if not points or points - location_ids:
            raise ConfigError(f"Sito di verifica non valido: {site}")

    archive = dict(settings.get("archive", {}))
    if archive:
        model_ids = {m.id for m in models}
        wrong = (set(archive["metadata"]) ^ model_ids) | (set(archive["fallback_models"]) - model_ids)
        if wrong:
            raise ConfigError(f"Archivio: modelli sconosciuti o senza metadati: {sorted(wrong)}")

    return Config(
        root=root,
        data_dir=root / settings["storage"]["data_dir"],
        parameters=parameters,
        locations=locations,
        models=models,
        open_meteo=dict(settings.get("open_meteo", {})),
        meteostat=dict(settings.get("meteostat", {})),
        regione_umbria=dict(settings.get("regione_umbria", {})),
        rain_networks=dict(settings.get("rain_networks", {})),
        ogimet=dict(settings.get("ogimet", {})),
        qc=dict(settings.get("qc", {})),
        verification=verification,
        backtest=dict(settings.get("backtest", {})),
        weights=dict(settings.get("weights", {})),
        intervals=dict(settings.get("intervals", {})),
        archive=archive,
        hash=config_hash(config_dir),
    )
