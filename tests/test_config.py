import pytest

from meteo.config import ConfigError, load_config


def test_carica_la_configurazione_reale(config):
    assert config.location("perugia").active
    assert [loc.id for loc in config.active_locations] == ["perugia", "perugia_pioggia"]
    assert len(config.locations) == 11  # 10 località (D2) + punto di verifica pioggia di Perugia
    assert {m.family for m in config.models} >= {"ecmwf", "icon", "gfs"}
    assert "temperature_2m" in config.parameters


def test_impronta_stabile_e_sensibile_alle_modifiche(project):
    first = load_config(project).hash
    assert load_config(project).hash == first
    path = project / "config" / "settings.toml"
    path.write_text(path.read_text() + "\n# modifica\n")
    assert load_config(project).hash != first


def test_localita_attiva_senza_coordinate_rifiutata(project):
    path = project / "config" / "locations.toml"
    path.write_text(path.read_text().replace(
        'station_icao = "LIML"\nstation_source = "meteostat"\nverified = false\nactive = false',
        'station_icao = "LIML"\nstation_source = "meteostat"\nverified = false\nactive = true'))
    with pytest.raises(ConfigError, match="milano"):
        load_config(project)


def test_id_duplicato_rifiutato(project):
    path = project / "config" / "models.toml"
    path.write_text(path.read_text().replace('id = "gem"', 'id = "gfs"'))
    with pytest.raises(ConfigError, match="duplicato"):
        load_config(project)


def test_localita_sconosciuta(config):
    with pytest.raises(ConfigError):
        config.location("atlantide")


def test_ecmwf_025_serie_separata_stessa_famiglia(config):
    models = {m.id: m for m in config.models}
    assert models["ecmwf_ifs025"].open_meteo_id == "ecmwf_ifs025"
    assert models["ecmwf_ifs025"].family == models["ecmwf_ifs"].family == "ecmwf"
    assert models["ecmwf_ifs025"].open_meteo_id != models["ecmwf_ifs"].open_meteo_id
