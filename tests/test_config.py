import pytest

from meteo.config import ConfigError, load_config


def test_carica_la_configurazione_reale(config):
    assert config.location("perugia").active
    assert len(config.active_locations) == 16  # passo 4: tutte le località
    assert len(config.locations) == 16  # 10 località (D2) + pluviometri di Perugia, Milano, Bolzano, Bologna, Roma e Bari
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
    path.write_text(path.read_text().replace('latitude = 45.4451\n', ''))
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


def test_variabili_per_localita(config):
    assert config.variables_for(config.location("corciano")) == ["precipitation"]
    assert config.variables_for(config.location("milano")) == list(config.parameters)


def test_variabile_sconosciuta_rifiutata(project):
    path = project / "config" / "locations.toml"
    path.write_text(path.read_text().replace('variables = ["precipitation"]', 'variables = ["pioggia"]'))
    with pytest.raises(ConfigError, match="corciano"):
        load_config(project)


def test_sito_di_verifica_sconosciuto_rifiutato(project):
    path = project / "config" / "settings.toml"
    path.write_text(path.read_text().replace('hourly = "bari"', 'hourly = "atlantide"'))
    with pytest.raises(ConfigError, match="atlantide"):
        load_config(project)
