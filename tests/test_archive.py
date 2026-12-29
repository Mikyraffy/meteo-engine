"""Archivio quotidiano: corse mancanti, ore di pubblicazione, ensemble, controllo delle emissioni."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
import requests

from meteo.archive import (import_sample, issue_time_check, published_times, render_archive, run_states, streams,
                           update_archive)
from meteo.clock import Clock
from meteo.config import ConfigError, load_config
from meteo.ingest import CallBudget, Downloader
from meteo.sources import open_meteo as om
from meteo.store import StoreError

from om_fixtures import UNITS

DAY = datetime(2026, 12, 28, tzinfo=UTC)
ENS = "ecmwf_ifs025_ens"


class Response:
    def __init__(self, payload, status=200):
        self.status_code = status
        self.content = json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)


class Source:
    """Finta Open-Meteo: metadati, singole corse ed ensemble. Il valore dipende dalla corsa."""

    def __init__(self, meta=None, refuse=(), down=False, null_runs=(), outside=(), null_at=()):
        self.meta, self.refuse, self.down, self.null_runs = meta or {}, set(refuse), down, set(null_runs)
        # Coppie (modello, latitudine), arrotondate come nelle richieste.
        self.outside, self.null_at = ({(m, f"{lat:.4f}") for m, lat in x} for x in (outside, null_at))
        self.calls = []

    def get(self, url, params, timeout):
        if url.endswith("meta.json"):
            domain = url.split("/")[-3]
            if domain not in self.meta:
                return Response({"error": True}, 404)
            issue, published = self.meta[domain]
            return Response({"last_run_initialisation_time": issue.timestamp(),
                             "last_run_availability_time": published.timestamp()})
        if self.down:
            raise requests.ConnectionError("rete assente")
        self.calls.append((url, dict(params)))
        if params["models"] in self.refuse:
            return Response({"error": True, "reason": "run not available"}, 400)
        place = (params["models"], params["latitude"])
        if place in self.outside:
            return Response({"error": True, "reason": "No data is available for this location"}, 400)
        run = datetime.fromisoformat(params.get("run", "2026-12-28T00:00")).replace(tzinfo=UTC)
        hours = 24 * int(params["forecast_days"])
        base = 10 + run.day / 10 + run.hour / 100
        hourly = {"time": [int((run + timedelta(hours=h)).timestamp()) for h in range(hours)]}
        units = {}
        for name in params["hourly"].split(","):
            unit = UNITS[name.removesuffix("_spread")]
            names = [name]
            if params["models"] == "ecmwf_ifs025_ensemble":
                names += [f"{name}_member{m:02d}" for m in range(1, 51)]
            for n in names:
                units[n] = "K" if n == "temperature_2m_spread" else unit
                hourly[n] = [None if run in self.null_runs or place in self.null_at else base] * hours
        return Response({"hourly": hourly, "hourly_units": units})


def downloader(config, store, source, now):
    budget = CallBudget.from_config(config)
    budget.per_minute = 1e9  # l'orologio dei test è fermo: il limite al minuto non passerebbe mai
    return Downloader(store=store, raw_dir=config.data_dir / "raw", budget=budget,
                      session=source, sleep=lambda s: None, wall_clock=lambda: now, retry_waits=(0,))


def update(config, store, source, now):
    return update_archive(config, store, Clock.at(now), downloader(config, store, source, now))


@pytest.fixture
def small(project):
    """Due sole località: una completa e una con la sola pioggia."""
    path = project / "config" / "locations.toml"
    head, *blocks = path.read_text(encoding="utf-8").split("[[location]]")
    keep = [b if '\nid = "perugia"\n' in b or '\nid = "corciano"\n' in b
            else b.replace("active = true", "active = false") for b in blocks]
    path.write_text("[[location]]".join([head, *keep]), encoding="utf-8")
    return load_config(project)


def test_corse_salvate_una_volta_sola(small, store):
    source = Source()
    now = DAY + timedelta(hours=11)
    first = update(small, store, source, now)
    # 11 modelli in 2 punti, più media e membri dell'ensemble in 2 punti: solo la corsa delle 00.
    assert first.requests_done == 11 * 2 + 4 and first.failed == first.quarantined == 0
    df = store.read("forecast_runs", Clock.at(now))
    assert set(df["issue_time"]) == {pd.Timestamp(DAY)} and df["issue_time_exact"].all()
    assert store.count("forecasts") == 0  # lo storico non viene toccato
    second = update(small, store, source, now + timedelta(hours=1))
    assert second.requests_done == 0 and len(source.calls) == first.requests_done


def test_pc_spento_recupera_le_corse_perse(small, store):
    small = replace(small, models=(small.model("gem"), small.model("gfs")))
    now = DAY + timedelta(days=4, hours=11)
    s = update(small, store, Source(), now)
    states = run_states(small, store, Clock.at(now))
    assert s.failed == 0 and all(x.complete for x in states)
    # 9 corse per modello (00 e 12 di quattro giorni, più quella di oggi), 5 per l'ensemble.
    assert sum(x.stream.id == "gfs" for x in states) == 9 and sum(x.stream.id == ENS for x in states) == 5


def test_ora_di_pubblicazione_letta_o_stimata(small, store):
    published = DAY + timedelta(hours=5, minutes=17)
    source = Source(meta={"ncep_gfs013": (DAY, published - timedelta(minutes=9)), "ncep_gfs025": (DAY, published)})
    now = DAY + timedelta(hours=11)
    update(small, store, source, now)
    df = store.read("forecast_runs", Clock.at(now))
    gfs, icon = df[df["model_id"] == "gfs"], df[df["model_id"] == "icon_eu"]
    # Con più file vale il più tardivo.
    assert (gfs["available_time"] == published).all() and gfs["available_exact"].all()
    assert (icon["available_time"] == DAY + timedelta(hours=4)).all() and not icon["available_exact"].any()
    assert published_times(store, Clock.at(now)) == {("gfs", DAY): published}


def test_lettura_dell_ora_resta_per_dopo(small, store):
    """L'ora letta oggi vale anche se la corsa si scarica in seguito."""
    published = DAY + timedelta(hours=4, minutes=50)
    now = published + timedelta(minutes=5)  # non sono ancora passati i 10 minuti
    source = Source(meta={"dwd_icon_eu": (DAY, published)})
    update(small, store, source, now)
    assert store.read("forecast_runs", Clock.at(now), where={"model_id": "icon_eu"}).empty
    later = DAY + timedelta(hours=20)
    update(small, store, Source(), later)
    df = store.read("forecast_runs", Clock.at(later), where={"model_id": "icon_eu", "issue_time": DAY})
    assert len(df) and df["available_exact"].all() and (df["available_time"] == published).all()


def test_metadati_discordi_non_si_usano(small, store):
    source = Source(meta={"ncep_gfs013": (DAY, DAY + timedelta(hours=5)),
                          "ncep_gfs025": (DAY - timedelta(hours=6), DAY)})
    now = DAY + timedelta(hours=11)
    update(small, store, source, now)
    assert published_times(store, Clock.at(now)) == {}


def test_ensemble_media_dispersione_e_membri(small, store):
    now = DAY + timedelta(hours=11)
    update(small, store, Source(), now)
    df = store.read("forecast_runs", Clock.at(now), where={"model_id": ENS, "location_id": "perugia"})
    temp = df[df["variable"] == "temperature_2m"]
    rain = df[df["variable"] == "precipitation"]
    assert set(temp["member"]) == {"mean", "spread"} and set(temp["unit"]) == {"degC"}
    assert set(rain["member"]) == {"mean", "spread", *(f"{m:02d}" for m in range(51))}
    assert set(df.loc[df["variable"] == "wind_direction_10m", "member"]) == {"mean"}


def test_membri_mancanti_in_quarantena(small):
    stream = next(s for s in streams(small) if s.model is None)
    from meteo.archive import run_requests
    request = next(r for r in run_requests(small, stream, DAY) if r.members > 1)
    payload = Source().get(request.url, request.params, 1).json()
    del payload["hourly"]["precipitation_member17"]
    with pytest.raises(om.OpenMeteoFormatError, match="Membri attesi 51"):
        om.parse_run(payload, request, DAY, True, DAY, False, DAY, "d")


def test_peso_dei_membri(small):
    from meteo.archive import run_requests
    stream = next(s for s in streams(small) if s.model is None)
    weights = sorted(om.estimated_call_weight(r) for r in run_requests(small, stream, DAY))
    # Corciano ha solo la pioggia: media + dispersione = 1; Perugia 7 + 6 variabili; membri 51.
    assert weights == [1.0, 1.3, 5.1, 5.1]


def test_corsa_rifiutata_resta_un_buco_dopo_alcuni_giorni(small, store):
    small = replace(small, models=(small.model("gem"), small.model("gfs")))
    source = Source(refuse={"gem_global"})
    now = DAY + timedelta(hours=11)
    s = update(small, store, source, now)
    assert s.failed == 1  # un solo tentativo: gli altri punti non si chiedono
    later = now + timedelta(days=9)
    calls = len(source.calls)
    update(small, store, source, later)
    asked = [p["run"] for _, p in source.calls[calls:] if p["models"] == "gem_global"]
    assert "2026-12-28T00:00" not in asked and "2027-01-05T00:00" in asked
    text = render_archive(small, store, Clock.at(later), None)
    assert "`gem` 2026-12-28 00 UTC: 0 richieste su 2, rifiutata dalla fonte" in text


def test_modello_che_non_copre_una_localita(small, store):
    """AROME non arriva a Napoli: gli altri punti si salvano e la corsa si chiude."""
    small = replace(small, models=(small.model("arome"), small.model("gfs")))
    first = small.active_locations[0]  # anche se il punto scoperto è il primo della lista
    source = Source(outside={("meteofrance_arome_france", first.latitude)})
    now = DAY + timedelta(hours=11)
    s = update(small, store, source, now)
    assert s.failed == s.quarantined == 0
    arome = next(x for x in run_states(small, store, Clock.at(now)) if x.stream.id == "arome")
    assert arome.complete and (arome.saved, arome.uncovered) == (1, 1) and not arome.refused
    calls = len(source.calls)
    update(small, store, source, now + timedelta(minutes=30))
    assert len(source.calls) == calls  # non si richiede più
    text = render_archive(small, store, Clock.at(now), None)
    assert "nell'ultima corsa completa: `arome` 1." in text and "Corse mancanti" not in text


def test_corsa_senza_alcun_punto_non_e_completa(small, store):
    small = replace(small, models=(small.model("arome"),))
    everywhere = {("meteofrance_arome_france", x.latitude) for x in small.active_locations}
    now = DAY + timedelta(hours=11)
    update(small, store, Source(outside=everywhere), now)
    arome = next(x for x in run_states(small, store, Clock.at(now)) if x.stream.id == "arome")
    assert not arome.complete
    update(small, store, Source(), now + timedelta(minutes=30))
    states = run_states(small, store, Clock.at(now + timedelta(minutes=30)))
    assert all(x.complete for x in states)


def test_punto_vuoto_non_ferma_i_successivi(project, store):
    config = load_config(project)
    config = replace(config, models=(config.model("gfs"),))
    second = config.active_locations[1]
    now = DAY + timedelta(hours=11)
    s = update(config, store, Source(null_at={("gfs_global", second.latitude)}), now)
    gfs = next(x for x in run_states(config, store, Clock.at(now)) if x.stream.id == "gfs")
    assert s.quarantined == 1 and gfs.saved == gfs.points - 1 and not gfs.complete


def test_corsa_vuota_non_risulta_salvata(small, store):
    now = DAY + timedelta(hours=11)
    s = update(small, store, Source(null_runs={DAY}), now)
    assert s.quarantined == 12 and store.count("forecast_runs") == 0
    assert not any(x.complete for x in run_states(small, store, Clock.at(now)))
    assert update(small, store, Source(), now + timedelta(hours=3)).quarantined == 0


def test_fonte_irraggiungibile_si_ferma_subito(small, store):
    s = update(small, store, Source(down=True), DAY + timedelta(hours=11))
    assert s.failed == 1 and s.requests_done == 0


def test_limite_raggiunto_salva_il_lavoro_fatto(small, store):
    now = DAY + timedelta(hours=11)
    dl = downloader(small, store, Source(), now)
    dl.budget.per_day = 5 / 0.8
    s = update_archive(small, store, Clock.at(now), dl)
    assert s.stopped_for_quota and 0 < s.requests_done <= 5
    log = store.read("download_log", Clock.at(now))
    assert (log["status"] == "ok").sum() == s.requests_done
    rest = update(small, store, Source(), now + timedelta(days=1))
    assert rest.failed == 0 and all(
        x.complete for x in run_states(small, store, Clock.at(now + timedelta(days=1))))


def test_riserva_solo_per_l_ultima_corsa(small, store):
    small.archive["fallback_models"] = ["gem"]
    now = DAY + timedelta(hours=20)
    source = Source(meta={"cmc_gem_gdps_15km": (DAY, DAY + timedelta(hours=5))})
    update(small, store, source, now)
    df = store.read("forecast_runs", Clock.at(now), where={"model_id": "gem"})
    assert set(df["source"]) == {om.SOURCE_FORECAST} and not df["issue_time_exact"].any()
    assert set(df["issue_time"]) == {pd.Timestamp(DAY)}
    calls = len(source.calls)
    update(small, store, source, now + timedelta(minutes=5))
    assert len(source.calls) == calls


def test_disponibilita_mai_prima_dell_emissione(store):
    row = {"source": "s", "model_id": "gfs", "location_id": "perugia", "issue_time": DAY, "issue_time_exact": True,
           "available_time": DAY - timedelta(hours=1), "valid_time": DAY, "lead_hours": 0.0,
           "variable": "temperature_2m", "value": 1.0, "unit": "degC", "download_id": "d", "ingested_at": DAY,
           "member": "", "available_exact": True}
    df = pd.DataFrame([row])
    for col in ("issue_time", "available_time", "valid_time", "ingested_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    with pytest.raises(StoreError, match="prima della sua emissione"):
        store.write("forecast_runs", df)


def test_modello_senza_metadati_rifiutato(project):
    path = project / "config" / "settings.toml"
    path.write_text(path.read_text(encoding="utf-8").replace('gem = ["cmc_gem_gdps_15km"]\n', ""), encoding="utf-8")
    with pytest.raises(ConfigError, match="gem"):
        load_config(project)


@pytest.mark.parametrize("shift, column", [(0, "stimata"), (-12, "precedente"), (12, "successiva")])
def test_controllo_emissioni_trova_la_corsa_usata(small, store, shift, column):
    small = replace(small, models=(small.model("gem"), small.model("gfs")))
    start, end = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 6, tzinfo=UTC)
    now = datetime(2026, 12, 20, tzinfo=UTC)

    class Varied(Source):
        def get(self, url, params, timeout):
            response = super().get(url, params, timeout)
            if "run" in params:
                payload = response.json()
                run = datetime.fromisoformat(params["run"])
                payload["hourly"]["temperature_2m"] = [float(run.day * 2 + run.hour / 12)] * 192
                return Response(payload)
            return response

    import_sample(small, store, Clock.at(now), downloader(small, store, Varied(), now), "perugia", start, end)
    rows = []
    for d in range(1, 4):
        issue = start + timedelta(days=d)
        used = issue + timedelta(hours=shift)
        rows.append({"source": om.SOURCE_PREVIOUS_RUNS, "model_id": "gem", "location_id": "perugia",
                     "issue_time": issue, "issue_time_exact": False, "available_time": issue + timedelta(hours=5),
                     "valid_time": issue + timedelta(hours=30), "lead_hours": 30.0, "variable": "temperature_2m",
                     "value": float(used.day * 2 + used.hour / 12), "unit": "degC", "download_id": "x",
                     "ingested_at": now})
    df = pd.DataFrame(rows)
    for col in ("issue_time", "available_time", "valid_time", "ingested_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    store.write("forecasts", df)
    table = issue_time_check(small, store, Clock.at(now), "perugia", start, end).set_index("model_id")
    assert table.loc["gem", "casi"] == 3 and table.loc["gem", column] == 100
    assert pd.isna(table.loc["gfs", "casi"])
