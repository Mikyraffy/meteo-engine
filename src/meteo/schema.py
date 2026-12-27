"""Schemi delle tabelle del motore (Fase 3, sezione "Database").

Ogni tabella dichiara:
- le colonne e i loro tipi;
- la chiave logica (una riga per chiave, per versione);
- la colonna di disponibilità: l'istante da cui il dato poteva essere noto.
  Il motore legge solo righe con disponibilità <= "adesso";
- la partizione dei file Parquet.

I dati non si sovrascrivono mai: una correzione è una nuova riga con la stessa
chiave e disponibilità più recente. In lettura vince la versione più recente
tra quelle già disponibili ad "adesso".
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa

TS = pa.timestamp("us", tz="UTC")


@dataclass(frozen=True)
class TableSchema:
    name: str
    layer: str  # "clean" (dati acquisiti), "derived" (dal motore), "meta"
    columns: pa.Schema
    key: tuple[str, ...]
    available_column: str | None
    partition: tuple[str, ...] = ()
    # Colonne calcolate solo per la partizione (non fanno parte dei dati).
    # Valori: "year:<colonna>" oppure "month:<colonna>".
    derived_partitions: tuple[tuple[str, str], ...] = ()
    # Ordine per scegliere la versione più recente di una chiave (decrescente).
    version_order: tuple[str, ...] = ()

    @property
    def column_names(self) -> list[str]:
        return self.columns.names


DOWNLOAD_LOG = TableSchema(
    name="download_log",
    layer="meta",
    columns=pa.schema(
        [
            ("download_id", pa.string()),
            ("source", pa.string()),
            ("request_hash", pa.string()),
            ("request", pa.string()),  # parametri della richiesta in JSON
            ("started_at", TS),
            ("finished_at", TS),
            ("status", pa.string()),  # ok | error | quarantined
            ("http_status", pa.int32()),
            ("rows", pa.int64()),
            ("raw_sha256", pa.string()),
            ("raw_path", pa.string()),
            ("message", pa.string()),
        ]
    ),
    key=("download_id",),
    available_column="finished_at",
    derived_partitions=(("month", "month:started_at"),),
    version_order=("finished_at",),
)

FORECASTS = TableSchema(
    name="forecasts",
    layer="clean",
    columns=pa.schema(
        [
            ("source", pa.string()),
            ("model_id", pa.string()),
            ("location_id", pa.string()),
            ("issue_time", TS),
            ("issue_time_exact", pa.bool_()),
            ("available_time", TS),
            ("valid_time", TS),
            ("lead_hours", pa.float64()),
            ("variable", pa.string()),
            ("value", pa.float64()),
            ("unit", pa.string()),
            ("download_id", pa.string()),
            ("ingested_at", TS),
        ]
    ),
    key=("source", "model_id", "location_id", "issue_time", "valid_time", "variable"),
    available_column="available_time",
    partition=("model_id",),
    derived_partitions=(("year", "year:valid_time"),),
    version_order=("available_time", "ingested_at"),
)

# Archivio quotidiano (Q1-Q9): singole corse con ora di emissione esatta ed
# ensemble. Tabella separata da ``forecasts``: le prove sullo storico non devono
# vedere due volte la stessa previsione.
FORECAST_RUNS = TableSchema(
    name="forecast_runs",
    layer="clean",
    columns=pa.schema(
        [
            *FORECASTS.columns,
            # "" per i modelli singoli; "mean", "spread" o "00".."50" per l'ensemble.
            ("member", pa.string()),
            # Vero se l'ora di pubblicazione è stata letta dalla fonte, falso se stimata.
            ("available_exact", pa.bool_()),
        ]
    ),
    key=(*FORECASTS.key, "member"),
    available_column="available_time",
    partition=("model_id",),
    derived_partitions=(("month", "month:issue_time"),),
    version_order=("available_time", "ingested_at"),
)

RUN_AVAILABILITY = TableSchema(
    name="run_availability",
    layer="meta",
    columns=pa.schema(
        [
            ("model_id", pa.string()),
            ("issue_time", TS),
            ("published_time", TS),  # ora dichiarata da Open-Meteo
            ("observed_at", TS),  # quando l'abbiamo letta
        ]
    ),
    key=("model_id", "issue_time"),
    available_column="observed_at",
    version_order=("observed_at",),
)

OBSERVATIONS = TableSchema(
    name="observations",
    layer="clean",
    columns=pa.schema(
        [
            ("source", pa.string()),
            ("station_id", pa.string()),
            ("location_id", pa.string()),
            ("valid_time", TS),
            ("variable", pa.string()),
            ("value", pa.float64()),
            ("unit", pa.string()),
            # Origine del singolo valore dentro la fonte (es. metar, isd_lite):
            # serve alla tracciabilità e a escludere i valori modellati.
            ("origin", pa.string()),
            ("qc_flag", pa.string()),  # valid | suspect | invalid | unchecked
            ("qc_reason", pa.string()),
            ("available_time", TS),
            ("retrieved_time", TS),
            ("download_id", pa.string()),
            ("ingested_at", TS),
        ]
    ),
    key=("source", "station_id", "valid_time", "variable"),
    available_column="available_time",
    derived_partitions=(("year", "year:valid_time"),),
    version_order=("available_time", "ingested_at"),
)

RUNS = TableSchema(
    name="runs",
    layer="meta",
    columns=pa.schema(
        [
            ("run_id", pa.string()),
            ("kind", pa.string()),  # live | backtest | import | maintenance
            ("now", TS),
            ("simulated", pa.bool_()),
            ("engine_version", pa.string()),
            ("config_hash", pa.string()),
            ("git_commit", pa.string()),
            ("status", pa.string()),  # started | ok | failed
            ("message", pa.string()),
            ("recorded_at", TS),
        ]
    ),
    key=("run_id",),
    available_column=None,  # tabella di servizio: non filtrata dall'orologio
    version_order=("recorded_at",),
)

TABLES: dict[str, TableSchema] = {t.name: t for t in (DOWNLOAD_LOG, FORECASTS, FORECAST_RUNS, RUN_AVAILABILITY,
                                                  OBSERVATIONS, RUNS)}

ALLOWED_QC_FLAGS = {"valid", "suspect", "invalid", "unchecked"}
