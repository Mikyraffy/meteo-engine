"""Archivio immutabile in Parquet, interrogato con DuckDB.

Regole (Fase 3, sezioni "Database" e "Integrità"):
- si aggiungono file, non si modificano né cancellano mai;
- ogni scrittura è validata contro lo schema prima di toccare il disco;
- le letture del motore passano dall'orologio: vedono solo righe con
  disponibilità <= "adesso", e per ogni chiave la versione più recente tra
  quelle già disponibili.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .clock import Clock
from .schema import ALLOWED_QC_FLAGS, TABLES, TableSchema


class StoreError(ValueError):
    """Dati rifiutati dallo store: nulla è stato scritto."""


@dataclass(frozen=True)
class WriteResult:
    table: str
    rows_received: int
    rows_written: int
    rows_skipped_existing: int
    files: tuple[Path, ...]


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


class Store:
    def __init__(self, data_dir: Path | str):
        self.data_dir = Path(data_dir)

    # ------------------------------------------------------------------ paths
    def table_dir(self, schema: TableSchema) -> Path:
        return self.data_dir / schema.layer / schema.name

    def _files(self, schema: TableSchema) -> list[Path]:
        root = self.table_dir(schema)
        if not root.exists():
            return []
        return sorted(root.rglob("*.parquet"))

    @staticmethod
    def _schema(table: str) -> TableSchema:
        try:
            return TABLES[table]
        except KeyError as exc:
            raise StoreError(f"Tabella sconosciuta: {table}") from exc

    # ------------------------------------------------------------- validation
    def _validate(self, schema: TableSchema, df: pd.DataFrame) -> pa.Table:
        expected = schema.column_names
        missing = [c for c in expected if c not in df.columns]
        extra = [c for c in df.columns if c not in expected]
        if missing or extra:
            raise StoreError(
                f"{schema.name}: colonne non conformi (mancanti={missing}, in più={extra})"
            )
        df = df[expected]

        for field in schema.columns:
            if pa.types.is_timestamp(field.type):
                col = df[field.name]
                if not isinstance(col.dtype, pd.DatetimeTZDtype):
                    raise StoreError(
                        f"{schema.name}.{field.name}: gli istanti devono avere il fuso orario (UTC)"
                    )

        required = set(schema.key)
        if schema.available_column:
            required.add(schema.available_column)
        required.update(schema.version_order)
        for col in sorted(required):
            if df[col].isna().any():
                raise StoreError(f"{schema.name}.{col}: valori mancanti in una colonna obbligatoria")

        self._domain_checks(schema, df)

        try:
            return pa.Table.from_pandas(df, schema=schema.columns, preserve_index=False)
        except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
            raise StoreError(f"{schema.name}: tipi non conformi allo schema: {exc}") from exc

    @staticmethod
    def _domain_checks(schema: TableSchema, df: pd.DataFrame) -> None:
        if schema.name in ("forecasts", "forecast_runs"):
            if (df["available_time"] < df["issue_time"]).any():
                raise StoreError(f"{schema.name}: una previsione non può essere disponibile prima della sua emissione")
            expected_lead = (df["valid_time"] - df["issue_time"]).dt.total_seconds() / 3600
            if ((expected_lead - df["lead_hours"]).abs() > 1e-6).any():
                raise StoreError(f"{schema.name}: lead_hours non coincide con validità meno emissione")
            if (df["lead_hours"] < 0).any():
                raise StoreError(f"{schema.name}: anticipo negativo")
        if schema.name == "observations":
            if (df["available_time"] < df["valid_time"]).any():
                raise StoreError("observations: un'osservazione non può essere disponibile prima di essere misurata")
            bad = set(df["qc_flag"].dropna()) - ALLOWED_QC_FLAGS
            if bad or df["qc_flag"].isna().any():
                raise StoreError(f"observations: flag di qualità non ammessi: {sorted(bad) or 'mancanti'}")

    # ------------------------------------------------------------------ write
    def write(self, table: str, df: pd.DataFrame) -> WriteResult:
        """Aggiunge righe alla tabella. Rifiuta tutto il blocco se una riga non è valida."""
        schema = self._schema(table)
        received = len(df)
        if received == 0:
            return WriteResult(table, 0, 0, 0, ())
        arrow = self._validate(schema, df)

        identity = list(schema.key) + [c for c in schema.version_order if c not in schema.key]
        con = duckdb.connect()
        try:
            con.register("incoming", arrow)
            cols = ", ".join(_quote(c) for c in identity)
            dup = con.execute(
                f"SELECT {cols}, count(*) AS n FROM incoming GROUP BY ALL HAVING count(*) > 1 LIMIT 1"
            ).fetchone()
            if dup is not None:
                raise StoreError(
                    f"{schema.name}: righe duplicate nello stesso blocco per chiave e versione {dup[:-1]}"
                )
            files = self._candidate_files(schema, df)
            if files:
                existing = self._scan(schema, files)
                cond = " AND ".join(f"i.{_quote(c)} IS NOT DISTINCT FROM e.{_quote(c)}" for c in identity)
                arrow = con.sql(
                    f"SELECT i.* FROM incoming i WHERE NOT EXISTS "
                    f"(SELECT 1 FROM {existing} e WHERE {cond})"
                ).to_arrow_table()
                arrow = arrow.cast(schema.columns)
        finally:
            con.close()

        skipped = received - arrow.num_rows
        if arrow.num_rows == 0:
            return WriteResult(table, received, 0, skipped, ())
        written = self._write_partitions(schema, arrow)
        return WriteResult(table, received, arrow.num_rows, skipped, tuple(written))

    @staticmethod
    def _partition_columns(schema: TableSchema, df: pd.DataFrame) -> pd.DataFrame:
        """Valori di partizione delle righe, con i nomi usati nelle cartelle."""
        parts = {col: df[col].astype(str) for col in schema.partition}
        for name, rule in schema.derived_partitions:
            kind, source = rule.split(":")
            parts[name] = df[source].dt.strftime("%Y" if kind == "year" else "%Y-%m")
        return pd.DataFrame(parts)

    def _candidate_files(self, schema: TableSchema, df: pd.DataFrame) -> list[Path]:
        """File che possono contenere le stesse chiavi delle righe in arrivo.

        Se la partizione dipende solo dalla chiave basta guardare nelle stesse
        cartelle; altrimenti si guardano tutti i file.
        """
        sources = {*schema.partition, *(rule.split(":")[1] for _, rule in schema.derived_partitions)}
        if not sources or not sources <= set(schema.key):
            return self._files(schema)
        root = self.table_dir(schema)
        files: list[Path] = []
        parts = self._partition_columns(schema, df).drop_duplicates()
        for values in parts.itertuples(index=False):
            folder = root.joinpath(*(f"{col}={val}" for col, val in zip(parts.columns, values)))
            files += sorted(folder.glob("*.parquet"))
        return files

    def _write_partitions(self, schema: TableSchema, arrow: pa.Table) -> list[Path]:
        df = arrow.to_pandas()
        part_cols: list[str] = list(schema.partition)
        for name, rule in schema.derived_partitions:
            kind, source = rule.split(":")
            ts = df[source]
            df[f"__{name}"] = ts.dt.strftime("%Y") if kind == "year" else ts.dt.strftime("%Y-%m")
            part_cols.append(f"__{name}")

        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
        paths: list[Path] = []
        groups = df.groupby(part_cols, sort=True, dropna=False) if part_cols else [((), df)]
        for values, group in groups:
            if not isinstance(values, tuple):
                values = (values,)
            target = self.table_dir(schema)
            for col, val in zip(part_cols, values):
                target = target / f"{col.lstrip('_')}={val}"
            target.mkdir(parents=True, exist_ok=True)
            path = target / f"part-{stamp}-{uuid.uuid4().hex[:12]}.parquet"
            if path.exists():  # pragma: no cover - uuid collision
                raise StoreError(f"File già esistente, non sovrascritto: {path}")
            table = pa.Table.from_pandas(
                group[schema.column_names], schema=schema.columns, preserve_index=False
            )
            pq.write_table(table, path)
            paths.append(path)
        return paths

    # ------------------------------------------------------------------- read
    def _scan(self, schema: TableSchema, files: list[Path] | None = None) -> str:
        paths = files or [self.table_dir(schema) / "**" / "*.parquet"]
        source = "[" + ", ".join("'" + str(p).replace("'", "''") + "'" for p in paths) + "]"
        cols = ", ".join(_quote(c) for c in schema.column_names)
        return (
            f"(SELECT {cols} FROM read_parquet({source}, hive_partitioning = false, "
            f"union_by_name = true))"
        )

    def _empty(self, schema: TableSchema) -> pd.DataFrame:
        return schema.columns.empty_table().to_pandas()

    def read(
        self,
        table: str,
        clock: Clock | None,
        where: dict[str, object] | None = None,
        latest_only: bool = True,
    ) -> pd.DataFrame:
        """Legge la tabella come appariva ad ``clock.now``.

        Le tabelle con colonna di disponibilità richiedono un orologio: non
        esiste una lettura "senza tempo" dei dati meteorologici.
        """
        schema = self._schema(table)
        if schema.available_column and clock is None:
            raise StoreError(f"{table}: la lettura richiede un orologio (istante 'adesso')")
        if not self._files(schema):
            return self._empty(schema)

        conditions: list[str] = []
        params: list[object] = []
        if schema.available_column:
            conditions.append(f"{_quote(schema.available_column)} <= ?")
            params.append(clock.now)
        for col, value in (where or {}).items():
            if col not in schema.column_names:
                raise StoreError(f"{table}: colonna di filtro sconosciuta {col}")
            conditions.append(f"{_quote(col)} = ?")
            params.append(value)

        sql = f"SELECT * FROM {self._scan(schema)} t"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        if latest_only:
            keys = ", ".join(_quote(c) for c in schema.key)
            order = ", ".join(f"{_quote(c)} DESC" for c in schema.version_order)
            sql += f" QUALIFY row_number() OVER (PARTITION BY {keys} ORDER BY {order}) = 1"
        sql += " ORDER BY " + ", ".join(_quote(c) for c in schema.key)

        con = duckdb.connect()
        try:
            con.execute("SET TimeZone = 'UTC'")
            result = con.sql(sql, params=params).to_arrow_table()
        finally:
            con.close()
        return result.cast(schema.columns).to_pandas()

    def count(self, table: str) -> int:
        """Numero totale di righe archiviate (tutte le versioni)."""
        schema = self._schema(table)
        if not self._files(schema):
            return 0
        con = duckdb.connect()
        try:
            return con.execute(f"SELECT count(*) FROM {self._scan(schema)}").fetchone()[0]
        finally:
            con.close()
