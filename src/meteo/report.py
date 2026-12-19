"""Rapporto su completezza e coerenza delle previsioni archiviate (passo 2).

Non valuta ancora la qualità delle previsioni (serve il confronto con le
osservazioni, passo 3): controlla soltanto che i dati ci siano, quanti ne
mancano e se contengono valori fisicamente impossibili.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from .clock import Clock
from .store import Store

# Limiti fisici larghi: un valore fuori è certamente un errore di dati.
PHYSICAL_LIMITS = {
    "temperature_2m": (-60.0, 60.0),
    "dew_point_2m": (-80.0, 40.0),
    "precipitation": (0.0, 300.0),
    "wind_speed_10m": (0.0, 75.0),
    "wind_direction_10m": (0.0, 360.0),
    "pressure_msl": (870.0, 1090.0),
    "cloud_cover": (0.0, 100.0),
}


def completeness(store: Store, clock: Clock, location_id: str) -> pd.DataFrame:
    df = store.read("forecasts", clock, where={"location_id": location_id})
    if df.empty:
        return pd.DataFrame()
    df["lead_day"] = (df["lead_hours"] // 24).astype(int)
    grouped = df.groupby(["model_id", "variable", "lead_day"])
    out = grouped.agg(
        ore=("valid_time", "nunique"),
        prima=("valid_time", "min"),
        ultima=("valid_time", "max"),
    ).reset_index()
    span_hours = ((out["ultima"] - out["prima"]).dt.total_seconds() / 3600 + 1).round()
    out["completezza_pct"] = (100 * out["ore"] / span_hours).round(1)
    return out


def out_of_range(store: Store, clock: Clock, location_id: str) -> pd.DataFrame:
    df = store.read("forecasts", clock, where={"location_id": location_id})
    rows = []
    for variable, (lo, hi) in PHYSICAL_LIMITS.items():
        sub = df[df["variable"] == variable]
        bad = sub[(sub["value"] < lo) | (sub["value"] > hi)]
        if len(bad):
            for model_id, n in bad.groupby("model_id").size().items():
                rows.append({"model_id": model_id, "variable": variable, "valori_fuori_limite": int(n)})
    return pd.DataFrame(rows)


def _fmt_day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def render_markdown(store: Store, clock: Clock, location_id: str, generated: datetime) -> str:
    comp = completeness(store, clock, location_id)
    lines = [
        f"# Completezza e coerenza delle previsioni: {location_id}",
        "",
        f"Generato il {generated:%Y-%m-%d %H:%M} UTC; dati visibili fino a {clock.now:%Y-%m-%d %H:%M} UTC.",
        "",
    ]
    if comp.empty:
        lines.append("Nessuna previsione archiviata per questa località.")
        return "\n".join(lines) + "\n"

    lines += [
        "## Copertura per modello (temperatura, giorni di anticipo 0-7)",
        "",
        "Completezza = ore presenti / ore tra la prima e l'ultima. Un modello con orizzonte breve",
        "non ha i giorni di anticipo più lunghi: è normale e non è un errore.",
        "",
        "| Modello | Primo giorno | Ultimo giorno | " + " | ".join(f"G{d}" for d in range(8)) + " |",
        "| --- | --- | --- | " + " | ".join("---" for _ in range(8)) + " |",
    ]
    temp = comp[comp["variable"] == "temperature_2m"]
    for model_id, sub in temp.groupby("model_id"):
        cells = []
        for d in range(8):
            row = sub[sub["lead_day"] == d]
            cells.append(f"{row['completezza_pct'].iloc[0]:.0f}%" if len(row) else "-")
        lines.append(f"| {model_id} | {_fmt_day(sub['prima'].min())} | {_fmt_day(sub['ultima'].max())} | "
                     + " | ".join(cells) + " |")

    lines += ["", "## Variabili presenti per modello", "", "| Modello | Variabili |", "| --- | --- |"]
    for model_id, sub in comp.groupby("model_id"):
        lines.append(f"| {model_id} | {', '.join(sorted(sub['variable'].unique()))} |")

    bad = out_of_range(store, clock, location_id)
    lines += ["", "## Valori fisicamente impossibili", ""]
    if bad.empty:
        lines.append("Nessuno.")
    else:
        lines += ["| Modello | Variabile | Valori fuori limite |", "| --- | --- | --- |"]
        for _, r in bad.iterrows():
            lines.append(f"| {r.model_id} | {r.variable} | {r.valori_fuori_limite} |")
    return "\n".join(lines) + "\n"
