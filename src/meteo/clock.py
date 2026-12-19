"""L'"orologio" del motore.

Nessuna funzione del motore legge l'ora del computer: riceve invece un istante
"adesso". In esercizio è l'ora reale; nel backtesting è una data passata.
Lo store restituisce solo i dati disponibili prima di "adesso", quindi lo
stesso codice serve per entrambi gli usi e il data leakage è impedito dalla
struttura (Fase 3, "Il principio dell'orologio").
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime


class ClockError(ValueError):
    """Istante non valido (per esempio senza fuso orario)."""


def as_utc(moment: datetime) -> datetime:
    """Converte in UTC; rifiuta gli istanti senza fuso orario."""
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ClockError(f"Istante senza fuso orario: {moment!r}. Usare sempre UTC esplicito.")
    return moment.astimezone(UTC)


@dataclass(frozen=True)
class Clock:
    """Istante di riferimento di un'esecuzione."""

    now: datetime
    simulated: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "now", as_utc(self.now))

    @classmethod
    def live(cls) -> Clock:
        return cls(now=datetime.now(UTC), simulated=False)

    @classmethod
    def at(cls, moment: datetime) -> Clock:
        """Orologio simulato per il backtesting."""
        return cls(now=moment, simulated=True)
