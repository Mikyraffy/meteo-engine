"""Intervalli di accumulo della pioggia, uguali per osservazioni e previsioni."""

from __future__ import annotations

import pandas as pd


def window_end(times: pd.Series, hours: int, close_utc_hour: int) -> pd.Series:
    """Fine dell'intervallo di ``hours`` ore a cui appartiene la misura che finisce in ``times``.

    Una misura è l'accumulo del passo precedente: appartiene all'intervallo che
    termina alla prossima chiusura >= ``times``. Gli intervalli si chiudono a
    ``close_utc_hour`` e a passi di ``hours`` ore da lì.
    """
    shift = pd.Timedelta(hours=close_utc_hour % hours)
    return (times - shift).dt.ceil(f"{hours}h") + shift
