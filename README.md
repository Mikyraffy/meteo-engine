# Motore meteo multi-modello

Sistema di previsione meteorologica composita: acquisisce le previsioni di più
modelli (ECMWF, GFS, ICON, GEM, ARPEGE/AROME, ICON-2I, UKMO), le verifica contro
le osservazioni, corregge i bias, attribuisce pesi dinamici e produce una
previsione con incertezza calibrata.

La progettazione è nei documenti di Fase 1, 2 e 3 del progetto. Il codice
segue l'ordine di sviluppo della Fase 3; questo è il **passo 1: fondamenta**.

## Requisiti

- Windows, macOS o Linux
- [uv](https://docs.astral.sh/uv/) (installa da solo Python 3.12)

## Uso

```
uv sync
uv run pytest        # tutti i test
uv run meteo check   # controlla configurazione e archivio
```

## Struttura

```
config/            località, modelli, impostazioni (TOML)
src/meteo/         codice del motore
tests/             test automatici
data/              archivio Parquet (non nel repository, va nel backup)
```

## Principi

- **Orologio:** nessuna funzione legge l'ora del computer; ogni lettura
  dell'archivio passa da un istante "adesso" e vede solo i dati già
  disponibili in quel momento. Lo stesso codice serve per l'esercizio e per il
  backtesting, e il data leakage è impedito dalla struttura.
- **Archivio immutabile:** si aggiungono file, non si modificano mai. Una
  correzione è una nuova versione con disponibilità successiva.
- **Ricostruibilità:** ogni esecuzione registra versione del motore, impronta
  della configurazione e commit del codice.

## Stato dei componenti

| Componente | Stato software | Stato scientifico |
| --- | --- | --- |
| config | VERIFIED (test) | non applicabile |
| clock | VERIFIED (test) | non applicabile |
| store | VERIFIED (test) | non applicabile |
| runs | VERIFIED (test) | non applicabile |

Le coordinate delle stazioni in `config/locations.toml` sono marcate
`verified = false` finché non vengono confermate con i metadati della fonte
delle osservazioni (passi 3 e 4).
