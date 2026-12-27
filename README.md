# Motore meteo multi-modello

Sistema di previsione meteorologica composita: acquisisce le previsioni di più
modelli (ECMWF, GFS, ICON, GEM, ARPEGE/AROME, ICON-2I, UKMO), le verifica contro
le osservazioni, corregge i bias, attribuisce pesi dinamici e produce una
previsione con incertezza calibrata.

La progettazione è nei documenti di Fase 1, 2 e 3 del progetto. Il codice
segue l'ordine di sviluppo della Fase 3. Stato: **passo 4** (tutte le località).

## Requisiti

- Windows, macOS o Linux
- [uv](https://docs.astral.sh/uv/) (installa da solo Python 3.12)

## Uso

```
uv sync
uv run pytest        # tutti i test
uv run meteo check   # controlla configurazione e archivio
uv run meteo import-history --start 2024-01-01   # storico Previous Runs (riprende se interrotto)
uv run meteo update  # archivia le corse mancanti di modelli ed ensemble
uv run meteo archive # rapporto dell'archivio: corse mancanti e ultimo backup
uv run meteo backup --to E:\meteo-backup   # copia sul disco esterno e controllo delle copie
uv run meteo report  # rapporto di completezza in reports/
```

L'import dello storico rispetta i limiti gratuiti di Open-Meteo con un margine
del 20%. Se il limite viene raggiunto si ferma (codice di uscita 3): basta
rilanciarlo il giorno dopo, riprende dai blocchi mancanti.

## Struttura

```
config/            località, modelli, impostazioni (TOML)
src/meteo/         codice del motore
tests/             test automatici
scripts/           avvio automatico su Windows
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
| sources/open_meteo | ACCEPTABLE: testato su risposte sintetiche, manca il confronto con risposte reali | non applicabile |
| ingest | VERIFIED (test) | non applicabile |
| archive | ACCEPTABLE: test su risposte sintetiche, manca la prova con le API reali | non applicabile |
| backup | VERIFIED (test) | non applicabile |
| report (completezza) | VERIFIED (test) | non applicabile |

L'ora di emissione delle previsioni storiche è ricostruita dalla cadenza
stimata delle corse (`config/models.toml`) e marcata come approssimata.

Le coordinate delle stazioni in `config/locations.toml` sono marcate
`verified = false` finché non vengono confermate con i metadati della fonte
delle osservazioni (passi 3 e 4).
