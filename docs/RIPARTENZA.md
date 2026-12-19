# Punto di ripartenza

Aggiornato al 19 dicembre 2026. Da leggere per primo in una nuova chat.

## Regole del progetto

- Lavoro per fasi. Ogni scelta strutturale, metodologica o che introduce dipendenze va proposta a Michele con alternative e raccomandazione motivata, e si attende la sua approvazione.
- Costi zero; nessun servizio a pagamento senza proposta.
- Prima la scienza, poi gli algoritmi, poi il software, solo alla fine l'interfaccia.
- Non inventare dati; dichiarare l'incertezza; non dichiarare miglioramenti senza prove statistiche.
- Ogni passo di sviluppo ha i suoi test e un rapporto; si passa al successivo con l'ok di Michele.

## Documenti di progetto (Claude Docs)

| Fase | Documento | Stato |
| --- | --- | --- |
| 1. Fattibilità e fonti | https://claude.ai/artifact/H6LeYwEyuFqgQAki2pnn66 | Decisioni D1–D8 approvate |
| 2. Progettazione scientifica | https://claude.ai/artifact/MnQ77jzxupPADQCdmJJ2LG | Decisioni S1–S8 approvate |
| 3. Progettazione software | https://claude.ai/artifact/6sGxU3GNyV8FaGwSmXwueZ | Decisioni A1–A7 approvate |

## Decisioni approvate (sintesi)

- **D1** uso personale non commerciale (Open-Meteo gratuito), con possibile passaggio al commerciale.
- **D2** località: Perugia, Corciano (PG), Milano, Bolzano, Venezia, Bologna, Roma, Napoli, Bari, Palermo.
- **D3** osservazioni: Meteostat per partire, poi reti regionali (Umbria per Corciano).
- **D4** previsioni da Open-Meteo; download diretti ECMWF/DWD/NOAA come riserva.
- **D5** modelli: ECMWF IFS e AIFS, GFS, ICON globale ed EU, ICON-2I, GEM, ARPEGE, AROME, UKMO; nei pesi solo con almeno 2 anni di storico.
- **D6** parametri v1: temperatura, punto di rugiada/umidità, pioggia, vento e direzione, pressione, nuvolosità.
- **D7** metodo a gradini: correzione bias, poi pesi dinamici, poi calibrazione EMOS; ML solo se dimostrato utile.
- **D8** Python + DuckDB/Parquet in locale.
- **S1** previsione alle coordinate e quota della stazione.
- **S2** bias con media mobile esponenziale; regressione lineare come concorrente in validazione.
- **S3** pesi inverso dell'errore con restringimento verso il livello superiore; pesi con covarianza solo come confronto.
- **S4** tetto al peso delle famiglie di modelli imparentati.
- **S5** EMOS gaussiano/troncato, logistica per la pioggia, gamma censurata come gradino successivo.
- **S6** classi di affidabilità per quintili dell'intervallo calibrato; soglie fisse solo come fallback.
- **S7** 2024 avvio, 2025 validazione, 2026 test chiuso, dal 2027 verifica in tempo reale.
- **S8** pioggia verificata su accumuli 6 h e 24 h.
- **A1** gira sul PC Windows di Michele. **A2** questo repository privato. **A3** Python 3.12 + uv. **A4** Utilità di pianificazione di Windows. **A5** richieste HTTP dirette (requests). **A6** backup su disco esterno. **A7** primi passi solo su Perugia.

## Ordine di sviluppo (Fase 4)

1. ✅ Fondamenta: configurazione, store, orologio "adesso", registro esecuzioni, test anti-leakage.
2. 🔶 Previsioni Open-Meteo: codice fatto e testato (49 test); **import reale dello storico di Perugia in corso sul PC di Michele**, poi rapporto di completezza.
3. Osservazioni Meteostat, controllo qualità, coppie, metriche per modello a Perugia; verifica coordinate della stazione LIRZ.
4. Tutte le 10 località; stazione regionale per Corciano.
5. Correzione del bias e primo backtesting sul 2025.
6. Pesi dinamici e confronto con i pesi uguali.
7. Calibrazione e incertezza.
8. Test finale 2026 a metodo congelato.
9. Esercizio quotidiano: scheduler, archivio proprio, backup.
10. API, poi dashboard.

## Prossimo passo concreto

1. Sul PC di Michele (cartella `D:\Desktop\meteo-engine`), dopo le variabili qui sotto: `git pull`, `uv sync`, `uv run pytest -q`, `uv run meteo import-history --start 2024-01-01` (se esce con codice 3 per il limite orario, rilanciare dopo un'ora: riprende da solo), poi `uv run meteo report`.
2. Leggere `reports/completezza-perugia.md` e confrontare il formato reale delle risposte con le fixture sintetiche dei test (`tests/om_fixtures.py`); se diverso, correggere l'adattatore.
3. Presentare il rapporto a Michele e chiedere l'ok per il passo 3.

## Cose da sapere

- I download reali vanno fatti dal PC di Michele: dall'ambiente cloud l'IP è condiviso e il limite gratuito di Open-Meteo risulta già esaurito.
- Sul PC (19 dic 2026): Git 2.56.1 in `C:\Program Files\Git\cmd`, uv 0.14.0 in `C:\Users\Michele\.local\bin`, repository in `D:\Desktop\meteo-engine` con `.venv` pronto. uv non riesce a creare il collegamento a Python in AppData\Roaming: prima dei comandi impostare in PowerShell
  `$env:Path = "C:\Users\Michele\.local\bin;C:\Program Files\Git\cmd;$env:Path"; $env:UV_PYTHON_INSTALL_DIR = "C:\Users\Michele\.uv-python"`
  (la seconda variabile andrebbe resa permanente). Python del Microsoft Store non serve: uv gestisce Python 3.12.
- L'ora di emissione delle previsioni storiche è ricostruita da cadenze **stimate** in `config/models.toml` (`issue_time_exact = false`): da confrontare con l'archivio proprio.
- Le coordinate delle stazioni in `config/locations.toml` sono `verified = false` fino ai passi 3–4.
- `data/` non è nel repository; va nel backup su disco esterno (A6).
- DuckDB 2.x: usare `con.sql(...).to_arrow_table()`.
