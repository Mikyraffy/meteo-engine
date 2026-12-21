# Punto di ripartenza

Aggiornato al 20 dicembre 2026. Da leggere per primo in una nuova chat.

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
- **E1** (20 dic) ECMWF IFS 0,25° (`ecmwf_ifs025`) aggiunto come serie separata, stessa famiglia `ecmwf`: copre i giorni 1-7 da febbraio 2024; la 9 km (`ecmwf_ifs`) ha i giorni 1-7 solo da ottobre 2025 ed entra nei pesi con 2 anni di storico. Mai cucire le due serie.
- **E2** (21 dic) Pioggia GFS oltre 120 h esclusa da metriche e pesi: dal giorno 5 i blocchi di 3 ore risultano divisi per 3 troppo spesso (totali circa un terzo del dovuto, probabile problema a monte su Open-Meteo). Regola in `config/settings.toml` `[[verification.exclude]]`; i dati restano in archivio, nulla viene modificato.
- **A1** gira sul PC Windows di Michele. **A2** questo repository privato. **A3** Python 3.12 + uv. **A4** Utilità di pianificazione di Windows. **A5** richieste HTTP dirette (requests). **A6** backup su disco esterno. **A7** primi passi solo su Perugia.

## Ordine di sviluppo (Fase 4)

1. ✅ Fondamenta: configurazione, store, orologio "adesso", registro esecuzioni, test anti-leakage.
2. 🔶 Previsioni Open-Meteo: import storico di Perugia completo per i 10 modelli iniziali (20 dic 2026, 0 errori); rapporto di completezza corretto (base = intero periodo del modello). Manca l'import di `ecmwf_ifs025`.
3. Osservazioni Meteostat, controllo qualità, coppie, metriche per modello a Perugia; verifica coordinate della stazione LIRZ.
4. Tutte le 10 località; stazione regionale per Corciano.
5. Correzione del bias e primo backtesting sul 2025.
6. Pesi dinamici e confronto con i pesi uguali.
7. Calibrazione e incertezza.
8. Test finale 2026 a metodo congelato.
9. Esercizio quotidiano: scheduler, archivio proprio, backup.
10. API, poi dashboard.

## Prossimo passo concreto

1. Sul PC di Michele, dopo le variabili qui sotto: `git pull`, `uv run pytest -q`, `uv run meteo import-history --start 2024-01-01 --model ecmwf_ifs025`, poi `uv run meteo report`.
2. Presentare a Michele il rapporto aggiornato e chiedere l'ok per il passo 3.

## Risultati dell'import (20 dic 2026)

- Completi su tutto il periodo: gfs, gem, icon_global, icon_eu, arpege, arome.
- ecmwf_ifs: giorni 1-7 solo da ottobre 2025, buchi a marzo-aprile 2026 (nulli già nella risposta di Open-Meteo).
- ukmo: giorni 1-6 completi solo ott 2025-mar 2026 e lug-dic 2026 (circa 12 mesi).
- ecmwf_aifs dal 2025-02, icon_2i dal 2025-04.
- Valori anomali: pioggia lievemente negativa (fino a -0,8 mm) su arome, arpege, aifs, icon_2i; nuvolosità GFS tra -1% e 101% (gen-giu 2024). Da gestire nel controllo qualità del passo 3.
- Formato JSON reale coerente con le fixture dei test.

## Cose da sapere

- I download reali vanno fatti dal PC di Michele: dall'ambiente cloud l'IP è condiviso e il limite gratuito di Open-Meteo risulta già esaurito.
- Sul PC (19 dic 2026): Git 2.56.1 in `C:\Program Files\Git\cmd`, uv 0.14.0 in `C:\Users\Michele\.local\bin`, repository in `D:\Desktop\meteo-engine` con `.venv` pronto. uv non riesce a creare il collegamento a Python in AppData\Roaming: prima dei comandi impostare in PowerShell
  `$env:Path = "C:\Users\Michele\.local\bin;C:\Program Files\Git\cmd;$env:Path"; $env:UV_PYTHON_INSTALL_DIR = "C:\Users\Michele\.uv-python"`
  (la seconda variabile andrebbe resa permanente). Python del Microsoft Store non serve: uv gestisce Python 3.12.
- L'ora di emissione delle previsioni storiche è ricostruita da cadenze **stimate** in `config/models.toml` (`issue_time_exact = false`): da confrontare con l'archivio proprio.
- Le coordinate delle stazioni in `config/locations.toml` sono `verified = false` fino ai passi 3–4.
- `data/` non è nel repository; va nel backup su disco esterno (A6).
- DuckDB 2.x: usare `con.sql(...).to_arrow_table()`.
