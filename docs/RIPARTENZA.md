# Punto di ripartenza

Aggiornato al 21 dicembre 2026. Da leggere per primo in una nuova chat.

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
- **Passo 3, regole approvate (20-21 dic):** Meteostat solo righe `isd_lite`/`metar` (niente MOSMIX né valori futuri); la pressione Meteostat è QNH (`pressure_qnh`). Pioggia dalla rete Regione Umbria solo giornaliera (24 h; 6 h sospese), punto `perugia_pioggia` = Ponte Felcino 354200. METAR OGIMET di LIRZ dal 2024 per vento e punto di rugiada. Pluviometro di Corciano 485200 tenuto così com'è (totali circa doppi delle vicine: decisione di Michele, non correggere né sostituire). Controllo qualità v1 (etichette valid/suspect/invalid, mai modificare i valori; previsioni impossibili riportate al limite fisico); regola "temperatura costante 24 h" lasciata invariata. Metriche del passo 3 solo sul 2024; il codice rifiuta i periodi chiusi (`open_until = "2025-01-01"`). Confronto tra modelli su campione comune (modelli con almeno metà delle coppie del più completo, ore in cui sono tutti presenti, minimo 3).
- **A1** gira sul PC Windows di Michele. **A2** questo repository privato. **A3** Python 3.12 + uv. **A4** Utilità di pianificazione di Windows. **A5** richieste HTTP dirette (requests). **A6** backup su disco esterno. **A7** primi passi solo su Perugia.

## Ordine di sviluppo (Fase 4)

1. ✅ Fondamenta: configurazione, store, orologio "adesso", registro esecuzioni, test anti-leakage.
2. ✅ Previsioni Open-Meteo: 11 modelli a Perugia 2024-2026 (incluso `ecmwf_ifs025`), più Ponte Felcino per la pioggia.
3. ✅ (da chiudere formalmente con Michele) Osservazioni, controllo qualità, coppie e metriche per modello a Perugia sul 2024. PR 1-9 unite in `main`.
4. Tutte le 10 località; stazione regionale per Corciano.
5. Correzione del bias e primo backtesting sul 2025.
6. Pesi dinamici e confronto con i pesi uguali.
7. Calibrazione e incertezza.
8. Test finale 2026 a metodo congelato.
9. Esercizio quotidiano: scheduler, archivio proprio, backup.
10. API, poi dashboard.

## Stato al 21 dicembre 2026

- Archivio sul PC (`D:\Desktop\meteo-engine\data`): previsioni 11 modelli; osservazioni Meteostat 16181 (2024-2026), pioggia giornaliera Regione Umbria, METAR OGIMET LIRZ 2024-2026 (165.569 righe nell'ultimo import, 0 errori). QC v1 eseguito su 404.357 osservazioni: nel 2024 nessun sospetto.
- Rapporto metriche 2024: `D:\Desktop\meteo-engine\reports\verifica-perugia-20240101-20250101.md` (generato con `uv run meteo verify --start 2024-01-01 --end 2025-01-01`). Sintesi nella cartella del progetto: `rapporti/passo3-campione-comune-2024.md`.
- Risultati principali 2024 (campione comune): ICON migliore per temperatura e rugiada fino a G4, ICON-EU per il vento fino a G4, ECMWF 0,25° migliore da G5 in poi; GEM troppo freddo (−0,7/−1,0 °C), AROME e ARPEGE troppo caldi, GFS ed ECMWF 0,25° troppo secchi; tutti sottostimano il vento. Tra i primi modelli gli intervalli al 95% spesso si sovrappongono.
- Test: 85 passati.

## Punti aperti

- Chiudere il passo 3 con Michele (presentare la sintesi e chiedere l'ok per il passo 4).
- Pressione: verifica rinviata (osservato QNH, previsto MSL). Proposta da sottoporre: scaricare `surface_pressure` da Open-Meteo e confrontare con QNH ridotto, oppure ricavare la pressione alla stazione.
- Umidità relativa senza coppie: le previsioni di umidità non sono in archivio. Da decidere se scaricarle o derivarle da temperatura e punto di rugiada.
- Pioggia 6 h sospesa (la rete Umbria pubblica solo dati giornalieri).
- Rapporto di verifica: i conteggi "previsioni escluse" e "valori riportati al limite" sono sull'intero archivio, non solo sul periodo; correzione estetica da fare.
- Ora di emissione delle previsioni storiche stimata (`issue_time_exact = false`).
- Pioggia GFS oltre 120 h: eventuale segnalazione a Open-Meteo solo con l'ok di Michele.

## Prossimo passo concreto

1. Presentare a Michele la sintesi del passo 3 (`rapporti/passo3-campione-comune-2024.md`) e chiedere l'ok per chiuderlo.
2. Proporre il piano del passo 4 (altre 9 località, osservazioni per ciascuna, stazione regionale per Corciano) con le decisioni da approvare, e la proposta sulla pressione.

## Come si lavora (pratica)

- I download reali e i comandi sull'archivio si fanno sul PC di Michele tramite Remote Control, un import alla volta. Open-Meteo ha limiti orari e giornalieri: l'import riprende da dove si è fermato (codice di uscita 3).
- Ogni PR va unita solo dopo l'ok esplicito di Michele per quella PR (scheda di decisione), non c'è un permesso permanente.
- I branch di lavoro già uniti non si riscrivono: per un nuovo lavoro si crea un nuovo branch `claude/<tema>-<numero>`.
- OGIMET: poche richieste, pause di 20 s, cache, citare la fonte.

## Cose da sapere

- I download reali vanno fatti dal PC di Michele: dall'ambiente cloud l'IP è condiviso e il limite gratuito di Open-Meteo risulta già esaurito.
- Sul PC (19 dic 2026): Git 2.56.1 in `C:\Program Files\Git\cmd`, uv 0.14.0 in `C:\Users\Michele\.local\bin`, repository in `D:\Desktop\meteo-engine` con `.venv` pronto. uv non riesce a creare il collegamento a Python in AppData\Roaming: prima dei comandi impostare in PowerShell
  `$env:Path = "C:\Users\Michele\.local\bin;C:\Program Files\Git\cmd;$env:Path"; $env:UV_PYTHON_INSTALL_DIR = "C:\Users\Michele\.uv-python"`
  (la seconda variabile andrebbe resa permanente). Python del Microsoft Store non serve: uv gestisce Python 3.12.
- L'ora di emissione delle previsioni storiche è ricostruita da cadenze **stimate** in `config/models.toml` (`issue_time_exact = false`): da confrontare con l'archivio proprio.
- Le coordinate delle stazioni in `config/locations.toml` sono `verified = false` fino ai passi 3–4.
- `data/` non è nel repository; va nel backup su disco esterno (A6).
- DuckDB 2.x: usare `con.sql(...).to_arrow_table()`.
