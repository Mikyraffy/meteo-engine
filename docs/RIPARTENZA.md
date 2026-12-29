# Punto di ripartenza

Aggiornato al 23 dicembre 2026. Da leggere per primo in una nuova chat.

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
- **F1-F7** (23 dic, [documento](https://claude.ai/artifact/8QSpGtBFTUL763qZ9M9snZ)): **F1** passo 3 chiuso come ACCEPTABLE. **F2** pressione osservata al livello del mare ricavata da QNH, quota e temperatura (+0,5 hPa ai QNH da METAR, troncati). **F3** umidità relativa da temperatura e rugiada, stessa formula su previsioni e osservazioni. **F4** pioggia a 6 ore solo dove i dati sono sotto l'ora. **F5** METAR OGIMET per gli 8 aeroporti, pioggia regionale a ondate: prima Milano, Bolzano, Roma, Bari; poi Bologna, Palermo, Venezia, Napoli dopo verifica di accesso e licenza. **F6** Corciano solo pioggia. **F7** origini Meteostat `ghcnh` e `dwd_poi` ammesse solo se concordano con i METAR; la pioggia `dwd_poi` MAI (segna sempre 0,0).
- **B1-B6** (24 dic, [piano del passo 5](https://claude.ai/artifact/Kez3s5PUdAUjnXw3drGXab)): **B1** 2025 aperto (`open_until = 2026-01-01`), 2026 chiuso. **B2** prova pilota su Perugia, poi tutte le località; niente si adotta sulla sola Perugia. **B3** regressione su ultimi 45 giorni più ±45 giorni dell'anno prima. **B4** memoria scelta nei mesi dispari, conferma nei mesi pari. **B5** un metodo per parametro, uguale per tutti i modelli. **B6** cambi bruschi solo segnalati (CUSUM). Dettagli dell'implementazione: anticipi 1-7 (il giorno 0 dello storico spesso non era ancora pubblicato all'ora prevista); ogni previsione usa l'ultimo stato delle 08 UTC non successivo alla sua pubblicazione; 10.000 ricampionamenti.
- **P1-P8** (24 dic, [piano del passo 6](https://claude.ai/artifact/X9wW32QmJWTX7uLMLkiTSz)): **P1** un modello ha un peso dopo 180 giorni verificati a quell'anticipo (cambia i 2 anni di D5). **P2** prudenza calcolata sui giorni utili della memoria di 90 giorni. **P3** livelli: grandezza e anticipo, poi località; stagione rimandata. **P4** tetto di famiglia = 1,5 volte la quota col solo modello migliore. **P5** riferimento: media semplice degli stessi modelli corretti. **P6** pioggia: solo evento >= 1 mm in 24 ore; quantità al passo 7. **P7** cambi bruschi: ogni modello contro gli altri, medie settimanali, soglia tarata sul 2024 (sostituisce la prima versione CUSUM). **P8** prova pilota su Perugia, poi tutte le località. La correzione usata (`[weights.correction]`) è provvisoria fino alla prova del passo 5 su tutte le località.
- **C1-C11** (24 dic, [piano del passo 7](https://claude.ai/artifact/Rxqa3gsNFn6QSbJKk4v4c8)): **C1** si parte dalla media semplice dei modelli corretti finché i pesi non superano la prova su tutte le località. **C2** finestre 90 e 365 giorni, scelta nei mesi dispari. **C3** quattro fasce di 6 ore. **C4** SciPy aggiunto. **C5** pioggia sulle 24 ore (0,1/1/5/10 mm), poi le 6 ore. **C6** 5 e 10 mm: stima comune a tutte le località, almeno 20 eventi. **C7** quantità di pioggia dopo. **C8** confini dei livelli dai mesi dispari 2025, controllati sui pari, poi fissi per il 2026. **C9** solo i declassamenti che corrispondono a errori più grandi. **C10** n0 = 10 aggiunto ai pesi. **C11** avvisi di cambio brusco tolti (sostituisce B6 e P7). Dettagli: coefficienti ristimati ogni settimana; riferimenti CRPS = ampiezza fissa e disaccordo grezzo.
- **Q1-Q9** (27 dic, [piano dell'archivio quotidiano](https://claude.ai/artifact/Mr32P6Wcao8bhVBqginfg2)): anticipati dal passo 9 solo archivio e backup. **Q1** solo archivio e backup. **Q2** Single Runs API con emissione esatta, Forecast API come riserva. **Q3** corse 00 e 12 UTC. **Q4** ora vera di pubblicazione letta a ogni avvio. **Q5** ensemble ECMWF: media e dispersione, 51 membri solo per la pioggia, corsa 00. **Q6** avvio di Windows ogni 3 ore, con recupero. **Q7** backup lanciato da Michele una volta a settimana. **Q8** controllo delle emissioni stimate su Perugia, 30 giorni. **Q9** si attiva solo a `import-history` finito.
- **A1** gira sul PC Windows di Michele. **A2** questo repository privato. **A3** Python 3.12 + uv. **A4** Utilità di pianificazione di Windows. **A5** richieste HTTP dirette (requests). **A6** backup su disco esterno. **A7** primi passi solo su Perugia.

## Ordine di sviluppo (Fase 4)

1. ✅ Fondamenta: configurazione, store, orologio "adesso", registro esecuzioni, test anti-leakage.
2. ✅ Previsioni Open-Meteo: 11 modelli a Perugia 2024-2026 (incluso `ecmwf_ifs025`), più Ponte Felcino per la pioggia.
3. ✅ Osservazioni, controllo qualità, coppie e metriche per modello a Perugia sul 2024. Chiuso il 23 dicembre come ACCEPTABLE (F1).
4. ⏳ Tutte le 10 località; stazione regionale per Corciano. In corso dal 23 dicembre.
5. ⏳ Correzione del bias e primo backtesting sul 2025: codice pronto (`meteo backtest`), prova pilota su Perugia fatta il 24 dicembre; manca la prova su tutte le località.
6. ⏳ Pesi dinamici e confronto con i pesi uguali: codice pronto (`meteo weights`), prova pilota su Perugia fatta il 24 dicembre; manca la prova su tutte le località.
7. ⏳ Calibrazione e incertezza: codice pronto (`meteo intervals`), prova pilota su Perugia fatta il 24 dicembre; manca la prova su tutte le località.
8. Test finale 2026 a metodo congelato.
9. ⏳ Esercizio quotidiano: archivio proprio e backup anticipati (codice pronto, da provare sul PC); previsione quotidiana e rapporto settimanale dopo il passo 8.
10. API, poi dashboard.

## Stato al 21 dicembre 2026

- Archivio sul PC (`D:\Desktop\meteo-engine\data`): previsioni 11 modelli; osservazioni Meteostat 16181 (2024-2026), pioggia giornaliera Regione Umbria, METAR OGIMET LIRZ 2024-2026 (165.569 righe nell'ultimo import, 0 errori). QC v1 eseguito su 404.357 osservazioni: nel 2024 nessun sospetto.
- Rapporto metriche 2024: `D:\Desktop\meteo-engine\reports\verifica-perugia-20240101-20250101.md` (generato con `uv run meteo verify --start 2024-01-01 --end 2025-01-01`). Sintesi nella cartella del progetto: `rapporti/passo3-campione-comune-2024.md`.
- Risultati principali 2024 (campione comune): ICON migliore per temperatura e rugiada fino a G4, ICON-EU per il vento fino a G4, ECMWF 0,25° migliore da G5 in poi; GEM troppo freddo (−0,7/−1,0 °C), AROME e ARPEGE troppo caldi, GFS ed ECMWF 0,25° troppo secchi; tutti sottostimano il vento. Tra i primi modelli gli intervalli al 95% spesso si sovrappongono.
- Test: 85 passati.

## Punti aperti

- Pioggia 6 h sospesa in Umbria (solo dati giornalieri).
- Coordinate e quote degli 8 aeroporti da confermare con WMO OSCAR (`verified = false`). La quota di Bolzano in Meteostat (1459 m) è errata: si usa 240 m.
- Pioggia di Venezia, Napoli e Palermo: NON verificata per decisione di Michele (F9, 24 dic): niente account MeteoHub.
- Roma, pioggia: Tor Vergata ha 273 giorni completi nel 2024 (quasi nulla tra metà gennaio e l'inizio di aprile) e 362 nel 2025; il 2026 non è ancora pubblicato.
- Milano: pioggia di marzo-maggio 2026 non ancora pubblicata nei due dataset regionali.
- Ora di emissione delle previsioni storiche stimata (`issue_time_exact = false`).
- Pioggia GFS oltre 120 h: eventuale segnalazione a Open-Meteo solo con l'ok di Michele.

## Osservazioni Meteostat nelle altre città (misurate il 23 dicembre 2026)

- Con `isd_lite` e `metar` la temperatura 2024 è completa al 95-100% (Bolzano 82%); nel 2026 è quasi vuota in 6 aeroporti su 8, dove i dati arrivano da `ghcnh` o `dwd_poi`.
- La pressione è QNH per `metar` (troncata all'hPa), `isd_lite` e `ghcnh` (con decimali): lo mostra il confronto tra ore vicine a Bolzano, Roma e Napoli. anche `dwd_poi` è QNH (0,45 hPa sopra il METAR, che è troncato).
- **F7, esito (24 dic, approvato da Michele)**: `ghcnh` e `dwd_poi` ammesse per temperatura, umidità, velocità del vento e pressione (accordo con i METAR in almeno il 98,6% delle ore); escluse per direzione del vento, pioggia e nuvolosità.

## Pluviometri della seconda ondata (controllati il 23 dicembre 2026)

- **Milano**: ARPA Lombardia (CC0), Lambrate 2006, 10 minuti. 346 giorni completi nel 2024 (1.610 mm), 355 nel 2025. Juvara è più vicino a Linate ma nel 2024 segna circa un quarto in meno delle stazioni attorno.
- **Bolzano**: Provincia (CC0), 83200MS, 5 minuti. 365 giorni completi nel 2024 (813 mm) e nel 2025 (676 mm).
- **Bari**: ARPA Puglia (CC BY). La stazione prevista, Corso Trieste, è guasta (55 mm in tutto il 2024). Carbonara (rete RRQA, id 16) segna 0 mm a settembre e ottobre 2024 e manca a novembre. Scelta approvata (F8): Molfetta (RRQA, id 21), a 14,7 km dall'aeroporto, oraria (ora solare, UTC+1), 361 giorni completi nel 2024 e 360 nel 2025 usando solo i valori con codice 1 (corretto), non i ricostruiti; più asciutta delle vicine (283 mm nel 2024).
- **Roma**: i CSV della Regione Lazio non hanno coordinate e vari mesi del 2024 danno errore 500. Scelta approvata (F8): ARPA Lazio, rete micrometeorologica, Tor Vergata AL001 (41,84153, 12,64792, 104 m; 6,5 km da Ciampino), ogni 30 minuti, CC BY, un file per anno 2013-2025 su `www.arpalazio.it`. Il minuto `60` è l'ora piena successiva. 
- **Bologna**: Arpae (CC BY 4.0), Bologna idrografico, 6 km dall'aeroporto, 15 minuti, un file al mese. 365 giorni completi nel 2024 (1.039 mm) e 364 nel 2025.
- **Venezia, Napoli, Palermo** (F9, non approvata: Michele non vuole creare un account): [MeteoHub](https://meteohub.agenziaitaliameteo.it) di ItaliaMeteo, reti regionali della Protezione Civile, CC BY 4.0, dati a 1-5 minuti. Archivio dichiarato da ottobre 2020 (da un inventario di terzi, non ancora provato): serve un account gratuito con l'archivio abilitato; senza account solo gli ultimi 10 giorni. Pluviometri vicini attivi il 23/12/2026: Zuccarello (4,1 km da Venezia Tessera), Napoli Capodimonte (5,3 km), Partinico SIAS (12,3 km da Punta Raisi) e Torretta (13,6 km). Può coprire anche i vuoti di Roma.
- L'orario di Bari e Roma indica la fine dell'intervallo in ora solare: verificato con il baricentro della radiazione nei giorni sereni.

## Prova pilota del passo 5: Perugia 2025 (24 dicembre 2026)

Mesi di conferma (pari), anticipo 1-7, 11 modelli. Non basta per adottare un metodo (B2).

| Grandezza | Metodo che supera la prova | MAE prima | MAE dopo |
| --- | --- | --- | --- |
| Temperatura (°C) | media mobile 0,05 | 1,877 | 1,730 |
| Punto di rugiada (°C) | media mobile 0,05 | 1,826 | 1,743 |
| Pressione (hPa) | regressione | 1,464 | 1,366 |
| Vento (m/s) | regressione | 1,359 | 1,194 |
| Umidità (%), ricalcolata | - | 9,166 | 8,674 |

- Sulla media semplice dei modelli il guadagno è netto per vento (circa 10-16% fino al giorno 5) e pressione (dal 21% al giorno 1 al 3% al giorno 5); per temperatura non è dimostrato, per rugiada e umidità è quasi nullo.
- Peggiorano 29 strati su 281, di cui 16 di `ecmwf_ifs` (storico corto).
- La carta CUSUM dà 212 segnalazioni: troppe, così non è utile. Causa probabile (da verificare): errori correlati da un giorno all'altro. Ogni modifica va proposta a Michele.

## Prova pilota del passo 6: Perugia 2025 (24 dicembre 2026)

Mesi di conferma, anticipo 1-7, modelli corretti. Non basta per adottare i pesi (P8).

| Grandezza | Solo `ecmwf_ifs025` | Miglior modello recente | Media semplice | Pesi dinamici |
| --- | --- | --- | --- | --- |
| Temperatura (MAE, °C) | 1,664 | 1,644 | 1,495 | 1,487 |
| Punto di rugiada (MAE, °C) | 1,684 | 1,628 | 1,459 | 1,443 |
| Pressione (MAE, hPa) | 1,401 | 1,323 | 1,237 | 1,226 |
| Umidità (MAE, %) | 8,349 | 8,328 | 7,492 | 7,407 |
| Vento (MAE, m/s) | 1,191 | 1,159 | 1,137 | 1,138 |
| Direzione (errore angolare, °) | 48,151 | 40,894 | 38,712 | 38,525 |
| Pioggia >= 1 mm in 24 h (Brier) | 0,204 | 0,203 | 0,128 | 0,128 |

- Il guadagno grande viene dal combinare i modelli; i pesi aggiungono circa l'1% o meno, nulla per vento e pioggia. Superano la prova 12 casi su 49 (grandezza x anticipo).
- Per la pioggia il confronto con un modello singolo non è alla pari: il singolo dà solo sì o no.
- n0 scelto = 30, il valore più basso provato (120 per la pioggia): aggiunto 10 con C10: guadagno quasi nullo, non serve scendere oltre.
- Cambi bruschi: nessun avviso, ma in una simulazione la segnalazione trovava quasi solo cambi di circa 4 °C: tolta con C11.

## Prova pilota del passo 7: Perugia 2025 (24 dicembre 2026)

Commit 5393985, scelte nei mesi dispari, risultati nei mesi pari, centro = media semplice dei modelli corretti (C1). Una sola località: niente si adotta.

| Grandezza | Finestra | CRPS grezzo | CRPS ampiezza fissa | CRPS ampiezza variabile | Copertura dell'80% | Copertura senza calibrazione |
| --- | --- | --- | --- | --- | --- | --- |
| Temperatura | 365 gg | 1,112 | 1,096 | 1,087 | 78,5% | 63,6% |
| Punto di rugiada | 365 gg | 1,065 | 1,045 | 1,038 | 79,4% | 70,5% |
| Pressione | 365 gg | 0,917 | 0,905 | 0,890 | 81,6% | 63,4% |
| Vento | 90 gg | 0,936 | 0,810 | 0,804 | 80,4% | 30,1% |

- L'ampiezza variabile supera la prova per tutte e quattro, ma sull'ampiezza fissa guadagna meno del 2%. Copertura tra 77,4% e 83,7% a ogni anticipo.
- Pioggia nelle 24 ore (Brier calibrato contro quota di modelli e frequenza storica): 0,1 mm 0,157 contro 0,195 e 0,233, migliora su entrambe; 1 mm 0,101 contro 0,112 e 0,174, 5 mm 0,068 contro 0,079 e 0,108, dimostrato solo sulla frequenza; 10 mm 0,054 contro 0,064 e 0,052, non batte la frequenza (solo 8 giorni).
- Livelli: l'errore cresce da ALTA a MOLTO BASSA per temperatura (0,99-2,13 °C), rugiada (0,93-2,13 °C), pressione (0,46-2,49 hPa) e vento (0,76-1,59 m/s). Pioggia non determinata: ALTA e BUONA invertite di poco (0,03 e 0,02).
- Declassamento per modelli in disaccordo: provato per temperatura e vento, non per rugiada, pressione e pioggia. "Mancano modelli" non è mai scattato: non valutabile.
- Pesi ripetuti con n0 = 10: scelto ovunque tranne la pioggia (120), guadagno su 30 quasi nullo; stessi 12 casi su 49. La temperatura sull'insieme degli anticipi passa da p 0,026 a p 0,056: non dimostrato.

## Archivio quotidiano (27 dicembre 2026)

- Comandi: `meteo update` (corse mancanti), `meteo archive` (rapporto), `meteo issue-check` (Q8), `meteo backup --to <cartella>`. Avvio automatico: `scripts/attiva-archivio.ps1`, da lanciare una volta.
- Tabella separata `forecast_runs`: le prove sullo storico leggono solo `forecasts` e non vedono doppioni. Ore di pubblicazione in `run_availability`.
- Un solo download alla volta (blocco in `data/state/download.lock`, codice di uscita 5 se occupato). L'import avviato con un commit precedente a questo NON conosce il blocco.
- Mai provato con le vere API delle singole corse e dell'ensemble: dal cloud il limite condiviso è esaurito. Nomi delle variabili di dispersione e disponibilità di ogni modello da confermare sul PC; i modelli senza singole corse vanno in `fallback_models`.
- AROME non copre Napoli: Open-Meteo risponde "No data is available for this location" per tutti i 36 mesi, quindi lì i modelli sono 10 (Bari e Palermo da verificare). L'archivio quotidiano segna quel punto come fuori dominio, salva gli altri e chiude la corsa; se nessun punto ha dati, la corsa resta mancante e si richiede.
- Prima lettura dei ritardi di pubblicazione (27 dic, UNA sola corsa per modello), ore reali contro stima: ICON 6,7 contro 4; GFS 6,8 contro 5; UKMO 7,2 contro 6; AROME 4,0 contro 3; GEM 5,9 contro 5; ICON-2I 2,0 contro 5; ARPEGE 4,0 contro 5; ICON-EU 3,0 contro 4; ECMWF 6,6-7,1 contro 7; AIFS 5,6 contro 7. Le stime in `models.toml` NON sono state cambiate: servono più letture e l'ok di Michele.

## Prossimo passo concreto

1. Sul PC, un import alla volta: `import-observations`, `import-metar`, `qc`, poi `import-history` (circa 5 giorni di limiti Open-Meteo per gli 8 aeroporti e Corciano).
2. Dopo `import-history`: rieseguire `import-observations` (rilegge i file con le origini F7) e `qc`.
3. Pioggia di Milano, Bolzano, Bologna, Roma e Bari: codice pronto (`import-rain`, accumuli 6 e 24 ore), da eseguire sul PC con `import-history` per i cinque nuovi punti.
4. `verify` sul 2024 per tutti i siti e rapporto del passo 4.
5. Archivio quotidiano: `meteo update` di prova, `meteo issue-check`, poi `scripts/attiva-archivio.ps1`; primo backup quando c'è il disco.
6. Ripetere `meteo backtest` su Perugia dopo la rilettura Meteostat, poi su tutti i siti con osservazioni orarie (`--site` ripetuto), e proporre l'adozione. Poi lo stesso con `meteo weights` (include Corciano per la pioggia) e con `meteo intervals`.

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
- `data/` non è nel repository; va nel backup su disco esterno (A6).
- DuckDB 2.x: usare `con.sql(...).to_arrow_table()`.
