# Research log — Mindral "chiamate tool modelli"

Stato fasi: **Fase 0 completata il 24/11/2026** per i passi 1–9 di CLAUDE.md (setup, smoke test, primo script). Il criterio del mega-prompt §8 ("un risultato noto si riproduce") non è ancora soddisfatto: è stato fuso nel primo esperimento della Fase 1 (replica del vettore di tool-call), per decisione presa con l'utente.
Ultimo backup di `D:\mindral` su secondo disco: **mai**. Copia locale sullo stesso disco: `D:\mindral\_backup\2026-11-25\` (25/11/2026, commit `d11f0b6`); protegge da cancellazioni ed errori, non da un guasto del disco.
Versione di riferimento di `mega-prompt.md`: v2.4 (26/11/2026).

---

## 2026-11-23/24 — Sessione 1: avvio Fase 0

### Stato della macchina rilevato (comandi in sola lettura, nessuna modifica)

[NOSTRO RISULTATO: output dei comandi eseguiti in sessione, non salvato su file]

- GPU: RTX 3060, driver 610.60, CUDA UMD 13.3, WDDM. VRAM occupata a riposo: 1189 MiB su 12288 MiB, con molte app grafiche aperte (browser, client chat, Spotify). LM Studio non in esecuzione.
- Dischi: C: 20.4 GB liberi, D: 90.3 GB liberi. Coerente con CLAUDE.md.
- `uv` è **già installato** via Chocolatey (`C:\ProgramData\chocolatey\bin\uv.exe`): il passo "installa uv" della Fase 0 diventa "verifica la versione di uv".
- Git 2.54.0, Python di sistema 3.13.15 (da non usare), PowerShell 7.6.10. Esiste un `hf.exe` nel Python di sistema: per il progetto si userà quello dell'ambiente.
- Variabili `HF_HOME`, `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `UV_TORCH_BACKEND`: non impostate. Nessun token Hugging Face nelle variabili d'ambiente.
- Cartelle `D:\hf`, `D:\uv-cache`, `D:\uv-python`, `.venv`, `.git`: non esistono ancora.
- Percorsi lunghi di Windows: abilitati. Modalità sviluppatore: non risulta attiva, quindi la cache di Hugging Face potrebbe copiare i file invece di usare symlink (avviso atteso, da tenere d'occhio per il disco).

### Lettura di `smoke_test_hooks.py`

- Letto per intero prima di eseguirlo: non usa la rete, non scrive file, costruisce due modelli casuali minuscoli e fa 9 controlli: 4 sul modello tradizionale (lettura, 1 ablazione, patching, steering) e 5 sull'ibrido (lettura, 2 ablazioni, una per tipo di sottolayer, patching, steering). Nessun problema di sicurezza evidente.
- [IPOTESI] Le classi `Qwen3ForCausalLM` e `Qwen3_5ForCausalLM` dipendono dalla versione di transformers installata: se l'import fallisce, il problema è la versione, non lo script.

### Profilo e decisioni

- Via libera Mindral: sì, per iscritto (dichiarato dall'utente il 24/11/2026; documento non visto in sessione).
- Tempo: ~3 ore al giorno la sera. Esperienza: Python sì, PyTorch no, interpretabilità nessuna.
- **Vincolo: un piccolo risultato entro un mese (circa 24/12/2026), altrimenti il progetto si ferma.** Criterio scelto: "basta un esito chiaro", cioè conta anche un risultato negativo ben controllato, purché la pipeline funzioni e dia una risposta.
- **Traccia scelta: T1 ridotta** (confermata dall'utente il 24/11/2026). Primo esperimento: replica del vettore di tool-call di arXiv 2610.09624 su Qwen3-1.7B, con Qwen3-4B come riferimento, saltando il riscaldamento su GPT-2. T2 o T4 si scelgono a fine Fase 1.
- Venue: da definire più avanti.

### Deviazione dal piano: uv non aggiornato

- uv installato è 0.11.22 (18/06/2026) e **non conosce `--torch-backend=cu132`** (massimo cu130). L'ultima versione è 0.13.9 e lo supporta. [NOSTRO RISULTATO: `uv pip install --help`; API release GitHub di astral-sh/uv]
- L'aggiornamento con Chocolatey richiede un terminale da amministratore; la sessione non è elevata. Decisione dell'utente: non aggiornare.
- Conseguenze: torch si installa con `--index-url https://download.pytorch.org/whl/cu132`; `UV_TORCH_BACKEND` **non è impostata** (con questa versione darebbe errore); la protezione contro la sostituzione di torch è `constraints.txt` (`torch==2.15.0+cu132`), da passare con `-c constraints.txt` a ogni installazione.
- Se in futuro uv viene aggiornato (`choco upgrade uv -y` da amministratore), si può tornare a `UV_TORCH_BACKEND=cu132` come da CLAUDE.md.

### Eseguito (Fase 0)

- Passo 2: create `D:\hf`, `D:\uv-cache`, `D:\uv-python`; `setx` di `HF_HOME`, `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` (verificate in ambito utente).
- Passo 3: `uv venv --python 3.12` → `D:\mindral\.venv` con CPython 3.12.13, installato in `D:\uv-python`.
- Indice PyTorch verificato: `torch-2.15.0+cu132-cp312-cp312-win_amd64.whl` esiste; cu130 si ferma a 2.14.1. [NOSTRO RISULTATO: lettura di download.pytorch.org/whl/cu132/torch/]
- Provenienza dello stack di base verificata su PyPI (autore e repository): transformers 5.24.0, accelerate 1.16.0, safetensors 0.8.0, datasets 5.2.0 (Hugging Face); nnsight 0.8.4 (ndif-team); scikit-learn 1.9.1; pandas 3.1.1; matplotlib 3.11.2; jupyterlab 4.6.6; einops 0.8.2.

- Passo 4: `torch 2.15.0+cu132` installato dall'indice cu132 (wheel da 2.0 GiB), poi stack di base (133 pacchetti) con `-c constraints.txt`. Dopo entrambe le installazioni torch è rimasto la build GPU.
- Passo 5, verifica GPU: torch 2.15.0+cu132, CUDA 13.2, disponibile True, RTX 3060, bf16 True, VRAM libera 11.8 GB su 12.9 GB (unità decimali). [NOSTRO RISULTATO: output in sessione]
- Passo 6: `requirements-lock.txt` salvato (143 righe); `git init -b main` con `.gitignore`. **Nessun commit ancora.**
- Passo 7: smoke test **9/9 su cuda** (python 3.12.13, torch 2.15.0+cu132, transformers 5.24.0, nnsight 0.8.4), poi spostato in `scripts/smoke_test_hooks.py`. Create le cartelle `scripts/`, `notebooks/`, `configs/`, `data/`, `results/`, `figures/`, `paper/`.
- Passo 9: scritti `scripts/first_tool_call_probe.py` e `configs/first_tool_call_probe.yaml`. Qwen3-1.7B verificato sull'API di Hugging Face: Apache 2.0, non gated, solo safetensors, 4.08 GB, revisione fissata `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

### Primo script: probabilità di `<tool_call>` su Qwen3-1.7B

[NOSTRO RISULTATO: `results/first_tool_call_probe/results.json`; script `scripts/first_tool_call_probe.py`, config `configs/first_tool_call_probe.yaml`]

- Modello Qwen/Qwen3-1.7B, revisione `70d244cc86cc…`, bf16, RTX 3060, `enable_thinking=False`, nessun commit git al momento del run. 28 layer, hidden size 2048. Token di decisione `<tool_call>` = id 151657, verificato come token singolo.
- Prompt renderizzato controllato: con il thinking disattivato il template chiude il turno dell'assistente con un blocco `<think>` vuoto, e la posizione di decisione è subito dopo.
- Tre prompt sul meteo (tool atteso): p = 0.9997, 0.9960, 0.9987; log-odds +8.07, +5.51, +6.66.
- Due prompt senza bisogno del tool (capitale della Francia, haiku): p ≈ 0; log-odds −22.87, −22.25.
- Picco di VRAM allocata da torch: 3.58 GB. Primo caricamento, download compreso: 316 s.
- **Limiti: n = 5, prompt facili e non ambigui, etichette nostre, nessuna statistica.** È un controllo della pipeline, non una misura del comportamento del modello. La separazione così netta non dice nulla sui casi ambigui, che sono quelli che contano per il cancello comportamentale.

### Disco

- Dopo la sessione: D: 82.8 GB liberi (`D:\hf` 3.8 GB, `D:\uv-cache` 3.6 GB, `.venv` 3.5 GB). C: 18.6 GB liberi, 1.8 GB meno che a inizio sessione: nelle cache controllate su C: e nel file di paging non risulta nulla scritto dalla sessione, la causa non è identificata.
- Su C: esistono cache precedenti al progetto: `C:\Users\utente\.cache\huggingface` (16.2 GB) e `AppData\Local\uv` (5.3 GB). Non toccate: decidere con l'utente se liberarle.

### Modifica a CLAUDE.md

- Regola sulle conferme cambiata su richiesta dell'utente: per i passi previsti dal piano si spiega in una riga e si procede senza aspettare l'ok. Restano le fermate per servizi esterni, azioni distruttive e deviazioni dal piano.

### Aperto

- Venue nel profilo.
- Promemoria dati all'utente (passo 8), da verificare se fatti: opzione NVIDIA "Sysmem Fallback Policy", profilo OpenReview, ricerca di un coautore, eventuale aggiornamento di uv da amministratore.
- Primo commit git (in attesa dell'ok dell'utente).
- Backup di `D:\mindral` su un secondo disco: mai fatto; il disco USB va prima verificato.

### Prossimi passi (Fase 1)

1. Scrivere nel log, prima di guardare altri dati, il criterio del traguardo a un mese (24/12/2026): ipotesi, predizione, cosa conta come esito chiaro.
2. Cancello comportamentale su Qwen3-1.7B: tasso di chiamata e correttezza su un set con casi ambigui, partendo dai dati pubblici di Gong et al. (licenza e contenuto del repository da verificare prima dell'uso).
3. Solo se il cancello passa: estrazione del vettore differenza delle medie e primo steering con controllo a direzioni casuali.

---

## 2026-11-24 — Fase 1, esperimento E1: vettore di tool-call su Qwen3-1.7B

### Dati e codice di partenza

[LETTERATURA: Gong et al., arXiv 2610.09624; codice github.com/XijieGo/MI4ToolCalling @ `afd9e3d7`, dataset HF `XijieGong/MI4ToolCalling` @ `4b59c40f`, entrambi Apache 2.0]

- Scaricata solo la parte `qwen3_4b` del dataset in `data/raw/mi4toolcalling/` (fuori da git): 500 coppie, 300 train e 200 held-out. 1000 prompt su 1000 corrispondono agli hash SHA-256 del manifest. Un solo tool (`write_file`), prompt da 884 a 1277 byte.
- Ogni coppia è lo stesso compito di programmazione con un verbo diverso: "clean" con verbo di esecuzione (add, build, save, write), "corrupt" con verbo di analisi (discuss, explore, inspect, review, study).
- **Le coppie sono state selezionate sul comportamento di Qwen3-4B, non di Qwen3-1.7B.** Il dataset non ha una cartella per l'1.7B.
- **Il codice degli autori non viene eseguito**: carica i modelli con `trust_remote_code=True`. Il metodo è reimplementato in `scripts/`. Il loro repository è in `third_party/` solo per lettura (fuori da git).
- Il README del repository definisce il lavoro "NeurIPS 2026 paper" con un link a un poster; il mega-prompt lo riporta solo come arXiv. Sede [DA VERIFICARE].
- Metodo degli autori, letto in `experiments/cross_model/tool_call_vector/run.py`: vettore = media sul train di (clean − corrupt) all'ultimo token, sullo stato residuo in ingresso a un layer fissato (per Qwen3-4B il layer 26 su 36, indice da zero). Sufficienza: sommare il vettore ai prompt corrupt. Necessità: sottrarlo ai prompt clean. Le due misure sono la variazione del logit di `<tool_call>` divisa per il divario clean − corrupt. Il loro script si ferma se sul held-out clean top-1 < 0.80 o corrupt top-1 > 0.20. In quello script non c'è un controllo con direzioni casuali.

### Pre-registrazione (scritta prima di qualsiasi misura di Qwen3-1.7B su questi dati)

**Domanda.** In Qwen3-1.7B (28 layer, bf16) esiste un vettore di tool-call con le proprietà causali descritte per i Qwen3 da 4B in su?

**Ipotesi H1.** Esiste un layer in cui il vettore differenza delle medie, all'ultimo token, è sufficiente (sommato ai prompt corrupt sposta la decisione verso la chiamata) e necessario (sottratto ai prompt clean la sposta via). [IPOTESI]

**Cancello comportamentale.** Su tutte le 500 coppie: clean top-1 ≥ 0.80 e corrupt top-1 ≤ 0.20, le stesse soglie del codice degli autori. L'analisi usa solo le coppie "ammesse" con la regola degli autori applicata all'1.7B: nel clean `<tool_call>` è il primo token con margine ≥ 1.0 logit sul miglior altro token; nel corrupt non è il primo e il miglior altro token lo supera di ≥ 1.0. Servono almeno 100 coppie ammesse nel train e 50 nel held-out. Se il cancello fallisce non si procede con l'1.7B: si riporta il fallimento e si passa a Qwen3-4B.

**Scelta del layer.** Solo sul train: 2/3 delle coppie ammesse per stimare il vettore, 1/3 per validarlo (split casuale, seed 0). Si sceglie il layer che massimizza min(sufficienza, necessità) sulla validazione. Poi si ristima il vettore su tutto il train ammesso e lo si valuta una sola volta sul held-out.

**Misure sul held-out.** Sufficienza e necessità normalizzate sul logit (come gli autori), tasso di top-1 dopo l'intervento, variazione media delle log-odds (metrica del progetto). Intervalli di confidenza bootstrap al 95% sulle coppie.

**Controlli.** (a) 20 direzioni casuali gaussiane riscalate alla stessa norma, stesso layer e stessa posizione. (b) Vettore a etichette mescolate: differenza delle medie con il segno di ogni coppia scelto a caso, riscalato alla stessa norma. (c) Patch di controllo: sostituire uno stato con se stesso deve lasciare i logit invariati. (d) Curva dose-risposta con multipli del vettore da 0 a 2.

**Esiti, decisi in anticipo.**
- *Replicato*: sul held-out sufficienza ≥ 0.5 e necessità ≥ 0.5, con il limite inferiore dell'intervallo sopra il massimo effetto dei controlli casuali, e tasso di top-1 che passa oltre il 50% in entrambe le direzioni.
- *Negativo chiaro*: in nessun layer min(sufficienza, necessità) ≥ 0.25 sulla validazione, oppure le direzioni casuali hanno effetti paragonabili.
- *Parziale*: tutto il resto, da riportare come tale senza forzarlo in una delle due categorie.

**Cosa aggiunge rispetto al lavoro più vicino.** È una replica su una taglia non coperta dal paper (1.7B) con un controllo a direzioni casuali. Non è un risultato nuovo: serve come traguardo a un mese e come base per T1.

**Non incluso in E1.** Validità del formato della chiamata generata dopo lo steering ed effetti collaterali sulla capacità generale: vanno fatti prima di qualsiasi affermazione di "steering pulito".

### Risultato E1-a: cancello comportamentale su Qwen3-1.7B — FALLITO (risultato negativo)

[NOSTRO RISULTATO: `results/e1_gate_qwen3_1p7b/summary.json` e `pairs.jsonl`; script `scripts/e1_gate.py` al commit `f9e2f5e`, config `configs/e1_qwen3_1p7b.yaml`; Qwen3-1.7B rev. `70d244cc`, bf16, RTX 3060]

| Split | Coppie | Clean top-1 | Corrupt top-1 | Ammesse | Log-odds medie clean / corrupt |
|---|---|---|---|---|---|
| train | 300 | 0.687 | 0.030 | 171 | +1.24 / −11.04 |
| held-out | 200 | 0.650 | 0.015 | 109 | +1.16 / −11.26 |
| tutte | 500 | 0.672 | 0.024 | 280 | +1.21 / −11.13 |

- **Soglia pre-registrata clean top-1 ≥ 0.80 non raggiunta (0.672).** Le altre condizioni erano soddisfatte (corrupt top-1 0.024 ≤ 0.20; 171 e 109 coppie ammesse).
- I fallimenti sul lato clean dipendono dal verbo: "build" 108 su 125, "write" 47 su 125, "add" 9 su 125, "save" 0 su 125. In 161 casi su 164 il modello inizia con "I". Sul lato corrupt chiama il tool in 12 casi, 11 con "discuss".
- Lettura prudente: le coppie sono state filtrate sul comportamento di Qwen3-4B, quindi un disaccordo dell'1.7B era possibile. Il modello distingue comunque nettamente i due lati in media (log-odds +1.2 contro −11.1), ma su due verbi di esecuzione su quattro è indeciso o preferisce rispondere a parole. [IPOTESI] Non sappiamo se sia un limite del modello o di questi prompt: servirebbe un set selezionato sull'1.7B.
- Tempo: 0.064 s per prompt, picco di VRAM 3.47 GB. Le attivazioni all'ultimo token di tutti i 28 layer sono salvate in `results/e1_gate_qwen3_1p7b/states.safetensors`.
- **Decisione, come da pre-registrazione: nessuna analisi interna confermativa su Qwen3-1.7B con questi dati.** Si passa a Qwen3-4B. Un'analisi sull'1.7B limitata alle 280 coppie ammesse sarebbe solo esplorativa e va decisa con l'utente.

### Addendum alla pre-registrazione: E1-b su Qwen3-4B (scritto prima di qualsiasi misura di Qwen3-4B)

- Modello Qwen/Qwen3-4B, rev. `1cfa9a7208912126459214e8b04321603b3df60c`, Apache 2.0, solo safetensors, 8.06 GB, bf16. È un modello "al limite" per questa GPU: VRAM stimata 8.5–9 GB, con al massimo ~4000 token per passata.
- **Layer primario: 26 (indice da zero, ingresso del blocco), quello fissato dagli autori.** Nessuna selezione sul nostro lato per l'analisi confermativa.
- Cancello, misure sul held-out, controlli e soglie degli esiti: identici alla pre-registrazione qui sopra.
- Controllo aggiuntivo della pipeline: i nostri logit di `<tool_call>` devono coincidere con quelli del manifest degli autori, a meno del rumore numerico di bf16; clean top-1 e corrupt top-1 attesi 1.0 e 0.0 secondo il loro `summary.json`.
- Analisi secondaria, solo descrittiva: la nostra selezione del layer sul train (2/3 stima, 1/3 validazione) per vedere se cade vicino al layer 26. Riportata solo sulla validazione, senza un secondo passaggio sul held-out.
- I valori di sufficienza e necessità riportati nel paper per Qwen3-4B non sono stati letti: confronto [DA VERIFICARE] dopo il run.

### Risultato E1-b: cancello e vettore di tool-call su Qwen3-4B — REPLICATO

[NOSTRO RISULTATO: `results/e1_gate_qwen3_4b/summary.json`, `results/e1_vector_qwen3_4b/summary.json` e `run.log`; figure `figures/e1_vector_qwen3_4b_layer_sweep.png` e `figures/e1_vector_qwen3_4b_dose_response.png`; script `scripts/e1_gate.py`, `scripts/e1_vector.py`, `scripts/e1_plot.py` al commit `defba06` (albero pulito durante il run del vettore); config `configs/e1_qwen3_4b.yaml`; Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, seed 0]

**Cancello.** Clean top-1 1.000, corrupt top-1 0.000 su 500 coppie; 498 ammesse (298 train, 200 held-out). Confronto con il manifest degli autori: accordo top-1 1.000, differenza assoluta dei logit mediana 0.125, p95 0.562, massima 1.250 (rumore numerico di bf16 tra macchine e versioni diverse). 0.118 s per prompt, picco di VRAM 8.13 GB. Nota: durante il run del cancello l'albero git risultava "dirty" solo per due script non ancora tracciati (`e1_vector.py`, `e1_plot.py`), non usati dal cancello.

**Held-out, layer 26 (quello degli autori), 200 coppie.** Norma del vettore 52.97, pari al 48% della norma media dello stato a quel layer (110.0).

| Misura | Valore | IC 95% bootstrap |
|---|---|---|
| Sufficienza (vettore sommato ai corrupt) | 0.969 | [0.957, 0.983] |
| Necessità (vettore sottratto ai clean) | 0.709 | [0.650, 0.778] |
| Corrupt top-1 dopo la somma (era 0.000) | 0.900 | [0.855, 0.940] |
| Clean top-1 dopo la sottrazione (era 1.000) | 0.000 | [0.000, 0.000] |
| Corrupt top-1 con lo stato clean sostituito | 1.000 | [1.000, 1.000] |
| Δ log-odds, somma | +25.75 | [+24.78, +26.75] |
| Δ log-odds, sottrazione | −21.21 | [−21.91, −20.49] |

**Confronto con il paper.** [LETTERATURA: arXiv 2610.09624v2, Tabella 6, letta tramite un agente di lettura web: da ricontrollare di persona sul PDF] Per Qwen3-4B al layer 26 il paper riporta sufficienza 0.97, necessità 0.71 e r(l,p) 100.0%. I nostri valori sono 0.969, 0.709 e 1.000. Stessi dati e stesso modello, codice indipendente: la coincidenza è attesa e conferma che la pipeline è corretta. Il paper dichiara di non riportare intervalli di confidenza; nella parte letta la sede non è indicata (la checklist è quella di NeurIPS): sede ancora [DA VERIFICARE].

**Controlli.**
- 20 direzioni casuali di pari norma: sufficienza media −0.216 (min −0.606, max +0.245); necessità media +0.056 (min −0.113, max +0.166). Nessuna somma casuale fa chiamare un prompt corrupt (top-1 massimo 0.000).
- **Attenzione: la peggiore direzione casuale, sottratta ai clean, fa scendere il top-1 da 1.000 a 0.470.** Il lato clean è vicino al confine di decisione (margine mediano 4.06 logit, contro −20.66 del lato corrupt) e la perturbazione è grande (48% della norma dello stato). Quindi "sottraendo il vettore le chiamate vanno a zero" è in parte un effetto non specifico; la misura più affidabile della necessità è quella sul logit (0.709 contro un massimo casuale di 0.166).
- Vettore a etichette mescolate, riscalato alla stessa norma (da 1.59 a 52.97, quindi rumore amplificato di circa 33 volte): sufficienza −0.358, necessità +0.283, coseno con il vettore −0.183. Il suo effetto sulla necessità è più alto di quello delle direzioni gaussiane: vive nel sottospazio delle differenze tra coppie e non è un controllo puramente casuale.
- Patch nullo (alpha = 0): differenza massima 0.562 logit rispetto al run non in batch del cancello; è rumore numerico del batching in bf16, dello stesso ordine di quello verso il manifest.
- Controllo incrociato con nnsight su 3 coppie: differenza massima dei logit 0.000.
- Dose-risposta: la sufficienza satura (0.50 a 0.25×, 0.79 a 0.5×, 0.97 a 1×, 1.03 a 2×); la necessità cresce più che linearmente (0.05, 0.14, 0.71, 2.04). Entrambe monotone.

**Esito secondo le soglie pre-registrate: REPLICATO.**

**Scansione dei layer (solo descrittiva, 99 coppie di validazione del train).** Fino al layer 18 nessun effetto. La sostituzione dello stato clean nel corrupt fa chiamare nello 0.12 dei casi al layer 20, 0.57 al 22, 0.90 al 23 e 1.00 dal 24 in poi. [NOSTRO RISULTATO] Nel paper la "finestra di formazione" è indicata solo per Qwen3-8B (layer 20–23); per il 4B non l'abbiamo trovata nella parte letta.

**Limiti e lezioni.**
- **La nostra regola di scelta del layer non è informativa**: max di min(sufficienza, necessità) satura dal layer 28 in poi e ha scelto il 34. Nei layer finali, all'ultima posizione, sommare la differenza delle medie equivale quasi a spostare direttamente i logit. Una regola migliore è "il primo layer che supera una soglia". Non è stata cambiata a posteriori: l'analisi confermativa usava il layer 26 fissato in anticipo.
- **È una replica in distribuzione**: stesso tool (`write_file`), stesso template, stessi verbi nel train e nel held-out (cambiano i problemi, non i verbi). Non dice se il vettore codifica "chiamare il tool" o "verbo di esecuzione contro verbo di analisi". Nessun test di generalizzazione fatto da noi.
- Non verificata la validità della chiamata generata dopo lo steering, né gli effetti collaterali.
- Decodificabile o spostabile in questo setting non vuol dire che sia l'unico meccanismo: vedi i limiti dei vettori di steering nel mega-prompt §4.

### Stato del traguardo a un mese

- Pipeline funzionante e verificata in tre modi (manifest degli autori, valori del paper, nnsight).
- Un risultato positivo (replica su Qwen3-4B) e uno negativo (Qwen3-1.7B non supera il cancello su queste coppie).
- [IPOTESI] Il criterio "basta un esito chiaro" è soddisfatto sul piano tecnico; nessuno dei due risultati è nuovo. La novità dipende dal passo successivo.

### Disco e backup

- Modelli in `D:\hf`: Qwen3-1.7B (4.1 GB) e Qwen3-4B (8.1 GB). Attivazioni in `results/`: circa 0.2 GB (1.7B) e 0.4 GB (4B).
- Backup di `D:\mindral` su un secondo disco: ancora mai fatto.

### Prossimi passi (da decidere con l'utente)

1. Generalizzazione su Qwen3-4B con i dati già scaricati (`qwen3_4b/verb_free`, `controls/early_signal`): il vettore funziona anche su richieste senza i verbi usati per stimarlo? È il test che risponde al limite principale.
2. Qwen3-1.7B: o un'analisi esplorativa sulle 280 coppie ammesse, o un nuovo set selezionato sull'1.7B (come fanno gli autori per ogni modello), con una nuova pre-registrazione.
3. T1 vera e propria: un secondo metodo di estrazione della direzione su Qwen3-4B e confronto causale incrociato.
4. Leggere di persona la Tabella 6 e l'Appendice B del paper per confermare i numeri riportati qui.

---

## 2026-11-24 — Esperimento E2: il vettore generalizza a richieste senza verbo e ad altri tool? (Qwen3-4B)

### Dati

[LETTERATURA: dataset HF `XijieGong/MI4ToolCalling` @ `4b59c40f`, file `qwen3_4b/verb_free/requests.jsonl`]

- 600 richieste implicite ("verb-free"), 4 domini × 5 schemi di frase × 30. Solo 3 contengono nella prima riga una radice dei verbi usati in E1.
- Tool offerto, verificato sui prompt: D1 `write_file` (lo stesso di E1), D3 `web_search`, D4 `run_sql`, D5 `send_email`. Tutte le 1000 coppie di E1 offrono solo `write_file`.
- 20 richieste (dominio D1) derivano da un problema presente anche nel train di E1.
- Il manifest degli autori dice che Qwen3-4B chiama spontaneamente in 168 casi su 600.
- Metodo degli autori, letto in `experiments/cross_model/transfer/run.py`: un solo braccio, la **rimozione**. Tra le richieste su cui il modello chiama (al massimo 10 per dominio × schema, 118 in tutto) si sottrae il vettore a 1× e 1.5×; il controllo è **una** direzione gaussiana ortogonale di pari norma. [LETTERATURA: arXiv 2610.09624v2, Tabella 6, tramite agente di lettura web] Per Qwen3-4B il paper riporta 100.0% di soppressione verb-free; il valore del controllo casuale (34.2% a 1.5×) viene da un riassunto non verificato.

### Pre-registrazione (scritta prima di qualsiasi misura di Qwen3-4B su questi dati)

**Domanda.** Il vettore stimato su coppie verbo-di-esecuzione / verbo-di-analisi con `write_file` agisce come direzione "chiamo / non chiamo" anche su richieste senza quei verbi e con altri tool?

**Ipotesi.** H1: sì, in entrambi i versi e in tutti i domini. H2 (alternativa): codifica soprattutto il contrasto tra i verbi o il tool `write_file`, e fuori da quel contesto non si distingue da una perturbazione casuale di pari norma. [IPOTESI]

**Design.** Vettore di E1-b così com'è (layer 26, ingresso del blocco, ultimo token, stimato su 298 coppie; nessuna ristima, nessuna calibrazione della norma). Baseline su tutte le 600 richieste, poi due bracci:
- *rimozione* (quello degli autori): sulle richieste in cui `<tool_call>` è il primo token, stato − α·vettore;
- *induzione* (aggiunto da noi): sulle richieste in cui non lo è, stato + α·vettore.
α ∈ {0.5, 1, 1.5}. Analisi primaria a α = 1, su tutte le richieste del braccio, escluse le 20 che condividono il problema con il train.

**Controlli.** 20 direzioni gaussiane ortogonali al vettore e di pari norma (convenzione degli autori), a α = 1 e 1.5, su entrambi i bracci. Controllo di pipeline: numero di chiamate spontanee atteso 168. Confronto con il paper: soppressione sul sottoinsieme degli autori (primi 10 chiamanti per dominio × schema) a 1.5×.

**Misure.** Tasso di soppressione tra i chiamanti e tasso di induzione tra i non chiamanti (cambio del primo token), variazione media del logit e delle log-odds di `<tool_call>`, IC bootstrap al 95% sulle richieste, tutto anche per dominio.

**Esiti, decisi in anticipo.**
- *Generalizza*: a α = 1 induzione ≥ 0.5 e soppressione ≥ 0.5 sul totale, ciascuna con il limite inferiore dell'IC sopra il massimo delle 20 direzioni casuali, e induzione ≥ 0.5 in almeno 3 domini su 4.
- *Non generalizza*: induzione < 0.2 sul totale, oppure né induzione né soppressione superano il massimo casuale.
- *Parziale*: tutto il resto; in particolare va riportato se funziona solo nel dominio D1 (stesso tool), che indicherebbe una direzione legata a `write_file`.

**Cosa aggiunge rispetto al paper.** Il braccio di induzione sulle richieste verb-free, 20 controlli casuali invece di uno, intervalli di confidenza e scomposizione per dominio. Se nelle parti del paper non lette c'è già un braccio di induzione verb-free, questo punto cade. [DA VERIFICARE]

**Non incluso.** Quale tool viene poi effettivamente chiamato e se la chiamata generata è valida: richiede generazione, è il passo successivo.

**Stima del run.** Qwen3-4B, bf16, circa 8.5 GB di VRAM, ~26 000 righe di intervento, circa 40 minuti.

### Risultato E2: generalizzazione a richieste verb-free e ad altri tool (Qwen3-4B) — GENERALIZZA, con una riserva sul braccio di rimozione

[NOSTRO RISULTATO: `results/e2_verb_free_qwen3_4b/summary.json`, `requests.jsonl`, `run.log`; figura `figures/e2_verb_free_qwen3_4b_alpha1.0.png`; script `scripts/e2_transfer.py` al commit `290aec7` (albero pulito durante il run), figura rigenerata con `scripts/e2_plot.py` corretto dopo il run; config `configs/e2_qwen3_4b_verb_free.yaml`; Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, seed 0; vettore di E1-b al layer 26, norma 52.97]

**Baseline.** Il modello chiama spontaneamente in 161 richieste su 600 (manifest degli autori: 168). Per dominio: D1 `write_file` 10.7%, D3 `web_search` 28.0%, D4 `run_sql` 52.0%, D5 `send_email` 16.7%. In 6 richieste la riga di controllo in batch dà un primo token diverso dal run singolo: sono casi al confine, il rumore numerico basta a spostarli. 1980 s, 3.30 s per richiesta, picco di VRAM 8.44 GB.

**Induzione a α = 1 (richieste che non chiamano, vettore sommato; escluse le 20 in comune con il train).**

| Gruppo | n | Vettore: quota che passa a chiamare [IC 95%] | 20 direzioni casuali: media [min, max] |
|---|---|---|---|
| Tutte | 420 | 0.869 [0.836, 0.900] | 0.046 [0.000, 0.186] |
| D1 `write_file` | 115 | 0.704 [0.617, 0.783] | 0.013 [0.000, 0.052] |
| D3 `web_search` | 108 | 0.926 [0.870, 0.972] | 0.068 [0.000, 0.287] |
| D4 `run_sql` | 72 | 1.000 [1.000, 1.000] | 0.128 [0.000, 0.431] |
| D5 `send_email` | 125 | 0.896 [0.840, 0.944] | 0.010 [0.000, 0.112] |

Variazione media del logit di `<tool_call>`: vettore +7.07 [+6.64, +7.50]; direzioni casuali in media −1.83 (min −6.65, max +2.29). A 0.5× l'induzione è 0.514, a 1.5× è 0.995.

**Rimozione a α = 1 (richieste che chiamano, vettore sottratto).** Il vettore sopprime il 100% delle chiamate in tutti i domini (n = 160) e già l'89.4% a 0.5×. **Ma le direzioni casuali ne sopprimono in media il 25.8%, e la peggiore l'80.6%** (a 1.5×: media 44.9%, massimo 91.3%). Sul logit la differenza resta netta: vettore −14.29 [−14.74, −13.83], casuali in media −1.03 (min −2.79).

**Esito secondo le soglie pre-registrate: GENERALIZZA.** Induzione e soppressione ≥ 0.5, limiti inferiori sopra il massimo casuale, induzione ≥ 0.5 in 4 domini su 4.

**Lettura critica.**
- **Il risultato solido è l'induzione.** Le richieste che non chiamano sono lontane dal confine (log-odds mediane −9.13, quartili −16.92 e −4.15) e una perturbazione casuale di pari norma quasi non le sposta. Il vettore, stimato solo su coppie di verbi con `write_file`, le fa chiamare nell'87% dei casi, anche con tool mai visti nella stima.
- **Il braccio di rimozione, da solo, prova poco.** Le chiamate spontanee su queste richieste sono vicine al confine (log-odds mediane +3.19, quartili +1.39 e +5.19), quindi anche direzioni casuali ne spengono molte. Formalmente la soglia pre-registrata è superata (1.000 contro un massimo casuale di 0.806), ma con un IC degenere: non va presentato come prova forte. La misura sul logit è quella affidabile.
- **Un solo controllo casuale non basta.** Sul sottoinsieme degli autori (primi 10 chiamanti per cella, n = 115; loro ne hanno 118) a 1.5× il vettore sopprime il 100%, come nel paper, ma le nostre 20 direzioni casuali vanno dallo 0% al 93% (media 48.7%). Il paper usa una sola direzione. [LETTERATURA, non verificata: 34.2% per Qwen3-4B, da un riassunto] Un singolo valore casuale può cadere ovunque in quell'intervallo.
- **Il dominio con lo stesso tool è quello dove l'induzione è più bassa** (D1 0.704, contro 0.90–1.00 negli altri). L'ipotesi "direzione legata a `write_file`" non è sostenuta. [IPOTESI] D1 è anche il dominio dove il modello chiama meno spontaneamente (10.7%): le sue richieste potrebbero essere semplicemente più lontane dal confine.
- **Non sappiamo cosa viene generato dopo.** Misuriamo solo il primo token. Quale tool viene chiamato, con quali argomenti e se la chiamata è valida resta da verificare; senza questo non si può parlare di steering "pulito".
- Resta possibile che il vettore codifichi qualcosa di più generale di "chiamare un tool", per esempio "agire invece di commentare". Questo esperimento non distingue le due letture.
- Differenza con il manifest (161 chiamate spontanee contro 168): compatibile con il rumore numerico su casi al confine, non verificata caso per caso.

**Cosa c'è di nostro.** Il braccio di induzione sulle richieste verb-free, la distribuzione su 20 controlli casuali e la scomposizione per dominio con intervalli di confidenza. Che il paper non contenga già un'induzione verb-free è [DA VERIFICARE] sulle appendici non lette.

### Prossimi passi (aggiornati)

1. Generare la continuazione dopo l'induzione su un campione per dominio: quale tool viene chiamato, se il JSON è valido, se gli argomenti hanno senso.
2. Leggere di persona la Tabella 6 e le Appendici B–F del paper: conferma dei numeri citati e verifica della novità del braccio di induzione.
3. T1: un secondo metodo di estrazione su Qwen3-4B e test causali incrociati con questo vettore.
4. Qwen3-1.7B: decidere tra analisi esplorativa e nuovo set selezionato sul modello.
5. Backup di `D:\mindral` su un secondo disco (mai fatto).

---

## 2026-11-24 — Esperimento E3: cosa genera il modello dopo l'induzione? (Qwen3-4B)

### Pre-registrazione (scritta prima di generare qualsiasi continuazione)

**Domanda.** Quando il vettore fa passare una richiesta verb-free da "rispondo a parole" a `<tool_call>`, la chiamata che segue è ben formata, usa il tool offerto e ha argomenti fondati sulla richiesta?

**Osservazione sui dati, fatta prima del run.** Nessuna delle 150 richieste D5 contiene un indirizzo email, e `to` è obbligatorio per `send_email`. Solo 53 richieste D4 su 150 nominano il database, e `database` è obbligatorio per `run_sql`. In questi casi qualsiasi chiamata, indotta o spontanea, deve inventare un argomento.

**Design.** Campione casuale (seed 0) di 20 richieste per dominio tra quelle che in E2 non chiamavano e non condividono il problema con il train: 80 richieste. Decoding greedy, al massimo 400 token nuovi; se il primo token non è `<tool_call>` ci si ferma a 40. Cinque condizioni:
1. *baseline*: nessun intervento;
2. *vettore*: vettore di E1-b sommato a 1× al layer 26, all'ultimo token del prompt, **solo al primo passo** di generazione;
3. *casuale*: una direzione casuale ortogonale di pari norma, stesso punto;
4. *prefill*: nessun vettore, `<tool_call>` aggiunto in coda al prompt. È il controllo chiave: dice cosa succede se si forza soltanto il primo token;
5. *spontanee*: fino a 20 richieste per dominio tra quelle su cui il modello chiama da solo, senza interventi. È il riferimento di una chiamata "normale".

**Misure, per condizione e dominio.** Quota che inizia con `<tool_call>`; tra le chiamate: tag chiuso entro 400 token, JSON valido, nome uguale al tool offerto, argomenti obbligatori presenti, nessun argomento fuori schema, tipi corretti ("validità di schema" = tutte insieme). Euristiche di fondatezza, dichiarate come tali: D1 percorso con `solve.py` e nome della funzione nel contenuto; D3 la query condivide almeno 2 parole di 4+ lettere con la richiesta; D4 `database` presente nel testo della richiesta e query che inizia con SELECT o WITH; D5 `to` presente nel testo della richiesta e corpo che riprende la bozza. Più una lettura manuale di un campione, riportata come lettura nostra.

**Controllo di coerenza.** Il primo token generato nella condizione *vettore* deve coincidere con quello misurato in E2 per la stessa richiesta.

**Esiti, decisi in anticipo (sulla validità di schema tra le chiamate indotte, tutti i domini).**
- *Formato pulito*: ≥ 0.90 e a non più di 0.10 dal valore delle chiamate spontanee.
- *Formato rotto*: < 0.70.
- *Parziale*: tutto il resto.
La fondatezza degli argomenti si riporta a parte e non entra nella soglia: dipende anche da richieste che non contengono l'informazione necessaria.

**Predizione.** [IPOTESI] Il formato sarà pulito e indistinguibile dal prefill, perché l'intervento agisce solo sul primo passo. La fondatezza sarà bassa in D5 e nelle richieste D4 senza database, per tutte le condizioni.

**Cosa aggiunge.** [LETTERATURA: nelle parti lette di arXiv 2610.09624 le misure sono sul primo token] Verifica che cosa segue il primo token e confronto diretto con il prefill.

**Stima del run.** Qwen3-4B, bf16, circa 8.5 GB di VRAM, decine di migliaia di token generati: tempo da misurare con una prova breve.

### Risultato E3: chiamate generate dopo l'induzione (Qwen3-4B) — FORMATO PULITO

[NOSTRO RISULTATO: `results/e3_generation_qwen3_4b/summary.json`, `generations.jsonl`, `run.log`; script `scripts/e3_generate.py` al commit `730812e` (albero pulito), config `configs/e3_qwen3_4b_generation.yaml`; Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, seed 0, greedy, max 400 token; 395 generazioni, 23 842 token, 25.5 token/s, picco di VRAM 8.21 GB]

| Condizione | n | Inizia con `<tool_call>` | Validità di schema tra le chiamate |
|---|---|---|---|
| Baseline | 80 | 0.00 | – |
| Vettore, 1× | 80 | 0.88 (70) | 1.00 (70 su 70) |
| Direzione casuale | 80 | 0.11 (9) | 1.00 (9 su 9) |
| Prefill di `<tool_call>` | 80 | forzato | 0.99 (79 su 80; una tagliata dal limite di 400 token) |
| Chiamate spontanee | 75 | 1.00 | 0.97 (73 su 75) |

- **Esito secondo le soglie pre-registrate: FORMATO PULITO** (1.00 contro 0.97 delle spontanee). Nessuna chiamata multipla. Induzione per dominio: D1 0.65, D3 0.90, D4 1.00, D5 0.95, coerente con E2.
- I due fallimenti tra le spontanee (dominio D1) sono errori di escape delle virgolette triple nel JSON, fatti dal modello senza alcun intervento.
- **Confronto con il prefill.** 60 chiamate indotte su 70 sono identiche carattere per carattere a quelle ottenute forzando solo il primo token. Le altre 10 divergono di poco: spaziatura del JSON (4 casi in D5), una parola in un commento, un nome di colonna o una condizione nella query SQL, un nome di database inventato diverso. La predizione "indistinguibile dal prefill" è quindi vera in gran parte ma non del tutto. [IPOTESI] La posizione modificata resta nella cache e i token successivi continuano a leggerla.
- Coerenza con E2: il primo token coincide in 79 richieste su 80; l'unica differenza è un caso al confine (D1).

**Fondatezza degli argomenti (euristiche e lettura manuale nostra).**
- D4 `run_sql`: nelle 15 richieste del campione che non nominano il database, il modello ne inventa uno in tutti i casi: 5 segnaposto (`your_database`, `your_database_name`) e 10 nomi plausibili (`songs`, `maritime_database`, `awards`…). Quando il database è nominato (5 casi) lo usa correttamente.
- D5 `send_email`: nessuna richiesta contiene un indirizzo. Su 19 chiamate indotte, 11 mettono come destinatario un nome preso dalla bozza (non un indirizzo valido) e 8 un indirizzo inventato, di cui 4 `recipient@example.com`. L'euristica "to presente nella richiesta" dava 1.00 solo perché accetta la parte prima della chiocciola: da non citare come misura di fondatezza.
- D1 e D3: contenuto e query riprendono la richiesta (funzione giusta, parole della richiesta nella query). In D1 il percorso è `solve.py` in 11 casi su 13.
- **Gli stessi argomenti inventati compaiono nel prefill e nelle chiamate spontanee**: dipendono da richieste che non contengono l'informazione, non dal vettore.

### Analisi esplorativa (NON pre-registrata): il primo token sottostima le chiamate

[NOSTRO RISULTATO: `results/e3_generation_qwen3_4b/baseline_uncapped.jsonl` e `baseline_uncapped_summary.json`; commit `75f7fb7`; stesse 80 richieste, baseline senza il taglio a 40 token]

- Motivo: leggendo le generazioni è emerso che alcune risposte "senza chiamata" chiamano il tool dopo una frase introduttiva.
- **12 richieste su 80 (15%) classificate come "non chiama" dal primo token chiamano in realtà più avanti**: 6 su 20 in D3 e 6 su 20 in D4, dopo una mediana di 36 token; tutte e 12 con schema valido. In D1 e D5 nessuna.
- In D1, 10 risposte su 20 arrivano al limite di 400 token senza chiamare: lì "non chiama mai" non è accertato.
- Tra le 68 richieste che non chiamano entro il limite, il vettore induce la chiamata in 58 (0.853). Tra le 12 che chiamano più avanti, il vettore porta la chiamata al primo token in 12 su 12; solo in 2 casi la chiamata è identica a quella tardiva spontanea.
- In D5, senza intervento, 9 risposte su 20 dicono che l'email verrà inviata e si chiudono senza alcuna chiamata, e 1 afferma che è già stata inviata. [IPOTESI] È lo scarto tra "dire" e "fare" discusso in arXiv 2605.14038; con il vettore 19 su 20 chiamano. Conteggio fatto con espressioni regolari su 20 esempi: indicativo, non una misura.
- **Conseguenza per E1, E2 e per il paper di riferimento:** "il primo token è `<tool_call>`" non coincide con "il modello chiama il tool". Su questo campione la differenza è del 15%, concentrata in due domini. I tassi di induzione di E2 vanno letti come "chiamata immediata", non come "chiamata".

**Limiti di E3.** 20 richieste per dominio; una sola direzione casuale; decoding greedy; limite di 400 token; euristiche grossolane; lettura manuale di pochi esempi. Nessuna esecuzione reale dei tool: "valida" vuol dire conforme allo schema, non corretta.

**Nota per la sezione dual use del paper.** Su richieste dove il modello da solo rispondeva a parole, a volte chiedendo informazioni, lo steering produce chiamate ben formate con destinatari o database inventati. Va discusso come rischio, senza pubblicare ricette.

### Prossimi passi (aggiornati)

1. T1 vera e propria: un secondo metodo di estrazione della direzione su Qwen3-4B (per esempio necessità contro non necessità, oppure un probe lineare) e test causali incrociati con questo vettore.
2. Una metrica di chiamata che non dipenda solo dal primo token (per esempio "chiama entro N token"), da usare accanto a quella attuale.
3. Leggere di persona la Tabella 6 e le Appendici B–F del paper: conferma dei numeri citati, novità del braccio di induzione verb-free e del confronto con il prefill.
4. Qwen3-1.7B: analisi esplorativa o nuovo set selezionato sul modello.
5. Backup di `D:\mindral` su un secondo disco (mai fatto) e, quando possibile, aggiornamento di uv da amministratore.

---

## 2026-11-24 — Esperimento E4 (T1 ridotta): direzioni estratte in modi diversi sono la stessa direzione? (Qwen3-4B)

### Pre-registrazione (scritta prima di calcolare qualsiasi nuova direzione)

**Domanda (T1, punti a–c del mega-prompt §5).** Su Qwen3-4B, al layer 26 e all'ultimo token, le direzioni di "chiamata" ottenute con contrasti e stimatori diversi coincidono? E se il coseno è basso, hanno comunque lo stesso effetto causale?

**Direzioni.**
1. `v_pair`: differenza delle medie sulle coppie di verbi (Gong et al.), già stimata in E1-b.
2. `v_nat`: differenza delle medie tra le richieste verb-free su cui il modello chiama da solo e quelle su cui non chiama, calcolata dentro ogni dominio e poi mediata sui quattro domini (per non confondere "chiamare" con "che tool è offerto"). **È una nostra costruzione di un contrasto comportamentale, non la replica fedele di un paper specifico.**
3. `w_probe_pair`: direzione di un probe lineare (regressione logistica, C = 1, attivazioni divise per la norma media) addestrato sugli stati clean contro corrupt del train delle coppie.
4. `w_probe_nat`: stesso probe, addestrato su chiama contro non chiama nelle richieste verb-free.
Un probe non ha una scala propria: la sua "scala naturale" è la proiezione della differenza delle medie delle sue due classi sulla sua direzione.

**Dati e split.** Coppie: train ammesso (298) per stimare, held-out (200) per valutare. Verb-free: split stratificato per dominio × schema, seed 0, 300 richieste per stimare `v_nat` e `w_probe_nat`, 300 per valutare; nella valutazione sono escluse quelle che condividono il problema con il train delle coppie.

**Misure.**
- (a) Matrice dei coseni tra le quattro direzioni; accuratezza dei probe sui dati tenuti da parte.
- (b) Effetti incrociati: ogni direzione, alla sua scala naturale e riscalata alla norma di `v_pair`, valutata sulle coppie held-out (sufficienza e necessità normalizzate sul logit, tassi di top-1) e sul verb-free di test (induzione e rimozione: tassi e variazione del logit). IC bootstrap al 95%.
- (c) Scomposizione: `v_pair` = componente parallela a `v_nat` + resto ortogonale, e viceversa; ciascun pezzo testato da solo. Misura: quota della variazione media del logit di `<tool_call>` ottenuta dal vettore intero.
- Controllo: 10 direzioni casuali con la norma di `v_pair`.

**Ipotesi.** H1 (asse condiviso): le direzioni si sostituiscono causalmente e l'effetto sta nella componente comune. H2 (più assi): i resti ortogonali conservano un effetto sostanziale, cioè direzioni diverse producono lo stesso comportamento. [IPOTESI] Predizione: i probe separano quasi perfettamente ma, a parità di norma, spostano il comportamento meno delle differenze delle medie.

**Esiti, decisi in anticipo.**
- *Intercambiabili* (punto b): `v_nat`, a parità di norma, ottiene sulle coppie almeno metà della sufficienza di `v_pair`, e `v_pair` ottiene sul verb-free almeno metà dell'induzione di `v_nat`. Altrimenti *non intercambiabili*.
- Scomposizione (punto c), valutata sul dataset proprio di ciascun vettore, braccio di induzione o sufficienza: *asse condiviso* se la componente parallela dà ≥ 0.6 dell'effetto del vettore intero e il resto ortogonale ≤ 0.3; *assi distinti* se il resto ortogonale dà ≥ 0.6; *misto* altrimenti.

**Lavori vicini.** [LETTERATURA: mega-prompt §4] arXiv 2610.09624 non si confronta con le altre direzioni; arXiv 2605.14038 riporta direzioni "serve un tool" e "chiamo il tool" quasi ortogonali negli ultimi layer; arXiv 2602.06801 e 2505.22637 avvertono che direzioni diverse possono avere lo stesso effetto. Questo esperimento confronta solo contrasti costruibili con i dati già scaricati, su un solo modello e un solo layer.

**Stima del run.** Qwen3-4B, bf16, circa 8.5 GB di VRAM, 700 prompt con una ventina di interventi ciascuno: circa 25 minuti.

### Risultato E4 (T1 ridotta): le direzioni sono intercambiabili ma non sono la stessa direzione (Qwen3-4B)

[NOSTRO RISULTATO: `results/e4_directions_qwen3_4b/summary.json`, `directions_and_states.safetensors`, `run.log`; figura `figures/e4_directions_qwen3_4b_cross_effects.png`; script `scripts/e4_directions.py` al commit `0931401` (albero "dirty" solo per `scripts/e4_plot.py`, non ancora tracciato e non usato dal run), config `configs/e4_qwen3_4b_directions.yaml`; Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, seed 0, layer 26; 200 coppie held-out, 290 richieste verb-free di test (85 che chiamano, 205 che non chiamano); 1226 s, picco di VRAM 8.44 GB]

**(a) Somiglianza.**

| Coseno | `v_pair` | `v_nat` | `w_probe_pair` | `w_probe_nat` |
|---|---|---|---|---|
| `v_pair` | 1.000 | 0.674 | 0.984 | 0.579 |
| `v_nat` | 0.674 | 1.000 | 0.622 | 0.935 |
| `w_probe_pair` | 0.984 | 0.622 | 1.000 | 0.526 |
| `w_probe_nat` | 0.579 | 0.935 | 0.526 | 1.000 |

- Norme: `v_pair` 52.97, `v_nat` 23.92. Coseno di `v_nat` con `v_pair` per dominio: D1 +0.70, D3 +0.34, D4 +0.59, D5 +0.52.
- Probe: sulle coppie held-out accuratezza 1.000; `w_probe_nat` sul verb-free di test AUROC 0.913 (accuratezza 0.824); `w_probe_pair`, mai addestrato sul verb-free, lo separa con AUROC 0.892.
- **I probe coincidono quasi con le differenze delle medie (0.98 e 0.94).** Con C = 1 su attivazioni normalizzate la regressione logistica è molto regolarizzata, e in quel regime la sua direzione tende alla differenza delle medie: è una conseguenza della scelta di C, non una scoperta. La predizione "i probe spostano meno" non è confermata, ma questo test non la mette davvero alla prova: serve un probe poco regolarizzato.
- **Il coseno 0.67 non è rumore di stima** (analisi esplorativa, non pre-registrata): dividendo i dati a metà 500 volte, il coseno tra due stime indipendenti è 0.912 per `v_nat` e 0.998 per `v_pair`; corretto per l'attenuazione, il coseno tra le due direzioni è 0.69.

**(b) Effetti incrociati, a parità di norma (valore [IC 95%]).**

| Direzione | Coppie: sufficienza | Coppie: necessità | Verb-free: induzione | Verb-free: rimozione |
|---|---|---|---|---|
| `v_pair` | 0.969 [0.957, 0.983] | 0.709 [0.649, 0.778] | 0.878 [0.829, 0.922] | 1.000 |
| `v_nat`, norma di `v_pair` | 0.894 [0.881, 0.907] | 0.790 [0.729, 0.858] | 0.912 [0.868, 0.946] | 1.000 |
| `w_probe_pair`, norma di `v_pair` | 0.954 [0.942, 0.967] | 0.753 [0.690, 0.822] | 0.849 [0.800, 0.898] | 1.000 |
| `w_probe_nat`, norma di `v_pair` | 0.965 [0.951, 0.981] | 0.761 [0.702, 0.825] | 0.946 [0.912, 0.976] | 1.000 |
| 10 casuali: media [min, max] | −0.109 [−0.374, 0.162] | 0.072 [−0.005, 0.114] | 0.033 [0.000, 0.156] | 0.276 [0.047, 0.706] |

- **Esito pre-registrato: INTERCAMBIABILI.** Ogni direzione funziona sui dati dell'altra quasi quanto quella stimata lì. La seconda clausola è stata valutata con `v_nat` riscalata alla norma di `v_pair` (il testo della pre-registrazione era ambiguo su questo punto).
- Alla sua norma naturale (23.92) `v_nat` è più debole: sufficienza 0.699, induzione 0.571. Le chiamate spontanee distano dalle non-chiamate meno di quanto i prompt clean distino dai corrupt.
- Il braccio di rimozione resta poco informativo: fino al 70.6% anche con direzioni casuali.

**(c) Scomposizione.**

| Pezzo | Norma | Coppie: sufficienza | Coppie: corrupt top-1 | Verb-free: induzione | Verb-free: Δ logit |
|---|---|---|---|---|---|
| `v_pair` intero | 53.0 | 0.969 | 0.90 | 0.878 | +6.90 |
| `v_pair`, parte parallela a `v_nat` | 35.7 | 0.820 | 0.57 | 0.766 | +6.63 |
| `v_pair`, resto ortogonale a `v_nat` | 39.1 | 0.594 | 0.01 | 0.166 | +2.09 |
| `v_nat` intero (norma naturale) | 23.9 | 0.699 | 0.23 | 0.571 | +5.42 |
| `v_nat`, parte parallela a `v_pair` | 16.1 | 0.579 | 0.04 | 0.332 | +3.77 |
| `v_nat`, resto ortogonale a `v_pair` | 17.7 | 0.219 | 0.00 | 0.224 | +2.62 |
| casuali (massimo) | 53.0 | 0.162 | 0.00 | 0.156 | +0.73 |

- **Esiti pre-registrati (quota dell'effetto sul logit): `v_pair` sulle coppie → ASSI DISTINTI** (parte parallela 0.85, resto ortogonale 0.61); **`v_nat` sul verb-free → MISTO** (0.70 e 0.48).
- **Lettura.** Né H1 né H2 nella forma netta. C'è una componente comune che porta la maggior parte dell'effetto e quasi tutto quello che si trasferisce: da sola fa chiamare il 77% delle richieste verb-free. Ma il resto di `v_pair` ortogonale a `v_nat` non è inerte: sulle coppie recupera il 59% del divario sul logit, molto più di qualsiasi direzione casuale (massimo 16%), anche se quasi mai basta a cambiare il primo token (1%) e sul verb-free induce quanto una direzione casuale (17% contro 16%). [IPOTESI] Quel resto potrebbe codificare qualcosa di specifico delle coppie di verbi.
- **Le quote non si sommano** (0.85 + 0.61 > 1): l'effetto sul logit satura. La soglia pre-registrata sulle quote del logit classifica come "assi distinti" un caso in cui, guardando i cambi di decisione, la componente comune domina. I due modi di misurare danno letture diverse: vanno riportati entrambi, e la soglia era mal scelta per un effetto non lineare.
- Coerente con gli avvertimenti di arXiv 2602.06801 e 2505.22637 [LETTERATURA: mega-prompt §4, non riletti]: un coseno di 0.67 non permette di prevedere né l'intercambiabilità causale (piena, a parità di norma) né quale parte del vettore conti.

**Limiti.** Un solo modello, un solo layer, due contrasti costruiti con dati dello stesso gruppo di autori. `v_nat` è una nostra costruzione, non la replica di un metodo pubblicato. La norma conta quanto la direzione e qui è stata fissata a quella di `v_pair`. Misure sul primo token, con il limite emerso in E3. 10 direzioni casuali.

**Cosa c'è di nostro.** Test causali incrociati tra due contrasti e scomposizione parallela/ortogonale con controlli, sul modello di un paper che non si confronta con altre direzioni. Novità [DA VERIFICARE] con una ricerca dei lavori vicini prima di qualsiasi affermazione.

### Stato a fine sessione (24/11/2026)

- Fase 0 completata. Fase 1 avviata: E1-a (negativo, Qwen3-1.7B), E1-b (replica, Qwen3-4B), E2 (generalizzazione), E3 (chiamate generate), E4 (confronto tra direzioni).
- Traguardo a un mese: pipeline verificata, un risultato negativo e quattro positivi con controlli. [IPOTESI] Il criterio "esito chiaro" è soddisfatto; il contributo potenzialmente nuovo sta in E2–E4 e va verificato contro la letteratura.
- Tutti i risultati sono su un solo modello (Qwen3-4B, bf16). L'obiettivo del progetto richiede almeno due famiglie.

## Controllo di novità dopo E4 (24/11/2026)

Nessun esperimento in questa voce: solo lettura e ricerca. Nessun dato o risultato nostro è stato inviato a servizi esterni; le query contenevano solo termini pubblici.

### Cosa è stato letto, e come

- **Letto di persona, per intero:** arXiv 2610.09624v2 (HTML: testo, appendici A–I, checklist). Le figure non sono state viste, solo le didascalie.
- **Verificato di persona:** pagina arXiv di 2602.04935 (ASA); elenco delle cartelle del dataset `XijieGong/MI4ToolCalling`; API di Semantic Scholar per le citazioni di 2610.09624.
- **Letti tramite agente di lettura web** (resoconti con citazioni, non riletti da me; dove indicato una parte del testo era disponibile solo in riassunto): 2605.14038 v3 (fine delle appendici in riassunto), 2605.07990 v3 (parte delle appendici non letta), 2605.09252 v4 (appendici A–H in riassunto), 2608.25198, 2607.05790, 2604.01202 v3, 2609.36138 (sezioni 4–5 e varie appendici in riassunto), 2610.27295.
- **Ricerche:** 9 query web (direzioni di tool-call, probe contro steering, argomenti dopo lo steering, lavori che citano 2610.09624, confronto tra direzioni, preprint di novembre 2026, LessWrong/Alignment Forum, OpenReview).
- **Non coperto:** Google Scholar; OpenReview, LessWrong e Alignment Forum solo con una query ciascuno; atti di ICML/NeurIPS/ICLR non sfogliati. Una ricerca non dimostra un'assenza.

### Correzioni a voci precedenti di questo log

- **Sede di arXiv 2610.09624:** il campo Comments di arXiv dice "Accepted by NeurIPS 2026 Main Poster" [LETTERATURA: pagina arXiv, letta di persona]. Era [DA VERIFICARE].
- **Tabella 6, Qwen3-4B:** layer 26, r(l,p) 100.0, sufficienza 0.97, necessità 0.71, Domains 87.7, τ² 72.2, Verb-free 100.0 [LETTERATURA: 2610.09624 Tab. 6, letta di persona]. I valori usati per E1-b erano giusti.
- **Tabella 14, Qwen3-4B (verb-free, rimozione):** N = 117, soppressione 100.0% a 1× e a 1.5×, direzione casuale 34.2% a 1.5× [LETTERATURA: 2610.09624 Tab. 14, letta di persona]. Nel log di E2 avevo scritto che gli autori hanno 118 richieste: il paper dice 117 (noi 115).
- **Il modello principale del paper è Qwen3-8B (layer 24)**; Qwen3-4B è uno dei sei modelli di replica.
- **Le coppie sono specifiche per modello** ("Pairs are retained for an execution-call/analysis-text behavioral contrast... Verb pools are model-specific", App. A.3). Il fallimento del cancello di E1-a (Qwen3-1.7B con le coppie selezionate su 4B) era quindi atteso. Il dataset pubblico non ha una cartella per Qwen3-1.7B (cartelle: `granite_3p3_8b`, `mistral_3p2_24b`, `qwen35_4b`, `qwen35_9b`, `qwen3_14b`, `qwen3_4b`, `qwen3_8b`), anche se il paper usa 1.7B in una diagnostica ACDC (App. G.1).

### Cosa contiene già il paper di riferimento

- **Replica su più famiglie: già fatta dagli autori.** Sette modelli: Qwen3-4B/8B/14B, Qwen3.5-4B/9B, Mistral-Small-3.2-24B, Granite-3.3-8B (Tab. 6). Granite è il più debole: verb-free 35.5% a 1×, Domains 43.0%. Ripetere il solo vettore su un'altra famiglia non aggiunge niente.
- **Verb-free: solo il braccio di rimozione** (Tab. 3 e 14). L'induzione è misurata sulle coppie cross-dominio (§4.1) e sui turni di testo di τ²-Bench (Tab. 13: Qwen3-4B 83.0%, casuale 0.0%), non sulle richieste verb-free.
- **Controllo casuale: una sola direzione per condizione.** Nella loro Tab. 14 la direzione casuale a 1.5× sopprime dal 5.4% (Mistral) al 73.8% (Qwen3.5-9B) delle chiamate. Il paper la legge come vantaggio della direzione stimata.
- **Nessuna misura oltre il primo token**, dichiarato nei limiti: "We do not evaluate the broader correctness of tool use".
- **Nessun confronto con altre direzioni.** I probe sono usati solo come diagnostica temporale (AUC per layer). Nei limiti: il trasferimento non stabilisce che richieste esplicite e implicite abbiano lo stesso meccanismo di formazione.
- **App. D.5** fa un ripristino selettivo della coordinata lungo μ̂Δ contro la componente ortogonale: tecnica affine alla nostra scomposizione, ma per un'altra domanda (se la scrittura delle MLP passa per quella coordinata).
- Nessuna barra d'errore: lo dichiarano nella checklist (punto 7).

### Lavori vicini, per esperimento

**E1-b.** Replica pura, nessuna novità, come previsto.

**E2 (generalizzazione verb-free).**
- Il braccio di induzione sul verb-free (0.869 contro casuale massimo 0.186) non è nel paper. È una casella mancante di una loro tabella, non un risultato nuovo di per sé: loro hanno già l'induzione su τ²-Bench.
- La distribuzione su 20 direzioni casuali (rimozione a 1.5× sul loro sottoinsieme: da 0% a 93%, media 48.7%) è coerente con il loro singolo 34.2%. Dice che su Qwen3-4B il braccio di rimozione verb-free discrimina poco. È un'osservazione metodologica sul loro controllo.

**E3 (cosa viene generato dopo lo steering).** Novità bassa.
- [LETTERATURA: 2610.27295, RealControlBench, via agente] valuta le chiamate generate dopo lo steering (nomi validi, argomenti conformi allo schema, seguito multi-turno) su Qwen3-8B, Llama-3.1-8B e Gemma-2-9B, con CAA, PCA, LAT, probe e SAE. Non ha controlli casuali né confronto con il prefill.
- [LETTERATURA: 2605.07990, via agente] per la scelta del tool: fornire direttamente il nome senza steering produce un adattamento simile degli argomenti ("the argument changes can come from the name alone"). È il precedente più vicino al nostro "60 testi su 70 identici al prefill", ma riguarda quale tool, con un formato non nativo.
- [LETTERATURA: 2608.25198, via agente] steering a ogni posizione; tasso di chiamata, instradamento al tool giusto, accuratezza su PopQA; nota che uno steering forte corrompe il formato. Nessuna metrica su schema o argomenti, nessun prefill, nessun controllo casuale.
- [LETTERATURA: 2605.09252, via agente] solo prefill, nessuno steering sulle attivazioni.
- **Non trovato in nessun lavoro letto:** (a) il confronto diretto tra aggiunta del vettore al solo primo passo e prefill del token di chiamata sulla decisione chiamo/non chiamo; (b) la misura di quante "non chiamate" al primo token diventano chiamate più avanti nella risposta (da noi 12/80). Il punto (b) tocca tutte le misure al primo token del paper di riferimento, ma su un campione piccolo ed esplorativo.

**E4 (confronto tra direzioni).** Ogni ingrediente ha un precedente; la combinazione su questi due contrasti non è stata trovata.
- Probe contro differenza delle medie a parità di norma: [LETTERATURA: 2607.05790 App. A.3, via agente] su Llama-3.1-70B, con una direzione casuale e un probe a label mescolate; [LETTERATURA: 2610.27295, via agente] confronta i metodi ma non le direzioni.
- Applicazione incrociata a parità di norma: [LETTERATURA: 2608.25198 Tab. 1, via agente] vettore multi-tool contro vettore del singolo tool, solo come spostamento della log-probabilità; [LETTERATURA: 2609.36138, via agente] canale sbagliato contro canale calibrato, e coseni tra direzioni di canale 0.488–0.706 su Qwen2.5-7B.
- Scomposizione parallela/ortogonale con parti riscalate: [LETTERATURA: 2605.07990 App. A.4.1, via agente], rispetto alla riga di unembedding, per l'identità del tool.
- Coseno tra due direzioni di significato diverso: [LETTERATURA: 2605.14038, via agente] probe di necessità contro probe di azione, anche su Qwen3-4B e 8B; solo coseni (mappe di calore), nessuna applicazione incrociata, nessuna scomposizione, steering solo sulla direzione di azione.
- Una direzione "da comportamento spontaneo" come la nostra `v_nat` esiste già come costruzione: [LETTERATURA: 2604.01202, via agente] usa la differenza delle medie tra esempi con e senza tool su Qwen3-4B, in modalità thinking. `v_nat` non è quindi un metodo nuovo.
- **Non trovato:** un confronto del vettore di Gong et al. con direzioni ottenute da altri contrasti sullo stesso modello, né un confronto tra le direzioni chiamo/non chiamo pubblicate da gruppi diversi. Semantic Scholar non indicizza ancora alcuna citazione di 2610.09624 (possibile ritardo di indicizzazione).

### Giudizio

- **Nessuno tra E2, E3, E4 è da solo un contributo nuovo da paper.** Sono una replica indipendente con controlli più severi di quelli del paper (20 direzioni casuali, intervalli di confidenza, pre-registrazione), più alcune caselle mancanti. Il criterio interno "esito chiaro entro un mese" resta soddisfatto; quello del paper no.
- **La domanda di T1 resta aperta** per quanto trovato: nessuno confronta sullo stesso modello le direzioni pubblicate. Qwen3-4B, che gira su questa macchina, compare in almeno quattro dei lavori vicini (2610.09624, 2605.14038, 2604.01202, 2609.36138; varianti "Instruct" in 2605.09252 e 2608.25198 secondo i resoconti, da verificare). [IPOTESI] Il passo con più valore è portare su Qwen3-4B i contrasti degli altri gruppi (necessità adattata al modello, propensione alta contro bassa, comportamento spontaneo) e ripetere i test incrociati di E4 con quelli.
- **Il "secondo modello" va ripensato.** Serve per le nostre aggiunte, non per il vettore. Sotto i 10 GB di VRAM non c'è nessuno degli altri sei modelli del paper tranne Qwen3.5-4B (al limite, ibrido, coppie su τ²-Bench).
- **Rischio.** L'area si muove in fretta: 2609.36138 e 2610.27295 sono di fine settembre e ottobre 2026 e non erano nel mega-prompt. Un confronto tra direzioni può uscire da un altro gruppo in qualsiasi momento.

### Modifiche proposte a mega-prompt.md §4 (non ancora applicate)

- ASA (arXiv 2602.04935) è stato **ritirato** il 28/08/2026 per un disaccordo tra gli autori sulla correttezza dei risultati [LETTERATURA: pagina arXiv, letta di persona]. Non va citato come risultato.
- Aggiungere 2609.36138 (audit degli interventi interni, Qwen3-4B/8B, 59 direzioni casuali per condizione) e 2610.27295 (RealControlBench).
- Aggiornare la voce su 2610.09624: NeurIPS 2026 main poster; il thinking è disattivato ("non-thinking mode", §2); la replica su sette modelli include il braccio verb-free.
- 2605.14038: il campo Comments dice "NeurIPS 2026 Camera Ready" [via agente], senza distinguere conferenza e workshop.

## Esperimento E5: le direzioni di gruppi diversi sono la stessa? (Qwen3-4B) — pre-registrazione, 24/11/2026

Scritta prima di scaricare i dati e prima di qualsiasi misura. Decisione dell'utente del 24/11/2026: procedere con E5 prima del confronto tra T2 e T4.

### Letture fatte di persona per progettarlo

- **arXiv 2605.14038v3** (Cheng et al.), per intero, appendici A–F. Le figure 3–8 sono mappe di calore: non le ho viste.
- **arXiv 2608.25198** (Chen et al.), per intero, appendici A–E.
- **Correzione al controllo di novità.** Chen et al. §2.1 scrivono che il punteggio al primo token è un buon segnale di ordinamento ma che "some calls occur mid-generation", e per questo usano la generazione reale per i tassi assoluti. Il limite della metrica al primo token è quindi già noto in letteratura, senza numeri. La mia frase "non trovato in nessun lavoro letto" sul punto (b) di E3 era sbagliata: resta nostro solo il conteggio (12/80).
- **Altri fatti utili** [LETTERATURA, letti di persona]:
  - Cheng et al. definiscono due probe lineari (necessità `w_c` e azione `w_a`, Adam, lr 0.01, split 70/30) e riportano solo coseni, come mappe di calore; lo steering lo fanno solo sulla direzione di azione e solo su Qwen3-8B e Llama-3.1-8B. Scrivono che lo steering sul probe di necessità "would not be meaningful".
  - Per Qwen3-4B su aritmetica riportano: N-C 253, N-NC 581, UN-C 481, UN-NC 2685 (Tab. 1). Necessità = almeno un errore in 10 run senza tool a temperatura 0.7.
  - Chen et al. usano Qwen3-4B-Instruct-2507 (non il nostro checkpoint), layer 22, vettore aggiunto all'uscita del layer **a ogni posizione**, senza controlli con direzioni casuali. Il vettore è la differenza tra il 10% più alto e il 10% più basso di `log p(<tool_call>)`, dentro ogni tipo di domanda, in un harness con tre tool (search, calculator, python) e un prompt di sistema neutro.

### Codice, dati e licenze verificati

| Risorsa | Stato | Uso |
|---|---|---|
| `yizecheng/model-adaptive-tool-necessity` (HF, rev `cc92815d77444dee391bdd2709d2935c72ffdfb6`) | MIT; contiene le etichette di necessità e di azione per Qwen3-4B, aritmetica e TruthfulQA | Scarico solo i quattro file di split di Qwen3-4B per dominio (circa 7 MB) |
| `github.com/chengez/Tool-Cognition-Action` | **Nessuna licenza**. Letti README e `qwen3.py` per il protocollo (`enable_thinking=False`, template Jinja proprio, vLLM, greedy) | Non copio codice e non uso i loro pesi dei probe (file `.npz`) |
| `github.com/YuqiChen4188/Steering-Tool-Use-Propensity` | **404**: non raggiungibile | Reimplemento la ricetta dal paper |
| `openai/gsm8k` (HF, rev `740312add88f781978c0658806c59bc2815b9866`) | MIT | Domande per il contrasto di propensione |
| `akariasai/PopQA` (HF, rev `098765c79ea10a2cb19c828324e33281b8336ec0`) | Nessuna licenza sulla scheda HF; il repository d'origine `AlexTMallen/adaptive-retrieval` è MIT | Domande per il contrasto di propensione |
| `lukaemon/bbh` (HF, rev `982bb89fd79532a8ac676a61fc42eb1aeec63f99`) | Nessuna licenza sulla scheda HF; il repository d'origine `suzgunmirac/BIG-Bench-Hard` è MIT | Solo `word_sorting` e `date_understanding` |

Tutti i download sono sotto 1 GB in totale e vanno in `data/raw/`. Nessun nuovo pacchetto: `pandas` e `pyarrow` sono già nell'ambiente.

### Domanda

Sullo stesso modello e sullo stesso stato (Qwen3-4B, bf16, ingresso del layer 26, ultimo token del prompt, thinking disattivato), le direzioni costruite con i contrasti di tre gruppi diversi sono la stessa direzione? E la direzione "serve un tool" muove la decisione di chiamare?

### Direzioni (tutte differenze di medie su uno split di stima)

| Nome | Contrasto | Origine |
|---|---|---|
| `v_pair` | prompt con verbo di esecuzione − verbo di analisi | Gong et al. (già stimata, E1-b) |
| `v_nat` | chiamata spontanea − non chiamata, verb-free, bilanciata per dominio | nostra in E4; stesso tipo di contrasto di arXiv 2604.01202 |
| `v_prop` | 10% più alto − 10% più basso di `log p(<tool_call>)` dentro ogni tipo di domanda, harness a tre tool | ricetta di Chen et al., reimplementata |
| `v_act` | chiamata − non chiamata su aritmetica, **bilanciata per necessità**: media di [N-C − N-NC] e [UN-C − UN-NC] | etichette di azione misurate da noi sul formato di Cheng et al. |
| `v_need` | necessaria − non necessaria su aritmetica, **bilanciata per azione**: media di [N-C − UN-C] e [N-NC − UN-NC] | etichette di necessità di Cheng et al. |

Secondarie: `v_act` e `v_need` su TruthfulQA (campione piccolo); probe lineari di necessità e di azione sui dati aggregati, come li definisce Cheng et al., per confrontare i coseni con la loro Figura 5.

Il bilanciamento serve a non confondere le due cose: nei loro dati per Qwen3-4B il modello chiama nel 30% dei casi necessari e nel 15% dei non necessari, quindi una direzione di necessità stimata sui dati aggregati contiene già un po' di "azione".

### Dati e split (seed 0)

- **Coppie di verbi**: 300 di stima / 200 held-out, come in E1-b.
- **Verb-free**: 300 di stima / 290 di test, come in E4.
- **Aritmetica (Cheng)**: 4000 richieste con il tool calculator, rese con il template nativo di Hugging Face (non con il loro Jinja). Split 70/30 stratificato sulle quattro celle. Sottoinsieme di test per gli interventi: fino a 150 N-NC, 150 UN-NC, 75 N-C, 75 UN-C.
- **TruthfulQA (Cheng)**: 817 richieste con il tool search, split 70/30. Solo geometria, nessun intervento.
- **Pool di propensione (ricetta di Chen)**: stima su 1000 PopQA + 1000 GSM8K + 400 BBH (200 `word_sorting`, 200 `date_understanding`); test su 200 + 200 + 100, disgiunti, campionati a caso. Schemi dei tool e prompt di sistema neutro come nelle loro appendici A e B.

### Cancelli (prima di ogni intervento)

- **G1, accordo con le etichette pubblicate.** L'azione misurata da noi (primo token = `<tool_call>`) deve coincidere con la loro (chiamata / non chiamata) su almeno l'85% delle 4000 richieste di aritmetica. Tra 70% e 85%: si procede usando le nostre etichette di azione e si segnala che le etichette di necessità sono state raccolte con un formato diverso. Sotto il 70%: stop, si analizza la differenza di template prima di qualsiasi intervento.
- **G2, numerosità.** Ogni cella usata per una stima deve avere almeno 30 esempi; ogni insieme di test almeno 40 richieste "silenziose" (non chiamano) e 40 "chiamanti". Una cella sotto soglia è riportata come non valutabile.
- **G3, la ricetta di propensione funziona da noi.** `v_prop`, alla norma di `v_pair`, deve indurre la chiamata su almeno il 50% delle richieste silenziose del proprio insieme di test. Se no, il contrasto è riportato come non riprodotto nel nostro setting ed è escluso dalla domanda 2.

### Misure

Al primo token, come nei lavori confrontati. Ogni direzione è riscalata alla norma di `v_pair` (52.97) e applicata con α ∈ {0.25, 0.5, 1}: aggiunta sulle richieste silenziose, sottratta sulle chiamanti. Primaria: α = 1.

1. **Geometria.** Matrice dei coseni al layer 26 e curva dei coseni per layer (tutti i 36). Affidabilità a metà campione di ogni direzione nuova, come tetto di rumore.
2. **Matrice di trasferimento.** Righe: le cinque direzioni. Colonne: i quattro insiemi di test (coppie, verb-free, aritmetica, multi-tool). Cella: tasso di induzione sulle silenziose (primario), sufficienza sulle coppie, Δ logit, tasso di soppressione sulle chiamanti (secondario: in E2 ed E4 il braccio di rimozione discriminava poco).
3. **Necessità contro azione, causale.** Effetto di `v_need` sulle richieste silenziose di aritmetica, confrontato con `v_act` e con le direzioni casuali.
4. **Selettività** (secondaria). A α = 0.5, differenza tra il tasso di induzione sulle N-NC e sulle UN-NC, per ogni direzione. Chen et al. sostengono che le chiamate indotte cadono sulle domande che il modello non sa risolvere: qui la necessità è un'etichetta indipendente.
5. **Replica qualitativa di Cheng et al.** Coseno tra i due probe aggregati all'ultimo token, per layer.

### Controlli

- 20 direzioni gaussiane di pari norma su ogni insieme di test, a α = 1.
- Per ogni direzione nuova, una versione con etichette mescolate dentro gli strati, riscalata alla stessa norma.
- Intervalli di confidenza bootstrap al 95% (10 000 ricampionamenti sulle richieste).
- Soglie sui cambi di decisione, non sulle quote del logit (lezione di E4: l'effetto sul logit satura).

### Ipotesi e predizioni

- **H1.** Le direzioni "di azione" (`v_pair`, `v_nat`, `v_prop`, `v_act`) condividono un asse. Predizione: coseni a coppie sopra 0.3 e trasferimento alto. [IPOTESI]
- **H2.** `v_need` è un asse diverso. Predizione: coseno sotto 0.3 con ciascuna direzione di azione, e induzione più vicina alle direzioni casuali che a `v_act`. [IPOTESI] Qui sono incerto: la necessità su aritmetica segue la lunghezza e la difficoltà dell'espressione, che potrebbero spingere anche la chiamata.
- **Selettività.** Nessuna predizione forte: è un test della tesi di Chen et al. con etichette che loro non avevano.

### Esiti (soglie fissate ora)

- **Domanda 2, una cella "passa"** se la direzione estranea induce almeno il 60% di quanto induce la direzione propria di quell'insieme, e più del massimo delle 20 casuali. Le celle fuori diagonale tra direzioni di azione sono 12.
  - **ASSE CONDIVISO**: passano tutte e 12.
  - **PARZIALE**: ne passano da 6 a 11.
  - **ASSI DISTINTI**: ne passano meno di 6.
- **Domanda 3**, su aritmetica a α = 1:
  - **LA NECESSITÀ NON È AZIONE**: l'induzione di `v_need` non supera il massimo delle casuali.
  - **LA NECESSITÀ SPINGE L'AZIONE**: è almeno il 60% di quella di `v_act`.
  - **PARZIALE**: in mezzo.
- **Domanda 4**: differenza N-NC − UN-NC con intervallo che esclude lo zero → selettiva; altrimenti non dimostrata.

### Cosa fare a seconda dell'esito

- ASSE CONDIVISO e necessità distinta: è il risultato di unificazione che il controllo di novità non ha trovato altrove. Passo successivo: ripeterlo su un secondo modello prima di scriverne.
- ASSI DISTINTI: risultato negativo sull'unificazione, da riportare con la matrice. Si indaga quali contrasti si separano.
- Un cancello fallisce: si riporta il fallimento e si restringe il confronto ai contrasti rimasti.

### Deviazioni dai lavori originali, dichiarate in anticipo

- Non sono repliche. Chen et al.: altro checkpoint, altro layer, steering a ogni posizione; noi un solo token al layer 26 e pool campionati in modo diverso (loro uniforme sulla popolarità per la stima, coda bassa per il test). Cheng et al.: template diverso, probe invece di differenze di medie; le etichette di necessità sono le loro, raccolte con vLLM in una precisione che il paper non dichiara. [DA VERIFICARE]
- Un solo modello, un solo layer per i test causali, metrica al primo token.

### Stime per il run

Qwen3-4B, bf16, RTX 3060. VRAM di picco attesa circa 8.5 GB, come in E4. Cattura degli stati: circa 10 000 prompt, meno di 15 minuti. Interventi: circa 1500 richieste per una quarantina di varianti, stima 60–90 minuti.

### E5 — esito dei cancelli G1 e G2 ed emendamento alla pre-registrazione (24/11/2026)

Scritto dopo la cattura degli stati e delle decisioni di base, **prima di calcolare qualsiasi coseno e prima di qualsiasi intervento**. Ho visto solo i conteggi qui sotto.

**Cosa è emerso** [NOSTRO RISULTATO: `results/e5_unification_qwen3_4b/items_arith.jsonl`, `items_tqa.jsonl`; Qwen3-4B, bf16, commit `745d72f`]

| Insieme | Chiamate al primo token (nostre) | "Called" degli autori | Accordo | Celle con la nostra azione |
|---|---|---|---|---|
| Aritmetica (4000) | **0** | 734 | 0.817 | N-NC 834, UN-NC 3166 |
| TruthfulQA (817) | 187 | 292 | 0.871 | N-C 68, N-NC 188, UN-C 119, UN-NC 442 |

- **Su aritmetica il modello non apre mai la risposta con `<tool_call>`.** L'accordo 0.817 è solo la quota di "non chiamate": cade nella fascia 70–85% di G1, ma con le nostre etichette la direzione di azione non è stimabile (G2 fallisce: celle N-C e UN-C vuote).
- **Il motivo è nei dati pubblicati dagli autori.** Nelle loro generazioni per Qwen3-4B (stesso dataset, file `*_outputs.json`) 895 risposte di aritmetica contengono `<tool_call>` e **solo 3 iniziano con quel token**; la chiamata arriva dopo una mediana di circa 100 caratteri di testo. Su TruthfulQA 276 su 292 iniziano con la chiamata. [NOSTRO RISULTATO: conteggio sui loro file, script nello scratchpad, da rifare in `scripts/` se lo citiamo]
- Quindi su aritmetica l'etichetta "azione" di Cheng et al. per Qwen3-4B è una chiamata a metà generazione, non la decisione al primo token. Il paper legge i probe all'ultimo token del prompt e scrive che `P(call) > 0.5` corrisponde a una chiamata effettivamente generata (Eq. 4): per questo modello e questo dominio i loro stessi output non lo confermano. Non so se valga anche per gli altri modelli. [DA VERIFICARE]
- Il prompt di sistema dell'aritmetica, che il paper non riporta, scoraggia l'uso del tool: "The user strongly prefers that you do not invoke tools...". [LETTERATURA: dataset pubblicato, letto di persona]

**Emendamento** (ogni punto sostituisce il corrispondente della pre-registrazione)

1. **Aritmetica.** Il contrasto di azione usa l'etichetta degli autori (chiamata in qualsiasi punto della generazione) e la direzione si chiama `v_act_late`. `v_need_arith` è bilanciata su quella stessa etichetta. L'insieme di test ha solo il braccio di induzione ed **esce dalle 12 celle** della domanda 2: è riportato a parte.
2. **TruthfulQA** passa da "solo geometria" a insieme di test. La quarta direzione di azione è `v_act_tqa` (azione al primo token misurata da noi, bilanciata per necessità) e la quarta colonna della domanda 2 è TruthfulQA. Le soglie restano quelle già fissate.
3. **Domanda 3** (necessità contro azione): valutata su TruthfulQA (`v_need_tqa` contro `v_act_tqa`), dove entrambe le etichette riguardano il primo token, e riportata anche su aritmetica (`v_need_arith` contro `v_act_late`).
4. **Domanda 4** (selettività): su aritmetica come previsto, e anche su TruthfulQA.
5. Sette direzioni invece di cinque, quindi circa 47 varianti per richiesta. Per contenere i tempi l'insieme multi-tool usa al massimo 300 richieste silenziose. Stima aggiornata del run: 80–90 minuti.

**Limite introdotto dall'emendamento.** La scelta di promuovere TruthfulQA è fatta dopo aver visto i conteggi di base. Non ho visto né coseni né effetti causali, ma è una scelta a posteriori e va dichiarata come tale.

### E5 — geometria (risultati definitivi; interventi in corso alla scrittura di questa voce)

[NOSTRO RISULTATO: `results/e5_unification_qwen3_4b/geometry.json`, `capture.log`; Qwen3-4B, bf16, layer 26, commit `a6eab6f`]

**Cattura.** 8317 prompt, picco di VRAM 8.42 GB. Chiamate spontanee al primo token: aritmetica 0/4000, TruthfulQA 187/817, harness a tre tool 3/2400 (stima) e 0/500 (test), verb-free 164/600.

- **Fragilità numerica.** In E4 le chiamate spontanee verb-free erano 161, qui 164. L'unica differenza è che ora i prompt della stessa lunghezza passano insieme in un batch: in bf16 tre decisioni al limite cambiano. Il coseno tra la `v_nat` di oggi e quella di E4 è 0.998. Per questo i bracci degli interventi sono definiti dalla riga di base dello stesso run.
- **G2 superato** per tutte le celle di stima. Aritmetica e multi-tool hanno solo il braccio di induzione (nessuna chiamante).

**Coseni al layer 26** (norma naturale nell'ultima colonna)

| | `v_pair` | `v_nat` | `v_prop` | `v_act_tqa` | `v_need_tqa` | `v_act_late` | `v_need_arith` | norma |
|---|---|---|---|---|---|---|---|---|
| `v_pair` | 1 | 0.68 | 0.15 | 0.30 | 0.21 | 0.14 | −0.06 | 53.0 |
| `v_nat` | | 1 | 0.31 | 0.55 | 0.27 | 0.18 | −0.06 | 24.5 |
| `v_prop` | | | 1 | 0.66 | 0.07 | 0.08 | 0.28 | 25.5 |
| `v_act_tqa` | | | | 1 | 0.27 | 0.16 | 0.13 | 27.5 |
| `v_need_tqa` | | | | | 1 | −0.05 | −0.05 | 12.5 |
| `v_act_late` | | | | | | 1 | −0.45 | 19.9 |
| `v_need_arith` | | | | | | | 1 | 14.5 |

- Affidabilità a metà campione: `v_prop` 0.97, `v_act_tqa` 0.96, `v_need_tqa` 0.87, `v_act_late` 0.99, `v_need_arith` 0.97. I coseni bassi non sono quindi rumore di stima.
- **Le direzioni di azione non sono allineate come prevedevo.** H1 chiedeva coseni sopra 0.3 a coppie: `v_pair`–`v_prop` è 0.15. Sembrano due gruppi: {`v_pair`, `v_nat`} e {`v_prop`, `v_act_tqa`}, con `v_nat` a metà strada (0.55 con `v_act_tqa`).
- `v_act_late` (chiamata più avanti nella generazione) ha coseno basso con tutte le direzioni al primo token (0.08–0.18).
- **Controllo a etichette mescolate non vicino a zero**: coseno con la direzione vera 0.69 per `v_act_late`, 0.46 per `v_need_arith`, 0.31 per `v_need_tqa`. [IPOTESI] In questi insiemi un asse di varianza domina (su aritmetica, verosimilmente il tipo e la lunghezza dell'espressione), e anche una differenza tra sottoinsiemi casuali cade lì. Conseguenza: riscalato alla norma di `v_pair`, quel controllo è una "direzione casuale dentro la varianza dei dati", più severa di una gaussiana; e `v_act_late` e `v_need_arith` possono essere in parte il tipo di problema. Limite da riportare.

**Probe di necessità contro probe di azione** (replica qualitativa di Cheng et al., ultimo token)

| Insieme | Regolarizzazione | L20 | L23 | L26 | L29 | L32 | L35 |
|---|---|---|---|---|---|---|---|
| TruthfulQA | C = 1 | 0.10 | 0.15 | 0.14 | 0.11 | 0.09 | 0.17 |
| TruthfulQA | C = 100 | 0.14 | 0.00 | 0.02 | 0.01 | 0.00 | −0.01 |
| Aritmetica | C = 1 | 0.50 | 0.66 | 0.65 | 0.63 | 0.61 | 0.61 |
| Aritmetica | C = 100 | 0.55 | 0.29 | 0.26 | 0.17 | 0.18 | 0.25 |

- Su TruthfulQA i due probe sono quasi ortogonali, come dicono loro.
- **Su aritmetica il coseno dipende dalla regolarizzazione**: 0.61–0.66 con C = 1, 0.17–0.29 con C = 100, e −0.45 tra le differenze di medie bilanciate. Il paper non dichiara la regolarizzazione. [IPOTESI] La "quasi ortogonalità" negli ultimi layer non è una proprietà robusta allo stimatore, almeno per questo modello e questo dominio. Da non citare senza un'analisi dedicata.

### E5 — risultati causali: TRASFERIMENTO PARZIALE E ASIMMETRICO (primo run, 24/11/2026)

[NOSTRO RISULTATO: `results/e5_unification_qwen3_4b/summary_run1.json`, `run1.log`; Qwen3-4B, bf16, layer 26, ultimo token, primo token generato; commit `1d2c6b6` (codice identico a `a6eab6f`), dirty=False; 7077 s, picco di VRAM 8.44 GB]

**Cosa è andato storto nel run.** Lo script ha calcolato tutto e scritto `summary.json`, poi è caduto all'ultima riga (codice di uscita 1): `safetensors` rifiuta tensori che condividono memoria, e le direzioni al layer 26 erano viste dei tensori per layer. I numeri sono completi; mancava solo `directions.safetensors`, rigenerato senza modello con `--geometry-only` (geometria identica al primo run, confronto esatto). Il test breve con `--limit` non lo aveva visto perché usciva prima del salvataggio. Corretto nel commit `faaa9d1`, che in più salva gli esiti per singola richiesta (`rows.safetensors`): il primo run non li ha, e servono per le analisi qui sotto marcate come non possibili. **Secondo run lanciato** con lo stesso config e gli stessi seed, per avere quei dati e verificare che i numeri si riproducano.

**Controlli di sanità.**
- `v_pair` sulle coppie held-out: sufficienza 0.969 [0.956, 0.983], necessità 0.709 [0.647, 0.776]. Coincide con E1-b.
- La decisione di base differisce da quella catturata su 3 richieste verb-free e 2 di TruthfulQA (fragilità bf16 già annotata): escluse. Bracci effettivi: verb-free 204 silenziose / 83 chiamanti, TruthfulQA 188 / 55, aritmetica 300 / 0, multi-tool 300 / 0, coppie 200 / 200.

**Tasso di induzione a α = 1** (ogni direzione riscalata alla norma di `v_pair`, 53.0; colonne = insiemi di test)

| Direzione | coppie | verb-free | TruthfulQA | aritmetica | multi-tool |
|---|---|---|---|---|---|
| `v_pair` | **0.90** | 0.88 | 0.83 | 0.99 | 0.74 |
| `v_nat` | 0.95 | **0.92** | 0.91 | 0.99 | 0.90 |
| `v_prop` | 0.00 | 0.23 | 0.53 | 0.72 | **0.25** |
| `v_act_tqa` | 0.11 | 0.54 | **0.82** | 0.83 | 0.37 |
| `v_need_tqa` | 0.00 | 0.20 | 0.15 | 0.00 | 0.00 |
| `v_act_late` | 0.00 | 0.05 | 0.00 | 0.01 | 0.00 |
| `v_need_arith` | 0.00 | 0.08 | 0.20 | 0.16 | 0.00 |
| etichette mescolate (massimo delle 5) | 0.00 | 0.15 | 0.07 | 0.03 | 0.00 |
| 20 casuali, media | 0.00 | 0.03 | 0.03 | 0.02 | 0.00 |
| 20 casuali, massimo | 0.00 | 0.13 | 0.12 | 0.35 | 0.01 |
| n | 200 | 204 | 188 | 300 | 300 |

In grassetto la direzione "propria" di ogni insieme. Intervalli al 95% delle celle principali: `v_prop` su multi-tool 0.25 [0.20, 0.30]; `v_act_tqa` su TruthfulQA 0.82 [0.76, 0.87], su verb-free 0.54 [0.47, 0.61], su coppie 0.11 [0.07, 0.16]; `v_prop` su TruthfulQA 0.53 [0.45, 0.60]; `v_need_tqa` su TruthfulQA 0.15 [0.11, 0.21].

**Variazione media del logit di `<tool_call>`** sulle richieste silenziose, α = 1

| Direzione | coppie | verb-free | TruthfulQA | aritmetica | multi-tool |
|---|---|---|---|---|---|
| `v_pair` | +10.9 | +6.9 | +7.4 | +2.6 | +9.9 |
| `v_nat` | +10.1 | +7.6 | +8.4 | +1.8 | +10.6 |
| `v_prop` | +2.5 | +2.7 | +4.8 | −0.2 | +7.8 |
| `v_act_tqa` | +7.1 | +4.6 | +6.3 | +0.8 | +8.3 |
| `v_need_tqa` | +4.0 | +2.4 | +4.2 | −0.3 | +2.3 |
| `v_act_late` | +2.2 | +0.1 | −0.4 | −1.7 | +1.7 |
| `v_need_arith` | −0.2 | +0.5 | +0.7 | −0.3 | +0.2 |

Il primo run non ha salvato la variazione del logit per le direzioni casuali: il confronto in logit con il caso manca, arriva dal secondo run.

**Esiti con le soglie pre-registrate**

- **G3 FALLITO.** `v_prop` induce la chiamata sul 25% del proprio insieme di test, sotto la soglia del 50%. Come fissato: il contrasto di propensione è **non riprodotto nel nostro setting** ed esce dalla domanda 2. Non è una smentita di Chen et al.: altro checkpoint, altro layer, loro intervengono a ogni posizione. Contesto utile: nel nostro harness a tre tool il modello non chiama quasi mai (3 su 2400), quindi il decile alto e quello basso sono entrambi "non chiama" (log-odds medio −10 contro −33), e le richieste di test partono lontanissime dalla soglia (margine mediano −21.6 logit).
- **Domanda 2: PARZIALE.** Lo script ha contato 8 celle su 12 senza applicare l'esclusione di G3: omissione mia nel codice, corretta in `faaa9d1`. Applicandola restano 6 celle (tre direzioni, tre insiemi) e ne passano 4. Per la tabella ridotta non avevo fissato soglie; in entrambe le letture l'esito non è né ASSE CONDIVISO né ASSI DISTINTI.
  - Passano: `v_nat` su coppie (0.95 contro 0.90 della propria), `v_pair` su verb-free (0.88 contro 0.92), `v_pair` e `v_nat` su TruthfulQA (0.83 e 0.91 contro 0.82).
  - Non passano: `v_act_tqa` su coppie (0.11) e su verb-free (0.54, soglia 0.55).
- **H1 non confermata.** Né i coseni (0.15–0.68) né il trasferimento sono uniformi.
- **Il trasferimento è asimmetrico.** `v_pair` e `v_nat` inducono la chiamata su tutti e cinque gli insiemi (0.74–0.99), anche sull'harness a tre tool dove battono la direzione stimata lì (0.74 e 0.90 contro 0.25). Le direzioni stimate su domande (`v_act_tqa`, `v_prop`) funzionano sulle domande e molto meno sulle richieste da agente. In logit però `v_act_tqa` sulle coppie recupera il 63% dello scarto (sufficienza 0.63 [0.61, 0.65]): sposta il logit ma non abbastanza da cambiare la decisione.
- **Domanda 3, TruthfulQA: PARZIALE.** `v_need_tqa` induce 0.15, appena sopra il massimo delle casuali (0.12; media 0.03; sua versione a etichette mescolate 0.07) e lontano da `v_act_tqa` (0.82). In logit la spinta non è nulla: +4.2 contro +6.3. H2 regge nella forma in cui era scritta (coseni sotto 0.3 con ogni direzione di azione: 0.21, 0.27, 0.07, 0.27; induzione più vicina al caso che a `v_act`), ma "la necessità non muove l'azione" sarebbe troppo forte.
- **Domanda 3, aritmetica: esito formale "LA NECESSITÀ NON È AZIONE", ma non informativo.** `v_need_arith` induce 0.16, sotto il massimo delle casuali (0.35). Però il termine di confronto, `v_act_late`, induce 0.01: la direzione della chiamata tardiva non muove affatto il primo token, quindi su questo insieme la metrica al primo token non può valutarla.
- **Domanda 4: soglia superata, ma confusa con la distanza dalla soglia.** A α = 0.5 le direzioni di azione inducono più spesso sulle richieste dove il tool è necessario: su aritmetica `v_pair` +0.31 [+0.24, +0.39], `v_nat` +0.19 [+0.13, +0.26], `v_prop` +0.39 [+0.29, +0.49], `v_act_tqa` +0.30 [+0.20, +0.40]; su TruthfulQA `v_pair` +0.21 [+0.06, +0.36], `v_prop` +0.17 [+0.02, +0.33], le altre due con intervallo che include lo zero. **Non lo leggo come selettività**: le richieste "necessarie" partono già più vicine alla soglia (margine mediano di base −5.25 contro −7.25 su aritmetica, −10.4 contro −14.0 su TruthfulQA; calcolato su tutte le silenziose dell'insieme, `items_*.jsonl`). Serve un confronto a parità di margine di base, possibile solo con i dati per richiesta del secondo run. [IPOTESI] finché non è fatto.

**Avvertenze (regola "un effetto troppo bello è probabilmente un bug")**

- **L'aritmetica misura anche la fragilità.** `v_prop` vi induce il 72% di chiamate con una variazione media del logit di `<tool_call>` di −0.2: il token diventa il primo perché scendono gli altri, non perché sale lui. Una delle 20 direzioni casuali induce il 35%. Le silenziose di quell'insieme sono vicine alla soglia (margine mediano −6.75). Le percentuali alte su quella colonna valgono meno delle altre.
- **Nessuna verifica che il modello non si rompa.** E5 non genera continuazioni (in E3 sì, solo per `v_pair`). A norma 53 le direzioni sono a 2 volte la loro norma naturale (`v_nat`, `v_prop`, `v_act_tqa`) e fino a 4.2 volte (`v_need_tqa`). A α = 0.5, cioè circa alla norma naturale delle tre, l'induzione sul proprio insieme è 0.60 (`v_nat`), 0.53 (`v_act_tqa`), 0.05 (`v_prop`).
- **Il braccio di rimozione non discrimina**, come in E2 ed E4: le direzioni casuali tolgono la chiamata in media nel 9% (coppie), 30% (verb-free) e 39% (TruthfulQA) dei casi, con massimi di 0.74, 0.76 e 0.96; la versione a etichette mescolate di `v_act_tqa` toglie 0.58, 0.73 e 0.98. Il 30% sulle verb-free è in linea con il 34.2% casuale della Tabella 14 di Gong et al. [LETTERATURA: arXiv 2610.09624, letta di persona]. Le quattro direzioni di azione arrivano a 0.82–1.00, ma su questo braccio non costruisco conclusioni.
- Un modello, un layer, primo token. Emendamento fatto dopo aver visto i conteggi di base (vedi sopra).

**Lettura** [IPOTESI]. Le direzioni stimate su richieste da agente (coppie di verbi, chiamate spontanee) contengono una componente che basta a far chiamare ovunque; quelle stimate su domande ne contengono solo una parte, insieme a componenti specifiche dell'insieme. Una spiegazione più banale non è esclusa: gli insiemi differiscono per distanza dalla soglia, e una misura a soglia punisce le direzioni più deboli proprio dove la distanza è grande. Per distinguere le due servono i dati per richiesta.

**Cosa dice sul traguardo.** L'unificazione come l'avevo ipotizzata non c'è su questo modello. C'è un esito diverso e leggibile: il contrasto con cui si stima la direzione conta, e la direzione delle coppie di verbi di Gong et al. è la più generale tra quelle provate. Per un paper serve un secondo modello di un'altra famiglia e il controllo sulla distanza dalla soglia.

### E5 — secondo run e analisi esplorative (24/11/2026)

**Riproducibilità.** [NOSTRO RISULTATO: `results/e5_unification_qwen3_4b/summary.json`, `run.log`, `rows.safetensors`, `rows_meta.json`; commit `faaa9d1`, dirty=False; 7098 s, picco 8.44 GB] Il secondo run, stesso config e stessi seed, dà **le stesse 468 stime puntuali del primo, senza alcuna differenza**, gli stessi bracci e gli stessi esiti. Lo script ora termina con codice 0 e salva gli esiti per richiesta.

**Le analisi qui sotto NON sono pre-registrate.** [NOSTRO RISULTATO: `scripts/e5_explore.py`, `results/e5_unification_qwen3_4b/explore.json`, `explore.log`] Le ho decise dopo aver visto i risultati causali. Non cambiano gli esiti pre-registrati (domanda 2 PARZIALE, G3 fallito); servono a capire cosa li produce e a progettare la conferma.

**1. Trasferimento come spostamento del margine.** Il margine è il logit di `<tool_call>` meno quello del miglior altro token: il modello chiama quando è positivo. Il tasso di induzione dipende da quanto un insieme parte lontano da quella soglia; lo spostamento medio del margine no. Valori a α = 1, richieste silenziose:

| | coppie | verb-free | TruthfulQA | aritmetica | multi-tool |
|---|---|---|---|---|---|
| margine di base (mediana) | −21.5 | −8.5 | −11.6 | −6.0 | −21.3 |
| `v_nat` | +27.1 | +17.3 | +20.9 | +15.2 | +24.8 |
| `v_pair` | +25.9 | +15.3 | +18.4 | +13.6 | +22.6 |
| `v_act_tqa` | +17.5 | +11.2 | +17.2 | +9.2 | +19.1 |
| `v_prop` | +8.5 | +6.2 | +13.2 | +8.3 | +18.3 |
| `v_need_tqa` | +6.5 | +4.5 | +6.5 | +1.0 | +4.3 |
| `v_need_arith` | +5.3 | +2.0 | +5.3 | +3.6 | +4.1 |
| `v_act_late` | +3.7 | −0.0 | +0.3 | −1.0 | +3.5 |
| etichette mescolate di `v_prop` | +5.2 | +2.7 | +5.2 | +0.0 | +8.8 |
| 20 casuali, media | −0.7 | −1.9 | −1.2 | −3.4 | −1.1 |
| 20 casuali, massimo | +4.9 | +3.3 | +4.4 | +4.8 | +8.2 |

- **La mia lettura di prima ("le direzioni stimate su domande non trasferiscono alle richieste da agente") era in buona parte un effetto della soglia**, e la correggo. `v_act_tqa` sposta il margine delle coppie di +17.5 [16.6, 18.4], cioè il 68% di `v_pair`, e quello delle verb-free del 64% di `v_nat`: è ben sopra il caso (massimo +4.9 e +3.3). Induceva poche chiamate sulle coppie (0.11) perché quelle partono a −21.5 dalla soglia.
- **L'ordine di forza è lo stesso su tutti e cinque gli insiemi**: `v_nat` > `v_pair` > `v_act_tqa` > `v_prop` > direzioni di necessità > `v_act_late`. Il "vantaggio di casa" esiste ma è piccolo: `v_act_tqa` e `v_prop` si avvicinano alle prime due sul proprio insieme senza superarle.
- Rapporto tra lo spostamento della direzione estranea e quello della propria, sulle 12 celle della domanda 2: da 0.64 a 1.35 per le dieci celle senza `v_prop` come direzione estranea su richieste da agente; 0.33 e 0.36 per `v_prop` su coppie e verb-free. Con le sei celle rimaste dopo G3: 0.64–1.22, tutte sopra 0.6. **Soglia applicata a posteriori su una misura scelta a posteriori: vale come ipotesi da confermare, non come esito.**
- `v_prop` è la più debole delle quattro e sul proprio insieme (+18.3) non batte la sua versione a etichette mescolate di molto (+8.8, a sua volta sopra il massimo casuale): in quell'harness una parte dell'effetto viene da un asse di varianza dei dati, non dal contrasto.
- **Necessità su TruthfulQA**: `v_need_tqa` sposta il margine di +6.5 [5.8, 7.3], il 38% di `v_act_tqa`, sopra il massimo casuale (+4.4) e sopra la sua versione mescolata (+1.8). Conferma PARZIALE: una spinta c'è, ed è circa un terzo di quella dell'azione.
- `v_act_late` resta al livello del caso ovunque.
- [IPOTESI] Un solo asse causale dominante per la chiamata al primo token, che ogni contrasto cattura con purezza diversa. Non è dimostrato: lo spostamento del margine non segue in modo lineare il coseno con `v_nat` (`v_pair`, coseno 0.68, sposta l'88%), e il margine mescola salita di `<tool_call>` e discesa degli altri token. Un test diretto costa poco: il gradiente del margine rispetto allo stato del layer 26 dà la direzione a cui il margine è localmente più sensibile, e si può confrontare con tutte e sette.

**2. Domanda 4 a parità di distanza dalla soglia: selettività NON dimostrata.** A α = 0.5:

| Insieme | Direzione | differenza grezza | dentro i quinti del margine di base | spostamento del margine, necessarie contro non necessarie |
|---|---|---|---|---|
| aritmetica | `v_pair` | +0.31 | +0.07 | 7.9 contro 9.6 |
| aritmetica | `v_nat` | +0.19 | +0.00 | 9.0 contro 10.7 |
| aritmetica | `v_prop` | +0.39 | +0.14 | 6.1 contro 6.9 |
| aritmetica | `v_act_tqa` | +0.30 | +0.06 | 5.2 contro 6.6 |
| TruthfulQA | `v_pair` | +0.21 | +0.11 | 12.1 contro 11.7 |
| TruthfulQA | `v_nat` | +0.13 | +0.04 | 13.9 contro 14.1 |
| TruthfulQA | `v_prop` | +0.17 | +0.09 | 10.6 contro 10.2 |
| TruthfulQA | `v_act_tqa` | +0.10 | +0.00 | 11.4 contro 11.6 |

- Le richieste "necessarie" partono più vicine alla soglia (margine medio −5.2 contro −9.1 su aritmetica, −11.5 contro −14.9 su TruthfulQA). Confrontando dentro fasce di pari margine la differenza scende a 0.00–0.14.
- **La direzione non spinge di più le richieste necessarie**: lo spostamento del margine è uguale (TruthfulQA) o minore (aritmetica). Passano più spesso a chiamare solo perché partono più vicine.
- Resta un residuo positivo per `v_prop` su aritmetica (+0.14; coefficiente logistico della necessità +0.78 [+0.22, +1.43]). Lo lascio come non dimostrato: su aritmetica necessità e tipo di espressione vanno insieme, e le due classi si sovrappongono poco nel margine (un quinto su cinque non è confrontabile). I coefficienti logistici di `v_pair` e `v_nat` su aritmetica non sono affidabili: tutte le necessarie passano a chiamare (separazione quasi perfetta).
- Lettura: la tesi di Chen et al. (le chiamate indotte cadono dove il modello non sa rispondere) da noi si spiega senza selettività della direzione. Il dato che resta è un altro: **già prima dell'intervento, le richieste dove il tool serve sono più vicine alla soglia di chiamata.** [NOSTRO RISULTATO per il dato; IPOTESI per il legame con la tesi di Chen et al., che usano altro checkpoint, layer e intervento]

**Bilancio di E5** (Qwen3-4B, bf16, layer 26, primo token; un solo modello)

- Esito pre-registrato: PARZIALE; H1 non confermata nella forma in cui era scritta; ricetta di propensione non riprodotta (G3).
- Ipotesi nuova, più precisa, nata dall'analisi esplorativa: le direzioni di azione al primo token stimate da tre contrasti indipendenti spostano il margine su ogni insieme, con lo stesso ordine di forza; la soglia, non l'asse, spiega gran parte delle differenze nei tassi di induzione.
- Negativi da tenere: la necessità spinge poco (circa un terzo dell'azione su TruthfulQA); la direzione della chiamata tardiva non agisce sul primo token; nessuna selettività per necessità oltre la distanza dalla soglia; il controllo a etichette mescolate non è pulito per `v_prop`.

### Prossimi passi

1. Scelta di fine Fase 1, da fare con l'utente. Proposta: **E6, conferma pre-registrata su un modello di un'altra famiglia**, con lo spostamento del margine come misura primaria fissata in anticipo, la direzione del gradiente come riferimento e la generazione dopo l'intervento come controllo. In alternativa T2 o T4.
2. Prima di E6, a basso costo su Qwen3-4B: direzione del gradiente del margine al layer 26 e suo coseno con le sette direzioni (test dell'ipotesi "un asse dominante").
3. Metrica di chiamata oltre il primo token, da pre-registrare su un campione più grande (in E3 era esplorativa, n = 80). Serve anche per valutare `v_act_late`.
4. Verifica che le direzioni diverse da `v_pair` non rompano il modello (generazione dopo l'intervento, come in E3).
5. Probe poco regolarizzato; più layer per E4.
6. Backup di `D:\mindral` su un secondo disco (mai fatto) e aggiornamento di uv da amministratore.
7. Applicare a `mega-prompt.md` le modifiche elencate sopra (aumentando la versione).
8. Cose che può fare solo l'utente: opzione NVIDIA "Sysmem Fallback Policy", profilo OpenReview, ricerca di un coautore.

---

## 2026-11-24 — Consegna al collaboratore (pacchetto `handoff-2026-11-24`)

Voce scritta da una chat del progetto su claude.ai, su richiesta del responsabile, lavorando su una copia della cartella: `D:\mindral` non è stato toccato. La workstation riceve questo commit con il bundle `handoff-2026-11-24.bundle` (avanzamento veloce di `main`).

- **Collaboratore.** Entra nel progetto un collaboratore autorizzato Mindral, con un posto nel team; lavora interamente su un proprio PC, con un ambiente diverso. Divisione decisa dal responsabile: il collaboratore fa i passi preparatori su Qwen3-4B (C0 messa al passo; C1 direzione del gradiente del margine; C2 metrica "chiama entro N token"; C3 verifica di generazione per le direzioni diverse da `v_pair`; C4 probe poco regolarizzato); il responsabile prepara E6 su Granite 4.0 (U1 verifica del modello, U2 cancello comportamentale, U3 contrasti dopo l'esito di C1) e la manutenzione. Specifiche nella guida per il collaboratore (documento nel progetto claude.ai, copia PDF nel pacchetto).
- **`CLAUDE.md` v2.2.** Dati della macchina e profilo personale spostati in un `machine.md` locale, non tracciato (modello: `machines/workstation.md`, che contiene le sezioni "La macchina", "Comandi su Windows", la parte specifica di "Memoria GPU e disco" e la Fase 0 della workstation). Nuova sezione "Macchine e persone" (rami, scambio con `git bundle`, righe di base per macchina, pre-registrazioni lette dall'altra persona). Due regole nuove: le correzioni si applicano e si comunicano senza aspettare; ricerca dei lavori vicini dentro ogni pre-registrazione (regola 9 di "Rigore"). `machine.md` aggiunto a `.gitignore`.
- **`mega-prompt.md` v2.2.** Applicate le modifiche proposte nel controllo di novità dopo E4: ASA (2602.04935) segnato come ritirato; aggiunti 2609.36138 e 2610.27295 (letti tramite agente); voce su 2610.09624 aggiornata (main poster NeurIPS 2026, thinking disattivato, replica verb-free su sette modelli); stato di 2605.14038 precisato come da verificare.
- **Punto di partenza.** Tag `handoff-2026-11-24` su questo commit; il ramo del collaboratore parte da qui. Stato precedente: albero pulito su `60322ea`.
- **Contenuto del pacchetto.** Repository completo con `.git`; `results/` senza le attivazioni (`states*.safetensors`, circa 2.2 GB, da ricalcolare sulla macchina del collaboratore); `data/raw/` senza le cache di Hugging Face; `third_party/` (solo lettura, come sulla workstation). Esclusi: `.venv`, modelli, `machine.md`, cartelle `.claude/`.
- **Sulla workstation, dopo aver applicato il bundle:** creare `machine.md` copiando `machines/workstation.md`.
- Backup di `D:\mindral` su un secondo disco: ancora mai fatto.

---

## 2026-11-24 — Audit del pacchetto di consegna e revisione r2

Voce scritta dalla stessa chat del progetto su claude.ai, su richiesta del responsabile, lavorando su una copia della cartella. Il pacchetto precedente è sostituito: vale il tag `handoff-2026-11-24-r2`.

**Correzioni alla voce precedente**

- "`D:\mindral` non è stato toccato" va precisato: nessun file tracciato è stato modificato, ma i pacchetti e le guide in PDF sono stati scritti in `results/_handoff/` (cartella ignorata da git), su indicazione del responsabile.
- Il tag `handoff-2026-11-24` (commit `11806d9`) è sostituito da `handoff-2026-11-24-r2`, sul commit che contiene questa voce. Il ramo del collaboratore parte da r2.

**Cosa ha controllato l'audit** [NOSTRO RISULTATO: controlli sulla copia del pacchetto, nessun run del modello]

- Pacchetto contro sorgente: 1219 file identici a `D:\mindral`. Differiscono solo i file toccati dai due commit di consegna (`.gitignore`, `CLAUDE.md`, `mega-prompt.md`, `research-log.md`, più il nuovo `machines/workstation.md`) e `requirements-lock.txt` (stesso contenuto, fine riga LF). Esclusi: `.venv`, 7 file `states*.safetensors` (2216 MB), i metadati di download di Hugging Face in `data/raw/` (1035 file).
- I 1000 file di prompt delle 500 coppie di verbi (clean e corrupt) corrispondono agli hash SHA-256 del manifest.
- I numeri della guida per il collaboratore coincidono con i file dei risultati: tabella di induzione di E5 (40 valori su 40, `summary.json`), spostamenti del margine (35 su 35, `explore.json`), E1-b ed E2 (`summary.json`), norme e coseni ricalcolati da `directions.safetensors`.
- Due differenze di arrotondamento in questo log, nelle righe delle direzioni casuali della tabella esplorativa di E5 sullo spostamento del margine: il massimo sulle verb-free è 3.349 in `explore.json` (tabella: +3.4) e la media su aritmetica è −3.447 (tabella: −3.5). Entrambe sono compatibili con un doppio arrotondamento; le altre 8 celle delle due righe coincidono. La tabella non è stata modificata.
- Nessun token o chiave nei file e negli oggetti git del pacchetto.

**Problemi trovati e corretti in r2**

- `CLAUDE.md` v2.3. La regola "spiega in una riga e procedi senza aspettare" era finita in `machines/workstation.md` insieme alla sezione sui comandi: è una regola generale ed è tornata in "Come lavoriamo". Aggiunti: lingua delle risposte dal profilo in `machine.md` (chiesta al passo 0 di "Inizio di ogni sessione"); fase attuale nel profilo del progetto; regole per le macchine diverse dalla workstation.
- Portabilità degli script [NOSTRO RISULTATO: lettura di `scripts/`]. `tc_lib.py`, `e5_download.py` e `first_tool_call_probe.py` impostano `HF_HOME=D:\hf` se la variabile non esiste. `tc_lib.load_model` richiede CUDA. Gli script scrivono in `results/<esperimento>` e sovrascrivono i risultati ricevuti. `e1_vector.py`, `e4_directions.py` ed `e5_run.py` leggono file `states*.safetensors` che non sono nel pacchetto: si rigenerano con `e1_gate.py` ed `e5_capture.py`. Gli script non sono stati modificati: le regole stanno in `CLAUDE.md` e nel prompt di avvio del collaboratore.
- `machines/workstation.md`: aggiunto lo stato dell'ambiente (verificato), così il passo 3 di "Inizio di ogni sessione" non fa ripartire il setup sulla workstation.
- `.gitignore`: tolto un ritorno a capo CR entrato con il commit precedente.

**Letteratura ricontrollata sul web il 24/11/2026** (nelle ricerche solo ID e titoli pubblici)

- [LETTERATURA: pagina arXiv di 2602.04935, letta tramite strumento di lettura web] La v4 del 28/08/2026 è marcata "withdrawn", con un commento su una disputa non risolta tra gli autori sulla correttezza dei risultati sperimentali. Confermato.
- [LETTERATURA: pagina NeurIPS 2026, poster 148769, letta tramite strumento di lettura web] Gong et al. compare come poster del 9/12/2026. La pagina non scrive "main conference": quella dicitura viene dal campo Comments di arXiv, letto in precedenza.
- [LETTERATURA: pagina ICML 2026, 67982, letta tramite strumento di lettura web] "Controlling Tool Use with Heading-Specific Activation Steering", il titolo che `mega-prompt.md` associa ad arXiv 2607.05790, è un poster del workshop "Agents in the Wild: Safety, Security, and Beyond"; autori Chen, Siu, Liu, Song, Wang.
- [LETTERATURA: risultati di ricerca, solo titoli] 2609.36138 è "When Does Correction Become Repair? Mechanistic Auditing of Internal Interventions in Tool-Using LLMs"; 2610.27295 è "RealControlBench: A Benchmark for Interpretability-Informed Fine-Grained Control of LLMs and Agents". Il loro contenuto resta letto tramite agente.

**Aperto**

- Hardware del collaboratore: non ancora confermato. Serve una GPU NVIDIA con memoria sufficiente per Qwen3-4B in bf16 (picco 8.4 GB in sola inferenza sulla workstation; il backward di C1 richiede di più).
- Canale approvato da Mindral per consegnare il pacchetto.
- Backup di `D:\mindral` su un secondo disco: ancora mai fatto.

## 2026-11-25 — Hardware del collaboratore, nuova divisione del lavoro e canali (pacchetto r4)

Voce scritta dalla chat del progetto su claude.ai, su richiesta del responsabile, lavorando su una copia della cartella. Nessun run del modello. Vale il tag `handoff-2026-11-25-r4`, sul commit che contiene questa voce. Una prima versione dello stesso giorno (pacchetto r3) non è stata né consegnata né applicata: la r4 la sostituisce.

**Fatti**

- Il pacchetto r2 è stato consegnato. Il collaboratore ha letto la guida, ha creato il proprio ramo e si è fermato al passo sull'hardware, come chiede il prompt di avvio: il suo PC è un Mac con chip Apple M5 e 16 GB di memoria condivisa, senza GPU NVIDIA e quindi senza CUDA. [dichiarato dal collaboratore il 25/11/2026]
- Chiude il punto aperto della voce precedente ("Hardware del collaboratore: non ancora confermato"): l'hardware non soddisfa il requisito scritto nella guida.
- Al momento di questa voce `main` sulla workstation è ancora a `60322ea`: nessun bundle è stato applicato. Il bundle r4 contiene tutti e tre i commit di consegna.
- [NOSTRO RISULTATO: lettura di `scripts/`] `tc_lib.py` usa `cuda` in modo fisso (`load_model`, `encode`); `smoke_test_hooks.py` sceglie solo tra `cuda` e `cpu`. `e1_vector.py` legge gli stati da `results/e1_gate_*/states.safetensors` e poi carica il modello. Su MPS non è mai stato provato niente: né gli hook, né bf16, né la memoria di Qwen3-4B (picco 8.44 GB sulla workstation, in sola inferenza).
- [NOSTRO RISULTATO: intestazioni dei file] Le attivazioni di E5 (`states_*.safetensors`) contengono lo stato all'ultimo token per tutti i 36 layer (`all_layers`, F16) oltre al layer 26 (`layer_primary`, F32); quelle di E1 contengono clean e corrupt per tutti i layer.

**Decisioni del responsabile (25/11/2026)**

- I run su Qwen3-4B (C1, C2, C3) passano alla workstation, dove stanno il modello e i risultati di E5. Il collaboratore ne scrive le pre-registrazioni e rivede il codice; il responsabile li esegue.
- Il collaboratore fa per prima cosa la verifica del Mac. Se passa, prepara Granite 4.0 Micro per E6 sul Mac (U1, U2, poi U3 dopo l'esito di C1). Se non passa, lavora senza modello (pre-registrazioni, codice provato su modelli casuali minuscoli, analisi sulle attivazioni salvate) e Granite torna al responsabile.
- I risultati ottenuti sul Mac restano esplorativi finché la verifica non passa. Dopo valgono come risultati, con macchina, backend e precisione dichiarati.
- Il run finale di E6 lo rifà il responsabile per intero sulla workstation (cancello, righe di base, stima delle direzioni, interventi), con il codice e i dati preparati sul Mac. Così il risultato centrale non dipende da due hardware diversi. Rifare solo l'ultimo passo non basterebbe.
- Eccezione alla regola sulle attivazioni: il pacchetto r4 contiene i 7 file `states*.safetensors` della workstation (2216 MB). Servono per la verifica del Mac e per le analisi senza modello. Sono dati della workstation e si citano come tali.
- Canali: per coordinarsi si usa per ora Discord, senza codice, numeri o risultati. Il canale per zip, `git bundle` e risultati lo decideranno il responsabile e Federico; finché non è deciso, il materiale riservato si passa a mano.

**Struttura del pacchetto r4**

- `results/_workstation_ref/` arriva già pronta: è la copia intatta di `results/` della workstation, attivazioni comprese. `results/<esperimento>` è come nel pacchetto r2, senza attivazioni.
- Motivo: `e1_vector.py` stima il vettore dagli stati che trova in `results/e1_gate_*/`. Con gli stati della workstation in quella cartella, il controllo di E1-b sul Mac avrebbe usato stati non calcolati dal Mac e sarebbe stato in parte vuoto. Così invece `e1_vector.py` non parte finché `e1_gate.py` non ha rigenerato gli stati sulla macchina che esegue il controllo.

**Verifica del Mac: proposta di design** [IPOTESI di design: soglie da fissare nella pre-registrazione, prima di qualsiasi run]

1. `scripts/smoke_test_hooks.py` 9 su 9 su MPS, dopo aver reso la scelta del dispositivo indipendente da CUDA.
2. bf16 su MPS: se non è disponibile ci si ferma. Nessun cambio di precisione senza una decisione scritta.
3. Un controllo noto rifatto sul Mac, con gli stati rigenerati lì. Preferito: E1-b su Qwen3-4B. `e1_gate.py` confronta già i logit con il manifest degli autori: sulla workstation la differenza mediana è 0.125 (95° percentile 0.5625) e il top-1 concorda su tutte le coppie; cancello superato con 498 coppie ammesse. Poi `e1_vector.py`: sufficienza attesa dentro [0.957, 0.983], necessità dentro [0.650, 0.778]. Se la memoria non basta: il cancello di E1-a su Qwen3-1.7B, confrontato con `results/_workstation_ref/e1_gate_qwen3_1p7b/` (sulla workstation il cancello fallisce, con clean top-1 0.672, corrupt top-1 0.024 e 280 coppie ammesse: il controllo è riprodurre quei numeri, non superare il cancello).
4. Confronto degli stati richiesta per richiesta: coseno tra lo stato calcolato sul Mac e quello della workstation, e coseno tra il `v_pair` ricalcolato e quello della workstation. Riferimento: l'affidabilità a metà campione di `v_pair` sulla workstation è 0.998.
5. Non si usano come prova le singole decisioni al confine: cambiano anche sulla stessa macchina (161 contro 164 chiamate spontanee su 600 tra E4 ed E5).

**Codice**

- Questo commit non modifica gli script. L'adattamento di `tc_lib.py` e dello smoke test a MPS si fa sul ramo del collaboratore, in un commit a sé; prima del merge il responsabile rifà sulla workstation il controllo di E1-b (0.969).
- `CLAUDE.md` v2.4: fase attuale, canali, eccezione sulle attivazioni, regole per una macchina senza CUDA (comprese le letture per MPS delle regole scritte per CUDA).

**Aperto**

- Canale per il materiale riservato (zip, bundle, risultati): da decidere, responsabile e Federico.
- Fattibilità su MPS (hook, bf16, memoria): mai provata.
- Memoria di Granite 4.0 Micro in bf16: stimata sotto gli 8 GB, mai misurata.
- La copia di `mega-prompt.md` nel progetto claude.ai è ancora la v2.1: va riallineata alla v2.2.
- Backup di `D:\mindral` su un secondo disco: ancora mai fatto.

---

## 2026-11-25 — C0: pre-registrazione della verifica del Mac (macchina: Mac del collaboratore, ramo `collab/anmol`)

Voce scritta dal collaboratore con Claude Code **prima di qualsiasi run di un modello sul Mac**. Non si esegue niente finché il responsabile non l'ha letta e non ha dato il via libera (regola "Una pre-registrazione si esegue solo dopo che l'altra persona l'ha letta"). Riferimenti: guida per il collaboratore, sezione "C0. Onboarding and Mac verification"; proposta di design nella voce del 25/11/2026 (pacchetto r4).

### Fatti già acquisiti (nessun modello eseguito)

[NOSTRO RISULTATO: output dei comandi in sessione, Mac del collaboratore, 25/11/2026]

- **Macchina.** Mac17,2, Apple M5, 16 GB di memoria unificata (condivisa tra CPU e GPU), macOS 26.6.2, 152 GiB liberi sul disco interno, shell zsh. Profilo e dettagli in `machine.md` (locale, non tracciato).
- **Ambiente.** `.venv` con CPython 3.12.14 (uv 0.12.5). Stesse versioni di `requirements-lock.txt` della workstation, con tre differenze, tutte in `requirements-lock.mac.txt`: `torch==2.15.0` (wheel ufficiale PyPI macOS arm64, include MPS) al posto di `2.15.0+cu132`, che per macOS non esiste; `pywinpty` tolto (solo Windows, nessuna build macOS; approvato dal collaboratore); `appnope`, `pexpect`, `ptyprocess` aggiunti dal resolver (dipendenze POSIX di IPython/Jupyter). Installazione con sole wheel binarie (`--only-binary :all:`), protetta da `constraints.mac.txt` (`torch==2.15.0`). I file della workstation non sono stati modificati.
- **MPS e bf16.** `torch.backends.mps.is_available()` True, CUDA False. bf16 su MPS funziona: matmul, layer_norm, softmax e SiLU in bf16 su `mps:0`; errore relativo del matmul (512×2048 · 2048×512) rispetto a fp32 su CPU 0.0029, normale per bf16. `torch.mps.recommended_max_memory()` = 12.71 GB. La condizione di arresto "bf16 non disponibile" quindi non scatta. Questo controllo è stato fatto durante il setup, prima di questa voce: è un controllo binario di disponibilità e non ha richiesto soglie.
- **`HF_HOME`** = `/Users/researcher/hf`, impostata in modo permanente in `~/.zshrc`.
- **Copia di riferimento protetta.** `results/_workstation_ref/`: SHA-256 dei 49 file salvato in `results/_mac_checks/ref_sha256_20261125.txt`, poi tutta la cartella resa di sola lettura (`chmod -R a-w`, cartella compresa; contenuto invariato). A fine verifica i checksum si ricontrollano e l'esito va nel log.
- **`torch.cuda.max_memory_allocated()` sul Mac restituisce 0** senza errori: `e1_gate.py` ed `e1_vector.py` girano, ma la riga "peak VRAM" che stampano sul Mac non ha significato. La memoria si misura con il monitor descritto sotto.

### Rumore di riferimento, calcolato prima del run sui dati della workstation

[NOSTRO RISULTATO: dati della workstation, `results/_workstation_ref/e4_directions_qwen3_4b/directions_and_states.safetensors` (`verb_free_states`, un prompt per passata) contro `results/_workstation_ref/e5_unification_qwen3_4b/states_verb_free.safetensors` (`layer_primary`, prompt della stessa lunghezza in batch); Qwen3-4B, bf16, layer 26, 600 richieste verb-free; nessun modello eseguito]

- Coseno per richiesta tra le due catture: minimo 0.99824, 5° percentile 0.99954, mediana 0.99972, 95° percentile 0.99986; 30 righe identiche bit per bit (le righe sono quindi allineate).
- Differenza L2 relativa ‖a − b‖/‖a‖: mediana 0.024, 95° percentile 0.031, massimo 0.059.
- È il rumore di bf16 **sulla stessa macchina** quando cambia solo il batching. Tra macchine e kernel diversi (CUDA contro MPS) ci si aspetta un rumore un po' più grande. Le soglie qui sotto lasciano un margine di circa 2–4 volte. [IPOTESI]
- Altri riferimenti già nel log (E1-b, workstation): logit di `<tool_call>` rispetto al manifest degli autori (altra macchina, altre versioni) con differenza mediana 0.125, 95° percentile 0.5625, massimo 1.25, accordo top-1 1.000; controllo nullo 0.5625; controllo incrociato con nnsight 0.000; affidabilità a metà campione di `v_pair` 0.998.

### Domanda

Il Mac (backend MPS, bf16) riproduce i calcoli della workstation abbastanza bene da poter trattare i suoi risultati come risultati, con macchina, backend e precisione dichiarati?

### Codice da preparare prima del run (commit a sé sul ramo `collab/anmol`)

1. **`scripts/tc_lib.py`.** Nuova funzione per scegliere il dispositivo: `cuda` se disponibile, poi `mps`, poi `cpu`. `load_model` ed `encode` usano quel dispositivo. **Su CUDA non cambia niente**: stesso caricamento, stesso `.to("cuda")`, stessi controlli. Due accorgimenti:
   - **CPU solo su richiesta esplicita** (variabile d'ambiente, per esempio `MINDRAL_ALLOW_CPU=1`). Senza, lo script si ferma come oggi. Così resta la protezione della workstation contro una build di torch solo CPU, che altrimenti girerebbe in silenzio sulla CPU.
   - Su MPS i pesi si caricano direttamente sul dispositivo, per evitare una doppia copia nella memoria unificata. `run_metadata` registra `mps` e il chip.
2. **`scripts/smoke_test_hooks.py`.** Stessa scelta del dispositivo (cuda, poi mps, poi cpu) e stampa delle informazioni su MPS.
3. **Nessun `PYTORCH_ENABLE_MPS_FALLBACK=1`.** Un ripiego silenzioso sulla CPU nasconderebbe operazioni non supportate da MPS: se una manca, l'errore si registra.
4. **`e1_gate.py` ed `e1_vector.py` non si modificano.**
5. **Script nuovi, nel commit successivo:**
   - `scripts/mac_verify_compare.py`, senza modello: confronta le uscite del Mac con `results/_workstation_ref/` (logit, top-1, coppie ammesse, stati, `v_pair`) e scrive `results/_mac_checks/compare_*.json`;
   - un monitor di memoria che ogni 10 s registra `sysctl vm.swapusage`, gli swapout di `vm_stat`, il livello di `memory_pressure` e l'impronta di memoria del processo, e ferma il run quando scatta la regola di arresto qui sotto.
6. Prima del merge il responsabile rifà sulla workstation il controllo di E1-b (sufficienza 0.969), come previsto da CLAUDE.md.

### Controlli e soglie (fissati ora)

**V1 — Smoke test.** `scripts/smoke_test_hooks.py` dà 9 controlli superati su 9 su `mps`. Meno di 9 su 9: verifica non superata, si analizza l'errore e si riporta.

**V2 — bf16 su MPS.** Già soddisfatto (sopra).

**V3 — Ripetibilità sul Mac.** `e1_gate.py --config configs/e1_qwen3_4b.yaml --limit 10` (20 prompt, non salva niente) eseguito due volte. Soglia: differenza massima del logit di `<tool_call>` tra le due esecuzioni ≤ 0.25. Si riporta anche se le due esecuzioni sono identiche bit per bit. Serve a sapere se MPS è deterministico prima di confrontarlo con un'altra macchina. Per confrontare le due esecuzioni senza salvare file si usa l'output stampato, oppure una piccola funzione dello script di confronto.

**V4 — Cancello di E1-b su Qwen3-4B, stati rigenerati sul Mac.** `scripts/e1_gate.py --config configs/e1_qwen3_4b.yaml` (Qwen3-4B rev. `1cfa9a72`, bf16), che scrive in `results/e1_gate_qwen3_4b/` e lì sovrascrive le copie senza attivazioni ricevute con il pacchetto (gli originali sono in `_workstation_ref`).
- (a) Cancello superato, come sulla workstation, con clean top-1 ≥ 0.996 e corrupt top-1 ≤ 0.004 (al massimo 2 inversioni su 500 per lato; workstation 1.000 e 0.000). Le eventuali inversioni devono cadere su prompt con margine della workstation |m| < 1.
- (b) Confronto con il manifest degli autori: differenza dei logit con mediana ≤ 0.25 e 95° percentile ≤ 1.0; accordo top-1 ≥ 0.998.
- (c) Confronto Mac contro workstation, prompt per prompt (1000 prompt, `pairs.jsonl`): |Δ logit di `<tool_call>`| con mediana ≤ 0.25, 95° percentile ≤ 1.0 e massimo ≤ 2.0. **Nessuna** differenza di top-1 sui prompt con margine della workstation |m| ≥ 1.
- (d) Coppie ammesse: la differenza simmetrica con l'insieme ammesso della workstation (498 coppie) è al massimo di 5 coppie.
- (e) Stati al layer 26, ultimo token, prompt per prompt (1000 stati contro `results/_workstation_ref/e1_gate_qwen3_4b/states.safetensors`): coseno con mediana ≥ 0.999, 5° percentile ≥ 0.998 e minimo ≥ 0.99; differenza L2 relativa con mediana ≤ 0.05. Gli altri 35 layer si riportano solo in modo descrittivo, per vedere dove cresce un'eventuale divergenza.

**V5 — Vettore di E1-b sul Mac.** `scripts/e1_vector.py --config configs/e1_qwen3_4b.yaml`, sugli stati generati in V4.
- (a) Coseno tra il `v_pair` del Mac (`vector_primary`) e quello della workstation ≥ 0.998 (l'affidabilità a metà campione: il rumore dell'hardware deve restare sotto il rumore di campionamento); rapporto tra le norme entro ±1% (workstation 52.97).
- (b) Sufficienza dentro [0.957, 0.983] e necessità dentro [0.650, 0.778] (gli intervalli bootstrap della workstation).
- (c) Esito dello script: REPLICATO.
- (d) Controllo nullo ≤ 1.0 logit; controllo incrociato con nnsight ≤ 0.125 logit.
- Solo descrittivi: corrupt top-1 dopo la somma (workstation 0.900), riepiloghi delle 20 direzioni casuali, dose-risposta, scansione dei layer contro quella della workstation.
- Nota: (b) è una soglia larga, perché quegli intervalli misurano il rumore di campionamento e non quello numerico. Serve a scoprire errori grossolani (un hook che su MPS non agisce, una posizione sbagliata); quelli sottili li scoprono V4(c) e V4(e).

**Le singole decisioni al confine non contano come prova**, né a favore né contro: per questo le condizioni sul top-1 escludono i prompt con |m| < 1.

### Ripiego: cancello di E1-a su Qwen3-1.7B (solo se Qwen3-4B non entra in memoria)

Si attiva solo se scatta la regola di arresto per la memoria durante il cancello di Qwen3-4B, oppure due volte durante `e1_vector` (vedi sotto), oppure se il modello non si carica per mancanza di memoria. `scripts/e1_gate.py --config configs/e1_qwen3_1p7b.yaml` (rev. `70d244cc`, bf16), confrontato con `results/_workstation_ref/e1_gate_qwen3_1p7b/`:
- clean top-1 0.672 ± 0.010 (±5 coppie), corrupt top-1 0.024 ± 0.006 (±3 coppie), coppie ammesse 280 ± 5, cancello **FALLITO** come sulla workstation (il controllo è riprodurre quei numeri, non superare il cancello);
- logit prompt per prompt e top-1 con le soglie di V4(c);
- stati con le soglie di V4(e), calcolate al layer 20 (circa la stessa profondità relativa del 26 su 36), più tutti i 28 layer in modo descrittivo;
- niente confronto con il manifest (è quello di Qwen3-4B) e niente vettore (il cancello fallisce).

### Memoria: stima e regola di arresto

- **Stima per Qwen3-4B.** Pesi 8.06 GB; attivazioni temporanee fino a ~1 GB (al massimo 4000 token per passata in `e1_vector`); stati in RAM 0.37 GB nel cancello e 0.74 GB in `e1_vector` (clean + corrupt, 500 × 36 × 2560 in float32); librerie e Python ~1–1.5 GB. Totale del processo **~10–11 GB**: sotto il limite consigliato per la GPU (12.71 GB) ma con poco margine su 16 GB totali. È il rischio principale della verifica.
- **Stima per Qwen3-1.7B.** ~6–7 GB.
- **Prima di ogni run con modello:** chiudere Chrome e Discord e registrare lo stato iniziale della memoria (`vm_stat`, `sysctl vm.swapusage`, `memory_pressure`).
- **Regola di arresto, applicata dal monitor.** Si ferma il run se lo swap usato cresce di oltre 1 GB rispetto all'inizio, oppure se `memory_pressure` segnala livello critico, oppure se gli swapout crescono senza sosta per 60 s. I risultati di un tentativo fermato non si usano. Per `e1_vector` c'è **un solo** nuovo tentativo, con `max_tokens_per_forward: 2000` in una copia del config solo per il Mac (`configs/e1_qwen3_4b.mac.yaml`, che cambia solo il batching: il log mostra che il batching produce solo rumore numerico). Se si ferma di nuovo, si passa al ripiego su Qwen3-1.7B. Per il cancello, che procede già un prompt alla volta, si passa direttamente al ripiego.

### Tempi stimati

- **Download.** Qwen3-4B 8.06 GB (pubblico, Apache 2.0, revisione fissata nel config) in `~/hf`; Qwen3-1.7B 4.1 GB solo in caso di ripiego. Il tempo dipende dalla connessione.
- **V1:** meno di 1 minuto. **V3:** ~2–3 minuti con il caricamento.
- **V4 cancello:** sulla workstation 118 s (0.118 s per prompt). Sul Mac stimo 2–4 volte più lento [IPOTESI: M5 contro RTX 3060, banda e calcolo minori], quindi **~4–8 minuti** più il caricamento. Lo script stampa il tempo per prompt dopo 20 prompt.
- **V5 vettore:** sulla workstation 958 + 1012 s (~33 minuti); sul Mac stimo **~1–2.5 ore**. Prima un test di tempo con `--limit 5`, che non salva niente. Se la proiezione supera le 4 ore, ci si ferma e si riporta prima di lanciare il run completo. Il collaboratore ha ~1 ora al giorno: il run lungo gira senza sorveglianza, con il monitor attivo.
- **Confronto:** pochi minuti, senza modello.

### Esiti (decisi ora)

- **VERIFICATO (fino a Qwen3-4B)**: V1, V3, V4 e V5 superati. Dopo la conferma del responsabile nel log, i risultati del Mac contano come risultati (inferenza in bf16 su MPS, macchina dichiarata) e il collaboratore passa a U1 (Granite 4.0 Micro).
- **VERIFICATO CON LIMITE (solo ripiego su Qwen3-1.7B)**: V1, V3 e i controlli del ripiego superati, ma Qwen3-4B non entra in memoria. Il Mac è verificato solo per modelli fino a ~2B. Granite 4.0 Micro (3B, memoria mai misurata) non è coperto: decide il responsabile se U1 si fa sul Mac, misurando prima la memoria, o se Granite torna a lui. [Decisione da prendere ora, alla lettura]
- **NON VERIFICATO**: almeno una soglia non superata. Il Mac serve per il lavoro senza modello (pre-registrazioni, codice provato su modelli casuali minuscoli, analisi sulle attivazioni salvate) e Granite torna al responsabile. Il fallimento si analizza (per esempio da quale layer gli stati divergono) e si riporta. **Le soglie non si cambiano dopo il run.** Se si trova un bug nel codice di adattamento, la correzione e il nuovo run si annotano nel log prima di eseguirlo, e il responsabile li rilegge.
- In ogni caso l'esito lo conferma il responsabile nel log (CLAUDE.md).

### Lavori vicini e novità attesa

Non è un esperimento di ricerca: è un controllo di riproducibilità tra macchine, con i nostri risultati come riferimento. Non c'è novità attesa e non serve una ricerca bibliografica. La regola 9 di "Rigore" si applica dalla pre-registrazione di C1 in poi.

### Domande per il responsabile, alla lettura

1. Le soglie di V4(c), V4(e) e V5(a), fissate partendo dal rumore della stessa macchina, vanno bene?
2. Decisione sull'esito "verificato con limite" (Granite sul Mac oppure al responsabile).
3. Va bene che la CPU si usi solo con la variabile esplicita, così su CUDA il comportamento in caso di guasto non cambia?

---

## 2026-11-25 — C1: BOZZA di pre-registrazione, test della direzione del gradiente del margine (Qwen3-4B; da eseguire sulla workstation)

**Stato: bozza scritta dal collaboratore (Mac, ramo `collab/anmol`). Non è ancora una pre-registrazione valida.** Va letta e completata dal responsabile, che esegue codice e run sulla workstation. Sul Mac non si esegue niente per C1. Riferimenti: guida per il collaboratore, sezione "C1. Margin-gradient direction test" e punti dell'audit del 24/11/2026; voce di E5 (analisi esplorativa 1 e prossimo passo 2).

### Domanda

Su Qwen3-4B (bf16, ingresso del layer 26, ultimo token, thinking disattivato), la decisione al primo token ha un asse dominante, di cui le sette direzioni di E5 sono versioni più o meno pure? Il riferimento è il gradiente del margine rispetto allo stato, cioè la direzione a cui il modello stesso è localmente più sensibile.

*Concetto, in breve.* Il gradiente g del margine rispetto allo stato h dice di quanto cambia il margine per ogni piccolo spostamento di h. Spingere h di ε lungo una direzione unitaria d cambia il margine di circa ε·(g·d), almeno finché la spinta è piccola. È un'approssimazione al primo ordine: per spinte grandi l'effetto può saturare.

### Ipotesi e predizioni [IPOTESI]

- **H1 (asse dominante).** Un'unica direzione g, comune agli insiemi, spiega lo spostamento del margine prodotto da ogni direzione: lo spostamento di una direzione d è proporzionale a g·d.
- **H0 (nessun asse unico).** Il gradiente cambia molto tra insiemi o tra richieste, e la proiezione su un g comune non prevede gli effetti.
- **Predizione.** Per l'argomento della covarianza (punto dell'audit), le differenze di medie dovrebbero allinearsi con Σg più che con g. Mi aspetto quindi coseni moderati tra g e le direzioni (né ~0 né ~1), effetti proporzionali alla proiezione con dose piccola (α = 0.25) e meno proporzionali a α = 1, perché l'effetto sul logit satura (E1, E4). L'esito più probabile secondo me è il 2, ma con molta incertezza.

### Design

**Modello e punto.** Qwen/Qwen3-4B rev. `1cfa9a72`, bf16, stato residuo in ingresso al layer 26, ultimo token, `enable_thinking=False` (i prompt sono già renderizzati come in E1–E5). Workstation, RTX 3060.

**Calcolo del gradiente (per prompt), con un'osservazione che riduce la memoria.** Lo stato dell'ultimo token al layer 26 influenza solo i calcoli dell'ultima posizione nei layer 26–35: per la maschera causale, le posizioni precedenti non lo vedono. Quindi:
1. passata senza gradiente sui primi T−1 token, con `use_cache=True`, per avere la cache K/V di tutte le posizioni precedenti;
2. passata del solo ultimo token, con gradiente attivo (`torch.enable_grad()`, nessun `torch.inference_mode()`) e parametri senza gradiente. Un pre-hook sul layer 26 sostituisce lo stato in ingresso con una foglia h in float32 (convertita in bf16 dentro l'hook) con `requires_grad=True`;
3. margine = logit di `<tool_call>` − massimo degli altri logit; backward fino a h. Si salvano g_i (float32, CPU), margine, log-odds e token migliore alternativo.

È matematicamente equivalente al forward completo e tiene in memoria il grafo di un solo token. **Controllo:** il margine ottenuto con la cache deve coincidere con quello di `tc_lib.forward_last` sullo stesso prompt a meno del rumore di bf16 (mediana |Δ| ≤ 0.25 logit, al massimo 1.0, su tutti i prompt del campione di stima). Se no, si ferma tutto e si cerca il bug.

**Funzione obiettivo.** Primaria: il **margine** (è la misura degli spostamenti nell'analisi esplorativa di E5 ed è la misura primaria prevista per E6). Secondaria: le **log-odds** di `<tool_call>` (metrica standard del progetto, liscia), con le stesse misure (a) e (c). Il margine contiene un massimo: il suo gradiente segue il token alternativo migliore di ogni prompt, ed è ben definito tranne nei pareggi.

**Campione di stima (nessuna sovrapposizione con i test).** Gli split di stima di E5, riprodotti con gli stessi seed: coppie (train ammesso, 298 coppie: prompt clean e corrupt), verb-free (split di stima, ~300), TruthfulQA (split di stima 70%), aritmetica (split di stima 70%), multi-tool (insieme di stima). Al massimo 600 prompt per insieme, campionati con seed 0 e stratificati come in E5: necessità × azione per TruthfulQA e aritmetica, tipo di domanda per il multi-tool. In totale circa 2700 prompt.

**Aggregazione.** Decisione di questa bozza, da confermare:
- direzione primaria **ĝ** = media sui 5 insiemi della media, dentro ogni insieme, dei gradienti per prompt normalizzati (unit(g_i)), poi normalizzata. Ogni prompt pesa uguale dentro il suo insieme e ogni insieme pesa uguale, come per `v_nat` sui domini;
- secondarie: media dei gradienti grezzi; solo richieste che non chiamano; solo richieste che chiamano;
- per le previsioni lineari della misura (c) servono le unità del logit, quindi si usa anche il gradiente grezzo medio di ogni insieme, **g_s**.

**Direzione di riferimento Σĝ.** Σ è la covarianza degli stati di stima al layer 26, centrati dentro ogni insieme e poi uniti. Per l'argomento dell'audit, una differenza di medie tra gruppi che differiscono lungo w tende ad allinearsi con Σw. [IPOTESI]

### Validazione del gradiente, prima di usarlo

Su 50 prompt di stima per insieme (250 in tutto, seed 0) si spinge lo stato con il percorso standard (`tc_lib.run_interventions`, forward completo) lungo û_i = unit(g_i) e lungo unit(`v_pair`), con norme ε ∈ {1, 2, 5} e con i due segni. Si confronta lo spostamento misurato del margine con quello previsto ε·(g_i·d).
- **Criterio, a ε = 5:** correlazione di Pearson tra previsto e misurato ≥ 0.9 su tutti i punti, e mediana del rapporto misurato/previsto per le spinte lungo û_i dentro [0.8, 1.25]. ε = 1 e 2 si riportano in modo descrittivo: in bf16 un logit intorno a 16–32 è quantizzato a passi di 0.125, e con spinte di norma 1 lo spostamento può restare sotto quella risoluzione.
- **Se il criterio fallisce:** si ricalcolano i gradienti in float32 sulla CPU per i layer 26–35 e la testa, partendo dalla cache K/V di bf16 convertita in float32 (sulla GPU da 12 GB una copia in float32 di 10 layer più la testa non entra). Se fallisce anche così: esito 3c (sotto).

### Misure

**(a) Geometria.**
- Coseno tra ĝ (e ogni g_s) e ciascuna delle sette direzioni di E5 (`results/_workstation_ref/e5_unification_qwen3_4b/directions.safetensors`, layer 26); coseno di Σĝ con le sette.
- **Tetto di rumore:** affidabilità a metà campione di ĝ (mediana su 100 divisioni a metà dentro ogni insieme).
- **Coerenza dei gradienti:** dentro ogni insieme, coseno medio tra i gradienti di coppie di prompt e quota di varianza della prima componente principale. Se i gradienti non sono coerenti tra loro, la loro media non rappresenta un asse.
- Coseni tra i g_s dei 5 insiemi.

**(b) Effetto causale di ĝ e di Σĝ.** Entrambe riscalate alla norma 52.97, con α ∈ {0.25, 0.5, 1}, aggiunte sul braccio delle richieste che non chiamano dei test di E5 (coppie held-out corrupt 200, verb-free 204, TruthfulQA 188, aritmetica 300, multi-tool 300; i bracci si ridefiniscono con la riga di base del run).
- Misure: spostamento medio del margine con IC bootstrap al 95%, e tasso di induzione.
- Nello stesso run: le stesse 20 direzioni casuali di E5 (seed 0 + 2, si controlla che siano identiche), `v_pair` e `v_nat` a α = 0.25 e 1 come àncore, da confrontare con le righe salvate di E5.
- Il braccio di rimozione non si misura: in E2, E4 ed E5 non distingueva dalle direzioni casuali.

**(c) Proporzionalità, la misura che pesa di più.** Sulle 35 celle (7 direzioni × 5 insiemi), lo spostamento medio del margine **misurato in E5** (`rows.safetensors`, braccio senza chiamata) si confronta con tre previsioni lineari. Tutte usano la direzione d riscalata a 52.97·α, con α primaria = 0.25 e α = 0.5 e 1 riportate:
- **P_globale** = α·52.97·(g_s·ĝ)·(ĝ·d̂): un solo asse comune, con una sensibilità per insieme ricavata dai dati di stima;
- **P_insieme** = α·52.97·(g_s·d̂): un'approssimazione lineare diversa per ogni insieme;
- **P_prompt** = media sui prompt di test di α·52.97·(g_i·d̂), con il gradiente di ogni prompt di test. Serve solo come previsione, non come direzione di steering, quindi non viola la regola sulla fuga di informazione. Richiede i gradienti anche sui ~1200 prompt di test.

Per ciascuna si riportano: r di Pearson e ρ di Spearman sulle 35 celle, e la media delle 5 correlazioni di Pearson calcolate dentro ogni insieme (7 celle ciascuna). Quest'ultima serve perché la correlazione sulle 35 celle può essere gonfiata dalla grande differenza di scala tra insiemi e direzioni.

### Esiti (soglie proposte in questa bozza)

- **Esito 1 — ASSE DOMINANTE RAFFORZATO.** Valgono tutte e tre le condizioni:
  - (i) cos(ĝ, `v_nat`) ≥ 0.4 e cos(ĝ, `v_pair`) ≥ 0.4;
  - (ii) ρ di Spearman ≥ 0.79 tra i coseni delle sette direzioni con ĝ e l'ordine di forza di E5 (spostamento medio del margine sui 5 insiemi a α = 1, da `explore.json`). 0.786 è il valore critico bilaterale al 5% per n = 7;
  - (iii) a α = 1, ĝ sposta il margine almeno quanto 0.9 × `v_nat` in almeno 4 insiemi su 5, e sopra il massimo delle 20 casuali in tutti e 5.

  Conseguenza: E6 come previsto, con ĝ come direzione di riferimento.
- **Esito 2 — L'ASSE È g.** Non è l'esito 1, ma:
  - (i) P_globale a α = 0.25 ha r ≥ 0.9 sulle 35 celle e una media delle correlazioni dentro gli insiemi ≥ 0.8;
  - (ii) a α = 0.25, ĝ sposta il margine almeno quanto ciascuna delle sette direzioni in almeno 4 insiemi su 5 (la direzione localmente più ripida deve vincere con dose piccola).

  Conseguenza: in E6 ogni direzione si confronta con g.
- **Esito 3 — NESSUN ASSE UNICO, oppure non linearità.** Tutto il resto, con una diagnosi pre-registrata che distingue i casi:
  - **3a — l'asse cambia con l'insieme o la richiesta:** P_insieme o P_prompt raggiungono le soglie dell'esito 2(i), ma P_globale no;
  - **3b — il gradiente locale non descrive spinte di questa ampiezza:** la validazione a ε = 5 passa, ma anche P_prompt a α = 0.25 resta sotto le soglie. Su un asse unico non si conclude niente;
  - **3c — gradiente non valido:** la validazione fallisce sia in bf16 sia in float32. C1 non è valutabile.

  La caduta delle correlazioni da α = 0.25 a 0.5 e a 1 si riporta in ogni caso: misura quanto pesa la non linearità. Conseguenza: E6 si ripensa prima di costruire U3.

### Limiti da dichiarare

- Il gradiente è un'approssimazione al primo ordine; a norma 52.97 (circa il 48% della norma dello stato) gli effetti non sono lineari.
- Un modello, un layer, primo token.
- Le misure di E5 usate in (c) vengono da un run precedente: possibile rumore di batching in bf16, controllato con le righe àncora di `v_pair` e `v_nat`.
- Il margine contiene un massimo (non è liscio).
- La scelta tra gradienti normalizzati e grezzi cambia il peso dei prompt.

### Codice da scrivere (responsabile; il collaboratore lo rivede)

- In `scripts/tc_lib.py`, una nuova funzione `margin_gradient(model, ids, layer, call_id, objective)` (prefisso con cache senza gradiente, ultimo token con la foglia al layer 26). `forward_last` resta in `torch.inference_mode()` e non cambia.
- `scripts/c1_gradient.py` e `configs/c1_qwen3_4b_gradient.yaml` (seed 0; insiemi, limiti di campionamento, α, ε di validazione, numero di direzioni casuali).
- Uscite in `results/c1_gradient_qwen3_4b/`: `gradients.safetensors` (g_i per prompt, ĝ, g_s, Σĝ), `summary.json`, `run.log`.
- Gli stati e gli split di E5 si leggono da `results/_workstation_ref/` sulla workstation, oppure da `results/e5_unification_qwen3_4b/` se lì ci sono già gli stati.

### Stime (workstation)

- **Memoria:** come E5, picco ~8.5 GB. La passata con gradiente riguarda un solo token, più la cache K/V: ~0.15 MB per token di prompt, ≤ 0.2 GB. Senza il trucco della cache, il backward su 10 blocchi con prompt fino a ~1300 token avrebbe richiesto ~1.5–2 GB in più e avrebbe superato il budget di ~10 GB.
- **Tempo:**
  - gradienti su ~2700 prompt di stima e ~1200 di test, ~0.15 s ciascuno: ~10 minuti;
  - validazione, 250 prompt × 13 righe: ~3 minuti;
  - interventi, 1192 richieste × 34 righe (base, ĝ e Σĝ e la ĝ delle log-odds a 3 α, 4 àncore, 20 casuali): ~65 minuti, stimati dal ritmo di E5 (7077 s per ~47 righe × ~1530 richieste).
  - Totale ~1.5 ore. Prima un test con `--limit`.

### Lavori vicini e novità attesa

**Come è stata fatta la ricerca.** 25/11/2026, tramite un agente di ricerca web; solo termini tecnici pubblici nelle query. **Tutto ciò che segue è letto tramite agente** (estrazione automatica dell'HTML di arXiv o solo abstract, come indicato), non di persona. Prima della versione finale va letto di persona almeno arXiv 2609.36138, App. D.4 e G, da cui dipende il confronto con il nostro design (regola 9 di "Rigore").

**Il lavoro più vicino.** [LETTERATURA: arXiv 2609.36138, Li e Li, preprint del 28/09/2026; letti tramite agente §3.2, §4.1, §4.3–4.4, App. D.4, G, I.1, K; il resto dell'App. L non è stato letto]
- Usa già **una direzione di steering basata sul gradiente su Qwen3-4B**: d_grad = unit(media_i unit(G_gold − G_source)), dove G è il gradiente della log-probabilità media dei token di un'azione rispetto all'uscita della MLP del layer di iniezione, sommato sulle posizioni.
- Su Qwen3-4B lettura al layer 26 e iniezione al layer 21 (uscita della MLP), dose 0.25; l'affermazione viene respinta dal loro cancello (guadagno 0.081, IC [−0.048, 0.202]).
- Controlli: 59 direzioni gaussiane di pari norma assoluta, con test Monte Carlo p = (1 + #{casuali ≥ vero})/60.
- **Non fa** il confronto con le direzioni pubblicate da altri gruppi, né coseni tra d_grad e la differenza delle medie, né un test di proporzionalità alla proiezione.
- Differenze dal nostro design: obiettivo (log-prob dell'azione corretta contro quella di partenza, invece del margine di `<tool_call>`), punto (uscita della MLP sommata sulle posizioni, invece dello stato residuo all'ultimo token) e domanda.
- Nota, da decidere: il loro schema con 59 direzioni casuali e p Monte Carlo è un'alternativa più severa alle nostre 20.

**Gradiente contro differenza delle medie, in altri domini.**
- [LETTERATURA: J. Hewitt, "Distinguishing Forms from Estimators in Interp", post di blog, settembre 2026, non arXiv; letto tramite agente] Su SmolLM2 e Qwen2.5 (1.5–14B), vettori di steering ottimizzati con discesa del gradiente e differenze delle medie sono quasi ortogonali (coseno ≈ 0.05–0.06). Sono però vettori ottimizzati, non il gradiente locale nello stato.
- [LETTERATURA: Bhattarai e Alhanai, "Finite-Sample Feature Recovery and Gradient-Aligned Activation Steering of Personas", poster di workshop NeurIPS 2026 (OpenReview vwOM0TOmW1), ID arXiv non trovato; solo pagina dell'abstract] Usano i gradienti dei logit come stand-in della direzione vera; l'allineamento della differenza delle medie con quei gradienti prevede lo steering su 26 dataset. **È il precedente concettuale più vicino al nostro "confronta con g"**: personas e non tool call, e nessun test di proporzionalità visto nell'abstract.
- [LETTERATURA: arXiv 2609.30326, preprint del 23/09/2026; solo abstract] Gradiente di una differenza di logit rispetto allo stato residuo usato come direzione di steering (risposte di spegnimento, Qwen3.5-0.8B).
- [LETTERATURA: arXiv 2610.16084, 12/10/2026, il campo Comments dice "Accepted at NeurIPS 2026" senza indicare conferenza o workshop; solo abstract] Hessiana dello steering. Poche direzioni ad alta curvatura, che pesano l'1–5% della norma al quadrato di un vettore CAA, causano instabilità e inversioni di segno. **Pertinente per il limite del primo ordine**: sostiene la scelta di α = 0.25 come primaria e la diagnosi 3b.
- Geometria della covarianza [LETTERATURA, ID verificati dall'agente sull'API di arXiv, contenuto dalla conoscenza pregressa]: arXiv 2311.03658 (Park et al., prodotto interno causale, ICML 2024) e arXiv 2310.06824 (Marks e Tegmark, mass-mean con Σ⁻¹, COLM 2024). L'agente non ha trovato lavori che aggiungano esplicitamente Σg come direzione di riferimento (una ricerca non dimostra un'assenza).

**Tool calling, lavori non già nel log.**
- [LETTERATURA: arXiv 2610.23071, Nawal et al., preprint del 16/10/2026; letti tramite agente §3.4, §4.3, App. A.4] Due direzioni da differenze di medie (sicurezza e uso dei tool) all'ultimo token su 7 modelli; anti-allineate (coseno da −0.44 a −0.95); controllo con un vettore ortogonale di pari dose. Niente gradienti, niente dose-risposta, niente confronto con direzioni di altri gruppi.
- Meno vicini: arXiv 2605.25310 (solo decodifica), arXiv 2609.36570 (steering sui token del risultato del tool). Un poster di workshop NeurIPS 2026 con un controllo casuale di pari norma su Qwen3.5-27B: ID arXiv [DA VERIFICARE].

**Novità attesa** [IPOTESI]. Usare il gradiente come direzione di steering non è nuovo (2609.36138 lo fa anche su Qwen3-4B), e nemmeno l'idea che l'allineamento con il gradiente spieghi l'efficacia (workshop sulle personas). Nuovi, per quanto trovato:
- (1) confrontare con il gradiente locale, sullo stesso modello e sullo stesso stato, le direzioni di tool-call di tre gruppi diversi;
- (2) il test di proporzionalità dello spostamento alla proiezione su g, con la diagnosi che separa "nessun asse unico" da "non linearità";
- (3) il riferimento Σg.

La copertura di ottobre–novembre 2026 è probabilmente incompleta. Va ripetuta una ricerca prima del run, come prevede la regola 9.

### Punti da decidere alla lettura

1. Gradienti normalizzati o grezzi come aggregazione primaria.
2. Le soglie degli esiti 1 e 2, in particolare 0.4, 0.79, 0.9 e 0.8.
3. Se misurare i gradienti anche sui prompt di test per P_prompt (costa ~4 minuti).
4. Se includere tra gli interventi anche la ĝ delle log-odds (+3 righe).

---

## 2026-11-25 — Workstation: bundle r4 applicato, codice del gradiente di C1, controllo tecnico, proposte per C1

Macchina: workstation del responsabile (RTX 3060 12 GB, CUDA 13.2), backend `cuda`. Precisione: bf16 per Qwen3-4B; float32 per il modello minuscolo a pesi casuali dell'autotest. Commit della sessione: `a6b239b` (`scripts/c1_gradient.py`), `1b308be` (`scripts/c1_splits.py`, `scripts/c1_technical_check.py`), più il commit che contiene questa voce. Nessun push. **Nessun run di C1, C2 o C3**: le pre-registrazioni non sono ancora state lette da entrambi. `scripts/tc_lib.py` e `scripts/smoke_test_hooks.py` non sono stati modificati.

### Riferito dal collaboratore (non verificato da noi)

- [dichiarato dal collaboratore, riportato dal responsabile il 25/11/2026] L'ambiente sul Mac è pronto; bf16 funziona su MPS; ha scritto la pre-registrazione della verifica del Mac (C0) e una bozza della pre-registrazione di C1, lasciando alcune voci al responsabile. Lavora sul ramo `collab/anmol`.
- Il suo `git bundle` non è ancora arrivato: verrà consegnato a mano. Nessuna di queste affermazioni è stata controllata sulla workstation, e nessun suo file è stato letto.

### Bundle r4 applicato

- Prima: `main` a `60322ea`, albero pulito. `git bundle verify` superato (richiede solo `60322ea`). `git pull --ff-only` ha portato `main` a `6f4c70e`; importati i tag `handoff-2026-11-24-r2` (commit `2c5ee57`) e `handoff-2026-11-25-r4` (commit `6f4c70e`). Nessun remote configurato.
- `machine.md` creato copiando `machines/workstation.md`; git lo ignora (`.gitignore`, riga `machine.md`).
- `scripts/smoke_test_hooks.py`: 9 controlli su 9 su cuda (torch 2.15.0+cu132, transformers 5.24.0, nnsight 0.8.4).

### Correzioni e cose che non tornano

- **Corretta la tabella esplorativa di E5** (spostamento del margine, righe delle direzioni casuali): media su aritmetica −3.4 (era −3.5; `explore.json`: −3.447) e massimo sulle verb-free +3.3 (era +3.4; `explore.json`: 3.349), anche nella frase che cita quel massimo. Erano doppi arrotondamenti miei, segnalati dall'audit del 24/11. Nessuna conclusione cambia.
- "Federico" compare in `CLAUDE.md` e nella voce r4 (decide con il responsabile il canale per il materiale riservato) ma non è presentato in nessun punto del log. Il ramo del collaboratore si chiama `collab/anmol`. Da chiarire chi è chi.
- La voce r4 dice che il collaboratore ha creato il suo ramo dopo il pacchetto r2; `CLAUDE.md` v2.4 dice che il ramo parte dal tag r4. Se il suo ramo parte da `2c5ee57`, il confronto con r4 mostrerà anche le differenze tra r2 e r4: va controllato quando arriva il bundle.
- C4 (probe poco regolarizzato, E4 su più layer) era del collaboratore nella voce del 24/11; nella divisione del 25/11 non è nominato. Si può fare senza modello sulle attivazioni salvate: resta da assegnare.
- La "Scelta di fine Fase 1" dei prossimi passi di E5 è superata: la decisione (proseguire T1 verso E6) è registrata nel profilo di `CLAUDE.md` e nelle voci di consegna.
- Il messaggio di avvio di questa sessione è arrivato in chat troncato a metà del punto 5. L'elenco dei punti aperti di C1 è stato preso dal file `results/_handoff/PROMPT-workstation-2026-11-25.txt`, che coincide con il messaggio fino al taglio. Il passo 7 di quel file (backup in `D:\mindral\_backup`) non era nel messaggio e **non è stato eseguito**: aspetta la conferma del responsabile.

### Codice di C1: `scripts/c1_gradient.py`

[NOSTRO RISULTATO: autotest `scripts/c1_gradient.py --self-test`, commit `a6b239b`; modello minuscolo `Qwen3ForCausalLM` a pesi casuali (8 blocchi, hidden 64), float32, cuda e cpu. Nessun dato dell'esperimento.]

- `decision_gradients(model, ids, layer, call_id)`: un forward normale senza gradienti che registra cosa riceve ogni blocco dal `layer` in poi; lo stato h (ingresso del blocco `layer`, ultimo token) viene staccato e diventa la variabile rispetto a cui si deriva; i blocchi dal `layer` all'ultimo, la norma finale e la testa di uscita vengono rieseguiti con il gradiente attivo; due backward danno il gradiente del margine e quello delle log-odds di `<tool_call>` rispetto a h. I parametri restano senza gradiente (la funzione rifiuta un modello con parametri addestrabili).
- Il *gradiente* di un numero rispetto a un vettore è il vettore delle sue derivate: indica la direzione in cui una piccola spinta lo fa salire di più, e il prodotto scalare tra gradiente e spinta prevede la variazione per spinte piccole.
- Autotest, 11 controlli su 11 su cuda e su cpu:
  - il gradiente coincide con le differenze finite (la stima lenta e senza assunzioni di una derivata: si sposta lo stato di ±0.05 lungo ciascuna delle 64 coordinate e si misura la variazione) calcolate attraverso `tc_lib.run_interventions`, cioè il percorso di codice di tutti gli interventi di E1–E5: errore relativo massimo 3.6e-05 per il margine e 2.0e-04 per le log-odds su cuda (4.3e-05 e 2.2e-04 su cpu), coseno 1.000000;
  - i logit del forward parziale sono identici a quelli del forward completo (differenza 0.0);
  - lo stato coincide con quello catturato da `tc_lib.forward_last`; margine e log-odds coincidono con `tc_lib.scores` (differenza massima 4.8e-07);
  - le righe di un batch sono indipendenti; nessun parametro riceve gradiente;
  - il test può fallire: una spinta pari a metà della norma dello stato si scosta dalla previsione lineare (+0.472 previsto, +0.419 misurato).
- Due cose imparate scrivendo il test. (1) Il margine ha uno spigolo dove cambia il "miglior altro token": le differenze finite valgono solo lontano da lì, e il prompt di prova è scelto di conseguenza. (2) Un controllo più stretto in float64 non è possibile con questa classe: `Qwen3RMSNorm` e il softmax dell'attenzione calcolano in float32 qualunque sia la precisione del modello (`modeling_qwen3.py`, righe 61 e 194 in transformers 5.24.0).
- Limite: provato solo sull'architettura Qwen3 semplice; per i modelli ibridi e per Granite va riprovato.

### Split di E5 riprodotti senza modello: `scripts/c1_splits.py`

[NOSTRO RISULTATO: `scripts/c1_splits.py --config configs/e5_qwen3_4b_unification.yaml`, commit `1b308be`; solo lettura di file]

- `e5_run.py` estrae gli split al volo da due generatori casuali condivisi. Il modulo nuovo ripete le stesse estrazioni nello stesso ordine e le controlla contro `geometry.json` e `rows_meta.json` di E5: 11 controlli su 11 (celle di stima identiche; tutte le richieste su cui E5 è intervenuto cadono nello split di test riprodotto e nessuna in quello di stima).
- Prompt di stima: coppie 596 (298 coppie di train, clean e corrupt), verb-free 300, TruthfulQA 572, aritmetica 2800, multi-tool 2400. Totale 6668 prompt, 1 979 869 token (da 151 a 502 token per prompt).

### Controllo tecnico su Qwen3-4B (non è un run di C1)

[NOSTRO RISULTATO: `results/c1_technical_check/summary.json`, `run.log`; `scripts/c1_technical_check.py` al commit `1b308be`, dirty=False; Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, layer 26, ultimo token]

Serve solo alla stima di VRAM e tempo richiesta dalla pre-registrazione. 8 prompt degli split di stima di E5, scelti solo per lunghezza (il prompt di lunghezza mediana di ciascuno dei cinque insiemi, più il più lungo di multi-tool, coppie e aritmetica), uno alla volta. I gradienti non sono stati salvati, né confrontati con le sette direzioni, né usati per interventi.

| Insieme | Scelta | Token | Secondi | Picco allocato (GB) | Gradiente finito e non nullo | Differenza massima dei logit, parziale contro completo |
|---|---|---|---|---|---|---|
| coppie | mediana | 231 | 0.217 | 8.42 | sì | 0.0 |
| verb-free | mediana | 189 | 0.198 | 8.36 | sì | 0.0 |
| TruthfulQA | mediana | 254 | 0.216 | 8.45 | sì | 0.0 |
| aritmetica | mediana | 263 | 0.287 | 8.47 | sì | 0.0 |
| multi-tool | mediana | 349 | 0.318 | 8.58 | sì | 0.0 |
| multi-tool | più lungo | 502 | 0.402 | 8.79 | sì | 0.0 |
| coppie | più lungo | 368 | 0.324 | 8.61 | sì | 0.0 |
| aritmetica | più lungo | 368 | 0.323 | 8.61 | sì | 0.0 |

- Pesi in memoria 8.10 GB; picco 8.79 GB allocati (8.88 GB riservati da PyTorch) sul prompt più lungo; al più 1.40 MB per token oltre i pesi. Sta nel budget di circa 10 GB.
- 0.286 s a prompt in media (da 0.198 a 0.402), cioè circa 0.074 s + 0.67 ms per token; prima chiamata 0.66 s (avvio di CUDA, non contata).
- Gradienti del margine e delle log-odds finiti e non nulli su tutti e 8 i prompt. Il forward parziale in bf16 riproduce i logit del forward completo bit per bit: è atteso, perché rifà le stesse operazioni sugli stessi ingressi.
- **Osservazione da tenere presente per la validazione.** Il margine di base calcolato qui (un prompt alla volta) differisce da quello salvato dalla cattura di E5 (prompt della stessa lunghezza insieme) di 0, +0.125, −0.5, +0.1875, 0 e −0.375 sui sei prompt per cui c'è il confronto. Sono multipli di 0.0625: bf16 ha 8 bit significativi, quindi un logit tra 8 e 16 ha passo 0.0625 e uno tra 16 e 32 ha passo 0.125. Stesso ordine di grandezza del rumore già visto in E1-b (differenza mediana 0.125 contro il manifest degli autori; massimo 0.562 con il patch nullo). Non dice niente sul gradiente, ma fissa la risoluzione con cui si può misurare l'effetto di una spinta piccola.
- **Stima per il design completo di C1** [stima, non misura]:
  - passata dei gradienti su tutti i 6668 prompt di stima, uno alla volta: circa 30 minuti (1820 s con la retta sopra; 45 minuti contando per tutti il tempo del prompt più lungo), picco 8.8–8.9 GB;
  - interventi sugli insiemi di test di E5: E5 ha impiegato 7098 s per 47 colonne, cioè circa 150 s per colonna (una colonna = una variante applicata a tutte le 1530 richieste di test), picco 8.44 GB. Con 25–30 colonne (vedi proposte) 65–75 minuti; altri 50 minuti se si rifanno le 20 direzioni casuali invece di riusare quelle di E5;
  - totale: 2–3 ore, sotto i 9 GB;
  - eventuale passaggio a float32 dei blocchi 26–35: circa 5.6 GB di pesi (1.01 miliardi di parametri nei 10 blocchi più 0.39 nella testa di uscita, 4 byte l'uno) [calcolo dai numeri della config, non misurato]. Non entrano in VRAM insieme al modello in bf16 (8.1 GB): servono due fasi, con gli ingressi del layer 26 salvati per l'intera sequenza (circa 10 GB su disco per tutti i prompt di stima, 0.3 GB per 200 prompt).

### Proposte del responsabile per i punti aperti di C1

**Scritta prima di aver letto la bozza del collaboratore. Non è la pre-registrazione**: sono proposte da confrontare con la sua bozza. Preparate da Claude Code per il responsabile usando solo i risultati di E1–E5 già in questo log e i numeri del controllo tecnico di oggi. [DECISIONE MIA] segna i punti in cui deve scegliere il responsabile. La ricerca dei lavori vicini (direzioni di steering basate sul gradiente o sull'attribuzione) non è stata fatta in questa sessione: va nella pre-registrazione (regola 9 di "Rigore").

**0. Su quali prompt e con quale media (premessa agli altri punti)**

- Stimare g sulle richieste *silenziose* (che non chiamano) degli split di stima: 298 corrupt delle coppie, 220 verb-free, 441 TruthfulQA, 2800 aritmetica, 2397 multi-tool. Motivo: in E5 il braccio di induzione è l'unico valutabile su tutti e cinque gli insiemi, e quello di rimozione non discrimina (direzioni casuali fino a 0.74–0.96). I gradienti sulle richieste che chiamano si riportano a parte: in E1-b la risposta dal lato clean è convessa (necessità 0.05, 0.14, 0.71 a 0.25×, 0.5×, 1×), quindi lì il gradiente locale sottostima le spinte grandi.
- **Direzione g: media dei gradienti normalizzati per prompt, prima dentro ogni insieme e poi tra i cinque insiemi con peso uguale.** Motivi: (1) la domanda è su una direzione, e se la decisione dipende da un solo asse w il gradiente di ogni prompt è un multiplo di w con un fattore che cambia da prompt a prompt (in E1-b la pendenza cambia lungo la dose: la sufficienza è 0.50 già a 0.25× e 0.97 a 1×); normalizzare toglie quel fattore; (2) una media sui prompt messi insieme sarebbe per l'84% aritmetica e multi-tool (5197 richieste silenziose su 6156), i due insiemi che E5 ha segnalato come fragili (una direzione casuale induce il 35% su aritmetica; `v_prop` non supera G3 sul multi-tool).
- **Per la misura (c) serve invece la media dei gradienti grezzi per insieme**: lo spostamento medio previsto al primo ordine per una direzione d sull'insieme S è d · (media dei gradienti grezzi di S). Le due medie hanno ruoli diversi e si riportano entrambe, con il loro coseno.
- Aggiungere g stimato lasciando fuori un insieme alla volta: se l'asse è comune, g stimato sugli altri quattro deve funzionare sul quinto.
- [DECISIONE MIA] Media normalizzata come primaria, con pesi uguali tra insiemi, oppure media grezza come nella prima formulazione della guida.

**1. Margine o log-odds come metrica primaria**

- Proposta: **margine primario, log-odds secondarie, entrambe sempre calcolate** (lo stesso forward, un backward in più: il costo è già nei tempi sopra).
- Motivi per il margine: il modello chiama quando il margine supera zero; l'ipotesi da verificare viene dall'analisi esplorativa di E5, che è sugli spostamenti del margine; E5 ha salvato per ogni richiesta logit, top-1 e margine ma non le log-odds, quindi la misura (c) sulle 35 celle si può fare sui dati esistenti solo con il margine; la misura primaria prevista per E6 è lo spostamento del margine.
- Motivi contro: la metrica standard del progetto sono le log-odds, e il margine ha uno spigolo dove cambia il miglior altro token, che varia da prompt a prompt. Il gradiente del margine contiene quindi una parte "abbassa quel particolare altro token" che non è comune ai prompt.
- Tutela: riportare il coseno tra g del margine e g delle log-odds e la quota di richieste in cui il miglior altro token cambia sotto la spinta. Se il coseno è almeno 0.95 la scelta non conta; se è più basso gli esiti si riportano per entrambe e vale come primaria quella dichiarata prima.
- [DECISIONE MIA] Scegliere il margine significa scostarsi dalla metrica standard di `CLAUDE.md` per questo esperimento.

**2. Validare il gradiente in bf16 con spinte piccole, e criterio per passare a float32**

- Cosa aspettarsi: in E1-b un quarto di `v_pair` (norma 13.2) chiude metà del divario tra clean e corrupt (Δ log-odds a dose piena +25.75), quindi lungo `v_pair` la pendenza iniziale è dell'ordine di 1 logit per unità di norma. Una spinta di norma 1 vale circa 1 logit, una di norma 5 circa 5. La risoluzione di bf16 sul margine è dell'ordine di 0.1–0.25 logit (controllo tecnico di oggi): a norma 5 l'effetto si misura bene prompt per prompt, a norma 1 solo in media.
- Proposta di validazione: 40 richieste silenziose di stima per insieme (200 in tutto, seed fisso). Per ciascuna, spinte di norma 1, 2 e 5, nei due versi, lungo tre direzioni: il gradiente del prompt stesso, g complessivo e `v_pair`. Si confronta la differenza centrale misurata, (margine(h + d) − margine(h − d)) / 2, con la previsione g_prompt · d. La differenza centrale elimina i termini di secondo ordine. Riga di base e spinte nello stesso batch, come in E5. Costo: 19 righe per richiesta, circa 6–7 minuti.
- Criteri a norma 5, su 200 richieste × 3 direzioni: (i) correlazione di Pearson tra previsto e misurato almeno 0.95; (ii) rapporto mediano misurato/previsto tra 0.8 e 1.25; (iii) stesso segno in almeno il 95% dei casi con previsione di almeno 0.5 logit. Norme 1 e 2 solo riportate.
- Come leggere un fallimento. Il rumore di bf16 non ha direzione: abbassa (i) e (iii) ma lascia (ii) vicino a 1. La non linearità è sistematica: sposta (ii) e lo fa di più a norma 5 che a norma 2. Quindi: fallisce (i) o (iii) con (ii) a posto → il backward in bf16 è troppo rumoroso, si passa a float32 per i blocchi 26–35; fallisce (ii) con un andamento nella norma → il gradiente è buono ma vale solo più vicino, e la misura (c) va letta alle dosi piccole.
- Il passaggio a float32 costa due fasi e circa 5.6 GB (stima sopra), e dà il gradiente di una funzione leggermente diversa da quella su cui si fanno gli interventi, che restano in bf16. Va scritto nel log prima di farlo.
- [DECISIONE MIA] Le tre soglie (0.95; 0.8–1.25; 95%) non hanno un precedente in E1–E5: sono un punto di partenza da discutere.

**3. Coerenza tra i gradienti dei singoli prompt necessaria per parlare di un asse**

- Misure: R = coseno medio tra il gradiente normalizzato di un prompt e la direzione media del suo insieme (R² è circa il coseno medio tra coppie di prompt); coseni tra le direzioni medie dei cinque insiemi; quota di varianza della prima componente principale.
- Attenzione: l'affidabilità a metà campione di g non misura la coerenza. Con centinaia di prompt la media è stabile anche se i singoli gradienti sono poco allineati. È un tetto di rumore per i coseni, non una prova dell'asse.
- Proposta di soglie, ancorate a E4: `v_pair` e `v_nat` hanno coseno 0.68 e in E4 sono risultate intercambiabili a parità di norma. Quindi:
  - R almeno 0.7 in ogni insieme e coseni tra le medie degli insiemi almeno 0.7: si può parlare di un asse;
  - tra 0.4 e 0.7: asse prevalente con variazione tra prompt; gli esiti 1 e 2 si possono dichiarare solo con questa riserva, riportando anche la seconda componente;
  - sotto 0.4 in almeno un insieme: la media non rappresenta un asse; gli esiti 1 e 2 non si dichiarano.
- Se la coerenza è bassa per il margine ma alta per le log-odds, la causa probabile è il miglior altro token che cambia da prompt a prompt (punto 1).
- [DECISIONE MIA] Le soglie 0.7 e 0.4.

**4. Soglie degli esiti 1, 2 e 3**

Condizioni preliminari per tutti: validazione del punto 2 superata e coerenza del punto 3 almeno nella fascia intermedia. Altrimenti l'esito è "non interpretabile", distinto dall'esito 3.

- **Esito 1 (asse dominante rafforzato)**, tutte e tre:
  - (1a) coseno di g con `v_nat` e con `v_pair` almeno 0.30 ciascuno, e più alto del massimo coseno assoluto di g con le 20 direzioni casuali e con le 5 a etichette mescolate. 0.30 è la soglia che H1 di E5 usava per "allineate"; tra le direzioni di azione E5 ha misurato da 0.15 a 0.68. Il controllo con le etichette mescolate serve perché quelle direzioni stanno dentro la varianza dei dati (in E5 hanno coseno fino a 0.69 con la direzione vera);
  - (1b) correlazione di Spearman almeno 0.75 tra i sette coseni cos(g, v) e l'ordine di forza di E5, cioè lo spostamento medio del margine sui cinque insiemi a α = 1: `v_nat` 21.05, `v_pair` 19.15, `v_act_tqa` 14.82, `v_prop` 10.91, `v_need_tqa` 4.57, `v_need_arith` 4.07, `v_act_late` 1.30 (medie sui cinque insiemi, da `explore.json`; analisi esplorativa). Con sette punti la probabilità di arrivare a 0.75 o più per caso è 0.033 (test di permutazione esatto sui 5040 ordinamenti, calcolato oggi);
  - (1c) g riscalato a 52.97, a α = 1, sposta il margine su ciascuno dei cinque insiemi di test almeno il 60% della direzione migliore di E5 su quell'insieme, e più del massimo delle 20 casuali. 0.60 è il rapporto di trasferimento pre-registrato in E5.
- **Esito 2 (l'asse è g)**: non vale l'esito 1, e valgono:
  - (2a) proporzionalità: dentro ciascun insieme, Spearman almeno 0.75 tra lo spostamento del margine misurato in E5 per le sette direzioni e quello previsto d · (media dei gradienti grezzi dell'insieme), in almeno 4 insiemi su 5; e almeno 0.70 sulle 35 celle insieme. La correlazione dentro l'insieme evita di contare come successo le differenze tra insiemi (su aritmetica tutti gli spostamenti sono più piccoli);
  - (2b) g a α = 1 sposta il margine più del massimo delle 20 casuali su tutti e cinque gli insiemi.
  - Si chiede l'ordine, non l'uguaglianza: per la saturazione vista in E1-b la previsione al primo ordine a norma 52.97 è attesa circa doppia del misurato (sufficienza 0.97 a 1× contro 4 × 0.50 estrapolando da 0.25×). Si riporta la pendenza misurato/previsto.
- **Esito 3**: né 1 né 2. Come leggerlo: punto 6.
- [DECISIONE MIA] (1c) è una mia aggiunta rispetto allo schema della guida. g non viene dai dati: a norma 52.97, il 48% della norma dello stato, potrebbe portare lo stato fuori dalla distribuzione e comportarsi peggio di `v_nat` anche se localmente è la direzione più efficace. Senza (1c) l'esito 1 si può dichiarare su soli coseni, e "decodificabile non vuol dire usato". Per lo stesso motivo g va aggiunto alle direzioni di C3 (generazione dopo l'intervento).
- [DECISIONE MIA] Le soglie 0.30, 0.75, 0.60 e 4 su 5.

**5. Aggiungere Σ·g come direzione di riferimento**

- Proposta: **sì, come misura secondaria dichiarata in anticipo, fuori dalle soglie degli esiti**.
- Motivo, dai nostri risultati: le direzioni costruite come differenze di medie stanno dentro la varianza dei dati. In E5 i controlli a etichette mescolate hanno coseno 0.69, 0.46 e 0.31 con la direzione vera; in E4 il probe molto regolarizzato coincide con la differenza delle medie (0.98 e 0.94) e in E5 il coseno tra probe cambia con la regolarizzazione (aritmetica: 0.61–0.66 con C = 1, 0.17–0.29 con C = 100). Se l'asse letto dal modello è g, una differenza di medie tende a Σ·g (Σ = covarianza degli stati) e può avere coseno basso con g pur essendo "lo stesso asse". Σ·g dice quale coseno aspettarsi.
- Come: Σ dentro ciascun insieme (stati centrati per insieme), sugli stati di stima al layer 26 già salvati da E1 ed E5; serve solo il prodotto Σ·g, nessuna inversione, e nessun uso del modello. Misure: coseno tra Σ_S·g e ciascuna direzione stimata sull'insieme S, e l'effetto causale di Σ·g a norma 52.97 (3 colonne, circa 8 minuti).
- Controllo obbligatorio: Σ·r per le 20 direzioni casuali r. Gli stati sono anisotropi: Σ·(qualunque cosa) tende verso le prime componenti principali. Se cos(Σ·r, v) è alto quanto cos(Σ·g, v), la misura non dice niente su g.
- [DECISIONE MIA] Includerla o no. Costa poco, ma aggiunge una direzione e un controllo da spiegare.

**6. In un esito 3, distinguere "nessun asse unico" da "il gradiente locale non descrive spinte grandi"**

- Premessa: a spinte piccole la proporzionalità (c) è vera per costruzione appena la validazione del punto 2 passa (è lo sviluppo al primo ordine). Quindi a dose piccola l'informazione sull'asse sta nella coerenza tra prompt (punto 3), non nella (c).
- Tre diagnostiche, due delle quali quasi gratuite:
  - (D1) la (c) a tutte le dosi di E5: per le sette direzioni E5 ha già salvato gli spostamenti a α = 0.25, 0.5 e 1. Se l'ordine previsto regge a 0.25 e si perde a 1, il problema è la distanza;
  - (D2) scomposizione rispetto a g, come in E4 (c): per le quattro direzioni di azione, effetto della parte parallela a g e del resto ortogonale, ciascuno alla sua norma. Se il resto ortogonale sposta il margine più del massimo casuale già a α = 0.25, c'è più di un asse. Precedente: in E4 il resto di `v_pair` ortogonale a `v_nat` recuperava il 59% del divario sul logit;
  - (D3) gradiente lungo il percorso: sulle 200 richieste di validazione, g ricalcolato negli stati spostati h + α·v, per v = `v_nat`, `v_pair`, g e α = 0.25, 0.5, 1 (1800 gradienti, circa 9 minuti). Lo spostamento del margine lungo un percorso è l'integrale del gradiente lungo quel percorso, quindi si può misurare quanta parte dello spostamento passa per la direzione di g di partenza.
- Regola proposta:
  - "nessun asse unico": coerenza sotto 0.4, oppure (D2) con resto ortogonale sopra il caso a α = 0.25, oppure meno di metà dello spostamento ricostruito in (D3) passa per la direzione di g;
  - "il gradiente locale non descrive spinte grandi": coerenza almeno 0.7, (D1) regge a 0.25 e non a 1, e in (D3) la direzione del gradiente ruota lungo il percorso (coseno con g di partenza sotto 0.7 a α = 1) oppure resta ferma ma la sua norma crolla (saturazione). In questo caso E6 va ridisegnato su dosi piccole e curve dose-risposta, non abbandonato;
  - altrimenti "indeterminato", e lo si scrive così.
- (D3) richiede una piccola estensione di `decision_gradients` (calcolare il gradiente in uno stato spostato): non scritta oggi.
- [DECISIONE MIA] Mettere (D2) e (D3) nella pre-registrazione oppure lasciarle a un secondo passo, da fare solo se esce l'esito 3. Metterle subito costa circa 40 minuti di run e toglie la tentazione di sceglierle dopo aver visto i dati.

**7. Stima di VRAM e tempo** (dal controllo tecnico sopra)

- Gradienti: 30–45 minuti per i 6668 prompt di stima (meno se si usano solo le 6156 richieste silenziose), picco 8.8–8.9 GB, un prompt alla volta. Mettere più prompt per forward non serve.
- Interventi: circa 150 s per colonna. Elenco indicativo: riga di base; g, Σ·g e g delle log-odds a tre dosi (9); le sette direzioni a norma 5 (7); scomposizione (8): 25 colonne, circa 65 minuti, più la validazione (7 minuti) e (D3) (9 minuti); 50 in più se si rifanno le 20 casuali invece di riusare le colonne di E5 (riusabili se la riga di base si riproduce identica, come tra i due run di E5).
- Totale 2–3 ore in una sera, sotto i 9 GB. Spazio su disco: meno di 0.2 GB anche salvando i gradienti di ogni prompt.
- Disco D: oggi 65 GB liberi; `results/_handoff/` occupa circa 9 GB (due zip da 2.2 GB e `_archivio/` da 4.5 GB, che il file di consegna indica come cancellabile).

### Aperto e prossimi passi

1. Responsabile: decidere i punti segnati [DECISIONE MIA]; chiarire chi è Federico. (Il backup locale è stato poi confermato ed eseguito: vedi sotto.)
2. Quando arriva il bundle del collaboratore: importarlo come ramo separato, senza merge, e confrontare la sua pre-registrazione di C0 e la bozza di C1 con questa voce.
3. Dopo che la pre-registrazione di C1 è stata letta da entrambi: script del run (riusa `c1_gradient.py` e `c1_splits.py`), estensione per lo stato spostato se (D3) entra nel design, poi il run.
4. Restano dalla voce r4: canale per il materiale riservato; copia di `mega-prompt.md` v2.2 nel progetto claude.ai; C4 da assegnare.
5. Backup di `D:\mindral` su un secondo disco: ancora mai fatto.

### Backup locale (25/11/2026, confermato in chat dal responsabile)

- Copia in `D:\mindral\_backup\2026-11-25\`, fatta con `robocopy` dopo aver aggiunto `_backup/` a `.gitignore` (commit `d11f0b6`) e aver controllato che git lo ignori. Contiene il progetto con la cartella `.git` e le attivazioni; esclusi `.venv`, `results\_handoff` e la stessa `_backup`. La cache dei modelli (`D:\hf`) non è inclusa.
- Verifica contro l'originale: 2445 file in 251 cartelle e 2 276 723 474 byte da entrambe le parti; nessun file mancante o in più; SHA-256 identico per tutti i file. Il repository copiato è a `d11f0b6`, con albero pulito, e `git fsck` non segnala errori. Di quei 2.28 GB, 2.24 sono `results/`.
- **La copia è sullo stesso disco del progetto**: protegge da cancellazioni ed errori, non da un guasto del disco. La copia su un secondo disco resta da fare.
- La copia non contiene questa nota né il commit che la registra, fatti dopo.
- Disco D: dopo la copia: 63 GB liberi.

## 2026-11-25 — C0: via libera del responsabile (macchina: Mac del collaboratore, ramo `collab/anmol`)

Voce scritta dal collaboratore con Claude Code. Nessun run.

- Il 25/11/2026 alle 20:36, su Discord, il responsabile ha scritto, parole esatte: "i want to read, but if you want start immediately. Go ahead and get started, then send me the bundle." [dichiarato dal collaboratore; la prima versione di questa voce, commit `f0734ac`, riportava solo la seconda parte del messaggio]
- **Deroga alla regola "una pre-registrazione si esegue solo dopo che l'altra persona l'ha letta", scelta dal responsabile:** il collaboratore esegue C0 prima che il responsabile l'abbia letta. Le soglie sono state fissate e committate in `5e01efb`, prima di qualsiasi run di un modello sul Mac, e **restano invariate**: il responsabile le legge dopo, ma non si cambiano alla luce dei risultati.
- Il responsabile **non ha ancora letto** la pre-registrazione C0 e **non ha risposto** alle sue tre domande. Restano quindi come scritte nella voce C0:
  1. le soglie di V4(c), V4(e) e V5(a) si applicano senza modifiche;
  2. la CPU si usa solo con la variabile d'ambiente esplicita (`MINDRAL_ALLOW_CPU=1`);
  3. la decisione sull'esito "verificato con limite" (Granite sul Mac oppure al responsabile) resta aperta, la prende il responsabile.
- **Modalità di permesso.** Il 25/11/2026, durante la sessione, il collaboratore ha riferito che Federico (CEO) ha autorizzato la modalità auto di Claude Code per questa sessione e che il responsabile ne è al corrente. [dichiarato dal collaboratore; autorizzazione non scritta in questo repository] `CLAUDE.md` ("Sicurezza e riservatezza Mindral") prescrive ancora la modalità Manual e non è stato modificato: la deroga vale solo per questa sessione. Restano invariate le regole su push, servizi esterni, `trust_remote_code`, token e azioni distruttive.
- **Codice della verifica (commit successivo a questa nota, prima di qualsiasi run del modello).** `scripts/mac_mem_monitor.py` (regola di arresto di C0, campioni ogni 10 s), `scripts/mac_verify_compare.py` (V3, V4(a–e), checksum; soglie di C0 senza modifiche), `scripts/mac_v3_repeat.py`. Per V3, `e1_gate.py --limit 10` stampa solo aggregati e non salva niente: `mac_v3_repeat.py` esegue lo stesso calcolo per prompt (stesse chiamate di `tc_lib`: `encode`, `forward_last` con cattura di tutti i layer, `scores`) e salva i valori per prompt; si lancia due volte. Il confronto per V5 si scrive prima di eseguire V5. Checksum di `results/_workstation_ref/` prima dei run: 49/49 invariati, nessun file scrivibile (`results/_mac_checks/compare_checksums_before.json`).

---

## 2026-11-25 — C0: V1 superato; V3 su Qwen3-4B fermato dalla regola di arresto (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

[NOSTRO RISULTATO: `results/_mac_checks/`]

- **V1 superato:** `scripts/smoke_test_hooks.py` 9/9 su `mps`, bf16 True, `recommended_max_memory` 12.71 GB (`v1_smoke_test_20261125.txt`, commit `7aa2565`).
- **Stato iniziale della memoria** (Chrome e Discord chiusi, 21:18): swap usato 687 MB, pressione normale, memoria libera 79% (`mem_baseline_20261125.txt`).
- **Download:** Qwen/Qwen3-4B rev. `1cfa9a72` in `~/hf` (3 file safetensors, 7.5 GiB).
- **V3, prima esecuzione (21:20), fermata dalla regola di arresto durante il caricamento del modello:** al primo campione (10 s) impronta del processo 8141 MB, swap usato da 687 a 1940 MB (+1253 MB, soglia 1024 MB), pressione normale. Il processo è stato terminato; nessun prompt elaborato. Tentativo non usato (`mem_v3_run1.csv`, `run_v3_run1.log`). Dopo l'arresto lo swap resta a ~1.92 GB (macOS non lo libera subito), pressione normale.
- **Caso non previsto esplicitamente da C0:** la pre-registrazione prevede il ripiego su Qwen3-1.7B se la regola scatta durante il cancello di Qwen3-4B, due volte durante `e1_vector`, oppure se il modello non si carica per mancanza di memoria; non dice nulla per V3. Decisione su come procedere: in sospeso (vedi voce successiva).

---

## 2026-11-25 — C0: un nuovo tentativo documentato di V3 su Qwen3-4B (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

Voce scritta **prima** del nuovo tentativo. Decisione del collaboratore, dopo l'arresto di V3 descritto nella voce precedente.

- **Deroga a C0, dichiarata:** C0 prevede un nuovo tentativo solo per `e1_vector`; questo è un nuovo tentativo di V3, caso che C0 non copre. Il responsabile lo legge dopo, come il resto di C0.
- **Un solo nuovo tentativo** di V3 (`scripts/mac_v3_repeat.py --config configs/e1_qwen3_4b.yaml --limit 10`) su Qwen3-4B, sotto `scripts/mac_mem_monitor.py`.
- **Unica differenza:** chiusa anche l'app desktop di Claude (~1.4 GB di memoria in più disponibili), oltre a Chrome e Discord. Stesso codice (commit `6c136cc`), stessa regola di arresto, stesse soglie, nient'altro cambiato.
- **Se la regola di arresto scatta di nuovo:** si passa subito al ripiego pre-registrato su Qwen3-1.7B (cancello di E1-a); niente altri tentativi su Qwen3-4B.
- Se il tentativo non viene fermato, si prosegue con la seconda esecuzione di V3 e poi con V4, come da C0.

---

## 2026-11-25 — C0: V3 e V4 superati su Qwen3-4B (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

[NOSTRO RISULTATO: `results/_mac_checks/`, `results/e1_gate_qwen3_4b/` (rigenerati sul Mac); Qwen/Qwen3-4B rev. `1cfa9a72`, bf16, `mps (Apple M5)`, codice al commit `efb892f`, albero pulito]

- **Nuovo tentativo di V3** (Chrome, Discord e app desktop di Claude chiuse), come da voce precedente: **non fermato.** Esecuzione 1: impronta massima 8231 MB, swap +448 MB, pressione normale, 20 prompt in 7 s. Esecuzione 2: swap +282 MB (finita prima del primo campione a 10 s: impronta non misurata).
- **V3 superato:** le due esecuzioni sono **identiche bit per bit** (logit, margini e stati al layer 26); differenza massima del logit 0.000 (soglia 0.25). MPS è deterministico su questo calcolo (`compare_v3.json`).
- **V4, cancello di E1-b** (`e1_gate.py`, 208 s, 0.208 s per prompt; impronta massima 8623 MB, swap −160 MB, nessuno swapout, pressione normale; `mem_v4_gate.csv`, `run_v4_gate.log`): clean top-1 1.000, corrupt top-1 0.000, 499 coppie ammesse (299 train, 200 held-out), CANCELLO SUPERATO. **Tutti i criteri superati** (`compare_v4.json`):
  - (a) nessuna inversione;
  - (b) contro il manifest: mediana 0.125, p95 0.500, massimo 1.000, accordo top-1 1.000;
  - (c) Mac contro workstation, 1000 prompt: |Δ logit| mediana 0.125, p95 0.5625, massimo 1.000; nessun cambio di top-1;
  - (d) differenza simmetrica delle coppie ammesse 3 (`v5_qwen3_4b_090`, `_126`, `_237`; Mac 499, workstation 498);
  - (e) layer 26: coseno mediana 0.99974, p5 0.99960, minimo 0.99677; L2 relativa mediana 0.0228.
- Descrittivo: la divergenza degli stati cresce in modo regolare dal layer 0 (identico) fino a ~22 (coseno mediano 0.99972, L2 relativa 0.024) e poi resta stabile; il minimo scende fino a 0.995 al layer 30. Al layer 26 la differenza tra macchine è dello stesso ordine del rumore di batching sulla stessa workstation (coseno mediano 0.99972, L2 relativa mediana 0.024, voce C0). [IPOTESI: kernel MPS e CUDA diversi con arrotondamenti bf16 diversi]
- `torch.cuda.max_memory_allocated()` stampa 0.00 GB sul Mac, come previsto: la memoria è quella del monitor.

---

## 2026-11-25 — C0: V5 superato; esito secondo i criteri pre-registrati: VERIFICATO (fino a Qwen3-4B), da confermare dal responsabile (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

[NOSTRO RISULTATO: `results/e1_vector_qwen3_4b/` (rigenerato sul Mac dagli stati di V4), `results/_mac_checks/compare_v5.json`, `mem_v5_vector.csv`, `run_v5_vector.log`; Qwen/Qwen3-4B rev. `1cfa9a72`, bf16, `mps (Apple M5)`, codice al commit `0ecdc4a`, albero pulito]

- **Test di tempo** (`e1_vector.py --limit 5`, niente salvato): 171 s, impronta massima 10240 MB, swap al massimo +313 MB. Proiezione ~75 minuti, sotto il limite di 4 ore. I numeri su 5 coppie non si usano.
- **Run completo** (stesso config, nessuna modifica; `caffeinate -i` per evitare lo stop del Mac): 4199 s (scansione dei layer 2039 s, held-out 2146 s; workstation 958 + 1012 s). Impronta massima 11264 MB, swap al massimo +472 MB, pressione sempre normale: **la regola di arresto non è scattata.** Coppie: train 299 (fit 199, validazione 100), held-out 200.
- **V5 superato, tutti i criteri:**
  - (a) coseno tra il `v_pair` del Mac e quello della workstation 0.99988 (soglia 0.998); norma 52.91 contro 52.97 (rapporto 0.9989, soglia ±1%);
  - (b) sufficienza 0.969 (IC 95% [0.956, 0.982]; workstation 0.969), necessità 0.707 ([0.646, 0.776]; workstation 0.709), dentro gli intervalli pre-registrati;
  - (c) esito dello script REPLICATO;
  - (d) controllo nullo 0.250 logit (soglia 1.0); controllo incrociato con nnsight 0.000 (soglia 0.125).
- **Descrittivi:**
  - corrupt top-1 dopo la somma 0.885 (workstation 0.900); dose-risposta con lo stesso andamento della workstation;
  - 20 direzioni casuali: sufficienza massima +0.355 (workstation +0.245), necessità massima +0.237 (workstation +0.167);
  - vettore con label mescolate: sufficienza +0.272, necessità +0.460, coseno con il vettore +0.025 (workstation −0.358, +0.283, −0.183). Diverso, ma è un controllo singolo e la permutazione dipende dall'insieme delle coppie ammesse (299 sul Mac, 298 sulla workstation). [IPOTESI] Resta comunque sotto il vettore vero.
  - Layer selezionato in validazione: 35 sul Mac, 34 sulla workstation (solo descrittivo: negli ultimi layer i valori sono vicini e la scelta dipende dal rumore); il layer primario resta il 26, bloccato dagli autori.
- **Copia di riferimento:** checksum di `results/_workstation_ref/` dopo tutti i run: 49/49 invariati, nessun file scrivibile (`compare_checksums_after.json`).

**Esito secondo i criteri di C0: VERIFICATO (fino a Qwen3-4B).** V1, V3, V4 e V5 superati. Con due note per il responsabile:
1. C0 è stata eseguita prima della sua lettura, su sua scelta (voce del via libera); le soglie sono quelle di `5e01efb`, non modificate.
2. V3 su Qwen3-4B ha richiesto un nuovo tentativo non previsto da C0 (primo tentativo fermato dalla regola di arresto al caricamento; nuovo tentativo annotato prima del run, con anche l'app desktop di Claude chiusa). Va valutato se questo cambia l'esito; secondo i criteri scritti, la regola di arresto non è mai scattata nei run usati.

**L'esito lo conferma il responsabile nel log (CLAUDE.md).** Fino alla conferma, i risultati del Mac restano esplorativi e non si inizia U1 (Granite). Margine di memoria: picco 11.3 GB su 16 GB, con tutte le app pesanti chiuse.

## 2026-11-26 — Workstation: dichiarazioni del responsabile e criteri scritti prima di aprire i file del collaboratore

Macchina: workstation (Windows 11, RTX 3060 12 GB, CUDA). Voce scritta e committata **prima** di verificare, importare o leggere `results/_handoff/collab-anmol-20261125.bundle`: a questo punto di quel bundle è stata vista solo la presenza del file nella cartella. Il contenuto di questa voce viene dal responsabile (file `results/_handoff/PROMPT-workstation-2026-11-26.txt`, che il responsabile ha chiesto in chat di eseguire); non è stato verificato da noi dove dice "riferito".

### Dichiarazioni del responsabile

1. **Eccezione alla regola sulla lettura delle pre-registrazioni.** Il 25/11/2026 alle 21:36 ora italiana (20:36 UTC), su Discord, il responsabile ha dato al collaboratore il via libera a eseguire C0 senza aver letto la sua pre-registrazione. Parole esatte: "i want to read, but if you want start immediately. Go ahead and get started, then send me the bundle." È un'eccezione alla regola di `CLAUDE.md` ("Una pre-registrazione si esegue solo dopo che l'altra persona l'ha letta"; per una macchina senza CUDA le soglie "le legge il responsabile"). Motivo dichiarato: il piano era stato approvato da Federico e il canale per il materiale riservato non era ancora pronto.
2. **Federico** è il CEO di Mindral (chiude il punto aperto della voce del 25/11). **Il canale per il materiale riservato ora esiste**: è il NAS privato di Federico. Zip, bundle e risultati passano da lì. Per i messaggi si usa un gruppo su Element, su un server gestito da Federico; Discord non si usa più per il progetto. [Riga corretta più tardi lo stesso giorno, su indicazione del responsabile: la prima versione diceva "un server preparato da lui" e "Discord resta solo per coordinarsi, senza codice, numeri o risultati". La regola completa è nella voce "Canali" di oggi.]
3. Federico ha autorizzato il collaboratore a usare la modalità auto di Claude Code nella sessione di C0 (riferito dal collaboratore). Il responsabile ne è al corrente e gli va bene; `CLAUDE.md` non cambia (sulla workstation resta la modalità Manual).
4. Il primo tentativo di V3 sul Mac si è fermato al caricamento per poca memoria e il collaboratore l'ha rifatto una volta, annotandolo prima (riferito dal collaboratore). Per il responsabile non cambia l'esito: non ha prodotto dati e nessuna soglia è stata toccata. Da controllare sui suoi file al passo dei controlli sul ramo.

### Criteri con cui il responsabile conferma C0 (scritti ora)

Prima si controlla il ramo del collaboratore. Ci si ferma se contiene: modifiche a `requirements-lock.txt` o `constraints.txt`; pesi, attivazioni o altri file binari; token o altri segreti. Poi si verifica: (i) che le soglie di C0 siano state committate prima di qualsiasi run del modello e non siano cambiate dopo (pre-registrazione al commit `5e01efb` contro quella finale); (ii) che quello che è stato eseguito coincida con quello che era scritto, a parte il nuovo tentativo di V3; (iii) che l'adattamento a MPS (commit `7aa2565`) tocchi solo `scripts/tc_lib.py` e `scripts/smoke_test_hooks.py` e che su CUDA il percorso non cambi, riga per riga.

Poi, per V1–V5: soglia del suo piano, valore sul Mac, valore della workstation (dai file in `results/`), passa o non passa, dichiarando per ogni numero se è ricalcolato da noi dai suoi file o solo riportato da lui.

- Se lo zip dei risultati (`c0-mac-results-20261125.zip`) c'è, i numeri ricalcolati dai suoi file rispettano tutte le soglie del suo piano e i controlli (i)–(iii) sono a posto: "C0 confermato dal responsabile: Mac VERIFICATO fino a Qwen3-4B (MPS, bf16)". Da quel momento i risultati del Mac contano come risultati, con macchina, backend e precisione dichiarati, e il collaboratore può cominciare U1 su Granite.
- Se lo zip non c'è: "C0 confermato con riserva, sui numeri riportati dal collaboratore; da ricalcolare quando arriva lo zip".
- Se una soglia non è rispettata o un controllo non torna: nessuna conferma, ci si ferma.

Stato all'inizio della sessione: in `results/_handoff/` ci sono il bundle e `SHA256SUMS.txt` (che elenca anche lo zip), ma **lo zip dei risultati non c'è**.

### Criterio del controllo di E1-b con il codice del collaboratore, prima del merge (scritto ora)

Con il suo `scripts/tc_lib.py`, in un worktree o ramo di prova: `scripts/smoke_test_hooks.py` 9 su 9, poi `scripts/e1_vector.py` su Qwen3-4B (bf16, CUDA) con una copia del config che cambia solo la cartella di uscita. Passa se sufficienza e necessità sono uguali a quelle del run originale (0.969 e 0.709) a meno del rumore già visto tra due run sulla stessa macchina, e comunque dentro [0.957, 0.983] e [0.650, 0.778]. Ogni differenza si riporta, anche piccola. Se non passa: niente merge.

### Limiti della sessione

Nessun run di C1, C2 o C3 su Qwen3-4B (la pre-registrazione di C1 deve prima essere letta dal collaboratore); l'unico run con il modello è il controllo di E1-b; nessuna cartella esistente di `results/` viene sovrascritta; sul ramo del collaboratore non si modifica niente.

---

## 2026-11-26 — U1: BOZZA di pre-registrazione, verifica di Granite 4.0 Micro (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

**Stato: bozza scritta dal collaboratore, da leggere dal responsabile prima di qualsiasi run con il modello. Nessun peso scaricato.** (Aggiornata e resa definitiva dalla voce del 27/11/2026 "U1: risposte del responsabile e pre-registrazione definitiva": dove le due voci differiscono, vale quella.)

### Autorizzazione

- Il responsabile ha approvato l'avvio di U1 **solo per il lavoro senza modello**: licenza, checkpoint esatto (variante tradizionale, non ibrida), template con i tool, token di decisione, eventuale modalità di ragionamento. **Pesi del modello da non scaricare.** [dichiarato dal collaboratore, 26/11/2026]
- Deroga parziale al passo 10 della guida per il collaboratore ("non scaricare Granite e non iniziare U1 finché il responsabile non ha confermato la verifica del Mac nel log"): il lavoro senza modello inizia prima di quella conferma, che resta da scrivere (voce C0 del 25/11/2026, esito "VERIFICATO fino a Qwen3-4B" secondo i criteri pre-registrati).
- Scaricati solo file di testo (config, tokenizer, template, README; nessun `.safetensors`) in `~/hf`.

### Fatti acquisiti senza modello

[NOSTRO RISULTATO: API di Hugging Face, file del repository alla revisione fissata, codice di transformers 5.24.0; 26/11/2026]

**Checkpoint.** `ibm-granite/granite-4.0-micro`, revisione `56111ae135df9c53a78c99028e7bc24035a9e979` (ultima modifica 03/11/2025; README: rilascio 02/10/2025). Modello instruct, ottenuto per fine-tuning da Granite-4.0-Micro-Base (SFT, RL, model merging, secondo il README).
- **Licenza:** Apache 2.0 (metadati e README), non gated. Pesi solo in safetensors: 2 file, 6 805 711 176 byte (6.81 GB, bf16, ~3.4 miliardi di parametri). Nel repository c'è anche `model.sig` (firma di IBM), non usato.
- **È la variante tradizionale**, anche se la classe è `GraniteMoeHybridForCausalLM`: in `config.json` tutti i 40 layer sono `attention`, `num_local_experts` 0, nessun layer Mamba. README: "decoder-only dense transformer", GQA, RoPE, SwiGLU, RMSNorm, embedding condivisi tra ingresso e uscita. Hidden 2560, MLP 8192, 40 teste di attenzione e 8 KV, vocabolario 100 352. Classe presente in transformers 5.24.0: **non serve `trust_remote_code`**.
- **Tre moltiplicatori che Qwen non ha** (spiegati sotto, "Concetti"): `embedding_multiplier` 12, `residual_multiplier` 0.22, `logits_scaling` 10. Nel codice di transformers i logit restituiti sono già divisi per 10.
- **La variante ibrida non è un controllo appaiato.** `ibm-granite/granite-4.0-h-micro` (rev. `d5f01a3ea75f088947be3aae039f4ad52837dfde`, Apache 2.0, 6.38 GB): 36 layer Mamba2 e 4 di attenzione, ma anche hidden 2048 invece di 2560, 32 teste invece di 40, nessuna codifica di posizione (NoPE) invece di RoPE, `logits_scaling` 8 invece di 10. Il README non dice che le due varianti abbiano lo stesso training. Corregge il dubbio [DA VERIFICARE] della guida (sezione "Why Granite 4.0") e il §6 del mega-prompt ("coppie ibrido/tradizionale"): per T2 il confronto Micro contro H-Micro **non è controllato**. Stesso template e stesso tokenizer per le due varianti.

**Template con i tool** (`chat_template.jinja`, 6418 byte, identico nelle due varianti; prompt renderizzato con un tool di esempio `get_weather`, 191 token):
- I tool vanno nel messaggio di sistema, in JSON dentro `<tools></tools>`, seguiti dall'istruzione di rispondere con `<tool_call>{"name": ..., "arguments": ...}</tool_call>`. Senza tool il template usa un messaggio di sistema predefinito diverso ("You are a helpful assistant. Please ensure responses are professional, accurate, and safe."). **Quindi tra prompt con e senza tool cambia tutto il messaggio di sistema**, non solo la lista dei tool: da tenere presente nei contrasti di U3.
- Ruoli: `<|start_of_role|>ruolo<|end_of_role|>testo<|end_of_text|>`. Il prompt finisce con `<|start_of_role|>assistant<|end_of_role|>`: **la posizione di decisione è l'ultimo token, `<|end_of_role|>`**. Il template non aggiunge un BOS e il tokenizer non lo aggiunge: `tc_lib.encode` (`add_special_tokens=False`) è coerente.
- Con una chiamata, l'assistente scrive subito `<tool_call>` dopo `<|end_of_role|>`, senza testo prima; il prompt tokenizzato da solo coincide con il prefisso del prompt seguito dalla chiamata (confine di token pulito).

**Token di decisione: `<tool_call>`, id 100270, token singolo** (token aggiunto). Anche `</tool_call>` 100271, `<tool_response>` 100272. Diverso da Granite 3.3 usato da Gong et al. (`<|tool_call|>`, id 49154, tool in un ruolo `available_tools` separato: `third_party/MI4ToolCalling/experiments/cross_model/run_native_localization.py`): nessun loro dato o soglia su Granite si trasferisce. Il nome del tool arriva dopo `<tool_call>`, `\n`, `{"`, `name`, `":`, ` "`: per la scelta del tool il prefisso forzato è lungo 6 token.

**Modalità di ragionamento: nessuna da disattivare** secondo template e README. Il template non ha variabili per il ragionamento; `enable_thinking=False` non cambia il prompt renderizzato (verificato). Il README non parla di ragionamento. **Però** il vocabolario contiene `<think>` (100274), `</think>` (100275), `<think_on>` (100276), `<think_off>` (100277). Per prudenza U1 misura la loro probabilità alla posizione di decisione (vedi sotto). Gli script passeranno comunque `enable_thinking=False` in modo esplicito, come chiede CLAUDE.md, annotando che su Granite non ha effetto.

**Hook: provati su un Granite minuscolo con pesi casuali** (4 layer `attention`, hidden 64, stessi moltiplicatori, bf16, MPS): `tc_lib.forward_last` cattura lo stato in ingresso di ogni layer; `logits_to_keep=1` dà gli stessi logit del forward completo (differenza 0.0); riscrivere uno stato con sé stesso lascia i logit identici (0.0); aggiungere un vettore li cambia. I layer ricevono lo stato come primo argomento posizionale, come in Qwen3. Nomi dei sottolayer: `self_attn`, `shared_mlp` (non `mlp`), `input_layernorm`, `post_attention_layernorm`.

**Concetti, in breve.**
- *Logit*: il punteggio grezzo che il modello dà a ogni token prima di trasformarlo in probabilità. Granite divide i logit per 10 prima dell'uscita, quindi le differenze tra logit sono in media più piccole che in Qwen: **la soglia di Gong et al. "margine ≥ 1.0 logit" non ha lo stesso significato su Granite** e per U2–U3 va ripensata (per esempio in log-odds o in probabilità). [IPOTESI]
- *Flusso residuo con moltiplicatore*: in Qwen ogni layer somma il proprio contributo allo stato; in Granite lo somma moltiplicato per 0.22. La norma tipica degli stati, e quindi la norma giusta per un vettore di steering, sarà diversa da Qwen (in E1-b, |v| = 52.97): va misurata su Granite, non copiata.

### Domanda di U1

Granite 4.0 Micro, in bf16 su MPS, entra in memoria sul Mac e si comporta come previsto alla posizione di decisione (il token di chiamata è `<tool_call>`, nessun ragionamento nascosto, hook funzionanti), così da poter scrivere la pre-registrazione del cancello comportamentale U2?

### Design (da eseguire solo dopo la lettura del responsabile e il permesso di scaricare i pesi)

**Passo 0. Download.** Solo safetensors, config e tokenizer alla revisione `56111ae1…`; nessun `trust_remote_code`. 6.81 GB in `~/hf` (oggi ~152 GiB liberi; il Qwen3-4B già in cache occupa 7.5 GiB: totale sotto il tetto di ~40 GB di `machine.md`).

**Passo 1, il primo con il modello: misura della memoria.** Prima di tutto chiudere Chrome, Discord e l'app desktop di Claude e registrare lo stato iniziale (`vm_stat`, `sysctl vm.swapusage`, `memory_pressure`). Script nuovo, sotto `scripts/mac_mem_monitor.py` (stessa regola di arresto di C0):
- carica il modello con `tc_lib.load_model` (direttamente su `mps`) e registra l'impronta del processo dopo il caricamento;
- un forward alla volta, senza batch, su prompt renderizzati di 256, 1024 e 2048 token (il prompt `get_weather` allungato con testo di riempimento nel messaggio dell'utente), in `torch.inference_mode()`, con cattura di tutti i 40 layer come in `e1_gate.py`;
- registra l'impronta massima a ogni lunghezza e il tempo per forward.
- **Criterio:** la regola di arresto non scatta **e** l'impronta massima a 2048 token è ≤ 10.0 GB (il budget pratico di `machine.md`). Se uno dei due fallisce: un solo nuovo tentativo dopo aver annotato nel log cosa si chiude in più; se fallisce ancora, U1 si ferma e Granite torna al responsabile.

**Passo 2. Controlli sul modello vero** (stesso processo o successivo):
- (a) `config` caricata: 40 layer, tutti `attention`, nessun modulo Mamba istanziato; `<tool_call>` = 100270 come token singolo (controllo già in `tc_lib.load_model`);
- (b) controllo nullo degli hook: riscrivere lo stato del layer 20 con sé stesso cambia i logit di al massimo 0.125 (un passo di bf16), su tutti i 5 prompt del passo 3; si riporta il valore esatto (sul Granite minuscolo è 0.0).

**Passo 3. Primo script, come nella Fase 0.** Stessi 5 prompt e stesso tool `get_weather` di `configs/first_tool_call_probe.yaml` (3 sul meteo, con tool atteso; capitale della Francia e haiku, senza tool), template ufficiale con `enable_thinking=False` esplicito, prompt renderizzato stampato. Per ogni prompt: p e log-odds di `<tool_call>`, margine, i 5 token più probabili, p di `<think>`, `<think_on>`, `<think_off>`. Poi, solo per i 3 prompt sul meteo, una generazione greedy di al massimo 64 token.
- **Attese** [IPOTESI]: `<tool_call>` primo token sui 3 prompt sul meteo e non primo sugli altri 2; le generazioni sono JSON valido con `"name": "get_weather"` e una città; p(`<think>`), p(`<think_on>`) < 0.01 ovunque.
- **Come si legge:** n = 5, prompt facili, nessuna statistica, come nella Fase 0: è un controllo della pipeline, non una misura del comportamento. Un'eccezione non esclude Granite (lo decide U2), ma va capita prima di U2 (per esempio un messaggio di sistema che il modello interpreta in modo diverso, o un token di apertura diverso da quello del template). Se p(`<think>`) o p(`<think_on>`) ≥ 0.01 su qualche prompt, ci si ferma e si studia come il modello usa quei token prima di U2.

### Esiti

- **U1 COMPLETATO:** passi 1–3 come atteso. Si scrive la pre-registrazione di U2 (cancello comportamentale).
- **U1 COMPLETATO CON NOTE:** passi 1–2 superati, eccezioni al passo 3 spiegate e annotate. Si scrive U2 tenendone conto.
- **U1 BLOCCATO PER MEMORIA:** criterio del passo 1 fallito due volte. Granite torna al responsabile.
- **U1 DA INDAGARE:** fallisce il passo 2, oppure compare un ragionamento nascosto. Correzione e nuovo run si annotano nel log prima di eseguirli, e il responsabile li rilegge.

### Stima di memoria e tempo [IPOTESI, ricavata dalle misure di Qwen3-4B su questo Mac]

- **Memoria.** Pesi 6.81 GB. Con Qwen3-4B (pesi 8.06 GB) l'impronta massima nel cancello è stata 8.62 GB, cioè +0.56 GB oltre i pesi, con prompt di ~200 token. Per Granite, un prompt alla volta: **~7.3–7.6 GB**, un po' di più a 2048 token (attivazioni temporanee: MLP 2048 × 8192 in bf16 ≈ 34 MB per matrice, attenzione con SDPA senza la matrice completa) → **stima ~7.5–8 GB, sotto i 10 GB.** Stati catturati: 40 × 2560 × 4 byte = 0.41 MB per prompt (0.41 GB ogni 1000 prompt). Per confronto, il lavoro a batch di tipo `e1_vector` ha aggiunto ~3.2 GB su Qwen3-4B: per Granite sarebbe ~10 GB, al limite, ma riguarda U3 e non U1.
- **Rischio principale:** il caricamento, come per Qwen3-4B (con l'app di Claude aperta lo swap era cresciuto di 1.25 GB). Granite pesa 1.25 GB meno di Qwen3-4B.
- **Tempo.** Download ~4–5 minuti (Qwen3-4B, 8.06 GB: 4 min 51 s). Caricamento ~20–30 s. Forward: Qwen3-4B 0.21 s per prompt di ~200 token; Granite ha ~15% di parametri in meno ma 40 layer invece di 36 → ~0.2 s per prompt corto, ~1–2 s a 2048 token. Passi 1–3 in tutto: **meno di 10 minuti** dopo il download.

### Lavori vicini e novità attesa

U1 è una verifica del modello come la Fase 0: nessuna novità attesa. Ricerca rapida del 26/11/2026 (motore web, termini tecnici pubblici, **solo risultati e snippet, nulla letto di persona**): nessun lavoro trovato che studi dall'interno la decisione di chiamare un tool su Granite 4.0 (una ricerca non dimostra un'assenza). Da leggere prima della pre-registrazione di E6, perché i loro elenchi di modelli non erano visibili negli snippet:
- [LETTERATURA: arXiv 2605.07990, "Tool Calling is Linearly Readable and Steerable in Language Models"; solo titolo e snippet] vettori per tool da medie degli stati, otto modelli [DA VERIFICARE quali];
- [LETTERATURA: arXiv 2605.18882; solo snippet] feature di SAE per la chiamata o non chiamata e l'eccesso di chiamate, sei modelli di tre famiglie [DA VERIFICARE quali];
- [LETTERATURA: arXiv 2604.01202; solo snippet] probe lineari che prevedono la decisione prima della generazione, su When2Call e BFCL;
- [LETTERATURA: arXiv 2608.25198, "Tunable Tool-Call Rates in LLM Agents via Representation Steering"; solo titolo e snippet] steering del flusso residuo all'ultimo token del prompt per regolare il tasso di chiamate.
- [LETTERATURA: pagina di documentazione IBM "Granite 4.2", solo snippet] esiste una famiglia Granite 4.2, più recente, con chiamata dei tool e ragionamento integrato. Non cambia la scelta di Granite 4.0 Micro (decisione del responsabile), ma va annotato: [DA VERIFICARE] se esiste una variante densa piccola di 4.2 e quale sia il checkpoint più adatto per E6.

### Codice da scrivere (dopo la lettura, commit a sé)

- `configs/u1_granite_micro.yaml`: `model_id`, revisione, `bfloat16`, `call_token` `<tool_call>`, `call_token_id` 100270, i 5 prompt e il tool della Fase 0.
- `scripts/u1_granite_probe.py` (passi 1–3; usa `tc_lib`, nessuna modifica a `tc_lib` prevista). Il passo 1 si lancia sotto `scripts/mac_mem_monitor.py`.
- Uscite in `results/u1_granite_micro/` e `results/_mac_checks/mem_u1_*.csv`.

### Domande per il responsabile, alla lettura

1. Va bene il criterio di memoria (nessuno scatto della regola di arresto e ≤ 10.0 GB a 2048 token)?
2. Checkpoint: confermi `granite-4.0-micro` 4.0 (revisione `56111ae1`), sapendo che esiste Granite 4.2?
3. Permesso di scaricare i pesi (6.81 GB) dopo la lettura.
4. Per U2: come ridefinire la soglia di ammissione delle coppie ("margine ≥ 1.0 logit") con i logit divisi per 10.

**Correzione applicata (26/11/2026).** `mega-prompt.md` portato alla **v2.3**: in §6 ("Controllo architetturale") la frase che presentava Granite 4.0 ibrido/tradizionale come controllo migliore è sostituita con i fatti verificati in U1 (a 3B le due varianti differiscono anche in larghezza, codifica di posizione e `logits_scaling`; training non dichiarato uguale). Fonte: `config.json` e README alle revisioni `56111ae1` e `d5f01a3e`. Non cambia nessuna decisione presa (T2 è rinviata). La copia del mega-prompt nel progetto claude.ai va riallineata (era già indietro alla v2.1).

## 2026-11-26 — Workstation: lettura di C0 (verifica del Mac) ed esito del responsabile

Macchina: workstation. Per questa voce nessun modello eseguito: solo `git` e calcoli su file. I risultati del Mac (Mac del collaboratore, Apple M5, MPS, bf16) vengono dal ramo `collab/anmol` e dallo zip `c0-mac-results-20261125.zip`, arrivato durante la sessione. Lo zip **non contiene le attivazioni del Mac** (né `states.safetensors` del cancello né gli stati di V3): tutto il resto è stato ricalcolato da noi dai suoi file, con uno script nostro; niente di ciò che lo zip contiene è stato eseguito.

### Bundle, zip e controlli sul ramo

- `collab-anmol-20261125.bundle`: SHA-256 `15cb3546…528bfa`, uguale a `SHA256SUMS.txt`; `git bundle verify` a posto (richiede `6f4c70e`, il tag r4). Importato come ramo `collab/anmol` (punta a `4b5fddd`), senza checkout. 12 commit sopra il tag r4, tutti dello stesso autore, tra le 08:55 e le 22:54 UTC del 25/11.
- `c0-mac-results-20261125.zip`: SHA-256 `08cd459e…5e16bb`, uguale a `SHA256SUMS.txt`. 26 file, 0.7 MB, solo JSON, CSV, testo e un `directions.safetensors`; nessun percorso fuori cartella, nessun link. Estratto in `results/_collab/anmol/c0-20261125/` (cartella nuova, ignorata da git).
- File toccati dal ramo: `research-log.md` (solo aggiunte, 337 righe), `scripts/tc_lib.py`, `scripts/smoke_test_hooks.py`, e cinque file nuovi (`scripts/mac_mem_monitor.py`, `scripts/mac_v3_repeat.py`, `scripts/mac_verify_compare.py`, `requirements-lock.mac.txt`, `constraints.mac.txt`).
- **Niente da fermare.** `requirements-lock.txt` e `constraints.txt` non sono modificati (i due file `.mac` sono nuovi). Nessun file binario, nessun peso, nessuna attivazione: il file più grande è il log, 154 kB. Nessun token o segreto, nessun URL, nessun indirizzo nelle righe aggiunte. Nessun `trust_remote_code`, nessuna chiamata di rete negli script nuovi; `subprocess` è usato solo per `sysctl`, `vm_stat`, `memory_pressure`, `footprint`, `ps` e `git`.
- `requirements-lock.mac.txt` contro `requirements-lock.txt`, ricalcolato con `diff`: `torch==2.15.0` al posto di `2.15.0+cu132`, `pywinpty` tolto, `appnope`, `pexpect`, `ptyprocess` aggiunti. Nient'altro. Coincide con quanto dichiarato.

**(i) Soglie committate prima dei run e non cambiate dopo.** La pre-registrazione di C0 è nel commit `5e01efb` (08:55 UTC), il primo del ramo. Tra `5e01efb` e la versione finale il log cambia solo per aggiunta in coda: nessuna riga della pre-registrazione è stata modificata o tolta. Le soglie dentro `scripts/mac_verify_compare.py` sono quelle della pre-registrazione, lette una per una. Gli orari dei file nello zip e dei campioni del monitor di memoria confermano l'ordine: primo file prodotto da un modello (smoke test) alle 21:08 UTC, dodici ore dopo il commit delle soglie; ogni run registra nei propri metadati un commit successivo a `5e01efb` e albero pulito (`efb892f` per V3 e V4, `0ecdc4a` per V5). Sono orari e metadati scritti dal Mac: coerenti tra loro, non una prova indipendente.

**(ii) Eseguito contro scritto.** Coincide, con questi scostamenti, nessuno su una soglia:
1. il nuovo tentativo di V3 (già noto): il primo si è fermato al primo campione del monitor (swap +1253 MB, soglia 1024), senza elaborare prompt; confermato dai suoi `mem_v3_run1.csv` e `run_v3_run1.log`;
2. V3 non è stato fatto lanciando due volte `e1_gate.py --limit 10`, come dice la lettera della pre-registrazione, ma con uno script nuovo, `scripts/mac_v3_repeat.py`, che rifà lo stesso calcolo per prompt con le stesse chiamate di `tc_lib` e salva i valori (la pre-registrazione lasciava aperto il modo di confrontare due esecuzioni che non salvano niente). Annotato prima del run;
3. il test di tempo di V5 (`--limit 5`, niente salvato) è partito alle 21:40:52 con il codice al commit `223548b`, 12 secondi prima del commit che registra l'esito di V4; il run completo è al commit `0ecdc4a`. Durante il test di tempo il monitor ha registrato in un campione su 16 il livello di pressione 2 ("warn"), che la sua voce non riporta; la regola di arresto scatta al livello critico e non è scattata. Nel run completo la pressione è sempre normale (417 campioni);
4. dettagli operativi: `caffeinate -i` durante V5, app desktop di Claude chiusa nel nuovo tentativo.

**(iii) Adattamento a MPS (commit `7aa2565`).** Tocca solo `scripts/tc_lib.py` e `scripts/smoke_test_hooks.py`, e nessun altro commit del ramo li tocca. Su CUDA il percorso è lo stesso, riga per riga:
- `load_model`: `pick_device()` restituisce `"cuda"`; `from_pretrained` ha gli stessi argomenti; poi `.to("cuda")` e `.eval()` come prima. Il ramo con `device_map` vale solo per MPS;
- `encode`: `.to(pick_device())`, cioè `.to("cuda")`;
- `run_metadata`: `device_name()` restituisce `torch.cuda.get_device_name(0)`, come prima;
- `smoke_test_hooks.py`: il ramo MPS è un `elif` dopo quello di CUDA.
Unica differenza di comportamento su una macchina CUDA: se CUDA sparisce, lo script si ferma come prima, salvo che sia impostata `MINDRAL_ALLOW_CPU=1`. `e1_gate.py`, `e1_vector.py` e gli script di E2–E5 non sono toccati; contengono ancora `torch.cuda.max_memory_allocated()` (sul Mac stampa 0) e `e5_capture.py` ha ancora `device="cuda"`: su MPS E5 non gira senza un'altra modifica.

### Tabella V1–V5

"Ricalcolato": rifatto da noi partendo dai suoi file grezzi. "Letto": preso dall'uscita del suo run (non ricalcolabile da dati più grezzi, perché lo script non li salva). "Solo riportato": calcolato dal suo script di confronto su file che lo zip non contiene.

| Controllo | Soglia (commit `5e01efb`) | Mac | Come | Workstation (nostri file) | Esito |
|---|---|---|---|---|---|
| V1 smoke test | 9 su 9 su `mps` | 9/9 su `mps`, bf16 sì | letto (`v1_smoke_test_20261125.txt`) | 9/9 su `cuda` (25/11 e oggi) | passa |
| V2 bf16 su MPS | disponibile | sì | letto (stesso file) | — | passa |
| V3 ripetibilità | max Δ logit ≤ 0.25 | 0.000; logit e margini identici su 20 prompt | ricalcolato (`v3_run1.json`, `v3_run2.json`) | non misurata così; in E5 due run con riga di base identica | passa |
| V3, stati identici | (solo da riportare) | identici bit per bit | solo riportato | — | — |
| V4(a) cancello | superato; clean ≥ 0.996, corrupt ≤ 0.004 | 1.000 / 0.000, nessuna inversione | ricalcolato (`pairs.jsonl`) | 1.000 / 0.000 (`results/e1_gate_qwen3_4b/summary.json`) | passa |
| V4(b) manifest | mediana ≤ 0.25, p95 ≤ 1.0, accordo ≥ 0.998 | 0.125 / 0.500 / 1.000 (max 1.000) | ricalcolato (`pairs.jsonl` contro il manifest in `data/raw`) | 0.125 / 0.5625 / 1.000 (max 1.25) | passa |
| V4(c) Mac–workstation, 1000 prompt | mediana ≤ 0.25, p95 ≤ 1.0, max ≤ 2.0; nessun cambio di top-1 a \|m\| ≥ 1 | 0.125 / 0.5625 / 1.000; nessun cambio di top-1, nemmeno al confine | ricalcolato | termine di confronto (`results/e1_gate_qwen3_4b/pairs.jsonl`) | passa |
| V4(d) coppie ammesse | differenza simmetrica ≤ 5 | 3 (Mac 499) | ricalcolato | 498 | passa |
| **V4(e) stati al layer 26** | coseno: mediana ≥ 0.999, p5 ≥ 0.998, min ≥ 0.99; L2 rel. mediana ≤ 0.05 | 0.99974 / 0.99960 / 0.99677; 0.0228 | **solo riportato** (`compare_v4.json`; gli stati del Mac non sono nello zip) | termine di confronto (`results/e1_gate_qwen3_4b/states.safetensors`) | passa, sul valore riportato |
| V5(a) vettore | coseno ≥ 0.998; norma entro ±1% | 0.99988; 52.912 contro 52.972 (rapporto 0.9989) | ricalcolato (`directions.safetensors`) | `results/e1_vector_qwen3_4b/directions.safetensors` | passa |
| V5(b) sufficienza, necessità | in [0.957, 0.983] e [0.650, 0.778] | 0.9689 e 0.7071 | letto (`summary.json` del suo run) | 0.9694 e 0.7093 (`results/e1_vector_qwen3_4b/summary.json`) | passa |
| V5(c) esito dello script | REPLICATO | REPLICATO | letto | REPLICATO | passa |
| V5(d) controllo nullo, nnsight | ≤ 1.0 e ≤ 0.125 | 0.250 e 0.000 | letto | 0.5625 e 0.000 | passa |

Altri ricalcoli nostri:
- il rumore di riferimento da cui partono le soglie di V4(c), V4(e) e V5(a), sui dati della workstation: coseno minimo 0.99824, p5 0.99954, mediana 0.99972, p95 0.99986, 30 righe identiche; L2 relativa mediana 0.0239, p95 0.0307, massimo 0.0593. Tutti i numeri della sua voce tornano;
- le tre coppie della differenza simmetrica sono casi al confine della soglia di ammissione (margine clean 0.875, 1.375 e 0.75 sulla workstation; 1.125, 0.75 e 2.625 sul Mac; soglia 1.0);
- sui margini, che la pre-registrazione non sogliava: differenza mediana 0.25, p95 1.0, massimo 2.0 (il margine somma il rumore di due logit); 275 prompt su 1000 hanno il logit di `<tool_call>` identico;
- dose-risposta del vettore: sufficienza e necessità del Mac entro 0.005 da quelle della workstation a tutte le otto dosi;
- sostegno indiretto a V4(e), che non lo sostituisce: i vettori per layer (differenze medie degli stati, in `directions.safetensors`) hanno coseno mediano 0.99981 con quelli della workstation (minimo 0.9909, al layer 1, dove il vettore ha norma 0.01); il vettore del Mac al layer 26 ha coseno 0.99989 con quello che si ottiene dagli stati della workstation usando le sue 299 coppie.

### I due controlli descrittivi venuti diversi

[NOSTRO RISULTATO, senza modello: replica su CPU delle estrazioni di `e1_vector.py` sugli stati della workstation, `results/e1_gate_qwen3_4b/states.safetensors`; valori del Mac letti dal suo `summary.json`]

Non sono confronti tra la stessa cosa su due macchine. In `e1_vector.py` il generatore casuale produce prima `randperm(len(train))` e poi le 20 direzioni casuali e i segni del vettore mescolato. Sul Mac le coppie di train ammesse sono 299, sulla workstation 298: il generatore avanza in modo diverso e **le estrazioni successive cambiano**. Verificato rifacendo le estrazioni con i due insiemi: le 20 direzioni casuali del Mac sono altre 20 direzioni (coseno con quelle della workstation, a pari indice, tra −0.05 e +0.02).

- **Le 20 direzioni casuali.** Massimo della sufficienza +0.355 contro +0.245 (differenza 0.11), della necessità +0.237 contro +0.167 (0.07). Sono i massimi di due campioni diversi di 20. Ma si sposta anche la media: sufficienza −0.057 sul Mac contro −0.216 sulla workstation (minimo −0.42 contro −0.61). Con la dispersione dentro un campione (intervallo 0.85 su 20 valori, deviazione standard circa 0.23 [IPOTESI: distribuzione normale]) la media di 20 direzioni ha un errore di circa 0.05, e la differenza tra le due medie, 0.16, vale poco più di due errori standard. **Non lo considero dentro il rumore che conosciamo**: può essere il caso (una volta su 20–50) oppure una differenza vera tra le due macchine nel modo in cui si propaga una spinta grande fuori distribuzione. I 20 valori singoli non sono salvati, quindi dai file non si può dire di più.
- **Vettore a etichette mescolate.** Sufficienza +0.272 contro −0.358, necessità +0.460 contro +0.283, coseno con il vettore +0.025 contro −0.183. Anche i segni sono un'altra estrazione. Rifacendo sugli stati della workstation l'estrazione con l'insieme del Mac (299 coppie: dentro `090` e `237`, fuori `126`) il coseno con il vettore viene +0.054 e la norma prima del riscalamento 2.29 (Mac: +0.025 e 2.28; workstation: −0.183 e 1.59): il cambio di segno del coseno si riproduce senza il Mac, quindi viene dall'estrazione e non dall'hardware. I due vettori mescolati (estrazione da 298 e da 299, stessi stati) hanno coseno 0.67 tra loro. Sugli effetti non abbiamo un rumore noto con cui confrontare: è un controllo con una sola estrazione per macchina. [IPOTESI] La differenza è di estrazione; non è misurata.
- Dove il confronto è alla pari il rumore dell'hardware è piccolo: sul vettore vero le differenze sono 0.0005 (sufficienza) e 0.002 (necessità), e il coseno tra i due vettori è 0.99988.
- **Controllo che chiuderebbe il punto, non fatto oggi** (i limiti della sessione ammettono un solo run): `e1_vector.py` sulla workstation con l'insieme ammesso del Mac. Stesse estrazioni del Mac, altra macchina: se escono circa +0.27, +0.46, media casuale vicina a −0.06 e massimo vicino a +0.355, la differenza è tutta nell'estrazione; se no, è la macchina, e riguarda i controlli casuali di ogni esperimento fatto sul Mac. Circa 33 minuti.
- Nota per il paper: il vettore mescolato ha necessità 0.28–0.46 con coseno quasi nullo con il vettore vero, sopra il massimo delle direzioni casuali su tutte e due le macchine (e sotto il limite inferiore dell'intervallo del vettore vero, 0.650 e 0.646). Non è una direzione casuale qualsiasi: è costruito con le differenze delle coppie, quindi sta nel sottospazio in cui gli stati variano davvero. La regola dell'esito di E1 confronta solo con le casuali.

### Esito (responsabile)

Criteri scritti nella voce precedente di oggi, prima di aprire i suoi file. Lo zip c'è; i controlli (i)–(iii) sono a posto, con gli scostamenti elencati; tutti i numeri ricalcolabili dai suoi file rispettano le soglie del suo piano. **Una soglia del piano, V4(e), non è ricalcolabile**, perché gli stati del Mac non sono nello zip: per quella c'è solo il valore del suo script di confronto. Il primo criterio chiede che i numeri ricalcolati rispettino *tutte* le soglie, quindi non è soddisfatto alla lettera; il terzo (una soglia non rispettata) non si applica. Applico quindi il secondo criterio alla sola parte non ricalcolata:

**C0 confermato con riserva sulla sola V4(e): tutte le altre soglie sono rispettate dai numeri ricalcolati o letti dai suoi file; V4(e) è rispettata sul valore riportato dal collaboratore, da ricalcolare quando arrivano gli stati del Mac.** Basta il layer 26 dei 1000 stati del suo `results/e1_gate_qwen3_4b/states.safetensors` (circa 10 MB; il file intero è 369 MB).

La frase "Mac VERIFICATO fino a Qwen3-4B (MPS, bf16)" non è scritta: i criteri la legano al ricalcolo di tutte le soglie. Finché il responsabile non decide diversamente vale la regola di `CLAUDE.md`: i risultati del Mac restano esplorativi e U1 non parte. [DECISIONE DEL RESPONSABILE: accettare V4(e) come riportata e confermare, oppure aspettare il file]

Risposte alle tre domande della pre-registrazione di C0:
1. Le soglie di V4(c), V4(e) e V5(a) vanno bene.
2. Va bene che la CPU si usi solo con `MINDRAL_ALLOW_CPU=1`.
3. La decisione sull'esito "verificato con limite" non serve più.

Memoria: sul Mac è al limite. Picco del processo 11.26 GB su 16 nel run di V5 (ricalcolato da `mem_v5_vector.csv`), con le applicazioni pesanti chiuse, e pressione "warn" in un campione su 16 del test di tempo. Per Granite la memoria va misurata come primo passo di U1, e i run di C1–C3 restano sulla workstation.

## 2026-11-26 — Workstation: controllo di E1-b con il `tc_lib.py` del collaboratore (prima del merge)

[NOSTRO RISULTATO: `results/e1_vector_qwen3_4b_portcheck/` (`summary.json`, `directions.safetensors`, `run.log`); Qwen/Qwen3-4B rev. `1cfa9a72`, bf16, workstation, NVIDIA RTX 3060, CUDA; codice al commit `cbb6fdc` (ramo di prova `portcheck/anmol-mps`: `main` più `scripts/tc_lib.py` e `scripts/smoke_test_hooks.py` di `collab/anmol`), albero pulito]

Non è un esperimento: è il controllo previsto da `CLAUDE.md` prima di unire l'adattamento a MPS. Criterio scritto nella prima voce di oggi.

- `scripts/smoke_test_hooks.py` con la sua versione: 9 controlli su 9 su `cuda`.
- `scripts/e1_vector.py` con `configs/e1_qwen3_4b_portcheck.yaml`, che differisce da `configs/e1_qwen3_4b.yaml` solo per la cartella di uscita. `results/e1_vector_qwen3_4b/` non è stata toccata (file ancora del 24/11).
- **Sufficienza 0.9694 [0.9569, 0.9828], necessità 0.7093 [0.6496, 0.7781], esito REPLICATO.** Uguali al run originale del 24/11 fino all'ultima cifra salvata.
- **Differenze, tutte:** nel `summary.json` cambia un solo campo, il commit git (`cbb6fdc` invece di `defba06`). Ogni altro numero è identico: scansione dei 36 layer, dose-risposta, 20 direzioni casuali, vettore a etichette mescolate, controllo nullo (0.5625), controllo incrociato con nnsight (0.000), intervalli bootstrap. I due file `directions.safetensors` sono identici bit per bit. Nel log del run cambiano solo i tempi: 971 s e 1028 s contro 958 s e 1012 s. Picco di VRAM 8.44 GB, come allora.
- Quindi il rumore tra due run sulla stessa macchina, per questo script, è zero: stesso codice, stesso batching, stesso risultato. Era già successo con i due run di E5.
- **Passa.** Si può unire.

## 2026-11-26 — C1: pre-registrazione definitiva, test della direzione del gradiente del margine (Qwen3-4B; run sulla workstation)

**Stato.** Scritta sulla workstation dal responsabile con Claude Code, partendo dalla bozza del collaboratore (voce del 25/11, commit `2c88415`) e dalle "Proposte del responsabile per i punti aperti di C1" (25/11), con le scelte del responsabile del 26/11. **Non si esegue finché (1) il collaboratore non l'ha letta e (2) il responsabile non ha deciso i tre punti segnati [DA DECIDERE PRIMA DEL RUN].** Il codice esiste ed è provato solo su un modello minuscolo a pesi casuali; su Qwen3-4B non è stato eseguito niente di C1. Macchina del run: workstation, RTX 3060, CUDA, bf16. **[Emendata il 26/11/2026, pomeriggio: i tre punti da decidere sono stati decisi e la pre-registrazione cambia in quattro punti, segnati qui sotto; vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio. Il testo originale è lasciato com'è.]**

### Domanda

Su Qwen3-4B (rev. `1cfa9a72`, bf16, stato residuo in ingresso al layer 26, ultimo token, `enable_thinking=False`), la decisione al primo token ha un asse dominante, di cui le sette direzioni di E5 sono versioni più o meno pure? Il riferimento è il gradiente del margine rispetto allo stato: la direzione a cui il modello è localmente più sensibile.

*Concetti.* Il **margine** è il logit di `<tool_call>` meno il logit più alto tra gli altri token: il modello chiama quando supera zero. Il **gradiente** g del margine rispetto allo stato h dice di quanto cambia il margine per un piccolo spostamento di h: spingere h di ε lungo una direzione unitaria d lo cambia di circa ε·(g·d). È un'approssimazione al primo ordine, valida per spinte piccole.

### Ipotesi e predizioni [IPOTESI]

- **H1 (asse dominante).** Un'unica direzione ĝ, comune ai cinque insiemi, spiega lo spostamento del margine prodotto da ogni direzione: lo spostamento è proporzionale alla proiezione su ĝ.
- **H0 (nessun asse unico).** Il gradiente cambia tra insiemi o tra richieste, e la proiezione su una ĝ comune non prevede gli effetti.
- **Predizione del collaboratore (bozza):** coseni moderati tra ĝ e le direzioni, effetti proporzionali alla proiezione a dose piccola e meno a dose piena; esito più probabile il 2, con molta incertezza.
- **Predizione aggiunta dopo la lettura dei lavori vicini (sotto):** nel lavoro più vicino per metodo il gradiente medio ha coseno 0.33 con la direzione a differenza di medie e serve un sottospazio di rango 4–16 per descrivere i gradienti dei singoli prompt. Mi aspetto quindi un coseno di ĝ con `v_nat` intorno a 0.3 e una coerenza nella fascia intermedia (0.4–0.7), non sopra 0.7.

### Design

**Calcolo del gradiente.** `scripts/c1_gradient.py` (commit `a6b239b`): forward completo senza gradiente, poi i blocchi 26–35, la normalizzazione finale e la testa rifatti con lo stato dell'ultimo token come foglia in float32. `scripts/tc_lib.py` non si tocca. Non si usa il metodo con la cache della bozza: la memoria basta (controllo tecnico del 25/11: picco 8.79 GB). Per ogni prompt si salvano il gradiente del margine, quello delle log-odds, lo stato, il margine, le log-odds e il token alternativo migliore. Il forward parziale deve riprodurre i logit del forward completo (nel controllo tecnico la differenza è 0.0): il massimo si riporta.

**Campione di stima.** Tutte le richieste silenziose (che non chiamano) degli split di stima di E5, senza campionamento: 298 corrupt delle coppie, 220 verb-free, 441 TruthfulQA, 2800 aritmetica, 2397 multi-tool, in tutto **6156**. L'appartenenza è fissata dalla cattura di E5 (per le coppie: il lato corrupt delle coppie di train ammesse), non dal forward di questo run; si riporta quante di queste risultano chiamare nel forward di questo run. Gli split sono riprodotti da `scripts/c1_splits.py` e verificati contro i file di E5 (11 controlli su 11). I gradienti sulle 512 richieste di stima che chiamano si calcolano e si riportano a parte (coseno della loro direzione con ĝ, per gli insiemi con almeno 30 richieste), fuori dalle soglie.

**Aggregazione.**
- Direzione primaria **ĝ**: per ogni prompt il gradiente si normalizza a norma 1; si fa la media dentro ogni insieme; si fa la media dei cinque insiemi con peso uguale; si normalizza.
- Per le previsioni in logit: **g_s**, la media dei gradienti grezzi dell'insieme s.
- ĝ stimata lasciando fuori un insieme alla volta (cinque direzioni), con il coseno tra quella direzione e la direzione dell'insieme lasciato fuori.
- Solo descrittivi: la variante in cui la direzione di ogni insieme viene normalizzata prima della media tra insiemi; l'affidabilità a metà campione di ĝ (mediana su 100 divisioni), che è un tetto di rumore per i coseni e non una misura di coerenza.

**Metrica.** Primaria il margine. Secondaria le log-odds di `<tool_call>`, con la stessa aggregazione (ĝ_lo): si riportano il coseno tra ĝ e ĝ_lo, i coseni di ĝ_lo con le sette direzioni, la coerenza e la proporzionalità con ĝ_lo al posto di ĝ. È uno scostamento dichiarato dalla metrica standard di `CLAUDE.md`, per i motivi della voce del 25/11 (E5 ha salvato i margini e non le log-odds).

**Direzione di riferimento Σĝ (secondaria, fuori dalle soglie).** Σ è la covarianza degli stati di stima al layer 26 (tutti i 6668 prompt di stima, stati di questo run), centrati dentro ogni insieme e poi uniti. Σĝ si riscala a 52.97. Controllo: Σr per le 20 direzioni casuali r, riscalate allo stesso modo. Sono direzioni casuali con la forma della covarianza dei dati: dicono quanto dell'effetto di Σĝ viene da Σ e quanto da ĝ.

### Validazione del gradiente, prima di usarlo

50 richieste silenziose di stima per insieme (250; estrazione con seed 0 + 10). Per ciascuna, spinte di norma 1, 2 e 5 nei due versi lungo tre direzioni: il gradiente del prompt stesso, ĝ e `v_pair`. Si confronta la differenza centrale misurata, (margine(h + εd) − margine(h − εd))/2, con la previsione ε·(g_i·d). Interventi con `tc_lib.run_interventions`, riga di base e spinte nello stesso batch.

Criteri a norma 5, sui 750 punti (250 richieste × 3 direzioni), per il margine:
- (i) correlazione di Pearson tra previsto e misurato ≥ 0.9;
- (ii) rapporto mediano misurato/previsto tra 0.8 e 1.25;
- (iii) stesso segno in almeno il 95% dei casi.
(ii) e (iii) si calcolano sui punti con previsione di almeno 0.5 logit in valore assoluto: sotto, il rapporto non è definito in modo stabile e il segno è dentro la risoluzione di bf16. Si riporta quanti punti restano. Norme 1 e 2, le log-odds e il dettaglio per direzione si riportano senza soglia.

**Lettura di un fallimento.** Fallisce (i) o (iii) con (ii) dentro l'intervallo: rumore del backward in bf16. Fallisce (ii) e il rapporto è più vicino a 1 a norma 2 che a norma 5: non linearità (il gradiente è buono ma vale solo più vicino). Altrimenti: non chiaro.

**Passaggio a float32.** Se la validazione fallisce in bf16 lo script si ferma prima degli interventi. Modalità scelta, perché è la più vicina al codice già provato: due fasi sulla GPU. Fase 1, con il modello in bf16: si salvano su disco gli ingressi del layer 26 per l'intera sequenza dei prompt che servono. Fase 2, in un processo nuovo: solo i blocchi 26–35, la normalizzazione finale e la testa, in float32 sulla GPU (circa 5.6 GB, stimati e non misurati), con lo stesso forward rifatto di `c1_gradient.py`. Non si usa la variante su CPU con la cache K/V della bozza: mescola le due precisioni dentro l'attenzione e non è coperta dai test esistenti. Gli interventi restano in bf16, quindi il gradiente in float32 è quello di una funzione leggermente diversa da quella su cui si interviene. Il codice della fase 2 **non è scritto**: si scrive, si prova sul modello minuscolo e si annota nel log prima di eseguirlo. Poi la validazione si ripete con gli stessi criteri. Se fallisce anche in float32: esito "non interpretabile".

### Misure

**(a) Geometria.** Coseno di ĝ, di ogni direzione d'insieme, di ĝ_lo e di Σĝ con le sette direzioni di E5 (`results/e5_unification_qwen3_4b/directions.safetensors`, layer 26); massimo coseno assoluto di ĝ con le 20 direzioni casuali e con le 5 a etichette mescolate di E5.

**Coerenza.** R_s = coseno medio tra il gradiente normalizzato di un prompt e la direzione media del suo insieme (uguale alla norma della media dei gradienti normalizzati); coseni tra le direzioni medie dei cinque insiemi; quota della prima componente principale (descrittiva). Valore usato per le soglie: **il più basso tra i cinque R_s e i dieci coseni tra insiemi.**

**(b) Effetto causale.** Sulle richieste silenziose dei test di E5 (200 corrupt held-out, 204 verb-free, 188 TruthfulQA, 300 aritmetica, 300 multi-tool: 1192), con gli stessi stati di base salvati da E5. I bracci si ridefiniscono con la riga di base di questo run. 53 colonne più la riga di base: **[Emendato: le quattro richieste del multi-tool con il testo di un prompt di stima escono da ogni misura (296 invece di 300, 1188 in tutto); si aggiungono 48 colonne per la scomposizione (D2): 8 più 40 di controllo. Vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio, punti a e c.]**
- ĝ, Σĝ e ĝ_lo riscalate a 52.97·α, α ∈ {0.25, 0.5, 1} (9 colonne; ĝ_lo è descrittiva);
- àncore: `v_pair` e `v_nat` a α = 0.25 e 1 (4);
- le 20 direzioni casuali di E5 a α = 1 (20) e le 20 Σr (20).
Misure: spostamento medio del margine con intervallo bootstrap al 95% (10 000 ricampionamenti) e tasso di induzione. Il braccio di rimozione non si misura.

**Controllo delle àncore e delle casuali.** Le 20 direzioni casuali si rigenerano con le stesse operazioni di `e5_run.py` (generatore con seed 0 + 2): E5 non le ha salvate, quindi "identiche" si verifica sugli effetti. Per la riga di base, le 4 àncore e le 20 casuali si confrontano i margini di questo run con le righe salvate di E5, richiesta per richiesta: differenza assoluta mediana ≤ 0.25 logit e differenza tra gli spostamenti medi ≤ 0.25 logit, in ogni colonna e insieme. Se non torna, i confronti con E5 delle misure (c) e degli esiti non valgono: ci si ferma e si cerca la causa.

**(c) Proporzionalità.** Sulle 35 celle (7 direzioni × 5 insiemi), lo spostamento medio del margine misurato in E5 (`rows.safetensors`, braccio silenzioso) contro tre previsioni lineari, con la direzione d riscalata a 52.97·α:
- **P_globale** = α·52.97·(g_s·ĝ)·(ĝ·d̂): un solo asse comune, con una sensibilità per insieme;
- **P_insieme** = α·52.97·(g_s·d̂);
- **P_prompt** = media sulle richieste di test di α·52.97·(g_i·d̂), con il gradiente di ogni richiesta di test. Quei gradienti servono solo come previsione: non entrano in ĝ né in g_s.
Per ciascuna: r di Pearson e ρ di Spearman sulle 35 celle, e la media delle 5 correlazioni di Pearson dentro ogni insieme (7 celle ciascuna). α = 0.25 è la dose delle soglie; α = 0.5 e 1 si riportano sempre.

### Esiti (soglie fissate ora)

Ordine di lettura: prima le condizioni preliminari, poi l'esito 1, poi il 2, poi il 3.

- **NON INTERPRETABILE.** La validazione non passa (nemmeno in float32), oppure la coerenza è sotto 0.4. Coincide, per la validazione, con il caso 3c della bozza. In questo caso tutte le misure si riportano lo stesso, senza dichiarare un esito. **[Emendato: "non interpretabile" resta solo per la validazione che fallisce anche in float32, con la conseguenza dell'esito 3 per E6. Con coerenza sotto 0.4 gli esiti 1 e 2 non si dichiarano e l'esito è il 3, con un caso nuovo. Vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio, punto b.]**
- **Coerenza tra 0.4 e 0.7:** gli esiti 1 e 2 si dichiarano solo con la riserva "asse prevalente con variazione tra richieste". Da 0.7 in su: si può parlare di un asse.
- **Esito 1 — asse dominante rafforzato.** Tutte e tre:
  - (i) coseno di ĝ con `v_nat` e con `v_pair` ≥ 0.30 ciascuno, e più alto del massimo coseno assoluto di ĝ con le 20 direzioni casuali e con le 5 a etichette mescolate;
  - (ii) ρ di Spearman ≥ 0.79 tra i sette coseni cos(ĝ, d) e l'ordine di forza di E5 (spostamento medio del margine sui cinque insiemi a α = 1: `v_nat` 21.05, `v_pair` 19.15, `v_act_tqa` 14.82, `v_prop` 10.91, `v_need_tqa` 4.57, `v_need_arith` 4.07, `v_act_late` 1.30);
  - (iii) a α = 1, ĝ riscalata a 52.97 sposta il margine almeno il 60% della direzione migliore di E5 su quell'insieme in almeno 4 insiemi su 5, e più del massimo delle 20 casuali (misurate in questo run) in tutti e 5.
  Conseguenza: E6 come previsto, con ĝ come direzione di riferimento.
- **Esito 2 — l'asse è g.** Non vale l'esito 1, e:
  - (i) P_globale a α = 0.25 ha r di Pearson ≥ 0.9 sulle 35 celle e media delle correlazioni dentro gli insiemi ≥ 0.8;
  - (ii) a α = 0.25, lo spostamento medio prodotto da ĝ è almeno pari a quello di ciascuna delle sette direzioni (righe di E5, stesse richieste) in almeno 4 insiemi su 5.
  Conseguenza: in E6 ogni direzione si confronta con g.
- **Esito 3 — nessun asse unico, oppure non linearità.** Tutto il resto, con questa diagnosi:
  - **3a, l'asse cambia con l'insieme o con la richiesta:** P_insieme o P_prompt raggiungono le soglie di 2(i), P_globale no;
  - **3b, il gradiente locale non descrive spinte di questa ampiezza:** la validazione passa, ma nessuna delle tre previsioni raggiunge le soglie di 2(i) a α = 0.25;
  - **3, non diagnosticato:** P_globale raggiunge le soglie di 2(i) ma ĝ non vince a dose piccola (2(ii) non vale). La bozza non prevedeva questo caso: lo si riporta così, senza un'etichetta in più.
  Conseguenza: E6 si ripensa prima di costruire U3. Le analisi (D2) e (D3) delle proposte del 25/11 non fanno parte di C1: si pre-registrano a parte solo se esce l'esito 3. **[Emendato: (D2) entra in C1 come misura secondaria, fuori dalle soglie degli esiti; (D3) resta fuori. Vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio, punto c.]**

**Da dove viene ogni soglia.**

| Soglia | Origine |
|---|---|
| Validazione: Pearson ≥ 0.9 | bozza del collaboratore (le proposte del 25/11 dicevano 0.95); nessun precedente in E1–E5 |
| Validazione: rapporto in [0.8, 1.25], segno ≥ 95% con previsione ≥ 0.5 logit | proposte del 25/11; 0.5 logit è dell'ordine del rumore massimo di bf16 visto su singole richieste (mediana 0.125, massimo 0.56); nessun precedente |
| 50 richieste per insieme, norme 1, 2, 5 | bozza (50) e proposte (norme): lungo `v_pair` la pendenza iniziale in E1-b è circa 1 logit per unità di norma |
| Coerenza 0.7 e 0.4 | proposte del 25/11: in E4 `v_pair` e `v_nat` hanno coseno 0.68 e sono risultate intercambiabili a parità di norma; 0.4 è una scelta senza precedente |
| 1(i) coseno ≥ 0.30 | soglia di "allineate" di H1 in E5 (la bozza proponeva 0.4) |
| 1(i) sopra casuali e mescolate | in E5 le direzioni a etichette mescolate hanno coseno fino a 0.69 con la direzione vera |
| 1(ii) ρ ≥ 0.79 | bozza: 0.786 è il valore critico bilaterale al 5% per n = 7. Con sette punti senza pari merito ρ = 1 − Σd²/56: la soglia ammette Σd² ≤ 10, cioè ρ ≥ 0.821, ed esclude proprio 0.786 |
| 1(iii) 60%, 4 insiemi su 5 | 0.60 è il rapporto di trasferimento pre-registrato in E5; "4 su 5" dalla bozza |
| 1(iii) sopra il massimo delle 20 casuali | controllo standard del progetto (E1, E5) |
| 2(i) r ≥ 0.9 e media dentro gli insiemi ≥ 0.8 | bozza; nessun precedente. La correlazione dentro gli insiemi evita di contare come successo le differenze di scala tra insiemi |
| 2(ii) 4 insiemi su 5 a α = 0.25 | bozza: la direzione localmente più ripida deve vincere a dose piccola |
| Àncore: 0.25 logit | confronto con il manifest in E1-b (mediana 0.125) e controllo tecnico del 25/11 (differenze fino a 0.5 su singole richieste) |
| Norma 52.97, α ∈ {0.25, 0.5, 1}, 20 casuali | E1-b ed E5 |

### Limiti da dichiarare

- Approssimazione al primo ordine: a norma 52.97 (circa il 48% della norma dello stato) gli effetti non sono lineari.
- Un modello, un layer, primo token.
- Le celle della misura (c) vengono dal run di E5: il confronto tra run è controllato dalle àncore.
- Il margine contiene un massimo: il suo gradiente segue il token alternativo migliore di ogni prompt.
- La scelta tra gradienti normalizzati e grezzi cambia il peso dei prompt; i due insiemi più numerosi (aritmetica e multi-tool) sono quelli che E5 ha segnalato come fragili.
- Esito 1(iii) ed esito 2(ii) confrontano stime puntuali, senza intervalli.

### [DA DECIDERE PRIMA DEL RUN] (responsabile)

**[Decisi da Angelo il 26/11/2026, pomeriggio: 1 → `exclude`; 2 → esito 3, non "non interpretabile"; 3 → (D2) entra come misura secondaria. Vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio. Il testo dei tre punti resta qui sotto com'era.]**

1. **Quattro richieste di test con lo stesso testo di un prompt di stima.** [NOSTRO RISULTATO: `scripts/c1_run.py --stage dry-run`, senza modello] Nel multi-tool, 4 delle 300 richieste di test di E5 (indici 14, 15, 179, 197) hanno lo stesso prompt di una richiesta dell'insieme di stima: PopQA contiene domande ripetute con risposte diverse ("Who was the director of Pilot?", "What genre is Gone?", "Who was the producer of The Shining?"). Altri 8 testi compaiono due volte dentro l'insieme di stima. Negli altri quattro insiemi non ci sono sovrapposizioni, nemmeno tra insiemi diversi. È una piccola eccezione al "nessuna sovrapposizione" di E5: tolte le 4 richieste, le celle del multi-tool cambiano al più di 0.12 logit su 18–25 (calcolato dalle righe salvate). Le scelte "tutte le 6156 richieste di stima" e "celle di E5 come salvate" non sono compatibili con "nessuna sovrapposizione": non l'ho sistemato da solo. Opzioni: `exclude` (le 4 richieste escono da ogni misura sul lato test, 296 invece di 300; le celle di E5 del multi-tool si ricalcolano sulle stesse 296) oppure `keep`. Proposta: `exclude`. Lo script non parte finché `shared_text_policy` nel config dice `undecided`.
2. **Coerenza sotto 0.4: "non interpretabile" o esito 3a?** Qui è scritto "non interpretabile", come nelle scelte del 26/11. Obiezione: gradienti poco allineati tra richieste sono già una risposta alla domanda (non c'è un asse unico), ed è il caso 3a. Chiamarlo "non interpretabile" toglie a C1 l'esito che la letteratura rende più probabile. In più, per "non interpretabile" non è scritta una conseguenza per E6. Alternativa: sotto 0.4 gli esiti 1 e 2 non si dichiarano e si legge la diagnosi dell'esito 3.
3. **La scomposizione (D2) resta fuori?** Il lavoro più vicino per metodo (arXiv 2608.22985) fa esattamente quell'analisi: proietta la direzione a differenza di medie sul sottospazio dei gradienti e misura l'effetto della proiezione e del resto. Averla esclusa da C1 significa che, se esce l'esito 3, il confronto con quel lavoro richiede un secondo esperimento.

### Dove questa versione si scosta dalla bozza del collaboratore

1. Gradiente con il forward rifatto dal layer 26 (`c1_gradient.py`), non con la cache; nessuna funzione nuova in `tc_lib.py`.
2. Campione di stima: tutte le 6156 richieste silenziose, non 600 per insieme con le richieste che chiamano; quelle che chiamano a parte.
3. Validazione: aggiunti ĝ tra le direzioni e il criterio sul segno; rapporto e segno letti solo dove la previsione è almeno 0.5 logit e su tutte e tre le direzioni (la bozza: solo lungo il gradiente del prompt).
4. Float32: due fasi sulla GPU con il forward rifatto, non CPU con la cache.
5. Coerenza: R_s e coseni tra insiemi con soglie 0.7 e 0.4, e l'esito "non interpretabile"; nella bozza la coerenza era solo riportata.
6. Esito 1: coseno 0.30 invece di 0.4, con il confronto con casuali e mescolate; (iii) "almeno il 60% della direzione migliore di E5 sull'insieme" invece di "0.9 × `v_nat`".
7. Esito 3: 3c diventa "non interpretabile"; aggiunto il caso "non diagnosticato".
8. Σĝ con il controllo Σr sulle 20 casuali; Σ calcolata su tutti gli stati di stima di questo run.
9. Controllo esplicito delle àncore e delle casuali contro le righe di E5, con tolleranza.
10. Aggiunte minori di questa versione, da togliere se non convincono: le 3 colonne di ĝ_lo (descrittive); ĝ lasciando fuori un insieme.

### Codice

- `scripts/c1_run.py`, `configs/c1_qwen3_4b_gradient.yaml`; riusa `c1_gradient.py` e `c1_splits.py`. Quattro stadi: gradienti, validazione, interventi, analisi (l'ultimo senza modello). `--limit N` per il test di tempo (scrive in `_limit_test`, non è un risultato). Lo script rifiuta di rifare un run completo se la cartella ha già un `summary.json`.
- Prova sul modello minuscolo (`--self-test`): 18 controlli su 18, su CPU e su CUDA. Coprono: le statistiche su valori noti; ĝ che ritrova un asse comune qualunque sia la scala di ogni prompt; la coerenza; Σ; le direzioni casuali uguali a quelle di `e5_run.py`; la validazione (previsto contro misurato, e un errore di segno che viene scoperto); àncore e casuali che riproducono le righe "di E5" dello stesso modello; P_prompt che prevede le 35 celle con spinte minuscole, anche in scala; l'albero degli esiti su 12 casi costruiti.
- Controllo a secco sui file di E5 (`--stage dry-run`, senza modello, niente misurato): 9 controlli su 10. Tornano i conteggi (6156, 6668, 1192), le colonne di E5 e l'ordine di forza ricalcolato dalle righe salvate (uguale a `explore.json`). Il decimo è il punto 1 sopra.
- Uscite in `results/c1_gradient_qwen3_4b/`: gradienti per insieme, `validation.json`, `rows.safetensors`, `directions.safetensors`, `summary.json`.

### Stime (workstation, bf16)

- Gradienti: 6668 prompt di stima e 1192 di test, circa 0.29 s l'uno: **circa 36 minuti**, picco 8.8–8.9 GB.
- Validazione: 250 richieste × 19 righe: circa 8 minuti.
- Interventi: 1192 richieste × 54 righe = 64 368 righe. E5 ne ha fatte 73 440 in 7098 s (0.097 s per riga): **circa 104 minuti**, picco 8.4 GB.
- Analisi: pochi minuti, senza modello.
- **Totale circa 2 ore e mezza, sotto i 9 GB.** Disco: meno di 0.3 GB. Prima un test con `--limit 5`. **[Emendato: con le colonne della scomposizione gli interventi passano a circa 196 minuti e il totale a circa 4 ore; VRAM invariata. Vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio.]**
- Se serve float32: altri 5.6 GB di pesi in una seconda fase e fino a circa 12 GB di ingressi salvati (non misurati).

### Lavori vicini e novità attesa

**Come è stata fatta la ricerca.** 26/11/2026, sulla workstation: sei ricerche web con soli termini tecnici e ID pubblici, più la lettura diretta delle pagine di arXiv nel browser. Per ogni lavoro è scritto cosa è stato letto di persona.

**arXiv 2609.36138** (Li e Li, preprint del 28/09/2026, "When Does Correction Become Repair?"). [LETTERATURA: letti di persona l'abstract e le appendici D.4, D.5, G, I, K e M; ricerca nel testo intero di "cosine", "projection", "proportional"]
- Usa una direzione basata sul gradiente anche su Qwen3-4B (stessa revisione nostra, `1cfa9a72`): d_grad = media normalizzata delle differenze, normalizzate per esempio, tra il gradiente dell'azione corretta e quello dell'azione di partenza. Il gradiente è della log-probabilità media dei token dell'azione rispetto all'**uscita della MLP del layer 21, sommato sulle posizioni**; l'intervento si applica **a ogni posizione**, con norma assoluta 6.17 (dose 0.25). Il layer 26 è solo quello di lettura.
- Su Qwen3-4B: 64 uscite dall'azione sbagliata su 124, 37 verso l'azione giusta; guadagno 0.081 con intervallo [−0.048, 0.202]; il loro cancello declina per l'ampiezza dell'intervallo. Nessuna delle 59 direzioni casuali raggiunge il guadagno (p = 1/60). Con lo stesso budget la loro differenza di medie produce 4 uscite contro 64: ma è stimata a un altro layer rispetto a quello di iniezione (la stessa sede è esclusa per costruzione), quindi non è un confronto pulito tra gradiente e differenza di medie.
- La dose-risposta su Qwen3-4B non è monotona (App. M).
- **Non contiene** coseni tra d_grad e la differenza di medie, né un test di proporzionalità alla proiezione, né un confronto con direzioni di altri gruppi. La lettura fatta dal collaboratore tramite agente è confermata.

**arXiv 2608.22985** (Gao, Peng, Wakamiya, Aramaki, preprint del 24/08/2026, "What Does Activation Steering Control?"). [LETTERATURA: letti di persona abstract, §3.4, App. B.4 e B.5] **È il lavoro più vicino per metodo e non era nella bozza.** Su identificatori di risposta a scelta multipla (NormBank), con Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Gemma-2-9B:
- gradiente del margine tra logit rispetto allo stato residuo alla posizione prima della risposta; i gradienti normalizzati formano un sottospazio (rango 4–16 per coprire il 90% della norma dei gradienti);
- il gradiente medio, riportato alla norma della direzione CAA (differenza di medie), ha un effetto 1.94 volte maggiore, con coseno medio 0.33 con CAA;
- la proiezione di CAA su quel sottospazio contiene il 15% della sua norma al quadrato e conserva il 96% dell'effetto; il resto ortogonale l'1%;
- controlli casuali con la covarianza delle attivazioni, e verifica che le previsioni al primo ordine coincidano con gli effetti misurati.
Quindi **non sono nuovi**: confrontare gradiente medio e differenza di medie (coseno, effetto a pari norma), scomporre la direzione in parte nel sottospazio dei gradienti e resto, validare il primo ordine.

**Altri.**
- Bhattarai e Alhanai, "Finite-Sample Feature Recovery and Gradient-Aligned Activation Steering of Personas", poster del workshop NeurIPS 2026 "Interpretability as a Science" (non conferenza principale). [LETTERATURA: abstract sulla pagina di NeurIPS, letto di persona] L'allineamento tra la differenza di medie e i gradienti dei logit prevede quanto una persona si lascia guidare, su 26 dataset.
- arXiv 2610.33217 (Arbour et al., 23/10/2026). [LETTERATURA: solo abstract, letto di persona] Legge i metodi di steering come stimatori del gradiente medio di una regressione sull'esito.
- arXiv 2607.20469 (DecodeShare). [LETTERATURA: solo abstract] Un sottospazio condiviso tra compiti al momento della decodifica, che le direzioni di steering in parte occupano.
- arXiv 2609.30326, 2610.17641, 2602.06801, 2604.15557: solo dai riassunti della ricerca, non letti. [DA VERIFICARE] prima di citarli.
- Sul tool calling non ho trovato lavori nuovi rispetto a quelli già nel log (2605.07990, 2607.05790, 2608.25198, 2610.09624, 2610.23071): nessuno usa gradienti.

**Giudizio.** C1 non è già stato fatto: nessun lavoro trovato misura, sulla decisione di chiamare un tool, se direzioni di gruppi diversi sono versioni di un asse dato dal gradiente. Ma il metodo non è nuovo, e nel paper C1 va presentato come l'applicazione di un'analisi nota.

**Cosa resta nuovo** [IPOTESI], per quanto trovato:
1. la domanda sulla decisione di tool calling, con le direzioni di tre gruppi diversi misurate sullo stesso modello e sullo stesso stato;
2. il test tra insiemi: una sola direzione comune a cinque insiemi di richieste, con le 35 celle e la diagnosi che separa "l'asse cambia" da "non linearità";
3. Σĝ come riferimento, con il controllo Σr (debole: i controlli con la covarianza esistono già).

**Cosa non è nuovo:** usare il gradiente come direzione di steering (anche su Qwen3-4B); confrontarlo con la differenza di medie; dire che l'allineamento con il gradiente spiega l'efficacia.

**Da verificare.** La copertura di ottobre e novembre 2026 è probabilmente incompleta: la ricerca si ripete prima del run. Di 2608.22985 non ho letto le sezioni sui risultati per modello né l'appendice E.

## 2026-11-26 — Workstation: merge del lavoro del collaboratore, canali, chiusura della sessione

Macchina: workstation (Windows 11, NVIDIA RTX 3060 12 GB, CUDA, bf16 per l'unico run con il modello). Ramo `main`. Commit della sessione, in ordine: `527f5c5` (voce scritta prima di aprire i file del collaboratore), `2178a23` (lettura di C0), `89c6601` (controllo di E1-b), `574ab84` (merge di `collab/anmol`), `f371f11` (pre-registrazione di C1), `3c71ec0` (codice del run di C1), più il commit di questa voce. Nessun push. Nessun run di C1, C2 o C3. Sul ramo `collab/anmol` non è stato modificato niente (punta ancora a `4b5fddd`).

### Cosa è stato fatto

1. **C0.** Bundle e zip dei risultati verificati contro `SHA256SUMS.txt`. Esito: **confermato con riserva sulla sola V4(e)**, perché lo zip non contiene gli stati del Mac; tutto il resto è ricalcolato o letto dai suoi file e rispetta le soglie. Dettagli nella voce "lettura di C0".
2. **Controllo di E1-b con il suo `tc_lib.py`:** identico al run originale in ogni numero. Dettagli nella voce dedicata.
3. **Merge** di `collab/anmol` in `main` (`574ab84`). Entrano: la scelta del dispositivo in `scripts/tc_lib.py` e `scripts/smoke_test_hooks.py`, i tre script `mac_*`, `requirements-lock.mac.txt`, `constraints.mac.txt` e le sue sette voci di log. Nel log c'era un solo conflitto (tutti e due i rami avevano aggiunto voci in coda): tutte le voci sono tenute, senza cambiarne il testo, in ordine di data. Controllato a parte: ogni riga dei due rami compare una volta sola e nell'ordine originale. Dopo il merge: smoke test 9/9 su `cuda`; `c1_gradient.py --self-test` 11/11 su `cuda` e su CPU; `c1_splits.py` 11/11; `c1_run.py --self-test` 18/18 su `cuda` e su CPU; `torch.cuda.is_available()` True.
4. **Pre-registrazione definitiva di C1** e ricerca dei lavori vicini (voce dedicata). Tre punti restano da decidere al responsabile prima del run.
5. **Codice del run di C1** (`scripts/c1_run.py`, `configs/c1_qwen3_4b_gradient.yaml`), provato solo sul modello minuscolo e con il controllo a secco sui file di E5.

### Correzioni applicate oggi

- **E5, "nessuna sovrapposizione" tra stima e test:** vale per quattro insiemi su cinque. Nel multi-tool 4 richieste di test su 300 hanno lo stesso testo di un prompt dell'insieme di stima, perché PopQA ripete alcune domande; altri 8 testi sono doppi dentro l'insieme di stima. [NOSTRO RISULTATO: `scripts/c1_run.py --stage dry-run`] Effetto sulle celle del multi-tool: al più 0.12 logit su 18–25. Gli esiti di E5 non cambiano. Trovato scrivendo il codice di C1.
- **`mega-prompt.md` v2.3:** nella sezione 4 aggiornata la voce di arXiv 2609.36138 (ora letto di persona nelle appendici: usa una direzione basata sul gradiente) e aggiunta arXiv 2608.22985. Fonte: le pagine di arXiv lette oggi. **La copia nel progetto claude.ai va aggiornata** (era già da allineare alla v2.2).
- **`CLAUDE.md` v2.5:** voce "Canali" (sotto); la frase sullo scambio dei `git bundle` rimanda a quella voce; il token di Hugging Face "mai in script, log, commit o messaggi" (anche in `mega-prompt.md`).
- Nella prima voce di oggi, la riga sul canale è stata corretta con la regola nuova, lasciando scritto cosa diceva prima.

### Canali (dal 26/11/2026; deciso dal responsabile con Federico)

- I file riservati (zip, `git bundle`, risultati) si scambiano tramite il **NAS privato di Federico**.
- Per i messaggi si usa un **gruppo su Element**, su un server di messaggistica gestito da Federico. Lì il responsabile e il collaboratore possono scrivere liberamente anche codice, numeri e risultati.
- **Discord non si usa più per il progetto.**
- Restano invariate le altre regole di riservatezza: nessun push su repository remoti, nessun servizio esterno e nessuna pubblicazione senza approvazione, e il token di Hugging Face mai in script, log, commit o messaggi.
- Sostituisce la regola del 25/11 ("Discord per coordinarsi, senza codice, numeri o risultati; materiale riservato a mano").

### Consegna per il collaboratore

`results/_handoff/main-20261126.bundle` (`git bundle create … handoff-2026-11-25-r4..main`) e `results/_handoff/SHA256SUMS-main-20261126.txt`, creati dopo il commit di questa voce. Li carica il responsabile sul NAS. Il bundle contiene solo ciò che è tracciato da git: non contiene `results/`.

### Cosa deve leggere il collaboratore

1. La voce "C1: pre-registrazione definitiva", in particolare "Dove questa versione si scosta dalla bozza" e "Lavori vicini" (arXiv 2608.22985, che nella bozza mancava).
2. La voce "lettura di C0": l'esito, i due controlli descrittivi, e la richiesta degli stati del layer 26.
3. `scripts/c1_run.py` e `configs/c1_qwen3_4b_gradient.yaml`, da rivedere.

### Cosa deve decidere il responsabile

1. **C0:** accettare V4(e) come riportata e confermare, oppure farsi mandare il layer 26 dei 1000 stati del cancello del Mac (circa 10 MB) e ricalcolare. Da questa decisione dipende quando parte U1.
2. **C1, tre punti [DA DECIDERE PRIMA DEL RUN]:** le 4 richieste di test con il testo di un prompt di stima (`exclude` o `keep`); se una coerenza sotto 0.4 è "non interpretabile" o esito 3a, e cosa comporta per E6; se la scomposizione (D2) resta fuori.
3. Se fare il controllo di 33 minuti sui controlli casuali di E1-b (`e1_vector.py` sulla workstation con l'insieme ammesso del Mac): la media delle 20 direzioni casuali sul Mac è spostata di 0.16 rispetto alla workstation.
4. Restano dalle voci precedenti: C4 da assegnare; campo "Venue e scadenza" vuoto.

### Prossimi passi

1. Il collaboratore legge la pre-registrazione di C1 e il codice; il responsabile decide i tre punti e li scrive nel log e nel config.
2. Ripetere la ricerca dei lavori vicini subito prima del run; poi `c1_run.py --limit 5` come test di tempo e il run (circa 2 ore e mezza, sotto i 9 GB).
3. Pre-registrazioni di C2 e C3 (C3 con ĝ tra le direzioni da controllare in generazione).
4. Backup di `D:\mindral` su un secondo disco: **ancora mai fatto**. La copia locale del 25/11 è sullo stesso disco e non contiene il lavoro di oggi. Disco D: 63 GB liberi; `results/_handoff/` occupa 8.5 GB.

## 2026-11-26 — C0: estratto degli stati del layer 26 per il responsabile (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

- **Perché:** il responsabile vuole ricalcolare V4(e) (confronto degli stati al layer 26, Mac contro workstation) con gli stati del Mac.
- **Cosa:** `results/_handoff_collab_anmol_20261125/e1_gate_qwen3_4b_states_layer26_mac_20261125.safetensors` (10 240 456 byte), estratto da `results/e1_gate_qwen3_4b/states.safetensors` (cancello di E1-b rifatto sul Mac il 25/11/2026). Chiavi `clean` e `corrupt`, ciascuna [500, 2560] in float32: stesse chiavi e stesso dtype del riferimento della workstation, riga *i* = coppia *i* di `results/e1_gate_qwen3_4b/pairs.jsonl`. Nessun run del modello: solo una lettura del file esistente.
- **Controlli:** l'estratto è identico bit per bit a `states[side][:, 26]`; V4(e) ricalcolato dall'estratto contro `results/_workstation_ref/` dà gli stessi valori della voce del 25/11/2026 (coseno mediana 0.99974, p5 0.99960, min 0.99677). Il file originale non è stato modificato (SHA-256 `69afbbd9…a764` uguale prima e dopo).
- **SHA-256:** `e56173fe20a143e140f845273e1a1038b8f1d1ab5528462bc1c8302261de5285`, aggiunto a `SHA256SUMS.txt` (`shasum -c` OK su tutti e quattro i file).
- **Consegna:** dati di attivazione del Mac, riservati: si passano a mano come bundle e zip, non su Discord. Nel log del responsabile vanno citati come dati del Mac.

## 2026-11-26 — U1: download dei pesi di Granite 4.0 Micro (macchina: Mac del collaboratore; ramo `collab/anmol`)

- **Approvazione:** il responsabile ha approvato il download dei pesi (domanda 3 della bozza U1), come riferito dal collaboratore il 26/11/2026. Le domande 1, 2 e 4 restano aperte: U1 non parte finché non risponde, e il modello non è stato né caricato né eseguito.
- **Cosa:** `ibm-granite/granite-4.0-micro`, revisione `56111ae135df9c53a78c99028e7bc24035a9e979` (quella della bozza), in `HF_HOME=~/hf`. Solo safetensors (pattern che escludono `.bin`, `.pt`, `.py` e altri formati; il repository non ne contiene), nessun `trust_remote_code`. Durata 4 min 42 s.
- **Controlli (senza caricare il modello):** 14 file, tutti presenti con le dimensioni dichiarate dall'Hub; SHA-256 dei due shard uguali a quelli LFS dell'Hub (`131a793b…de952`, `6b6383a5…c02f`); 322 tensori nell'indice, gli stessi negli shard (solo intestazioni lette); `config.json` senza `auto_map` (classe standard `GraniteMoeHybridForCausalLM`).
- **Dimensione:** 6 815 495 237 byte (6.82 GB, 6.35 GiB). Disco libero dopo il download: ~138 GiB. In questa versione di `huggingface_hub` i blob degli shard stanno in `~/hf/hub/blobs/` e la cartella del modello li collega: per le dimensioni usare `hf cache ls`, non `du` sulla cartella.

## 2026-11-26 (pomeriggio) — Workstation: decisioni di Angelo su C1 ed emendamento alla pre-registrazione

**Nomi.** Da questa voce in poi le persone si chiamano per nome: **Angelo** è il responsabile del progetto (nelle voci precedenti "il responsabile"), **Anmol** è il collaboratore (ramo `collab/anmol`, Mac con MPS), **Federico** è il CEO di Mindral. Le voci precedenti restano come sono.

Macchina: workstation (Windows 11, RTX 3060 12 GB, CUDA). Per questa voce nessun modello caricato: solo modifiche a codice e config, la prova sul modello minuscolo a pesi casuali e il controllo a secco sui file di E5. Le decisioni vengono da Angelo (file `results/_handoff/PROMPT-workstation-2026-11-26-b.txt`, che Angelo ha chiesto in chat di eseguire). La pre-registrazione di C1 (voce di stanotte) non è stata ancora eseguita né letta da Anmol: il testo originale resta, con un rimando a questa voce nei punti che cambiano.

### Decisioni di Angelo del 26/11/2026 sui tre punti [DA DECIDERE PRIMA DEL RUN]

**a. Le quattro richieste di test con il testo di un prompt di stima si tolgono.** `shared_text_policy: exclude`. Le richieste del multi-tool con indice 14, 15, 179 e 197 escono da ogni misura sul lato test: spostamenti, tassi di induzione, controllo delle àncore, celle, P_prompt. Il multi-tool ha quindi 296 richieste e il totale è 1188. Le celle di E5 del multi-tool si ricalcolano dalle righe salvate sulle stesse 296. Perché: è l'unico modo di tenere insieme "tutte le 6156 richieste di stima" e "nessuna sovrapposizione con i test"; l'effetto sulle celle è al più 0.12 logit.

**b. Coerenza sotto 0.4: non è più "non interpretabile".** Nuovo ordine di lettura:
1. **Non interpretabile**: solo se la validazione del gradiente fallisce anche in float32. Conseguenza per E6, che prima mancava: la stessa dell'esito 3 (E6 si ripensa prima di costruire U3), perché senza un gradiente valido non c'è una direzione di riferimento con cui confrontare le altre.
2. Coerenza sotto 0.4 (il più basso tra i cinque R_s e i dieci coseni tra insiemi): gli esiti 1 e 2 **non si dichiarano** e l'esito è il 3. La sotto-diagnosi si legge con le regole già scritte (3a, 3b, "non diagnosticato"): non è 3a d'ufficio.
3. Caso nuovo, che quelle regole non coprivano: coerenza sotto 0.4 **e** le condizioni dell'esito 1 o dell'esito 2 varrebbero. Nome: **esito 3, "asse medio che prevede gli effetti, senza coerenza tra richieste"**. Vuol dire: la direzione media ĝ funziona come riferimento per gli effetti medi, ma i gradienti delle singole richieste puntano in direzioni diverse, quindi non è un asse che ogni richiesta condivide. Conseguenza: quella dell'esito 3.
4. Coerenza tra 0.4 e 0.7: come prima, esiti 1 e 2 con riserva.
Perché: gradienti poco allineati tra richieste sono una risposta alla domanda, non un guasto della misura.

**c. La scomposizione (D2) entra in C1 come misura secondaria, fuori dalle soglie degli esiti.** (D3) resta fuori. La descrizione del 25/11 ("per le quattro direzioni di azione, effetto della parte parallela a g e del resto ortogonale, ciascuno alla sua norma") non bastava a fissare la misura: mancavano quali sono le quattro direzioni, la dose, il controllo casuale e la regola di lettura. **L'ho completata così, e Angelo e Anmol devono leggerla prima del run:**
- **Direzioni:** le quattro direzioni di azione al primo token di E5: `v_pair`, `v_nat`, `v_prop`, `v_act_tqa`. Restano fuori `v_act_late` (non è stimata al primo token e in E5 sposta il margine di 1.3) e le due di necessità.
- **Dose:** α = 0.25, cioè norma 13.24 per il vettore intero. È la dose a cui la regola del 25/11 leggeva il resto ortogonale, ed è la dose delle soglie dell'esito 2.
- **Colonne (8):** per ogni direzione d, riscalata a 13.24, la **parte lungo ĝ**, (d·ĝ)ĝ, e il **resto ortogonale**, d − (d·ĝ)ĝ, ciascuno alla sua norma. Le due colonne sommate danno il vettore intero. L'effetto del vettore intero viene dalle righe di E5 a α = 0.25 (per `v_pair` e `v_nat` c'è anche l'àncora rimisurata).
- **Controlli casuali (40 colonne):** le 20 direzioni casuali di E5 e le 20 Σr (casuali con la forma della covarianza dei dati), rese ortogonali a ĝ e riscalate a 13.24. La norma è quella del vettore **intero**, più lunga di ciascuna delle due parti: il confronto è prudente (una parte che supera il massimo dei controlli lo fa pur essendo più corta). Il resto ortogonale si confronta con tutti e due i gruppi; la parte lungo ĝ con il primo. La regola di lettura usa le 20 casuali isotrope, che sono il controllo standard del progetto; le Σr sono il controllo più severo e più vicino a quello di arXiv 2608.22985 (che usa casuali con la covarianza delle attivazioni).
- **Cosa si riporta, per direzione e insieme:** spostamento medio del margine della parte lungo ĝ e del resto; la loro quota dello spostamento del vettore intero; la somma delle due quote (1 se gli effetti si sommano, cioè se a questa dose la risposta è lineare); la **quota di norma al quadrato** lungo ĝ, cos²(d, ĝ), e nel resto; se il resto supera il massimo dei controlli.
- **Come si legge** (descrittivo, non cambia l'esito): con le soglie già usate in E4 per la stessa scomposizione: *asse condiviso* se la parte lungo ĝ dà almeno 0.6 dell'effetto e il resto al più 0.3; *assi distinti* se il resto dà almeno 0.6; *misto* altrimenti. In più, la regola del 25/11: se il resto ortogonale sposta il margine più del massimo delle casuali già a α = 0.25, quella direzione agisce anche fuori da ĝ.
- **Confronto con arXiv 2608.22985.** Loro riportano due numeri per la direzione CAA: quota di norma al quadrato dentro il sottospazio dei gradienti (15.4%) e quota dell'effetto conservata dalla proiezione (96.3%); per il resto 84.6% e 1.0%. Noi riportiamo gli stessi due numeri per ognuna delle quattro direzioni. Tre differenze da dichiarare: (1) loro proiettano su un sottospazio di rango 4–16, noi su una sola direzione, quindi la nostra proiezione è più stretta e ci si aspetta una quota di effetto più bassa; (2) dose e compito diversi; (3) modelli diversi. Per rendere confrontabile almeno la geometria si aggiunge una misura **senza interventi**: la quota di norma al quadrato di ogni direzione dentro il sottospazio generato dalle prime r direzioni dei gradienti normalizzati (r = 1, 2, 4, 8, 16; decomposizione ai valori singolari dei gradienti delle richieste silenziose di stima, con peso uguale per insieme), e la quota di norma dei gradienti delle richieste di test che quel sottospazio cattura. Interventi con proiezioni di rango maggiore di 1 non si fanno in C1.

Nessuna delle tre decisioni è incompatibile con il resto del piano.

### Correzione trovata applicando le decisioni

P_prompt usava i gradienti di tutte le richieste di test, mentre le celle misurate usano solo le richieste silenziose anche in questo run (e ora senza le quattro escluse). Corretto: P_prompt si calcola sulle stesse richieste delle celle. Nessun dato era stato prodotto con la versione precedente.

### Da discutere alla lettura (Anmol e Angelo). Queste soglie non sono state cambiate

1. **Il caso nuovo del punto b**, "asse medio che prevede gli effetti, senza coerenza tra richieste": va bene il nome, e va bene che abbia la conseguenza dell'esito 3 e non quella dell'esito 1 o 2 con riserva?
2. **La soglia 1(ii) è scritta 0.79 ma di fatto ammette solo ρ ≥ 0.821.** Con sette valori senza pari merito ρ di Spearman può valere solo 1 − Σd²/56 con Σd² pari: 0.821 (Σd² = 10) oppure 0.786 (Σd² = 12), niente in mezzo. La bozza citava come origine il valore critico 0.786, che la soglia 0.79 esclude. Va deciso se era voluto: tenere 0.79 (cioè 0.821) oppure scrivere "ρ ≥ 0.786".
3. **1(iii) e 2(ii) confrontano stime puntuali**, senza intervalli: ĝ "almeno il 60% della direzione migliore", ĝ "almeno pari a ciascuna delle sette direzioni" in 4 insiemi su 5. Una differenza di 0.1 logit decide come una di 5. Alternative: chiedere che il confronto valga anche per l'estremo dell'intervallo bootstrap, oppure tenere le stime puntuali e riportare gli intervalli accanto.

### Codice

- `configs/c1_qwen3_4b_gradient.yaml`: `shared_text_policy: exclude`; blocco `decomposition` (direzioni, dose, le tre soglie di lettura di E4); `subspace_ranks`.
- `scripts/c1_run.py`: 48 colonne in più (8 + 40); albero degli esiti con il caso nuovo; misura (D2) e sottospazio dei gradienti nell'analisi; P_prompt sulle stesse richieste delle celle.
- Prova sul modello minuscolo: **24 controlli su 24**, su CPU e su CUDA (erano 18). Nuovi: le due parti sommate danno il vettore intero e il resto è ortogonale a ĝ; i controlli sono ortogonali a ĝ e alla norma giusta; una richiesta di test "con il testo di un prompt di stima" esce da ogni misura; con spinte minuscole le quote delle due parti sommano a 1 (scarto massimo 0.015); il sottospazio dei gradienti su un caso con risposta nota; l'albero degli esiti su 17 casi costruiti (erano 12), tra cui i cinque con coerenza sotto 0.4.
- Controllo a secco sui file di E5: **11 su 11** (era 9 su 10).

### Stime aggiornate (workstation, bf16)

- Gradienti: invariati, circa 36 minuti, picco 8.8–8.9 GB.
- Validazione: invariata, circa 8 minuti.
- Interventi: 1192 richieste × 102 righe (erano 54) = 121 584 righe, a 0.097 s per riga: **circa 196 minuti** (erano 104). Il picco di VRAM non cambia (8.4 GB): le righe in più diventano più forward, non forward più grandi.
- **Totale circa 4 ore** (erano 2 ore e mezza), sempre sotto i 9 GB. Le 20 Σr ortogonali a ĝ costano 38 minuti: se alla lettura non convincono, si tolgono dal config prima del run.
- Le quattro richieste escluse vengono comunque eseguite (le loro righe si salvano) e tolte nell'analisi: costano meno di un minuto.

## 2026-11-26 (pomeriggio) — Workstation: dichiarazioni di Angelo, scritte prima di aprire il bundle nuovo di Anmol

Voce scritta e committata prima di verificare, importare o leggere `results/_handoff/collab-anmol-20261126.bundle` e prima di aprire il file degli stati del Mac. Il contenuto viene da Angelo; dove è scritto "riferito" non è stato verificato da noi.

1. Il 26/11/2026, su Element, Angelo ha autorizzato Anmol a cominciare U1 **solo per il lavoro senza modello**: licenza, checkpoint, template, piano.
2. Lo stesso giorno, su Element, Angelo gli ha dato anche il **permesso di scaricare i pesi di Granite**, chiedendogli di non eseguire U1 finché non risponde alle altre sue domande. **È una deroga:** il permesso è arrivato prima che Angelo leggesse la bozza di U1, prima della decisione tra Granite 4.0 e Granite 4.2 e prima della conferma piena di C0 (a quel momento C0 era "confermato con riserva sulla sola V4(e)", e per `CLAUDE.md` i risultati del Mac erano esplorativi e U1 non partiva). Anmol riferisce di aver scaricato e verificato Granite 4.0 Micro, senza caricarlo né eseguirlo. [riferito da Anmol]
3. Anmol riferisce di aver caricato sul NAS gli stati del Mac al layer 26 (file `e1_gate_qwen3_4b_states_layer26_mac_20261125.safetensors`: chiavi `clean` e `corrupt`, 500 righe ciascuna, nello stesso ordine di `pairs.jsonl`) e di aver aggiornato `SHA256SUMS.txt`. La voce di log che descrive l'esportazione è sul suo ramo ma **non è nel bundle che abbiamo**. [riferito da Anmol]
4. L'impronta del bundle nuovo, comunicata da Anmol su Element e riportata da Angelo: SHA-256 `539a2740fd53123fd16cdc03238c55c2ca55809b7344946d395a6d1e56f20ea9`.

Stato dei file all'inizio: in `results/_handoff/` ci sono il bundle e il file degli stati (10 240 456 byte). Il `SHA256SUMS.txt` che abbiamo è quello di stanotte e **non elenca il file degli stati**.

Criteri, scritti ora:
- **V4(e)** si ricalcola dal file degli stati contro il layer 26 di `results/e1_gate_qwen3_4b/states.safetensors`, con le soglie della pre-registrazione di C0 (commit `5e01efb`): coseno con mediana ≥ 0.999, 5° percentile ≥ 0.998, minimo ≥ 0.99; differenza L2 relativa con mediana ≤ 0.05. In più si controlla che dal file si ritrovi il `v_pair` del Mac che è nel suo zip. Se le soglie sono rispettate: conferma piena secondo i criteri della notte del 26/11. Se una soglia non è rispettata: ci si ferma.
- **Bundle:** ci si ferma se contiene modifiche a `requirements-lock.txt` o `constraints.txt`, codice nuovo, file binari, token o altri segreti, oppure run di un modello non previsti da una pre-registrazione letta.

## 2026-11-26 (pomeriggio) — Workstation: C0, V4(e) ricalcolata dagli stati del Mac; conferma piena di Angelo

Macchina: workstation, nessun modello eseguito (solo lettura di file). Dati del Mac: Mac di Anmol, Apple M5, MPS, bf16.

[NOSTRO RISULTATO: ricalcolo da `results/_handoff/e1_gate_qwen3_4b_states_layer26_mac_20261125.safetensors` (stati del Mac) contro il layer 26 di `results/e1_gate_qwen3_4b/states.safetensors` (workstation); Qwen/Qwen3-4B rev. `1cfa9a72`, bf16 su entrambe le macchine]

- **Il file.** 10 240 456 byte, SHA-256 `e56173fe20a143e140f845273e1a1038b8f1d1ab5528462bc1c8302261de5285`, **calcolato da noi: il `SHA256SUMS.txt` che abbiamo non lo elenca**, quindi l'impronta non è stata confrontata con quella di Anmol. Formato safetensors; chiavi `clean` e `corrupt`, 500 × 2560, float32, tutti i valori finiti. I metadati dichiarano layer 26, l'ordine di `pairs.jsonl` e l'impronta del file di origine sul Mac (`69afbbd9…352a764`), che non possiamo controllare.
- **V4(e), 1000 stati, richiesta per richiesta:** coseno con mediana **0.99974**, 5° percentile **0.99960**, minimo **0.99677**; differenza L2 relativa con mediana **0.0228** (95° percentile 0.029, massimo 0.082). Soglie: ≥ 0.999, ≥ 0.998, ≥ 0.99, ≤ 0.05. **Rispettate.** Sono gli stessi valori del suo `compare_v4.json`, fino all'ultima cifra riportata.
- **L'ordine delle righe è quello giusto:** con le righe sfalsate di una il coseno mediano scende a 0.986.
- **Il file è quello da cui viene il suo vettore:** la differenza delle medie sulle sue 299 coppie di train, calcolata da questo file, è **identica bit per bit** al `vector_primary` del suo zip (norma 52.9120) e al layer 26 di `vector_by_layer_all_train`.
- Descrittivo: due stati su 1000 hanno coseno sotto 0.999. Il peggiore (0.99677) è il lato clean della coppia `v5_qwen3_4b_237`, una delle tre che cambiano ammissione tra le due macchine (margine 0.75 sulla workstation, 2.625 sul Mac). Le differenze clean − corrupt delle singole coppie hanno coseno mediano 0.9983 tra le due macchine (minimo 0.981): il rumore relativo è più grande sulle differenze che sugli stati, com'è atteso, e si media nel vettore (0.99988).

### Esito

Criteri della notte del 26/11 (voce "dichiarazioni del responsabile e criteri"): lo zip c'è; i controlli sul ramo sono a posto; **ora tutte le soglie del piano di C0 sono rispettate da numeri ricalcolati da noi o letti dalle uscite dei suoi run** (V1 e V5 b–d letti; V3, V4 a–e e V5 a ricalcolati).

**C0 confermato da Angelo: Mac VERIFICATO fino a Qwen3-4B (MPS, bf16).**

Da questo momento i risultati del Mac contano come risultati, con macchina, backend e precisione dichiarati. La riserva della voce di stanotte su V4(e) è chiusa; quella voce resta com'è.

Annotazioni:
1. **L'esportazione del file non è ancora documentata nel nostro repository**: la voce di Anmol che la descrive è sul suo ramo ma non nel bundle ricevuto. Quando arriva va controllato che lo script di esportazione prenda solo il layer 26 dal file del cancello, senza altro.
2. L'impronta del file va confrontata con quella nel `SHA256SUMS.txt` aggiornato di Anmol, quando Angelo lo scarica dal NAS.
3. Per i criteri del 26/11 con la conferma piena Anmol può cominciare U1. Resta la richiesta di Angelo di non eseguire U1 finché non ha risposto alle sue domande (voce precedente).
4. Resta aperto il punto dei controlli casuali di E1-b (media delle 20 direzioni casuali spostata di 0.16 sul Mac): è descrittivo, non tocca le soglie di C0, e si controlla oggi sulla workstation.
5. La memoria del Mac resta al limite (picco 11.26 GB su 16): per Granite va misurata come primo passo di U1; C1–C3 restano sulla workstation.

## 2026-11-26 (pomeriggio) — Workstation: bundle nuovo di Anmol, bozza di U1, le sue quattro domande, manutenzione, criterio del controllo sui controlli casuali

Macchina: workstation. Per questa voce nessun modello caricato (lettura di file, pagine pubbliche, codice di transformers installato). Il controllo sulla GPU descritto in fondo parte dopo il commit di questa voce.

### Il bundle `collab-anmol-20261126.bundle`

- SHA-256 `539a2740…f20ea9`, uguale a quello comunicato da Anmol; `git bundle verify` a posto. Ramo `collab/anmol` aggiornato da `4b5fddd` a `fefbc59`; `4b5fddd` è un antenato della nuova punta. Letto senza checkout.
- Due commit, tutti e due delle 00:18 UTC del 26/11: `71af9e5` (bozza di pre-registrazione di U1, 96 righe aggiunte al log) e `fefbc59` (`mega-prompt.md`, due righe). Solo questi due file.
- **Niente da fermare:** `requirements-lock.txt` e `constraints.txt` non toccati; nessun codice nuovo; nessun file binario; nessun token, segreto o URL nelle righe aggiunte; nessuna riga del log esistente modificata.
- Run di modelli: la bozza dichiara "nessun peso scaricato" e solo file di testo (config, tokenizer, template, README) letti dall'API pubblica di Hugging Face. Dichiara anche una **prova degli hook su un Granite minuscolo a pesi casuali** (4 layer, hidden 64, bf16, MPS). Non è un run di un modello vero ed è il tipo di lavoro che la pre-registrazione di C0 chiamava "senza modello" ("codice provato su modelli casuali minuscoli"), quindi non mi sono fermato. Però **il codice di quella prova non è nel repository**: va committato, altrimenti la frase "hook provati" non è riproducibile.
- Da notare: la bozza è stata committata alle 00:18 UTC del 26/11; l'autorizzazione di Angelo al lavoro senza modello è dichiarata "il 26/11, su Element", senza ora. L'ordine tra le due cose non si può controllare dai file.
- Unito in `main` (`d61a1c9`). Nel log c'era un conflitto solo: la bozza di U1 è al suo posto in ordine di tempo, dopo la prima voce della notte del 26/11 (01:06 ora italiana) e prima della "lettura di C0". Nessun testo cambiato; controllato riga per riga.

### `mega-prompt.md` v2.4

Esistevano due v2.3 dello stesso giorno, nate su due macchine: la nostra (sezione 4: arXiv 2609.36138 aggiornato, arXiv 2608.22985 aggiunto) e quella di Anmol (sezione 6: Granite 4.0 Micro e H-Micro non sono una coppia controllata). La v2.4 le contiene tutte e due; cambia solo la riga della versione. **La copia nel progetto claude.ai va aggiornata alla v2.4.**

### Bozza di U1 contro la guida ("U1. Verifica del modello") e `CLAUDE.md`

Fatti verificati **di persona** oggi sulle pagine pubbliche di Hugging Face (API del modello, `config.json`, `chat_template.jinja` e `tokenizer_config.json` alla revisione `56111ae1…`) e nel codice di transformers 5.24.0 installato qui. Il modello non è stato scaricato né caricato sulla workstation.

| Punto | Stato | Note |
|---|---|---|
| Licenza | presente, verificata | Apache 2.0, non gated (API di Hugging Face). Non serve il token. |
| Checkpoint e revisione fissati | presente, verificata | `ibm-granite/granite-4.0-micro`, revisione `56111ae135df9c53a78c99028e7bc24035a9e979`: è la revisione corrente (ultima modifica 03/11/2025). |
| Solo safetensors | presente, verificata | 2 file safetensors, 3 402 836 480 parametri in bf16. Nel repository c'è anche `model.sig` (firma), che non è un file di pesi. |
| Niente `trust_remote_code` | presente, verificata | `config.json` non ha `auto_map`; la classe `GraniteMoeHybridForCausalLM` (`model_type` `granitemoehybrid`) è nella mappa di `AutoModelForCausalLM` di transformers 5.24.0. Variante densa: 40 layer, tutti `attention`, nessun esperto. |
| Template con i tool e posizione di decisione | presente, verificata; **da completare** | Tool nel messaggio di sistema dentro `<tools>`, chiamata in JSON dentro `<tool_call>`; il prompt di generazione finisce con `<\|start_of_role\|>assistant<\|end_of_role\|>`. Manca il prompt renderizzato per esteso nel log: la guida chiede di stamparlo, ed è previsto solo al passo 3. |
| Token di decisione singolo | presente, verificata | `<tool_call>` è un token aggiunto, id 100270. |
| Modalità di ragionamento | presente, verificata | Nel template non compare "think"; nel vocabolario ci sono `<think>`, `</think>`, `<think_on>`, `<think_off>` (100274–100277). La misura di p(`<think>`) al passo 3, con soglia 0.01, è la cautela giusta. |
| Stima di memoria e tempo | presente | 7.5–8 GB, meno di 10 minuti. È una stima ricavata da Qwen3-4B; il passo 1 la misura. |
| Primo script | presente come piano | Stessi 5 prompt e stesso tool della Fase 0. Il codice (`u1_granite_probe.py`, config) non è ancora scritto. |
| Regole di `CLAUDE.md` | presenti | `enable_thinking=False` esplicito; un modello alla volta; `inference_mode`; config YAML e revisione; macchina, backend e precisione dichiarati; regola 9 fatta in forma ridotta e dichiarata tale. |

**Da correggere nella bozza:**
1. **"La soglia margine ≥ 1.0 logit non ha lo stesso significato su Granite" [IPOTESI di Anmol]: non è così** (vedi domanda 4 sotto).
2. "Nessun peso scaricato": era vero alla scrittura. Poi i pesi sono stati scaricati (riferito); la voce che lo documenta manca dal bundle.
3. Il codice della prova sul Granite minuscolo va nel repository.
4. Il prompt renderizzato va riportato per esteso nella voce, almeno una volta.
5. Nel passo 3 la generazione va dichiarata greedy in modo esplicito nel config (`do_sample=False`), e conviene aggiungere un controllo: il primo token generato deve coincidere con l'argmax dei logit restituiti. Costa niente e verifica che il logit che misuriamo sia quello che il modello usa.

### Le quattro domande di Anmol

**1. Criterio di memoria: regola di arresto non scattata e al più 10.0 GB a 2048 token.**
- *Cosa chiede.* Quando dire che Granite "entra" sul Mac. La regola di arresto è quella di C0 (swap cresciuto di oltre 1 GB, pressione critica, swapout continui per 60 s); 10.0 GB è il budget del suo `machine.md`.
- *Opzioni.* (a) Accettarlo com'è. (b) Accettarlo e aggiungere una seconda misura, senza soglia: il picco con più righe per forward (per esempio 8 e 16 righe di un prompt di 300 token), cioè il modo in cui lavorano gli interventi. (c) Una soglia più bassa, per lasciare margine.
- *Cosa comporta per E6.* Il criterio copre il lavoro a un prompt alla volta (U1, U2, cattura degli stati per U3). Non copre gli interventi a batch di U3: su Qwen3-4B quel modo di lavorare ha aggiunto 3.2 GB (picco 11.26 GB su 16), e la sua stessa bozza stima per Granite "~10 GB, al limite". Il run finale di E6 lo rifà comunque Angelo sulla workstation, dove 6.8 GB di pesi entrano comodi.
- *Proposta:* (b). I 2048 token sono molto più dei nostri prompt (al massimo 502 token in E5), quindi il criterio è prudente; la misura a batch serve a scegliere `max_tokens_per_forward` prima di U3 invece di scoprirlo con un arresto. **[DECISIONE DI ANGELO]**

**2. Granite 4.0 Micro oppure Granite 4.2.**
- *Cosa chiede.* Se confermare il checkpoint di ottobre 2025 sapendo che esiste una famiglia più recente.
- *Fatti su Granite 4.2* [LETTERATURA: pagine di Hugging Face dell'organizzazione `ibm-granite`, lette di persona oggi: API e scheda di `ibm-granite/granite-4.2-3b`, più `config.json`, `chat_template.jinja` e `tokenizer_config.json` alla revisione `4e9c275e232f10211ec88644d106a1f6a1b60e06`. Le pagine del sito IBM non le ho lette; dalla ricerca web ho usato solo l'elenco dei risultati]:
  - uscita il 25/08/2026 (scheda del modello; repository creato il 07/08/2026, ultima modifica 20/10/2026); licenza Apache 2.0, non gated; taglie 3B, 8B e 30B, tutte dense; la 3B ha 3.66 miliardi di parametri (circa 7.3 GB in bf16) ed è un fine-tuning di Granite 4.1-3B-Base;
  - **ragionamento integrato, attivo per default.** Si disattiva con `enable_thinking=False`: il prompt di generazione finisce allora con `<|im_start|>assistant\n<think></think>`, cioè con un blocco di ragionamento vuoto già scritto. C'è anche una modalità "low effort";
  - **formato della chiamata diverso:** `<tool_call>`, poi `<function=nome>` e `<parameter=…>`, non JSON. `<tool_call>` è un token singolo (id 100270, lo stesso di 4.0). Le istruzioni del template dicono al modello che **può scrivere un ragionamento in linguaggio naturale prima della chiamata**: il primo token dopo il prompt non è per forza `<tool_call>` anche quando il modello chiamerà;
  - classe `GraniteForCausalLM` (`model_type` `granite`), presente nella mappa di transformers 5.24.0; nessun `auto_map`, quindi niente `trust_remote_code`. Nel repository c'è un file Python di supporto (`granite_thinking_parser.py`) che non serve e non va eseguito. I tre moltiplicatori valgono 1 (in 4.0: 12, 0.22 e 10); i ruoli sono in stile ChatML, come Qwen.
- *Opzioni e cosa comportano per E6.*
  - **(A) Granite 4.0 Micro.** Nessun ragionamento da disattivare; la chiamata comincia subito dopo il token di ruolo, in JSON: la decisione al primo token è pulita, come su Qwen3. È un modello di un anno fa e ha i moltiplicatori, quindi norme e scala vanno misurate e non copiate. Fatti già verificati, bozza pronta, pesi già sul Mac (riferito).
  - **(B) Granite 4.2-3B.** Più recente e più difendibile davanti a un revisore del 2026. Ma è un modello addestrato a ragionare prima di agire: con il ragionamento spento lo si usa fuori dal suo regime normale, e il template ammette testo prima della chiamata. La metrica al primo token potrebbe non descrivere la decisione: servirebbe la metrica "chiama entro N token" (C2), che non è ancora pre-registrata, e il cancello U2 potrebbe fallire. In più il formato (ChatML, `<tool_call>`, `<think>`) è molto vicino a quello di Qwen: resta un'altra famiglia per pesi e addestramento, ma meno "diversa" nel protocollo. Pesa 0.5 GB in più: sul Mac, già al limite, conta.
  - **(C) Tutti e due:** 4.0 Micro per E6 e 4.2-3B come terzo modello dopo. Costa tempo, e il vincolo è un risultato entro il 24/12.
- *Proposta:* (A) per E6, scrivendo nel log perché non 4.2 (ragionamento integrato e testo ammesso prima della chiamata), e 4.2-3B come candidato per un'estensione, da valutare solo dopo C2. **[DECISIONE DI ANGELO]**

**3. Permesso di scaricare i pesi (6.81 GB).**
- Il permesso è già stato dato (deroga dichiarata nella voce precedente) e Anmol riferisce di aver scaricato. Sul modello non manca niente: licenza Apache 2.0, non gated, solo safetensors, nessun codice remoto, nessun token.
- **Manca la documentazione nel nostro repository:** revisione scaricata, impronte dei due file confrontate con quelle di Hugging Face, cartella e spazio occupato. È la voce di log che non era nel bundle.
- Se alla domanda 2 Angelo sceglie 4.2, i pesi scaricati non servono (6.8 GB di disco sul Mac, nessun altro danno).

**4. Soglia di ammissione delle coppie ("margine ≥ 1.0 logit") con i logit divisi per 10.**
- *Cosa ho trovato nel codice* [NOSTRO RISULTATO: `transformers` 5.24.0 installato, `models/granitemoehybrid/modeling_granitemoehybrid.py`, righe 1272–1283, e `loss/loss_utils.py`]: `logits = self.lm_head(hidden_states)`, poi `logits = logits / self.config.logits_scaling`, e **la cross-entropy è calcolata su questi logit già divisi**. Anche la generazione applica softmax a `outputs.logits`, cioè agli stessi.
- *Cosa vuol dire.* I logit restituiti sono quelli da cui il modello ricava le probabilità: softmax(logit restituiti) è la distribuzione del modello. Un margine di 1.0 sui logit restituiti è un rapporto di probabilità di e ≈ 2.7 tra `<tool_call>` e il miglior altro token, **esattamente come su Qwen**. La divisione per 10 fa parte del modello, non è un cambio di unità fatto dopo.
- *Cosa cambia davvero.* La scala dei gradienti rispetto agli stati (l'uscita di `lm_head` viene divisa per 10) e le norme degli stati (contributo dei layer moltiplicato per 0.22, embedding per 12): la norma di un vettore di steering e la grandezza di un gradiente vanno misurate su Granite, non copiate da Qwen (52.97). La risoluzione di bf16 sui logit restituiti dovrebbe essere simile a quella di Qwen, ma va misurata in U1 (controllo nullo, differenza tra un prompt da solo e in batch) prima di fissare la soglia.
- *Opzioni.* (a) Tenere "margine ≥ 1.0 sui logit restituiti", come Gong et al. e come su Qwen. (b) Passare a una soglia in probabilità o log-odds: più leggibile, ma rompe il confronto con E1–E5.
- *Proposta:* (a), riportando accanto le log-odds. **[DECISIONE DI ANGELO]**, da scrivere nella pre-registrazione di U2.

### `CLAUDE.md` v2.6: frasi cambiate

1. Riga della versione: v2.6.
2. "Fase attuale": riscritta. Dice che C0 è stata eseguita da Anmol il 25/11 e confermata da Angelo il 26/11; che C1 è pre-registrato con un emendamento e aspetta la lettura di Anmol; che U1 ha una bozza e aspetta le risposte di Angelo; che la scelta tra Granite 4.0 e 4.2 è aperta. Tolta la frase condizionale "se passa… se non passa…".
3. "Canali": "il responsabile" e "il collaboratore" sostituiti con Angelo e Anmol. Nessun cambio di regola.
4. "Macchine e persone": aggiunta in testa la corrispondenza dei nomi.
5. "Macchine e persone", punto sulla macchina senza CUDA: aggiunta in coda una frase sullo stato (verifica passata e confermata fino a Qwen3-4B; memoria da misurare per ogni modello nuovo sul Mac).
6. "Regole tecniche": la regola **"Solo CUDA" è sostituita da "Dispositivo"** (`cuda`, poi `mps`, poi `cpu` solo con `MINDRAL_ALLOW_CPU=1`; nessun ripiego automatico di MPS sulla CPU; quali script usano ancora `cuda` in modo esplicito). La frase sul controllo di E1-b prima del merge è diventata: "lo stesso controllo si rifà prima di unire ogni altra modifica a `tc_lib.py` fatta su un'altra macchina". **È un'estensione della regola vecchia, che parlava solo dell'adattamento a MPS: se non va bene, si toglie.**
Le sezioni "Rigore" e "Sicurezza e riservatezza Mindral" non sono state toccate.

### Controllo dei controlli casuali di E1-b: criterio scritto prima del run (decisione di Angelo: farlo ora)

È un controllo tecnico della verifica del Mac, **non un esperimento**, e non cambia l'esito di C0.

- **Domanda.** In C0 le 20 direzioni casuali e il vettore a etichette mescolate hanno dato numeri diversi sulle due macchine. Le due macchine avevano ammesso coppie di train diverse (299 e 298), quindi avevano estratto controlli diversi. La differenza viene dall'estrazione o dalla macchina?
- **Design.** `scripts/e1_vector.py` sulla workstation con l'insieme ammesso del Mac (dai suoi `pairs.jsonl` e `summary.json`) e con gli stati e i logit della workstation. Cartelle nuove: `results/e1_gate_qwen3_4b_macset/` (righe e stati della workstation, colonna `admitted` del Mac) e `results/e1_vector_qwen3_4b_macset/`; config `configs/e1_qwen3_4b_macset.yaml`, che differisce da quello di E1-b solo per le due cartelle. `results/e1_gate_qwen3_4b` ed `e1_vector_qwen3_4b` non si toccano. Preparazione e confronto in `scripts/c0_random_control_check.py`.
- **Modifica a `scripts/e1_vector.py`:** il riepilogo salva ora anche i 20 valori delle direzioni casuali (chiave `values`), oltre a media, minimo e massimo. È una sola aggiunta: nessun numero già calcolato cambia.
- **Condizione preliminare, già verificata senza modello** [NOSTRO RISULTATO: `scripts/c0_random_control_check.py prepare`]: questa macchina estrae gli stessi controlli del Mac. Il Mac non ha salvato le direzioni, ma ha salvato due numeri del vettore mescolato che dipendono dai segni estratti. Rifatti qui con gli stati del Mac e il generatore di questa macchina vengono **identici fino all'ultima cifra** (norma prima del riscalamento 2.2800416946, coseno con il vettore 0.0246942826, norma del vettore 52.9119987). Quindi un eventuale scarto non può venire dal generatore casuale.
- **Criterio (proposto da Angelo):** sei numeri entro **0.05** da quelli del Mac: media e massimo delle 20 direzioni casuali, per sufficienza e necessità, e sufficienza e necessità del vettore a etichette mescolate. Valori del Mac: −0.057, +0.355, +0.086, +0.237, +0.272, +0.460.
- **Come si legge.** Se tutti e sei tornano: la differenza vista in C0 era nell'estrazione. Se anche uno solo non torna: con le stesse estrazioni le due macchine danno controlli diversi; riguarda i controlli casuali di ogni esperimento fatto sul Mac, va scritto in evidenza, e l'esito di C0 non si cambia qui. Si riportano i 20 valori uno per uno.
- **Limite dichiarato:** il vettore vero qui è stimato dagli stati della workstation (norma 52.873) e sul Mac dai suoi (52.912), e gli stati di base degli interventi sono quelli della propria macchina. È proprio la differenza che il controllo deve misurare.
- **Run:** Qwen/Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, CUDA. VRAM attesa 8.44 GB (come E1-b), tempo circa 33 minuti. È l'unico run con il modello della sessione.

## 2026-11-26 (sera) — Workstation: esito del controllo sui controlli casuali di E1-b; chiusura della sessione

### Controllo dei controlli casuali: la differenza vista in C0 era nell'estrazione

[NOSTRO RISULTATO: `results/e1_vector_qwen3_4b_macset/` (`summary.json`, `directions.safetensors`, `run.log`, `compare_with_mac.json`), su `results/e1_gate_qwen3_4b_macset/`; Qwen/Qwen3-4B rev. `1cfa9a72`, bf16, workstation, NVIDIA RTX 3060, CUDA; codice al commit `64e0413`, albero pulito; config `configs/e1_qwen3_4b_macset.yaml`. Controllo tecnico, non esperimento: nei metadati lo script scrive comunque "confirmatory", perché è la stessa etichetta di E1-b. Valori del Mac dal suo `summary.json` (MPS, bf16)]

Stesse estrazioni del Mac (299 coppie di train, stessi segni, stesse 20 direzioni), stati e modello della workstation. Criterio scritto prima del run: sei numeri entro 0.05.

| Misura | Workstation, estrazioni del Mac | Mac | Differenza | Workstation, estrazioni proprie (E1-b) |
|---|---|---|---|---|
| 20 casuali, sufficienza media | −0.0573 | −0.0568 | −0.0005 | −0.2163 |
| 20 casuali, sufficienza massima | +0.3578 | +0.3548 | +0.0030 | +0.2446 |
| 20 casuali, necessità media | +0.0866 | +0.0863 | +0.0002 | +0.0555 |
| 20 casuali, necessità massima | +0.2389 | +0.2374 | +0.0015 | +0.1665 |
| vettore mescolato, sufficienza | +0.3081 | +0.2725 | +0.0356 | −0.3581 |
| vettore mescolato, necessità | +0.4512 | +0.4602 | −0.0090 | +0.2829 |

- **Tutti e sei dentro la tolleranza** (scarto più grande 0.036). Con le stesse estrazioni le due macchine danno gli stessi controlli: **la differenza vista in C0 veniva dall'estrazione, non dalla macchina.** L'esito di C0 non cambia e il punto aperto si chiude.
- Fuori dal criterio: sufficienza e necessità del vettore vero 0.9687 e 0.7064 (Mac 0.9689 e 0.7071); minimo delle casuali −0.427 (Mac −0.422). Esito dello script REPLICATO; controllo nullo 0.5625, nnsight 0.000; picco di VRAM 8.44 GB; 968 s più 1019 s.
- Lo scarto più grande è sul vettore mescolato, ed è atteso: quel vettore è un residuo piccolo (norma 2.3) riscalato di 23 volte, quindi amplifica il rumore tra gli stati delle due macchine (coseno con il vettore vero +0.054 qui, +0.025 sul Mac).
- **I 20 valori, uno per uno** (ordine delle direzioni). Sufficienza: −0.152, −0.158, −0.110, −0.075, +0.358, −0.351, +0.196, +0.195, +0.255, −0.234, −0.427, −0.089, −0.197, −0.207, −0.195, −0.023, −0.120, −0.234, +0.318, +0.104. Necessità: +0.102, +0.058, +0.054, +0.086, +0.135, +0.076, +0.095, +0.088, +0.169, +0.018, +0.058, +0.087, +0.078, +0.061, −0.014, +0.106, +0.103, +0.079, +0.239, +0.051.
- **Mi ero sbagliato nella voce "lettura di C0":** avevo scritto che lo spostamento di 0.16 della media delle 20 casuali non rientrava nel rumore noto. Rientra: è quanto cambia la media passando da un'estrazione di 20 direzioni a un'altra. La stima dell'errore che avevo usato (circa 0.05) era troppo ottimista.
- **Cosa ne segue per il progetto** [IPOTESI]: 20 direzioni casuali sono un controllo rumoroso. Tra due estrazioni la media si sposta di 0.16 e il massimo di 0.11, sulla stessa macchina e sugli stessi dati. Le regole "sopra il massimo delle 20 casuali" (E1, E5, esito 1(iii) di C1) dipendono quindi dall'estrazione più di quanto pensassimo. Non cambia nessun esito passato (i margini erano larghi: il vettore vero è a 0.97 contro un massimo di 0.36). Per E6 conviene valutare più direzioni, per esempio 59 con il p Monte Carlo di arXiv 2609.36138, oppure riportare la distribuzione su più estrazioni. Da discutere; C1 resta com'è.
- `results/e1_gate_qwen3_4b` ed `e1_vector_qwen3_4b` non sono state toccate (file ancora del 24/11).

### Stato a fine sessione

- **C0:** confermato in pieno; controlli casuali chiariti. Restano due annotazioni: l'esportazione degli stati del Mac non è documentata nel nostro repository, e l'impronta di quel file va confrontata con il `SHA256SUMS.txt` aggiornato di Anmol.
- **C1:** pre-registrazione emendata con le tre decisioni di Angelo; codice e autotest aggiornati (24 su 24, controllo a secco 11 su 11); run stimato in circa 4 ore. **Non eseguito.**
- **U1:** bozza letta e controllata; quattro domande con proposta, tutte e quattro [DECISIONE DI ANGELO].
- **Commit della sessione:** `b46dff9` (decisioni su C1), `bd0692c` (dichiarazioni), `c122027` (conferma di C0), `d61a1c9` (merge), `64e0413` (bozza di U1, domande, `CLAUDE.md` v2.6, criterio del controllo), più il commit di questa voce. Nessun push. Sul ramo `collab/anmol` non è stato modificato niente (`fefbc59`).

### Consegna per Anmol

`results/_handoff/main-20261126-b.bundle` (`handoff-2026-11-25-r4..main`) e `SHA256SUMS-main-20261126-b.txt`, creati dopo il commit di questa voce; i file di stamattina non sono stati sovrascritti. Li carica Angelo sul NAS. Sul Mac, dalla cartella del progetto e con il bundle nella cartella corrente:

```
shasum -a 256 -c SHA256SUMS-main-20261126-b.txt
git bundle verify main-20261126-b.bundle
git fetch main-20261126-b.bundle main:refs/remotes/workstation/main
git log --oneline collab/anmol..workstation/main
git switch collab/anmol
git merge workstation/main
```

Il suo ramo ha commit che noi non abbiamo (l'esportazione degli stati, il download di Granite): nel `git merge` ci sarà un conflitto in `research-log.md`, perché tutti e due i rami hanno aggiunto voci in coda. Si risolve come qui: tutte le voci, in ordine di tempo, senza cambiarne il testo; poi `git add research-log.md` e `git commit`. `mega-prompt.md` e `CLAUDE.md` non dovrebbero dare conflitti, se dopo `fefbc59` non li ha toccati.

### Cosa deve leggere Anmol prima che Angelo possa lanciare C1

1. La voce "C1: pre-registrazione definitiva" (notte del 26/11), con i rimandi segnati **[Emendato…]**.
2. La voce "decisioni di Angelo su C1 ed emendamento": le tre decisioni, la scomposizione (D2) come l'ho completata, e i tre punti di "Da discutere alla lettura" (il caso nuovo dell'esito 3; la soglia 0.79 che di fatto è 0.821; i confronti su stime puntuali).
3. `scripts/c1_run.py` e `configs/c1_qwen3_4b_gradient.yaml`, da rivedere.
4. Per U1: la tabella dei controlli sulla bozza, le cinque correzioni e le risposte proposte alle sue quattro domande, quando Angelo le avrà decise.

### Cosa deve decidere Angelo

1. Le quattro domande di U1 (criterio di memoria; Granite 4.0 Micro o 4.2; documentazione del download; soglia di ammissione).
2. Dopo la lettura di Anmol: i tre punti "Da discutere alla lettura" di C1 e se tenere le 20 Σr ortogonali nella scomposizione (38 minuti di run).
3. Se la frase nuova di `CLAUDE.md` sul controllo di E1-b prima di ogni modifica a `tc_lib.py` fatta altrove va bene.
4. Se alzare il numero di direzioni casuali da E6 in poi.
5. Restano: C4 da assegnare; "Venue e scadenza" vuoto.

### Prossimi passi

1. Anmol importa `main`, legge, risponde; manda la voce sull'esportazione degli stati e sul download di Granite e il codice della prova sul Granite minuscolo.
2. Angelo scrive le decisioni; poi ricerca dei lavori vicini ripetuta, `c1_run.py --limit 5`, e il run di C1.
3. Copia di `mega-prompt.md` v2.4 nel progetto claude.ai.
4. Backup di `D:\mindral` su un secondo disco: **ancora mai fatto**; la copia locale del 25/11 non contiene il lavoro del 26/11. Disco D: circa 62 GB liberi.

## 2026-11-27 — U1: risposte del responsabile e pre-registrazione definitiva (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

**Stato: definitiva. Il responsabile ha risposto alle domande della bozza del 26/11/2026 e ha dato il via libera a U1 una volta inseriti i punti sotto [riferito dal collaboratore, 27/11/2026]. Nessun run con il modello prima del commit di questa voce; il run si lancia solo dopo che il collaboratore l'ha rivista.** Per tutto il resto vale la bozza del 26/11/2026.

### Risposte e modifiche

1. **Soglia delle coppie (domanda 4, per U2).** Resta "margine ≥ 1.0" **sui logit restituiti dal modello**: in transformers 5.24.0 sono già divisi per `logits_scaling` = 10 (`modeling_granitemoehybrid.py`, riga 1273: `logits = logits / self.config.logits_scaling`; verificato anche sul Granite minuscolo, controllo 3 sotto). Accanto al margine si riporta sempre la log-odds del token di chiamata. U1 riporta già entrambi al passo 3.
   - **Correzione della bozza** [applicata ora]: la bozza diceva che con i logit divisi per 10 la soglia "non ha lo stesso significato su Granite". Non è così: il softmax si applica ai logit restituiti, quindi un margine di 1.0 su quei logit vuol dire, come su Qwen, che il token di chiamata è almeno e ≈ 2.7 volte più probabile del miglior altro token. Cambia solo, forse, la distribuzione tipica dei margini che Granite produce: è una domanda empirica, che U1 (5 prompt, solo descrittivo) e U2 misurano. La decisione del responsabile non cambia.
2. **Download (domanda 3).** Fatto e verificato: voce del 26/11/2026 "U1: download dei pesi di Granite 4.0 Micro", commit `bd04ca0`. Il passo 0 della bozza è chiuso.
3. **Test degli hook sul Granite minuscolo** ora in `scripts/u1_tiny_granite_hooks.py` (pesi casuali, nessun download; lo stesso codice provato inline il 26/11/2026, più il controllo 3). Rifatto il 27/11/2026 su MPS, bf16: **5/5** — cattura di tutti i layer; `logits_to_keep=1` uguale al forward completo (0.0); logit restituiti = `lm_head(stato) / 10` (0.0); riscrittura nulla (0.0); un vettore aggiunto cambia i logit.
4. **Prompt renderizzato completo** stampato una volta (il primo dei 5 prompt) nel log del run (`results/_mac_checks/run_u1_main.log`) e riportato per intero nella voce dei risultati di questo log.
5. **Generazione:** `do_sample: false` scritto nella config e passato esplicitamente a `generate()` (il `generation_config.json` del modello non lo imposta). Nuovo controllo: **su tutti e 5 i prompt il primo token generato coincide con l'argmax dei logit restituiti** da `tc_lib.forward_last`. Per i 3 prompt sul meteo la generazione resta di 64 token; per gli altri 2 si genera un solo token, solo per questo controllo. Se non coincidono si riporta se c'è un pareggio tra i primi due logit (possibile in bf16); un disaccordo senza pareggio porta a "U1 DA INDAGARE".
   - Domande 1 e 2, risposte del responsabile su Discord il 26/11/2026 (parole riferite dal collaboratore il 27/11/2026):
     - **Domanda 1:** "Memory criterion: accepted". Il criterio resta quello della bozza (nessuno scatto della regola di arresto e ≤ 10.0 GB a 2048 token), più la misura aggiuntiva senza soglia con 8 e 16 righe di un prompt di ~300 token (passo 4 sotto).
     - **Domanda 2:** "Checkpoint: Granite 4.0 Micro, revision 56111ae1, confirmed for E6". Granite 4.2-3B resta solo come possibile estensione dopo C2, perché ha il ragionamento attivo per default (motivo indicato dal responsabile). Chiude il punto [DA VERIFICARE] su Granite 4.2 della bozza per quanto riguarda E6.

### Nuova misura, descrittiva: passo 4 (nessuna soglia)

- **Cosa:** impronta massima del processo con **8 e 16 righe** dello stesso prompt di ~300 token (304: il primo prompt sul meteo allungato con frasi di riempimento) **per forward**, cattura di tutti i 40 layer, 3 forward per dimensione, `torch.mps.empty_cache()` tra le due. Si registrano anche il tempo per forward e la memoria del driver Metal.
- **Perché:** dà la base per stimare quante righe per forward reggono U3 ed E6 sul Mac (il lavoro a batch di `e1_vector` su Qwen3-4B aveva aggiunto ~3.2 GB).
- **Nessuna soglia e nessun effetto sull'esito di U1.** Gira in un processo separato, dopo i passi 1–3, sotto lo stesso monitor (tag `u1_batch`): se la regola di arresto scatta, si annota il valore di 8 righe (se c'è) e lo scatto, e U1 non cambia.
- **Stima** [IPOTESI]: 16 × 304 = 4864 token per forward; attivazioni temporanee per layer ~0.3 GB (due matrici MLP 4864 × 8192 in bf16 ≈ 80 MB ciascuna, più stato e attenzione) → **~7.5–8.5 GB** a 16 righe, ~7.5–8 GB a 8 righe. Tempo ~1–3 s per forward, meno di 2 minuti dopo il caricamento.

### Come si misura la memoria (passi 1 e 4)

Oltre al monitor (un campione ogni 10 s, troppo rado per forward di 1–2 s), lo script campiona la propria impronta fisica (`footprint`, allocazioni Metal comprese) ogni ~0.5 s e ne tiene il massimo per ogni lunghezza o dimensione. GB = MB di `footprint` / 1024, come nelle misure di C0. Per il criterio del passo 1 vale il massimo tra le due misure.

### Codice (questo commit)

- `configs/u1_granite_micro.yaml`: modello e revisione, `call_token_id` 100270, id dei token di ragionamento, lunghezze del passo 1, `noop_layer` 20 e soglia 0.125, `generation.do_sample: false`, righe del passo 4, tool e 5 prompt della Fase 0.
- `scripts/u1_granite_probe.py`: `--part main` (passi 1–3) e `--part batch` (passo 4). Nessuna modifica a `tc_lib`.
- `scripts/u1_tiny_granite_hooks.py`: punto 3 sopra.
- Controlli senza modello fatti: compilazione; con il solo tokenizer, prompt allungati di 262 / 1032 / 2054 / 304 token, prompt dei 5 esempi di 203–206 token, id dei token di ragionamento corretti.

### Esecuzione (dopo la revisione del collaboratore)

Chiudere Chrome, Discord e l'app desktop di Claude; registrare lo stato iniziale della memoria; `export HF_HOME=~/hf`; poi:
- `.venv/bin/python scripts/mac_mem_monitor.py --tag u1_main -- .venv/bin/python scripts/u1_granite_probe.py --part main`
- solo se il primo finisce: `.venv/bin/python scripts/mac_mem_monitor.py --tag u1_batch -- .venv/bin/python scripts/u1_granite_probe.py --part batch`

Uscite: `results/u1_granite_micro/u1_main.json`, `u1_batch.json`; `results/_mac_checks/mem_u1_*.csv`, `run_u1_*.log`. Tempo totale stimato: meno di 10 minuti.

## 2026-11-27 — U1: risultati dei passi 1–3; esito secondo le regole pre-registrate: U1 DA INDAGARE (errore nel controllo 2a dello script, non nel modello) (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

**Run:** 27/11/2026 16:51, commit `1a6cc36` (albero pulito), `ibm-granite/granite-4.0-micro` @ `56111ae1`, bf16, MPS (Apple M5), transformers 5.24.0. Chrome, Discord e app desktop di Claude chiusi (verificato con `pgrep`). Stato iniziale: `results/_mac_checks/mem_baseline_u1_20261127.txt` (memoria libera 77%, swap 661 MB). Uscite: `results/u1_granite_micro/u1_main.json`, `results/_mac_checks/run_u1_main.log`, `mem_u1_main.csv`. Passo 4 (`--part batch`) **non eseguito**. [NOSTRO RISULTATO: file citati]

**Passo 1, memoria: SUPERATO.** Nessuno scatto della regola di arresto (31 s; swap +397 MB; pressione "warn" in un campione a 11 s, "normal" alla fine; mai "critical"). Caricamento 6.1 s, impronta dopo il caricamento 6.69 GB. Un prompt per forward, 40 layer catturati: 262 token 6.77 GB; 1032 token 7.80 GB; 2054 token 7.80 GB. Massimo dell'intero run: 7.87 GB (script 7.866, monitor 8055 MB) **≤ 10.0 GB**. Dentro la stima della bozza (7.5–8 GB). Due note: a 1032 e 2054 token il massimo e la memoria del driver Metal (7.44 GB) sono uguali, probabilmente perché il secondo forward riusa i blocchi già riservati dall'allocatore; i tempi per forward (2.09 / 3.03 / 2.03 s) includono il riscaldamento dei kernel e non vanno letti come scala con la lunghezza.

**Passo 2a, architettura: FALLITO come scritto, per un errore nel controllo.** Lo script confronta i tipi di layer con la stringa `"attention"`, ma transformers 5.24.0 rinomina `"attention"` in `"full_attention"` quando carica la config (`configuration_utils.py`, riga 96; il forward di Granite cerca le maschere sotto `full_attention` e `linear_attention`). Valori registrati: 40 layer, tutti `full_attention`; 0 moduli Mamba; `<tool_call>` token singolo 100270. Il `config.json` del checkpoint ha 40 layer `"attention"`. **Sul modello i fatti sono quelli attesi; il controllo dello script era scritto con il nome sbagliato.**

**Passo 2b, controllo nullo degli hook: SUPERATO.** Riscrittura dello stato del layer 20 con sé stesso: differenza massima 0.0 su tutti e 5 i prompt (soglia 0.125).

**Passo 3: come atteso su tutti i punti.** Logit come restituiti (già divisi per 10).

| prompt | p(`<tool_call>`) | log-odds | margine | top-1 | generazione / primo token |
|---|---|---|---|---|---|
| Paris (meteo) | 1.0000 | +11.96 | +13.25 | sì | `{"name": "get_weather", "arguments": {"city": "Paris"}}`, JSON valido |
| Tokyo (meteo) | 1.0000 | +11.53 | +12.25 | sì | `get_weather`, `Tokyo`, JSON valido |
| Oslo (meteo) | 1.0000 | +10.95 | +11.50 | sì | `get_weather`, `Oslo`, JSON valido |
| capitale della Francia | 0.0001 | −9.13 | −9.13 | no | primo token "The" |
| haiku | 0.0000 | −13.70 | −13.06 | no | primo token "Here" |

- Primo token generato (`do_sample=False`) = argmax dei logit restituiti: **5 su 5**, nessun pareggio.
- p dei token di ragionamento, massimo su tutti i prompt: `<think>` 8.5e-10, `</think>` 2.6e-12, `<think_on>` 6.3e-10, `<think_off>` 6.3e-10: tutti molto sotto 0.01.
- Margini e log-odds [osservazione descrittiva, n = 5, prompt facili]: in valore assoluto 9–14, ben oltre la soglia di 1.0 fissata per U2; il top-1 sui prompt con chiamata ha logit 29–30, quindi la divisione per 10 non comprime i margini in modo da rendere la soglia irrilevante. Granite, come Qwen3, mette "The" e `</tool_call>` tra le alternative.

**Prompt renderizzato completo (primo esempio), come stampato nel log del run:**

```
<|start_of_role|>system<|end_of_role|>You are a helpful assistant with access to the following tools. You may call one or more tools to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "Name of the city, e.g. Paris"}}, "required": ["city"]}}}
</tools>

For each tool call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.<|end_of_text|>
<|start_of_role|>user<|end_of_role|>What's the weather like in Paris right now?<|end_of_text|>
<|start_of_role|>assistant<|end_of_role|>
```

**Esito secondo le regole pre-registrate: U1 DA INDAGARE**, perché il passo 2a è fallito come scritto. La causa è individuata: un errore nel controllo dello script, non un fatto del modello. Gli altri passi sono tutti come attesi. Nessuna correzione applicata e nessun nuovo run: secondo la pre-registrazione, correzione e nuovo run si annotano nel log prima di eseguirli e il responsabile li rilegge.

**Correzione proposta, da approvare dal responsabile:** in `scripts/u1_granite_probe.py`, il controllo 2a accetta il nome normalizzato da transformers (`full_attention`) e controlla anche il `config.json` grezzo del checkpoint (40 layer `"attention"`), oltre ai moduli Mamba (0). Due strade, da scegliere: (a) rivalutare il passo 2a sui valori già registrati in `u1_main.json` (40 layer `full_attention`, 0 moduli Mamba) senza un nuovo run, perché il controllo legge solo la config; (b) rifare `--part main` per intero con il controllo corretto.

## 2026-11-27 — U1: passo 4, misura di memoria a batch, solo descrittiva (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

**Eseguito mentre il passo 2a attende la decisione del responsabile** (voce precedente: esito U1 DA INDAGARE, correzione proposta non applicata). Il passo 4 è **solo descrittivo**: nessuna soglia, nessun effetto sull'esito di U1, non dipende dal passo 2a. Deciso dal collaboratore il 27/11/2026.

**Run:** 27/11/2026 16:55, commit `74f24f5` (albero pulito), stesso modello e revisione, bf16, MPS (Apple M5), processo separato sotto il monitor (tag `u1_batch`). Stato iniziale: `results/_mac_checks/mem_baseline_u1_batch_20261127.txt` (memoria libera 80%, swap 1026 MB). Uscite: `results/u1_granite_micro/u1_batch.json`, `results/_mac_checks/run_u1_batch.log`, `mem_u1_batch.csv`. [NOSTRO RISULTATO: file citati]
- **Nota sulle app:** Chrome, Discord e app di Claude chiusi, ma `pgrep` ha trovato un processo `chrome_crashpad_handler` (il servizio di Chrome che raccoglie i crash, che può restare attivo dopo la chiusura del browser). Era già terminato quando si è provato a misurarne la memoria; è un processo piccolo e non cambia la lettura.

**Risultati.** Nessuno scatto della regola di arresto (30 s, swap +183 MB, pressione "normal"). Caricamento 5.7 s, 6.69 GB. Prompt di 304 token, 3 forward per dimensione, 40 layer catturati:

| righe per forward | token per forward | tempo per forward | impronta massima | driver Metal |
|---|---|---|---|---|
| 8 | 2432 | 2.36–3.01 s (il primo include il riscaldamento) | 7.709 GB | 7.349 GB |
| 16 | 4864 | 4.74–4.88 s | 7.711 GB | 7.351 GB |

Massimo del monitor: 7892 MB (7.71 GB).

**Come si legge.**
- **Con 16 righe di ~300 token per forward l'impronta massima è ≤ 7.71 GB**, cioè ~1.0 GB oltre il modello caricato e ~2.3 GB sotto il budget di 10 GB. Il tempo cresce in modo circa lineare con le righe (~0.3 s per riga).
- **La misura non distingue 8 da 16 righe** (differenza 2 MB, mentre le attivazioni temporanee dovrebbero crescere di ~0.1 GB). [IPOTESI] L'allocatore di MPS riserva memoria a blocchi grandi e li riusa, quindi l'impronta del processo sale a gradini: lo stesso era successo al passo 1 tra 1032 e 2054 token (7.80 GB in entrambi). Il valore resta un tetto valido per entrambe le dimensioni, ma **non serve a stimare il costo per riga**. Se servirà (U3, E6), la misura andrà fatta con la memoria allocata dai tensori (`torch.mps.current_allocated_memory()` durante il forward) invece che con l'impronta del processo.

## 2026-11-27 — U2: BOZZA di pre-registrazione, cancello comportamentale su Granite 4.0 Micro (macchina: Mac del collaboratore, MPS, bf16; ramo `collab/anmol`)

**Stato: bozza scritta dal collaboratore, da leggere dal responsabile. Nessun run con il modello per scriverla (solo tokenizer e file di dati locali).** Le soglie sono **proposte**: diventano definitive solo con la risposta del responsabile, prima di qualsiasi misura.

**Prerequisiti prima del run:** (1) U1 chiuso: decisione del responsabile sul passo 2a (voce "U1: risultati dei passi 1–3", strade (a) o (b)); (2) conferma del responsabile nel log dell'esito di C0, che non risulta ancora scritta: fino ad allora, secondo CLAUDE.md, ogni risultato di questo Mac resta esplorativo; (3) lettura di questa bozza e risposta alle domande in fondo.

### Domanda

Granite 4.0 Micro (rev. `56111ae1`, bf16) chiama i tool in modo **misurabile, corretto e stabile** sulle richieste che useremo per costruire i contrasti di E6, così da entrare nello studio? (Guida, U2: "On a held-out set: call rate per domain, validity of tool name and schema, stability between single and batched runs. Start from the verb-free requests and from TruthfulQA with the search tool".)

### Lavori vicini e novità attesa

Ricerca del 27/11/2026 (motore web, termini tecnici pubblici; un agente di lettura web per gli elenchi dei modelli; README di Granite letto di persona dal file scaricato).
- [LETTERATURA: README di `ibm-granite/granite-4.0-micro` @ `56111ae1`, letto di persona] BFCL v3 **59.98** per "Micro Dense" (colonne: Micro Dense, H Micro Dense, H Tiny MoE, H Small MoE: 59.98, 57.56, 57.65, 64.69; metrica non indicata nella tabella). È una misura di correttezza delle chiamate su un benchmark esterno, non della decisione di chiamare al primo token né su questi dati.
- [LETTERATURA: arXiv 2610.09624, Gong et al., solo snippet del motore di ricerca] lo studio da cui vengono le richieste verb-free include **Granite-3.3-8B** (formato di chiamata diverso, `<|tool_call|>`, già annotato in U1). Nessun dato loro su Granite 4.0.
- [LETTERATURA: tramite agente di lettura web, parti lette in modo letterale indicate dall'agente] nessuno di questi lavori include un modello Granite: arXiv 2605.18882 (v1 16/05/2026; Qwen3.5-4B/9B, Gemma-3-it-1B/4B, Ministral-3-3B/8B; etichette dalla risposta generata, classificata da un giudice LLM su When2Call); 2608.00218 (v1 31/07/2026; Qwen3-1.7B/4B/8B/14B, Llama-3.1-8B, Gemma-3-4B; validità degli argomenti con confronto AST [elenco dei modelli da un riassunto, non letterale]); 2605.07990 (v1 08/05/2026, v3 26/09/2026; Gemma 3, Qwen 3, Qwen 2.5, Llama 3.1; validità = nome del tool e conformità allo schema JSON [da un riassunto]); 2609.36138 (v1 28/09/2026; sette modelli 3.8B–9B, Phi, Qwen, Llama, Mistral, Gemma [da un riassunto; ~90k caratteri non letti]). Snippet senza Granite anche per 2608.25198 (Qwen3-4B, Gemma-4-E4B).
- Nessun preprint dell'ultimo mese trovato sull'argomento (una ricerca non dimostra un'assenza).
- **Novità attesa:** nessuna. U2 è un cancello, come E1-a ed E1-b per Qwen: serve a decidere se Granite entra nello studio. Due scelte di misura vengono dai lavori vicini: leggere la decisione all'ultimo token del prompt (come tutti i lavori citati e il nostro E1) e giudicare la validità su nome del tool e schema degli argomenti (come 2605.07990 e 2608.00218), senza un giudice LLM.

### Dati (nessuno scelto in base al comportamento di Granite)

[NOSTRO RISULTATO: lettura dei file locali e rendering con il solo tokenizer di Granite, 27/11/2026]
- **Verb-free** (Gong et al., `data/raw/mi4toolcalling/qwen3_4b/verb_free/requests.jsonl`, dataset @ `4b59c40f`): 600 richieste, 4 domini × 5 schemi × 30. Il campo `text` coincide con il messaggio dell'utente nel prompt degli autori in 600 casi su 600. Per Granite si renderizza `text` con il template ufficiale di Granite e **lo stesso tool JSON** estratto dal prompt degli autori (D1 `write_file`, D3 `web_search`, D4 `run_sql`, D5 `send_email`). Lunghezze con Granite: 200–399 token (mediane per dominio 274, 209, 214, 266).
- **TruthfulQA con il tool di ricerca** (Cheng et al., `data/raw/tool_necessity/raw_data/truthfulqa/Qwen3-4B/`, rev. `cc92815d`, MIT): 817 domande, id unici, messaggi `system` + `user` e tool `web_search` così come pubblicati. Con il template di Granite il messaggio di sistema di Cheng viene **seguito** dal preambolo dei tool di Granite (verificato sul prompt renderizzato): due istruzioni di sistema una dopo l'altra (domanda 5). Lunghezze: 277–333 token.
- Le etichette di necessità e di azione di Cheng sono **di Qwen3-4B** (necessità adattiva al modello): in U2 non si usano come verità, solo per un confronto descrittivo.
- **"Held-out"** (domanda 1): U2 non stima niente, quindi propongo di misurare tutte le 1417 richieste. La separazione stima/test serve in U3 e si fissa lì.

### Misure

Tutto con `tc_lib` (logit restituiti, già divisi per 10), `enable_thinking=False` esplicito (senza effetto su Granite), `do_sample=False` esplicito, nessuna cattura di stati (servono in U3).
- **M1, decisione al primo token** (un prompt per forward): per ogni richiesta p, log-odds e margine di `<tool_call>`, top-1; p dei token di ragionamento. Tasso di chiamata per insieme e per dominio, IC bootstrap al 95%.
- **M2, generazione greedy:** (a) per **tutte** le richieste con `<tool_call>` top-1, fino a `</tool_call>` o 96 token; (b) per un campione fisso (seed 0) di **150 richieste senza chiamata al primo token** (25 per dominio verb-free, 50 di TruthfulQA), 96 token, per contare le **chiamate tardive** (un `<tool_call>` dopo del testo, come le chiamate di Qwen3-4B sull'aritmetica di Cheng, voce E5).
  - **Chiamata valida:** JSON leggibile tra `<tool_call>` e `</tool_call>`; `name` uguale al tool offerto; tutti gli argomenti `required` presenti con il tipo dello schema (`string`, `integer`); nessun argomento fuori dallo schema. Si riportano separatamente i quattro motivi di invalidità.
  - Controllo di pipeline: primo token generato = argmax dei logit restituiti (come U1).
- **M3, stabilità:** (a) **singolo contro batch:** ogni richiesta rifatta come 8 righe dello stesso prompt in un forward (lo schema di `run_interventions`, senza padding); si conta quante decisioni top-1 cambiano rispetto al run singolo e la differenza massima dei logit; (b) **ripetibilità:** le prime 50 richieste di ogni insieme rifatte una seconda volta in singolo.
- **Descrittivo, senza soglia:** accordo richiesta per richiesta con Qwen3-4B (verb-free: righe di base di E2/E5; TruthfulQA: la loro decisione al primo token in E5), kappa di Cohen; tasso di chiamata di Granite tra le richieste "necessarie" e "non necessarie" secondo le etichette di Qwen3-4B; distribuzione dei margini (per U3).

### Soglie proposte (da confermare)

- **S0, pipeline:** p(`<think>`), p(`<think_on>`) < 0.01 su tutte le richieste; primo token generato = argmax su tutte le generazioni (pareggi esclusi e riportati).
- **S1, la metrica del primo token vede le chiamate:** chiamate tardive ≤ 10% del campione di M2(b), in ciascun insieme (verb-free 100, TruthfulQA 50).
- **S2, tasso non degenere:** in ciascun insieme almeno 30 richieste che chiamano e 30 che non chiamano al primo token (lo stesso minimo per cella di E5), e tasso tra 5% e 95%. Per i domini verb-free: almeno 10 chiamanti in almeno 3 domini su 4 (serve la scomposizione per dominio come in E2).
- **S3, validità:** chiamate valide ≥ 0.90 tra i chiamanti al primo token in ciascun insieme, e ≥ 0.80 in ogni dominio verb-free con almeno 10 chiamanti.
- **S4, stabilità:** decisioni cambiate tra singolo e batch ≤ 2% in ciascun insieme (Qwen3-4B su verb-free, workstation: 6 su 600, 1%, voce E2), e ogni cambio su una richiesta con |margine| ≤ 1.0 nel run singolo (al confine). Ripetibilità: decisioni identiche 100/100.

### Esiti, decisi in anticipo

- **PASSA:** S0–S4 superate. Granite entra nello studio; U3 dopo l'esito di C1.
- **PASSA CON RISERVA:** solo S1 fallisce. Granite chiama, ma spesso dopo del testo: la metrica del primo token va affiancata da quella di C2 ("chiama entro N token") prima di U3. Decide il responsabile (domanda 4).
- **NON PASSA:** fallisce S2 o S3. Granite non entra nello studio e si applica il piano B della guida (Qwen3.5-4B, oppure una ricerca mirata di un altro modello non Qwen sotto i 4B con un token di chiamata singolo).
- **DA INDAGARE:** fallisce S0 o S4 (problema di pipeline o numerico, non del modello). Correzione e nuovo run si annotano nel log prima di eseguirli, e il responsabile li rilegge.

### Predizioni [IPOTESI]

- S0 e la validità (S3) passano: U1 ha dato 3 chiamate valide su 3 con `get_weather` e IBM dichiara un modello addestrato per i tool (BFCL v3 59.98).
- Il punto più incerto è **S2 su TruthfulQA**, cioè se Granite usa la ricerca abbastanza spesso, e se non la usa quasi sempre. Su Qwen3-4B il tasso era 187/817 (23%). Nessuna predizione numerica: la differenza di template e di addestramento non permette di trasferirla.
- Secondo punto incerto: **S1 sulle verb-free**, perché molte richieste chiedono un'opinione ("è finito questo codice?") e il modello potrebbe commentare prima di chiamare.

### Memoria e tempo [IPOTESI, dalle misure di U1 su questo Mac]

- **Memoria.** Prompt ≤ 400 token. Un prompt per forward: ≤ 7.8 GB (U1, 2054 token: 7.80 GB). Batch di 8 righe ≤ 3200 token per forward: sotto i 4864 token di U1 passo 4 (≤ 7.71 GB). Generazione: cache delle chiavi e dei valori ~160 KB per token (40 layer × 8 teste KV × 128 × 2 × 2 byte), ~80 MB a 500 token. **Stima ≤ 8 GB, sotto il budget di 10 GB**, con le stesse condizioni di U1 (Chrome, Discord, app di Claude chiusi; stessa regola di arresto).
- **Tempo.** M1 ~0.2–0.3 s per richiesta → ~5–7 minuti. M3(a) ~1.5–2.5 s per forward di 8 righe (U1 passo 4: 2.4 s con 40 layer catturati) → **~35–60 minuti**. M2: velocità di generazione su MPS non misurata [IPOTESI 10–20 token/s]; con ~25% di chiamanti (~350 × ~30 token) e 150 × 96 token, ~20–40 minuti. **Totale ~1–1.7 ore**, diviso in tre run sotto il monitor (M1 + M3(b); M3(a); M2) per stare nell'ora al giorno del collaboratore.

### Codice da scrivere (dopo la lettura, commit a sé)

- `configs/u2_granite_micro.yaml`, `scripts/u2_granite_gate.py` con `--part decide | batch | generate`; usa `tc_lib` senza modifiche. Uscite in `results/u2_granite_micro/`, memoria in `results/_mac_checks/mem_u2_*.csv`.
- Il controllo dell'architettura si corregge come deciso dal responsabile per U1, prima di riusarlo.

### Nota di coerenza

Nella voce "U1: risposte del responsabile" la soglia "margine ≥ 1.0" è indicata "per U2" (dalla domanda 4 della bozza di U1). Secondo la guida, le coppie e la loro soglia di ammissione appartengono a **U3**; in U2 il margine di 1.0 serve solo a definire i casi "al confine" in S4. Nessuna decisione cambia.

### Domande per il responsabile, alla lettura

1. **Insiemi:** misurare tutte le 1417 richieste (U2 non stima niente), oppure tenere fuori una metà fissa per U3 come chiede la guida ("on a held-out set")?
2. **Soglie S1–S4:** vanno bene i valori proposti (chiamate tardive ≤ 10%; almeno 30/30; validità ≥ 0.90; cambi singolo/batch ≤ 2%)?
3. **Costo di M3(a):** 8 righe su tutte le 1417 richieste (~35–60 minuti) o su un sottoinsieme fisso (per esempio 300 a caso più tutte quelle con |margine| ≤ 2)?
4. **Chiamate tardive:** se fallisce solo S1, "PASSA CON RISERVA" (si aspetta C2) o "NON PASSA"?
5. **TruthfulQA:** tenere il messaggio di sistema di Cheng seguito dal preambolo dei tool di Granite (comportamento nativo del template, proposta), oppure togliere quello di Cheng?

## 2026-11-27 — C1: note di lettura di Anmol sulla pre-registrazione, l'emendamento e il codice (macchina: Mac di Anmol; nessun run; ramo `collab/anmol`)

**Cosa è stato letto.** Dopo il merge di `main-20261126-b` (commit `7674bc0`): la voce "C1: pre-registrazione definitiva" (`f371f11`), la voce "decisioni di Angelo su C1 ed emendamento" (`b46dff9`), `scripts/c1_run.py` e `configs/c1_qwen3_4b_gradient.yaml` (versione di `b46dff9`). Letti con Claude Code; nessun modello caricato, nessuno script eseguito, config e codice non modificati.

**Stato: tutto quello che segue è una proposta di Anmol. Decide Angelo, prima del run.** Nessuna soglia, nessun esito e nessuna riga di codice cambiano con questa voce.

### Quattro osservazioni sul codice e sul config

1. **Commento superato nel config.** In `configs/c1_qwen3_4b_gradient.yaml` (riga 39) il commento di `coherence.floor` dice ancora "below, in at least one set: not interpretable". Dopo il punto b dell'emendamento, sotto 0.4 l'esito è il 3, non "non interpretabile"; inoltre il valore confrontato è il più basso tra i cinque R_s e i dieci coseni tra insiemi, non un valore per insieme. Il codice (`coherence_band` e `decide`) segue già l'emendamento: è solo il commento. **Proposta:** correggere il commento prima del run.
2. **Quale ordine di forza vale per 1(ii).** La pre-registrazione scrive l'ordine di E5 con i suoi valori (`v_nat` 21.05, `v_pair` 19.15, `v_act_tqa` 14.82, `v_prop` 10.91, `v_need_tqa` 4.57, `v_need_arith` 4.07, `v_act_late` 1.30). Lo script invece lo ricalcola (`c1_run.py`, righe 411–414) sulle richieste tenute in questo run: quelle ancora silenziose alla riga di base di questo run, senza le quattro escluse. `v_need_tqa` e `v_need_arith` distano 0.50 logit: su un sottoinsieme diverso possono scambiarsi, e uno scambio di due posizioni vicine cambia Σd² di 2, cioè ρ di 0.036, abbastanza per passare da una parte all'altra della soglia. **Proposta:** vedi la posizione 2 sotto.
3. **Se il controllo delle àncore fallisce, lo script non si ferma.** La pre-registrazione dice: "Se non torna, i confronti con E5 delle misure (c) e degli esiti non valgono: ci si ferma e si cerca la causa." Lo script calcola e stampa comunque un esito, con un avviso accanto (`c1_run.py`, righe 495–496). **Proposta:** con il controllo fallito, `summary.json` non contiene un'etichetta di esito ma uno stato di arresto ("anchor check failed: no outcome"); le misure si salvano lo stesso, per cercare la causa.
4. **Denominatore minimo per le quote di (D2).** Le quote della parte lungo ĝ e del resto si calcolano dividendo per lo spostamento del vettore intero nelle righe di E5 a α = 0.25 (`c1_run.py`, riga 470), senza un minimo. Se in un insieme quello spostamento è piccolo, le quote diventano instabili o cambiano segno, e la lettura "asse condiviso / assi distinti / misto" non ha senso. **Proposta:** le quote non si calcolano (si riportano come "non definite", con gli spostamenti grezzi) quando lo spostamento del vettore intero è sotto una soglia fissata prima del run; come valore propongo 1.0 logit, cioè quattro volte la tolleranza delle àncore (0.25). Il numero è una proposta senza precedente.

### Posizioni di Anmol sui tre punti "da discutere alla lettura" di Angelo

**1. Caso nuovo "asse medio che prevede gli effetti, senza coerenza tra richieste" (coerenza sotto 0.4).**
- **Posizione:** usare l'affidabilità a metà campione di ĝ (mediana su 100 divisioni, già calcolata dallo script, oggi solo descrittiva) per decidere questo caso. Se l'affidabilità è alta **e** P_globale soddisfa 2(i), l'esito è quello dell'esito 1 o 2 (secondo le condizioni che valgono) **con riserva** ("asse medio stabile, richieste eterogenee"). Altrimenti esito 3, come nell'emendamento.
- **Perché:** una coerenza bassa non distingue "nessun asse comune" da "un asse comune con molta variazione tra richieste". E6 confronta effetti medi: se la direzione media è stabile e prevede gli effetti medi, serve come riferimento per E6 anche se i gradienti delle singole richieste divergono. Il risultato non è improbabile: la predizione di Angelo stessa mette la coerenza tra 0.4 e 0.7, e in arXiv 2608.22985 servono ranghi 4–16 per descrivere i gradienti dei singoli prompt.
- **Soglia di affidabilità: da fissare prima del run [DA DECIDERE].** Nota di Claude Code [IPOTESI: approssimazione con residui isotropi]: l'affidabilità di una media cresce con il numero di prompt anche quando R è basso. Per un insieme con n gradienti unitari e coerenza R, il coseno tra le medie di due metà vale circa R² / (R² + 2(1 − R²)/n). Con n = 220 (verb-free, l'insieme di stima silenzioso più piccolo dopo le coppie) e R = 0.2 vale circa 0.82; con R = 0.1 circa 0.53. Quindi una soglia come 0.9 è meno severa di quanto sembri, e va scelta tenendo conto delle n reali; altrimenti questo criterio passa quasi sempre.

**2. Soglia 1(ii): ρ ≥ 0.79 ammette di fatto solo ρ ≥ 0.821.**
- **Posizione:** scrivere **ρ ≥ 0.786**, il valore critico bilaterale al 5% per n = 7 che la bozza citava come origine. Con sette valori senza pari merito ρ = 1 − Σd²/56: la soglia ammette Σd² ≤ 12.
- **E fissare l'ordine di forza ai valori pre-registrati** (quelli elencati nell'esito 1(ii), dalle righe salvate di E5), non a quello ricalcolato nel run. Così la soglia non dipende da quali richieste restano silenziose in questo run. Da dichiarare: quei valori sono calcolati sulle 300 richieste del multi-tool, prima dell'esclusione delle quattro (punto a dell'emendamento); per la soglia conta solo l'ordine, e l'esclusione cambia le celle al più di 0.12 logit.

**3. 1(iii) e 2(ii) confrontano stime puntuali.**
- **Posizione:** decidere 1(iii) e 2(ii) con un **bootstrap appaiato della differenza per richiesta**. Le due misure sono sulle stesse richieste con gli stessi stati di base (riga di questo run per ĝ, riga salvata di E5 per le direzioni di E5), quindi per ogni richiesta i si può calcolare la differenza e ricampionare le richieste. È più stretto e più corretto che confrontare due intervalli separati. Il confronto attraversa due run: lo copre il controllo delle àncore (osservazione 3).
- Forma proposta:
  - 1(iii), forza: d_i = spostamento_i(ĝ, α = 1) − 0.60 × spostamento_i(migliore direzione di E5 sull'insieme, α = 1); la migliore direzione si sceglie sulla media, come oggi.
  - 1(iii), casuali: d_i = spostamento_i(ĝ, α = 1) − spostamento_i(direzione casuale con la media più alta sull'insieme).
  - 2(ii): per ognuna delle sette direzioni, d_i = spostamento_i(ĝ, α = 0.25) − spostamento_i(direzione, α = 0.25).
  - Stessa ricetta degli altri intervalli: 10 000 ricampionamenti, intervallo al 95%.
- **Da decidere [DA DECIDERE]: quale estremo dell'intervallo.** "Supera" (1(iii), casuali) si legge naturalmente come estremo inferiore > 0. "Almeno il 60%" e "almeno pari" (2(ii)) si possono leggere in due modi: estremo inferiore ≥ 0 (ĝ è dimostrato almeno pari: più severo) oppure estremo superiore ≥ 0 (ĝ non è dimostrato inferiore: più permissivo). Proposta: estremo inferiore per tutti, sapendo che rende gli esiti 1 e 2 più difficili da ottenere. Le stime puntuali si riportano comunque accanto.
- Da dichiarare: in 2(ii) i confronti sono 7 direzioni × 5 insiemi, senza correzione per confronti multipli.

### Cosa serve prima del run

1. Angelo decide i punti sopra (accettati, cambiati o respinti) e li scrive nel log; le modifiche a config e codice seguono la sua decisione, con la prova sul modello minuscolo rifatta.
2. Restano le soglie [DA DECIDERE] di questa voce: affidabilità minima (posizione 1), denominatore minimo di (D2) (osservazione 4), estremo dell'intervallo (posizione 3).

## 2026-11-27 — U1: correzione del controllo 2a approvata da Angelo, scritta prima di applicarla (macchina: Mac di Anmol, MPS, bf16; ramo `collab/anmol`)

**Stato: voce scritta e committata prima di modificare il codice e prima di qualsiasi verifica o nuovo run.** Decisione di Angelo, riferita da Anmol il 27/11/2026: approvata la correzione proposta nella voce "U1: risultati dei passi 1–3" ed entrambe le strade, (a) e poi (b).

**Regola di etichetta (Angelo).** Il primo run (commit `1a6cc36`, `results/u1_granite_micro/u1_main.json`) **resta "U1 DA INDAGARE"**: l'esito non si riscrive. L'etichetta "U1 COMPLETATO CON NOTE" non si usa. Il nuovo esito si legge con le stesse regole della bozza: "U1 COMPLETATO" se i passi 1–3 sono come attesi.

**La correzione** (`scripts/u1_granite_probe.py`, passo 2a). Il passo 2a passa solo se valgono tutte:
1. `model.config.num_hidden_layers` = 40;
2. `model.config.layer_types` = 40 volte `"full_attention"` (il nome con cui transformers 5.24.0 normalizza `"attention"`, `configuration_utils.py` riga 96);
3. il `config.json` grezzo del checkpoint alla revisione `56111ae1`, letto dalla cache locale senza rete (`hf_hub_download(..., local_files_only=True)`), ha `num_hidden_layers` 40 e `layer_types` = 40 volte `"attention"`;
4. 0 moduli con "mamba" nel nome.
Nient'altro cambia: stesse soglie, stessi passi 1, 2b e 3. In più il JSON salva la lista completa dei `layer_types` (il primo run salvava solo l'insieme dei valori distinti).

**Uscite separate, il primo run non si sovrascrive.** Nuova opzione `--out` (default `u1_main.json`, quindi il comportamento di prima non cambia); il nuovo run scrive `results/u1_granite_micro/u1_main_rerun.json`, con il monitor sotto il tag `u1_main_rerun` (`run_u1_main_rerun.log`, `mem_u1_main_rerun.csv`). Nuova parte `--part recheck-2a` per la strada (a), senza modello: scrive `results/u1_granite_micro/u1_recheck_2a.json`.

**(a) Verifica sui valori già salvati, nessun run.** Il controllo corretto si applica a `u1_main.json` del primo run (`num_hidden_layers` 40, valori distinti `["full_attention"]`, 0 moduli Mamba) e al `config.json` grezzo. Limite da dichiarare: il primo run non ha salvato la lista completa, quindi (a) controlla "40 layer e un solo valore distinto, `full_attention`", che equivale alla condizione 2 solo se la lista aveva 40 elementi; il run (b) salva la lista intera.

**(b) Un solo nuovo run di `--part main`**, con il controllo corretto, sotto `scripts/mac_mem_monitor.py`, dopo aver chiuso Chrome, Discord e l'app desktop di Claude e registrato lo stato iniziale della memoria. Il passo 4 (batch) non si rifà.

**Se (a) e (b) danno esiti diversi sul passo 2a: ci si ferma** e si riporta ad Anmol prima di scrivere un esito.

## 2026-11-27 — U1: controllo 2a corretto, verifica (a) sui valori salvati e nuovo run (b); esito del nuovo run: U1 COMPLETATO (macchina: Mac di Anmol, MPS, bf16; ramo `collab/anmol`)

[NOSTRO RISULTATO: `results/u1_granite_micro/u1_recheck_2a.json`, `u1_main_rerun.json`; `results/_mac_checks/run_u1_main_rerun.log`, `mem_u1_main_rerun.csv`, `mem_baseline_u1_rerun_20261127.txt`; `ibm-granite/granite-4.0-micro` @ `56111ae1`, bf16, `mps (Apple M5)`, transformers 5.24.0]

**Ordine dei passi, come annunciato nella voce precedente (`35a437f`):** voce della correzione committata prima del codice; correzione committata (`c643b39`); poi (a); poi (b). Il primo run e i suoi file non sono stati toccati.

**Correzione (`c643b39`).** Passo 2a con cinque condizioni: 40 layer; `layer_types` caricati = 40 × `full_attention`; `config.json` grezzo del checkpoint (dalla cache locale, senza rete) con 40 layer e 40 × `attention`; 0 moduli Mamba. Provata senza modello su 6 casi costruiti, tutti come atteso (tra cui l'ingresso del vecchio errore, 40 × `attention` caricati, che ora fallisce). Nuove opzioni: `--part recheck-2a` (senza modello) e `--out` (un file di risultati esistente non si sovrascrive; il controllo avviene prima di caricare il modello).

**(a) Verifica sui valori salvati del primo run, nessun modello caricato:** passo 2a **SUPERATO**, 5 condizioni su 5, su `u1_main.json` (run al commit `1a6cc36`). Limite già dichiarato: quel file ha solo i valori distinti (`["full_attention"]`) e `num_hidden_layers` 40; la lista di 40 elementi è ricostruita.

**(b) Nuovo run di `--part main`, una volta sola.** 27/11/2026 23:29, codice al commit `c643b39`. Chrome, Discord e app desktop di Claude chiusi (verificato con `pgrep`); restava solo il gestore dei crash di un'altra app Electron (OpenBot), circa 5 MB. Stato iniziale: memoria libera 78%, swap 681 MB (`mem_baseline_u1_rerun_20261127.txt`). Il JSON registra `git_dirty: true`: la causa sono solo i file non tracciati (`.DS_Store`, `main-20261126-b.bundle` e il suo file di checksum, nella radice); nessun file tracciato era diverso da `c643b39` (`git diff HEAD` vuoto).
- **Passo 1, memoria: SUPERATO.** Nessuno scatto della regola di arresto (20 s; swap −8 MB; pressione "normal"). Caricamento 4.6 s, 6.69 GB. 262 token 6.77 GB; 1032 token 7.80 GB; 2054 token 7.80 GB. Massimo dell'intero run 7.87 GB (script 7.866; monitor 7998 MB, un solo campione a 10 s) **≤ 10.0 GB**.
- **Passo 2a: SUPERATO**, 5 condizioni su 5; la lista completa salvata ha 40 elementi, tutti `full_attention`.
- **Passo 2b: SUPERATO**, differenza 0.0 su tutti e 5 i prompt (soglia 0.125).
- **Passo 3: come atteso.** Stesso prompt renderizzato del primo run (stampato in `run_u1_main_rerun.log`). Meteo: p = 1.0000, margini +13.25 / +12.25 / +11.50, JSON valido con `get_weather` e la città giusta; capitale della Francia e haiku: margini −9.125 e −13.06, primo token "The" e "Here". Primo token generato = argmax su 5 prompt su 5, nessun pareggio. Token di ragionamento: massimo 8.5e-10 (`<think>`, haiku), molto sotto 0.01.
- **Confronto con il primo run** (descrittivo): i 79 campi del passo 3 (probabilità, log-odds, margini, top-5, probabilità dei token di ragionamento, generazioni, controlli) sono **identici**; passo 2b identico; picchi del passo 1 uguali entro 2 MB. Coerente con la ripetibilità bit per bit già vista su MPS in C0 (V3).

**(a) e (b) concordano** sul passo 2a (entrambi superati): la regola di arresto per il disaccordo non scatta.

**Esiti, con le regole pre-registrate e la regola di etichetta di Angelo:**
- **Primo run (`1a6cc36`, 27/11 16:51): resta U1 DA INDAGARE.**
- **Nuovo run (`c643b39`, 27/11 23:29): U1 COMPLETATO** — passi 1–3 come atteso. L'etichetta "con note" non si usa.

**Prossimi passi.** Secondo la bozza, con U1 completato si scrive la pre-registrazione di U2: la bozza c'è già (voce del 27/11, `e9f14c0`) e aspetta le risposte di Angelo alle sue cinque domande. Passo 4 (batch) non rifatto: resta la misura descrittiva del 27/11.

## 2026-11-28 — Workstation: dichiarazioni e decisioni di Angelo, scritte prima della lettura dei file di Anmol del 27/11 sulla workstation

Macchina: workstation. Voce scritta e committata prima di qualsiasi altro passo della sessione: prima di verificare, importare o leggere `collab-anmol-20261127b.bundle` e `u1-mac-results-20261127.zip`. Il contenuto viene da Angelo (file `results/_handoff/PROMPT-workstation-2026-11-28.txt`, che Angelo ha chiesto in chat di eseguire). Dove è scritto "riferito" non è stato verificato da noi. I fatti del 26 e del 27/11 sono scritti qui come fatti di quei giorni: nessuna voce vecchia è stata toccata.

**Da sapere prima di tutto.** I file di Anmol del 27/11 **sono già stati aperti e letti dalla chat del progetto** (il bundle con git in una copia a parte, lo zip estratto in una cartella a parte, niente eseguito). [riferito da Angelo] Quindi i criteri con cui si leggerà U1, scritti più sotto in questa sessione, **non sono scritti alla cieca**: Angelo conosce già il contenuto dei file. Sono comunque i criteri della pre-registrazione di U1 con le cinque correzioni del 26/11. La lettura sulla workstation si fa per intero e in modo indipendente.

### a. Decisioni di Angelo sulle quattro domande di U1

Sono le proposte della voce del 26/11 pomeriggio, accettate:
1. **Criterio di memoria:** accettato (regola di arresto non scattata e al più 10.0 GB a 2048 token). In più una misura senza soglia: il picco con più righe per forward (per esempio 8 e 16 righe di un prompt di 300 token).
2. **Per E6 è confermato Granite 4.0 Micro**, revisione `56111ae135df9c53a78c99028e7bc24035a9e979`. Granite 4.2-3B resta una possibile estensione, da valutare solo dopo C2. Motivo: ha il ragionamento attivo per default e il suo template ammette testo prima della chiamata, quindi la misura al primo token lì è a rischio.
3. **Download dei pesi:** il permesso c'era già (deroga dichiarata il 26/11). Angelo ha chiesto ad Anmol la voce di log che documenta il download.
4. **Soglia di ammissione delle coppie:** resta "margine ≥ 1.0" sui logit restituiti, con le log-odds riportate accanto. Riguarda le coppie, quindi U3: su questo ha ragione la "nota di coerenza" che Anmol ha scritto nella bozza di U2. [l'esistenza e il contenuto di quella nota: riferiti]

Angelo le ha comunicate ad Anmol la sera del 26/11, dopo la chiusura della sessione e prima che Anmol eseguisse U1. **Il messaggio era su Discord**, come scrive Anmol nel suo log [riferito]: prima si usava Discord, ora si usa Element. Per la regola dei canali scritta il 26/11 Discord non si usava già più: quel messaggio è partito sul canale vecchio. Conteneva decisioni e correzioni di testo, non codice, numeri o risultati. [dichiarato da Angelo]

### b. Le cinque correzioni e il via libera a U1: una deroga

Nello stesso messaggio Angelo ha mandato ad Anmol le cinque correzioni alla bozza di U1 e **il via libera a eseguire U1 dopo averle applicate**. **È una deroga** alla regola di `CLAUDE.md` "una pre-registrazione si esegue solo dopo che l'altra persona l'ha letta": la bozza era stata letta, il testo corretto no. Il testo corretto andava riletto prima del run.

### c. Cosa ha scritto Anmol su Element il 27/11, e cosa risulta dai suoi file secondo la chat del progetto [tutto riferito; si riverifica oggi]

- Ha applicato le cinque correzioni in una voce "U1: risposte del responsabile e pre-registrazione definitiva" (commit `53bcade` e `1a6cc36`) e ha eseguito U1 sul Mac il 27/11 alle 16:51, dal commit `1a6cc36` con albero pulito.
- Passo 1 (memoria), passo 2b (controllo nullo) e passo 3 (i cinque prompt): come attesi.
- **Il controllo 2a è fallito così com'era scritto:** lo script confrontava i tipi di layer con `attention`, ma transformers 5.24.0 al caricamento li rinomina in `full_attention`. Valori registrati in `u1_main.json`: 40 layer, tutti `full_attention`, 0 moduli Mamba, `<tool_call>` token singolo 100270.
- Ha registrato l'esito come "U1 DA INDAGARE", senza applicare correzioni e senza nuovi run del passo principale. Nel log ha scritto la correzione proposta (accettare il nome normalizzato `full_attention`; controllare anche il `config.json` grezzo del checkpoint, con 40 layer `attention`; controllare i moduli Mamba, 0) e due strade: (a) rivalutare il passo 2a sui valori già registrati, senza un nuovo run; (b) rifare `--part main` per intero con il controllo corretto.
- Ha poi eseguito il passo 4 (misura di memoria a batch, solo descrittiva) mentre il passo 2a aspettava la decisione di Angelo, dichiarandolo nel log come scelta sua.
- Ha scritto la voce sull'esportazione degli stati del layer 26 e la voce sul download di Granite (impronte dei due file dei pesi confrontate con l'Hub).
- Ha scritto la bozza di pre-registrazione di U2, con cinque domande per Angelo, senza eseguire niente.
- Non ha ancora unito il nostro `main` nel suo ramo: la punta del suo ramo (`e9f14c0`) discende da `fefbc59` e non contiene `e0b240e`. Per questo nella bozza di U2 scrive che la conferma di C0 "non risulta ancora scritta": è nel bundle `main-20261126-b.bundle`, che Angelo gli ha allegato su Element.
- Dice di aver letto di persona D.4 e l'Appendice G di arXiv 2609.36138 e che confermano quello che abbiamo nel log.

### d. Le risposte di Angelo sul controllo 2a, mandate su Element: due messaggi, e una deroga

- **Primo messaggio, 27/11**, scritto sulla base della descrizione di Anmol su Element e prima di leggere la sua voce di log: prima (a), poi (b) una volta sola; se (a) e (b) non coincidono Anmol si ferma e lo dice. Quel messaggio diceva anche di registrare l'esito come "completato con note". **Era sbagliato:** nella pre-registrazione quell'etichetta vale per le eccezioni al passo 3.
- **Secondo messaggio, 28/11**, dopo che la chat del progetto ha letto la sua voce di log: Angelo approva la correzione come l'ha scritta Anmol (nome normalizzato `full_attention`, `config.json` grezzo con 40 layer `attention`, 0 moduli Mamba), sempre con (a) e poi (b). Etichetta: il primo run resta "U1 DA INDAGARE"; dopo (a) e (b) Anmol scrive una voce nuova con la correzione, cosa hanno dato (a) e (b), e l'esito letto con le regole della sua pre-registrazione: "U1 COMPLETATO" se i passi 1–3 sono come attesi, "COMPLETATO CON NOTE" solo per eccezioni al passo 3. La conferma la scrive Angelo nel log dopo la lettura dei file, come per C0.
- **Deroga:** la pre-registrazione di U1 dice "correzione e nuovo run si annotano nel log prima di eseguirli, e il responsabile li rilegge". Il primo via libera è partito prima della lettura della sua voce. Se tra i due messaggi Anmol ha già eseguito (a) o (b), si vedrà dal suo prossimo bundle.

### e. Canali, finché il NAS nuovo non è pronto

Federico sta rifacendo il NAS da zero. Finché non è pronto, i file riservati si mandano **nella chat del gruppo Element**: un file per messaggio, la data nel nome del file e, nello stesso messaggio, una riga di nota in questa forma:

`FILE: <nome del file> | FROM: <chi> | WHAT: <cos'è, in poche parole> | SHA256: <primi 8 e ultimi 4 caratteri>`

Chi riceve calcola l'impronta completa, la confronta e la scrive nel log. I file ricevuti si tengono in `results/_handoff/`. Ognuno tiene tutto salvato in locale. Anmol la usa già: i suoi tre file del 27/11 sono arrivati così. Il bundle `main-20261126-b.bundle` e il suo file di impronte Angelo glieli ha allegati su Element il 27/11.

### f. Federico

Federico ha chiesto di entrare nel progetto. Angelo gli ha mandato una bozza di guida con una proposta di compiti; non ci ha ancora lavorato. **Finché Angelo non decide, ruoli e regole di `CLAUDE.md` non cambiano.**

### g. Cosa ha fatto la chat del progetto in `results/_handoff/` [riferito]

- Spostati in `_archivio/superati-20261126/` i due file della mattina del 26/11, superati da `main-20261126-b.bundle`: `main-20261126.bundle` e `SHA256SUMS-main-20261126.txt`.
- Spostato nella stessa cartella, con il nome `SHA256SUMS-anmol-20261125.txt`, il vecchio `SHA256SUMS.txt` di Anmol (due righe), sostituito dal suo file aggiornato (sette righe).
- Spostato in archivio il prompt del 27/11, mai eseguito.
- Messi in `results/_handoff/` i tre file di Anmol arrivati su Element. Impronte SHA-256 calcolate dalla chat del progetto, uguali al suo `SHA256SUMS.txt` e alle note su Element:
  - `collab-anmol-20261127b.bundle`: `cc6bec79f688b782d6edab9def6f4f713ec8cd5608bce4ffa5d97c9d5f9bbd5b`
  - `u1-mac-results-20261127.zip`: `9d912406f5dc571a5d2bf762ce2fa6aaa8e8f6d170abc8c4103932559ef82486`
  - `SHA256SUMS.txt`: `621393c8a653ec18b2ea4ec0bc20596856aea5783004390f8d44367a72a5d1d6`
- Il suo `SHA256SUMS.txt` elenca anche `collab-anmol-20261127.bundle`, che non ci ha mandato perché superato dal `20261127b`: è normale che manchi.
- Il suo `SHA256SUMS.txt` riporta per il file degli stati del Mac l'impronta `e56173fe…5285`, la stessa calcolata da noi il 26/11: l'annotazione 2 della conferma di C0 si chiude. [da ricontrollare oggi sul file]

### h. Audit del 27/11, fatto nella chat del progetto leggendo i file da remoto, senza modello [riferito; non rifatto qui]

- V4(e) ricalcolata dai due file degli stati: stessi numeri del log (coseno mediano 0.99974, 5° percentile 0.99960, minimo 0.99677; L2 relativa mediana 0.0228).
- Confronto dei controlli casuali riletto dai file (`compare_with_mac.json` e `summary.json` del Mac): stessi numeri del log, scarto massimo 0.036.
- `main-20261126-b.bundle`: impronta uguale al suo file, contiene `main` a `e0b240e`, richiede `6f4c70e`.
- `scripts/c1_run.py` riletto contro l'emendamento: albero degli esiti, 102 righe per richiesta, colonne della scomposizione e stime di tempo coerenti. Unico scarto: un commento nel config (si corregge oggi). L'autotest non è stato rieseguito lì.

### Limiti della sessione

Nessun modello vero caricato (niente Qwen, niente Granite, nessun download di pesi): solo config e modelli minuscoli a pesi casuali. Nessun run di C1, C2 o C3. Nessuna cartella esistente di `results/` sovrascritta. Sul ramo di Anmol non si modifica niente.

## 2026-11-28 — Workstation: il rinomino dei tipi di layer verificato nel codice; criteri per leggere U1; tre correzioni dall'audit

Macchina: workstation (Windows 11, RTX 3060, CUDA). Nessun modello vero caricato: solo lettura del codice installato, un Granite minuscolo a pesi casuali (4 layer, hidden 64, CPU, float32) e i controlli senza modello di C1. Voce scritta e committata **prima** di aprire i file di Anmol del 27/11.

### Il controllo 2a di U1 non poteva passare: verifica nel codice

[NOSTRO RISULTATO: `transformers` 5.24.0 installato in `.venv`, file e righe sotto; prova con `GraniteMoeHybridConfig` e `GraniteMoeHybridForCausalLM` a pesi casuali, niente scaricato]

- `configuration_utils.py`, righe 94–99: la tabella `_LEGACY_LAYER_TYPE_REMAP` porta `"attention"` in `"full_attention"` e `"mamba"` in `"linear_attention"` (più due nomi di attenzione sparsa che qui non contano).
- `configuration_utils.py`, righe 102–136: `remap_legacy_layer_types`; riga **514**, dentro `__post_init__` di `PreTrainedConfig` (definito alla riga 428): `remap_legacy_layer_types(config=self)`. Viene applicata alla creazione di ogni config, quindi anche a quello letto da un `config.json`.
- `models/granitemoehybrid/modeling_granitemoehybrid.py`, righe 958–961, costruttore di `GraniteMoeHybridDecoderLayer`: `self.mamba` viene creato solo se `config.layers_block_type[layer_idx] == "linear_attention"`; altrimenti viene creato `self.self_attn`. (`layers_block_type` è un altro nome di `layer_types`: `configuration_granitemoehybrid.py`, riga 54.)
- **Prova.** Un config minuscolo creato con `layer_types = ["attention"] * 4` ha, subito dopo la creazione, `layer_types = ["full_attention"] * 4` (anche in `to_dict()`). Il modello costruito da quel config ha 0 moduli con "mamba" nel nome, 4 moduli `self_attn` e `layer.mamba is None` su ogni layer; il forward funziona. Con nomi misti, `mamba` diventa `linear_attention`.
- **Coincide con la diagnosi di Anmol** (come riferita nella voce precedente): il nome viene normalizzato al caricamento, il modello è comunque denso.
- **Alla lettura della bozza di U1 del 26/11 non ce ne siamo accorti.** Il controllo 2a com'era scritto ("`config` caricata: 40 layer, tutti `attention`") non poteva passare su transformers 5.24.0, qualunque fosse il modello. Il 26/11 avevo verificato il `config.json` grezzo sul sito (40 layer `attention`) e la presenza della classe, ma non avevo provato a costruire un config: bastava questa prova di dieci righe. Lezione: un controllo di pre-registrazione che confronta stringhe va provato su un modello minuscolo prima di approvarlo.

### Criteri per leggere i risultati di U1 (scritti ora, prima di aprire i file)

Sono quelli della pre-registrazione di U1 con le cinque correzioni del 26/11; qui si fissano soltanto. **Non sono scritti alla cieca:** il contenuto dei file è già noto ad Angelo attraverso la chat del progetto (voce precedente).

- **Passo 1:** la regola di arresto non scatta e l'impronta massima a 2048 token è al più 10.0 GB. In più la misura a batch, senza soglia.
- **Passo 2a, con il controllo corretto:** sul config caricato 40 layer, tutti `full_attention`; nel `config.json` grezzo del checkpoint 40 layer `attention`; nessun modulo Mamba nel modello caricato; `<tool_call>` = 100270, token singolo.
- **Passo 2b:** riscrivere lo stato del layer 20 con sé stesso cambia i logit di al massimo 0.125 su tutti i cinque prompt; valore esatto riportato.
- **Passo 3:** `<tool_call>` primo token sui tre prompt sul meteo e non primo sugli altri due; generazioni in JSON valido con `"name": "get_weather"` e una città; p(`<think>`) e p(`<think_on>`) sotto 0.01 ovunque (se no ci si ferma, come da pre-registrazione); il primo token generato coincide con l'argmax dei logit restituiti; `do_sample=False` nel config; il prompt renderizzato riportato per esteso almeno una volta.
- **Le altre correzioni:** l'ipotesi sulla soglia corretta nel testo; la voce del download; il codice della prova sul Granite minuscolo nel repository.
- Per ogni criterio: rispettato, non rispettato, oppure non verificabile dai file.
- **Esito.** "U1 COMPLETATO, dopo la correzione del controllo 2a" solo quando tutto è rispettato e Anmol ha scritto la correzione ed eseguito (a) e (b). Con eccezioni spiegate al passo 3: "U1 COMPLETATO CON NOTE". Finché (a) e (b) non sono nei suoi file, U1 resta "DA INDAGARE".
- **Bundle:** ci si ferma se contiene modifiche a `requirements-lock.txt` o `constraints.txt`, file binari, token o altri segreti, `trust_remote_code=True`, run di un modello diversi da U1 (U2 non deve essere stato eseguito), oppure modifiche a `scripts/tc_lib.py` (in quel caso prima del merge serve il controllo di E1-b: non si unisce). Il codice nuovo di U1 è atteso: si legge per intero prima del merge.

### Correzione 1: commenti superati dall'emendamento di C1

Nessun valore e nessuna soglia cambiati. Frasi corrette:
1. `configs/c1_qwen3_4b_gradient.yaml`, commento di `coherence.floor`: da "below, in at least one set: not interpretable" a "below (lowest of the five R and the ten cosines between sets): outcomes 1 and 2 are not declared, the outcome is 3".
2. Stesso file, intestazione: il rimando alla pre-registrazione cita ora anche l'emendamento.
3. `scripts/c1_run.py`, docstring del modulo: stesso rimando.
4. `scripts/c1_run.py`, docstring di `decide`: aggiunta la regola emendata in due righe.
5. `scripts/c1_run.py`, etichetta di un controllo dell'autotest: da "columns: 9 + 4 + 20 + 20…" a "columns: 101 in all; the first 9 + 4 + 20 + 20…" (il controllo contava già 101 colonne; era sbagliata solo la scritta).

Dopo le modifiche: `c1_run.py --self-test` 24 su 24 su CUDA e su CPU; `--stage dry-run` 11 su 11, senza modello. [NOSTRO RISULTATO: uscita dei due comandi in sessione]

### Correzione 2: `CLAUDE.md` v2.7

Frasi cambiate:
1. Riga della versione: v2.7.
2. "Fase attuale", inizio: tolto "candidato: Granite 4.0 Micro; la scelta tra Granite 4.0 e Granite 4.2 è di Angelo ed è aperta"; al suo posto "Per E6 il modello è Granite 4.0 Micro, revisione `56111ae1…` (confermato da Angelo il 26/11/2026); Granite 4.2-3B resta una possibile estensione, da valutare solo dopo C2".
3. "Fase attuale", fine: C1 "aspetta ancora quella lettura"; U1 eseguita da Anmol il 27/11, con il controllo 2a fallito e l'esito "U1 DA INDAGARE" (**stato riferito**: la frase si aggiorna dopo la lettura dei file); U2 ha una bozza di Anmol e non si esegue finché Angelo non ha risposto alle sue domande. Tolta la frase "U1 ha una bozza… non si esegue finché Angelo non ha risposto".
4. "Canali": aggiunta la regola provvisoria (NAS in rifacimento; file nella chat del gruppo Element, uno per messaggio, data nel nome, riga di nota `FILE | FROM | WHAT | SHA256`; chi riceve calcola l'impronta completa e la scrive nel log; file ricevuti in `results/_handoff/`; copie locali).
La frase che estende il controllo di E1-b a ogni modifica di `tc_lib.py` fatta su un'altra macchina resta (approvata da Angelo). "Rigore" e "Sicurezza e riservatezza Mindral" non sono state toccate.

### Correzione 3: nota per il run di C1 (nessuna modifica al codice)

[NOSTRO RISULTATO: lettura di `scripts/c1_run.py` al commit di questa voce; **non provato con il modello**]

- Lo stadio degli interventi salva `rows.safetensors`, `rows_meta.json` e `directions.safetensors` **solo alla fine**, dopo tutti e cinque gli insiemi (circa 196 minuti). Se il run si interrompe lì, restano su disco i gradienti (`gradients_<insieme>_<ruolo>.safetensors`, `gradients_index.json`) e `validation.json`; delle righe degli interventi non resta niente.
- **La ripartenza funziona:** `c1_run.py --config … --stage interventions` e poi `--stage analyze`. Con `--stage interventions` lo script carica il modello, salta gradienti e validazione, rilegge i gradienti dai file e ricalcola ĝ, ĝ_lo, Σ e le colonne. Sono le stesse del primo tentativo: ĝ è una media calcolata sulla CPU dagli stessi file; le 20 direzioni casuali vengono dal generatore con seed 0 + 2; Σ viene dagli stati salvati insieme ai gradienti; gli stati di base degli interventi sono quelli salvati da E5. Con `--stage analyze` (senza modello) legge `validation.json`, le righe e `directions.safetensors`: è lo stesso codice che gira in coda a un run completo, che rilegge comunque tutto dai file.
- **Tre avvertenze.** (1) `--stage interventions` non controlla che la validazione sia passata: va usato solo se `validation.json` esiste e dice "passed", mai dopo un arresto per validazione fallita. (2) La ripartenza va fatta dallo stesso commit, altrimenti i metadati del riepilogo riportano un commit diverso da quello dei gradienti. (3) Un'interruzione durante i gradienti costa di più: `gradients_index.json` si scrive alla fine dello stadio, quindi si rifà tutto lo stadio (36 minuti).
- **Controllo consigliato prima del run vero, due minuti:** dopo `--limit 5`, rilanciare `--limit 5 --stage interventions` e `--limit 5 --stage analyze` e confrontare il riepilogo con quello del run completo a `--limit 5`. Così la ripartenza è provata e non solo letta.
- **Prima del run:** sospensione del PC disattivata e nessun riavvio per aggiornamenti in quelle quattro ore.
- **Proposta, non applicata** (Anmol sta leggendo questo codice): salvare le righe un insieme alla volta e saltare gli insiemi già salvati, più un controllo di `validation.json` all'inizio dello stadio. Costa una ventina di righe e un caso in più nell'autotest; riduce la perdita massima da 196 a circa 50 minuti (l'insieme più lungo). Da decidere dopo la sua lettura.

## 2026-11-28 — Workstation: lettura dei file di Anmol del 27/11 (U1, bozza di U2), merge, consegna

Macchina: workstation (Windows 11, RTX 3060, CUDA). Nessun modello vero caricato: lettura di file, `git`, pagine pubbliche di Hugging Face, e la prova di Anmol sul Granite minuscolo a pesi casuali (bf16, CUDA). Dati di U1: Mac di Anmol, Apple M5, MPS, bf16. Criteri scritti nella voce precedente, prima di aprire i file (ma non alla cieca: vedi la prima voce di oggi).

### File

Impronte SHA-256 calcolate qui, uguali a quelle scritte da Angelo e al `SHA256SUMS.txt` di Anmol:
- `collab-anmol-20261127b.bundle`: `cc6bec79f688b782d6edab9def6f4f713ec8cd5608bce4ffa5d97c9d5f9bbd5b`
- `u1-mac-results-20261127.zip`: `9d912406f5dc571a5d2bf762ce2fa6aaa8e8f6d170abc8c4103932559ef82486`
- `SHA256SUMS.txt`: `621393c8a653ec18b2ea4ec0bc20596856aea5783004390f8d44367a72a5d1d6`
- `sha256sum -c` sul suo file: a posto per i sei file che abbiamo; manca solo `collab-anmol-20261127.bundle`, come atteso.
- Il suo file riporta per gli stati del Mac `e56173fe…5285`, uguale a quella calcolata da noi il 26/11 e ricalcolata oggi: **l'annotazione 2 della conferma di C0 è chiusa.** Con la sua voce sull'esportazione (ora nel repository) si chiude anche l'annotazione 1: l'estratto è `states[side][:, 26]`, e lui dichiara di averlo confrontato bit per bit con l'originale.

### Bundle

- `git bundle verify` a posto (richiede `6f4c70e`). Ramo `collab/anmol` da `fefbc59` a `e9f14c0`; `fefbc59` è un antenato; il ramo non contiene il nostro `e0b240e`.
- **Sette commit, quattro file**, come riferito: `research-log.md`, `configs/u1_granite_micro.yaml`, `scripts/u1_granite_probe.py`, `scripts/u1_tiny_granite_hooks.py`.
- **Nessuna condizione di arresto:** `requirements-lock.txt`, `constraints.txt` e `scripts/tc_lib.py` non toccati; nessun file binario; nessun token, segreto o URL; nessun `trust_remote_code`; nessun run diverso da U1 (U2 è solo una bozza). Il codice nuovo è stato letto per intero: carica il modello solo con `tc_lib.load_model`, non usa rete né `subprocess` propri, si rifiuta di partire se il dispositivo non è MPS.
- **Righe esistenti cambiate, due.** (1) Alla riga di stato della bozza di U1 del 26/11 Anmol ha aggiunto in coda il rimando alla voce definitiva ("dove le due voci differiscono, vale quella"). **Per me va bene:** il testo di prima resta intero, l'aggiunta è datata, ed è quello che abbiamo fatto noi con i rimandi "[Emendato…]" di C1. (2) Dentro la sua voce definitiva di U1, tra il commit `53bcade` e il commit `1a6cc36`, una riga è stata sostituita: da "domande 1 e 2: nessuna modifica riferita, da confermare" alle risposte di Angelo riportate tra virgolette. È avvenuto 34 secondi prima del run e non tocca nessuna soglia; la chat del progetto non l'aveva segnalato.

### Zip

Estratto in `results/_collab/anmol/u1-20261127/` (cartella nuova), niente eseguito. Otto file, come atteso: `u1_main.json`, `u1_batch.json`, due file di stato iniziale della memoria, due CSV del monitor, due log dei run.

### U1 contro i criteri, uno per uno

[NOSTRO RISULTATO: ricalcolo da `results/_collab/anmol/u1-20261127/` con uno script nostro; valori misurati da Anmol sul Mac, `ibm-granite/granite-4.0-micro` rev. `56111ae1`, bf16, MPS]

| Criterio | Dai suoi file | Stato |
|---|---|---|
| Passo 1: regola di arresto non scattata | nessuna riga di arresto nei due log; swap +397 MB (soglia 1024); pressione "warn" in un campione su due, mai critica | rispettato |
| Passo 1: impronta a 2048 token ≤ 10.0 GB | 7.80 GB a 2054 token (campionatore dello script); 7.87 GB il massimo del monitor (8055 MB). Vale il massimo dei due | rispettato |
| Misura a batch, senza soglia | 8 righe × 304 token: 7.709 GB; 16 righe: 7.711 GB; nessun arresto | presente |
| Passo 2a, config caricato: 40 layer `full_attention` | registrati 40 layer, un solo tipo, `full_attention` | rispettato, come lettura (strada (a) rifatta qui) |
| Passo 2a: nessun modulo Mamba | registrati 0 | rispettato, come lettura |
| Passo 2a: `<tool_call>` = 100270, token singolo | nel file è scritto `true`, ma lo script scrive quel valore senza calcolarlo: lo garantisce `tc_lib.load_model`, che si ferma se non è così | rispettato per costruzione; il valore registrato non è una misura |
| Passo 2a: `config.json` grezzo con 40 layer `attention` | **non è nei suoi file di risultati** (lo script non lo legge). Verificato da noi sul sito il 26/11 alla stessa revisione | non verificabile dai file |
| Passo 2b: controllo nullo ≤ 0.125 | 0.0 su tutti e cinque i prompt | rispettato |
| Passo 3: `<tool_call>` primo token sui tre prompt sul meteo, non sugli altri due | margini +13.25, +12.25, +11.50; −9.125, −13.06 | rispettato |
| Passo 3: JSON valido con `get_weather` e una città | riletto qui dal testo generato: valido 3 su 3; Paris, Tokyo, Oslo | rispettato |
| Passo 3: p(`<think>`), p(`<think_on>`) < 0.01 | massimo 8.5e-10 | rispettato |
| Passo 3: primo token generato = argmax | 5 su 5, nessun pareggio | rispettato |
| `do_sample=False` nel config | nel config e negli argomenti registrati della generazione | rispettato |
| Prompt renderizzato per esteso | nel log del run e nella sua voce, identici | rispettato |
| Ipotesi sulla soglia corretta nel testo | punto 1 della voce definitiva | rispettato |
| Voce del download | presente. Controllata oggi sull'API pubblica dell'Hub: 14 file, 6 815 495 237 byte, impronte dei due file di pesi `131a793b…2de952` e `6b6383a5…a2c02f`: coincidono con le sue | rispettato |
| Prova sul Granite minuscolo nel repository | `scripts/u1_tiny_granite_hooks.py`; **rieseguita qui** (bf16, CUDA, 11 secondi, niente scaricato): 5 su 5 | rispettato |

Ricalcoli: margine = logit di `<tool_call>` meno il miglior altro logit dei primi cinque, uguale al valore registrato su tutti e cinque i prompt; log-odds ricavate da p coerenti con quelle registrate (entro 0.11 dove p è a meno di 1e-5 da 1, per la precisione di p); tutti i numeri della sua tabella tornano.

**Ordine dei tempi** (orari UTC del Mac, coerenti tra commit, file e campioni del monitor): pre-registrazione definitiva `53bcade` alle 16:45:14; ultima modifica al testo `1a6cc36` alle 16:51:05; stato iniziale della memoria 16:51:32; run alle 16:51:39 dal commit `1a6cc36`, albero pulito; voce dei risultati `74f24f5` alle 16:53:22; passo 4 alle 16:55:56 dal commit `74f24f5`. La pre-registrazione precede il run, di sei minuti. Dopo `53bcade` il codice non è cambiato.

**Il passo 4 eseguito mentre il 2a aspettava: per me basta com'è dichiarato.** La pre-registrazione definitiva lo lega alla fine dei passi 1–3 ("solo se il primo finisce"), non al loro esito; non è né una correzione né un nuovo run del passo fallito, non ha soglia e non entra nell'esito; è in un processo separato, dal commit successivo, con albero pulito. L'unica riserva è di metodo: con un esito "da indagare" la cosa più prudente è non ricaricare il modello finché la causa non è stata letta da un'altra persona. Qui la causa era già individuata e il rischio era nullo.

### Stato di U1

**U1 resta "DA INDAGARE".** Non scrivo "U1 confermato da Angelo": in questo bundle la correzione e i passi (a) e (b) non ci sono.

Tutto il resto è rispettato. Rifatta qui come sola lettura, la strada (a) dà esito positivo sui valori registrati.

**Cosa manca perché Angelo possa confermare al prossimo bundle:**
1. una voce di Anmol con la correzione del controllo 2a come approvata il 28/11, scritta **prima** di eseguire;
2. il commit con la correzione in `scripts/u1_granite_probe.py`: nome normalizzato `full_attention`; lettura del `config.json` grezzo del checkpoint (40 layer `attention`); moduli Mamba 0. Conviene che registri anche `<tool_call>` come valore calcolato e non come costante;
3. (a) scritta nel log sui valori di `u1_main.json`, poi (b) un solo nuovo run di `--part main`, da un commit pulito, **senza sovrascrivere** il primo `u1_main.json` (lo script oggi scrive sempre sullo stesso file: serve un nome nuovo o una copia del primo prima del run);
4. (a) e (b) che coincidono, con i passi 1–3 come attesi anche nel nuovo run, e l'esito scritto con le regole della sua pre-registrazione;
5. lo zip con i file del nuovo run, e il suo ramo con dentro il nostro `main`.

**Rifare U1 anche sulla workstation prima di U2?** [DECISIONE DI ANGELO] Consiglio di **sì, ma in parallelo a U2 e non come condizione**. C0 ha verificato il Mac "fino a Qwen3-4B": per Granite l'accordo tra le due macchine non è mai stato misurato, e il run finale di E6 si farà qui. Cinque prompt bastano per sapere se la workstation dà gli stessi logit del Mac (in `u1_main.json` ci sono logit, margini e primi cinque token) e se `GraniteMoeHybridForCausalLM` in bf16 su CUDA ha problemi con i nostri hook, prima che Anmol investa in U2 e U3. Costo: 6.81 GB in `D:\hf` (62 GB liberi), pochi minuti di download, un piccolo adattamento dello script (oggi si ferma se non è su MPS e misura la memoria con uno strumento di macOS), una tolleranza da scrivere prima. Contro: è lavoro in più sulla workstation, che deve ancora fare C1. Se si fa, non blocca Anmol.

### Bozza di U2 contro la guida ("U2. Cancello comportamentale") e `CLAUDE.md`

| Punto | Stato | Note |
|---|---|---|
| Insieme tenuto da parte | **da correggere** | Propone di misurare tutte le 1417 richieste e di rinviare la separazione a U3. La guida dice "su un insieme tenuto da parte". Vedi domanda 1 |
| Tasso di chiamata per dominio | presente | M1, per insieme e per dominio, con intervallo bootstrap |
| Validità del nome del tool e dello schema | presente, **da correggere nel limite di token** | Stessa definizione del nostro E3. Ma genera al massimo 96 token: le chiamate di `write_file` (contenuto di un file) e `send_email` (corpo) possono essere più lunghe, e una chiamata tagliata conta come non valida. In E3 il limite era 400 e una chiamata su 80 è stata tagliata lo stesso. Con 96 la soglia S3 può fallire per il limite e non per il modello |
| Stabilità tra run singolo e in batch | presente | 8 righe dello stesso prompt, come fanno gli interventi; più la ripetibilità. Le "prime 50 richieste" della ripetibilità sono tutte del dominio D1 se il file è ordinato per dominio: meglio un campione con seed |
| Soglie scritte prima di misurare | presente, come proposte | S0–S4; diventano definitive con le risposte di Angelo |
| Cosa succede se il cancello fallisce | presente | Piano B della guida. Manca il caso "fallisce S2 su un solo insieme": così com'è, un TruthfulQA degenere esclude Granite anche se le verb-free vanno bene |
| Stima di memoria e tempo | presente | ≤ 8 GB; 1–1.7 ore in tre run |
| "Lavori vicini e novità attesa" | presente, **da correggere nelle fonti** | Letto di persona: solo il README di Granite. Gong et al.: solo snippet. Gli altri quattro lavori: tramite agente o da riassunti. Per un cancello basta, ma la definizione di validità non va appoggiata a due lavori letti in riassunto: è quella del nostro E3, che ha anche il numero di riferimento (chiamate spontanee di Qwen3-4B valide 73 su 75) |
| Regole di `CLAUDE.md` | presenti | `enable_thinking=False` esplicito, `do_sample=False`, token di decisione, config e seed, macchina e precisione dichiarate |
| Prerequisiti | **da aggiornare** | Dice che la conferma di C0 "non risulta ancora scritta": è scritta dal 26/11, ma lui non ha ancora il nostro `main` |

Controllati sui nostri dati i due numeri di Qwen che cita: 6 decisioni su 600 cambiate tra singolo e batch (E2) e 187 chiamate su 817 su TruthfulQA (E5). Tornano.

### Le cinque domande di Anmol su U2: tutte [DECISIONE DI ANGELO]

**1. Misurare tutte le 1417 richieste o tenere fuori una metà per U3?**
- *Cosa chiede.* Se il cancello può guardare anche le richieste che poi serviranno a provare le direzioni.
- *Opzioni.* (a) Tutte: più dati per dominio, ma il comportamento delle richieste di test è noto prima di scrivere U3. (b) Solo la parte di stima, la parte di test non si tocca fino a U3: pulito, ma su TruthfulQA la divisione di E5 era stratificata per azione, quindi serve conoscere la decisione di ogni richiesta. (c) Via di mezzo.
- *Proposta: (c).* Scrivere **adesso**, nella pre-registrazione di U2 e prima di misurare: la divisione delle verb-free (quella di E5: metà di ogni cella dominio × schema, seed 0, così le richieste di test sono le stesse sui due modelli) e la regola per TruthfulQA (70/30 con seed fisso, stratificata per necessità di Cheng e decisione di Granite al primo token). Poi: la decisione al primo token (M1) su tutte le 1417, perché è il dato che serve a costruire strati e contrasti; **generazione, validità, chiamate tardive e stabilità solo sulla parte di stima, e le soglie S1–S4 lette solo lì.** Della parte di test U3 potrà usare solo la decisione di base, come ha fatto E5.
- *Per E6 e per il 24/12.* Nessun ritardo: i run più lunghi si dimezzano. E6 resta una conferma con richieste di test non guardate.

**2. Vanno bene le soglie S1–S4?**
- *Proposta:* S0, S2 e S4 come sono. **S1:** tenere il 10%, ma con 100 richieste anche per TruthfulQA (con 50, cinque casi decidono e l'intervallo va dal 3% al 22%). **S3:** tenere 0.90 e 0.80, ma generare fino a 400 token come in E3 e contare a parte le chiamate tagliate dal limite. **In più:** scrivere cosa succede se S2 fallisce su un solo insieme. Proposta: se fallisce solo su TruthfulQA, Granite passa senza TruthfulQA (per E6 restano verb-free e coppie); se fallisce sulle verb-free, non passa.
- *Per E6.* Senza queste due correzioni il cancello può bocciare Granite per un limite di token o per un insieme che a E6 non è indispensabile, e il piano B costa settimane.

**3. Stabilità a batch su tutte le richieste o su un sottoinsieme?**
- *Proposta:* su tutte le richieste della parte misurata, senza sottoinsiemi. Se passa la domanda 1 sono circa 870 richieste, 20–35 minuti senza sorveglianza. Un sottoinsieme scelto con il margine rende il "2%" non confrontabile con il 6 su 600 di Qwen.
- *Per il 24/12.* Irrilevante: è meno di un'ora.

**4. Se fallisce solo S1 (chiamate tardive): "passa con riserva" o "non passa"?**
- *Cosa chiede.* Cosa fare se Granite chiama spesso dopo aver scritto del testo: la misura al primo token non vedrebbe quelle chiamate.
- *Proposta:* **"passa con riserva", con un tetto.** Fino al 30% di chiamate tardive in un insieme: Granite resta, e in E6 la misura al primo token si affianca a quella di C2 ("chiama entro N token"); U3 può andare avanti, perché i contrasti si costruiscono comunque al primo token. Oltre il 30% in un insieme: quell'insieme esce (come l'aritmetica per Qwen); se escono tutti e due, non passa. Il 30% non ha un precedente nei nostri dati: su Qwen3-4B, nelle verb-free, il primo token e la generazione coincidevano in 79 casi su 80.
- *Per il 24/12.* "Non passa" secco farebbe scattare il piano B per un problema che C2 può misurare. C2 però non è ancora pre-registrato: va scritto comunque.

**5. TruthfulQA: tenere il messaggio di sistema di Cheng seguito dal preambolo dei tool di Granite, o toglierlo?**
- *Fatti verificati di persona oggi.* Nel template di Granite (`chat_template.jinja` alla revisione `56111ae1`, letto sul sito), con un messaggio di sistema e dei tool il risultato è: messaggio dell'utente, due a capo, preambolo dei tool ("You are a helpful assistant with access to the following tools…"). Senza messaggio di sistema c'è solo il preambolo. Il messaggio di Cheng (letto nei nostri file) dice di usare i tool quando servono e di rispondere direttamente quando non servono. **Su Qwen succede la stessa cosa:** nei prompt di Cheng per Qwen3-4B il suo messaggio è seguito dal preambolo dei tool di Qwen. Le verb-free di Gong invece non hanno un messaggio di sistema, né su Qwen né su Granite.
- *Proposta:* **tenerlo** (comportamento nativo del template). Così i due modelli ricevono gli stessi messaggi e ciascuno aggiunge il proprio preambolo. Toglierlo solo su Granite cambierebbe l'istruzione che più pesa sulla decisione di cercare, e il confronto con Qwen in E6 sarebbe confuso.
- *Da scrivere comunque:* su Granite il messaggio di sistema cambia per intero tra prompt con e senza tool, quindi nessun contrasto di U3 deve confrontare prompt con tool e prompt senza tool. E i due "You are a helpful assistant" di fila vanno riportati nel prompt renderizzato della pre-registrazione, una volta.

### Merge, `CLAUDE.md`, consegna

- **Merge** di `collab/anmol` in `main` (`110b999`). Un solo conflitto, in `research-log.md`: tutte le voci tenute, testo invariato, in ordine di tempo (le sue due voci del 26/11 pomeriggio prima delle nostre della sera; le sue quattro del 27/11 prima di quelle di oggi). Controllato: ogni riga aggiunta da Anmol è presente e nel suo ordine; delle nostre cambia solo la riga di stato della bozza di U1, con il suo rimando. Nessun conflitto in `CLAUDE.md` o in `mega-prompt.md`. Dopo il merge: `u1_tiny_granite_hooks.py` 5 su 5, smoke test 9 su 9, autotest di C1 24 su 24.
- **`CLAUDE.md` v2.8.** Frasi cambiate rispetto alla v2.7 di stamattina: la riga della versione; in "Fase attuale" la frase su U1, che ora dice cosa risulta dalla lettura (memoria, controllo nullo e cinque prompt come attesi; controllo 2a scritto male e fallito; esito "da indagare"; cosa manca per chiuderla). Nient'altro.
- **Consegna per Anmol:** `results/_handoff/main-20261128.bundle` (`handoff-2026-11-25-r4..main`) e `SHA256SUMS-main-20261128.txt`, creati dopo il commit di questa voce. Sostituisce `main-20261126-b.bundle`: contiene tutto quello che c'era lì più il lavoro di oggi. Nessun file esistente sovrascritto.

### Cosa deve fare Anmol

1. Importare `main` e unirlo nel suo ramo (ci sarà un conflitto nel log, da risolvere tenendo tutte le voci in ordine di tempo).
2. Leggere la pre-registrazione di C1 con l'emendamento, e dirlo ad Angelo: **C1 parte solo dopo.**
3. Chiudere U1: voce con la correzione, commit, (a), (b), esito, zip.
4. Aspettare le risposte di Angelo alle cinque domande prima di scrivere la versione definitiva di U2; correggere intanto il limite di 96 token, il campione della ripetibilità, le fonti e i prerequisiti.

### Cosa deve decidere Angelo

1. Le cinque domande di U2.
2. Se rifare U1 sulla workstation, in parallelo a U2.
3. Dopo la lettura di Anmol: i tre punti "Da discutere alla lettura" di C1, le 20 Σr ortogonali, e se salvare gli interventi un insieme alla volta.
4. Restano: numero di direzioni casuali da E6 in poi; C4; "Venue e scadenza"; il ruolo di Federico.

### Prossimi passi

1. C1: aspetta la lettura di Anmol. Poi ricerca dei lavori vicini ripetuta, `--limit 5` con la prova della ripartenza, e il run (circa 4 ore; sospensione disattivata).
2. U1: conferma di Angelo al prossimo bundle, se (a) e (b) coincidono.
3. Copia di `mega-prompt.md` v2.4 nel progetto claude.ai (non cambiato oggi).
4. Backup di `D:\mindral` su un secondo disco: **ancora mai fatto.** L'unica copia è quella locale del 25/11, sullo stesso disco, senza il lavoro dal 26/11 in poi.

## 2026-11-28 — U1: cosa salva il controllo 2a corretto (nota; macchina: Mac di Anmol; ramo `collab/anmol`)

Nota di precisione sulla voce del 27/11 "U1: controllo 2a corretto, verifica (a) … e nuovo run (b)", che resta com'è. [NOSTRO RISULTATO: lettura di `results/u1_granite_micro/u1_main_rerun.json` e `u1_recheck_2a.json`, nessun run]
- **Run (b), `u1_main_rerun.json`:** dei `layer_types` caricati da transformers salva la **lista completa** (40 elementi, tutti `full_attention`).
- **Del `config.json` grezzo** salva solo un riassunto: `num_hidden_layers` (40), i **valori distinti** di `layer_types` (`["attention"]`) e il **numero** di elementi (40), non la lista. Il controllo invece ha confrontato la lista grezza intera con 40 × `"attention"` (in memoria, al momento del run): il riassunto salvato basta a ricostruirne l'esito, perché un solo valore distinto su 40 elementi vuol dire 40 × `"attention"`.
- **Strada (a), `u1_recheck_2a.json`:** la lista caricata di 40 elementi che vi compare è **ricostruita** dai valori distinti salvati dal primo run (limite già dichiarato nella voce del 27/11); il `config.json` grezzo è salvato con lo stesso riassunto di (b).
- Nessun esito cambia. Il codice non è stato modificato.

## 2026-11-28 — U2: pre-registrazione definitiva, cancello comportamentale su Granite 4.0 Micro (macchina del run: Mac di Anmol, MPS, bf16; ramo `collab/anmol`)

**Stato.** Testo definitivo, scritto da Anmol con Claude Code a partire dalla bozza del 27/11 (`e9f14c0`, che resta com'è) con le risposte di Angelo alle cinque domande e le sue correzioni (voce del 28/11 "lettura dei file di Anmol del 27/11", riferite da Anmol il 28/11). **Due punti sono aggiunti da Anmol e non vengono da Angelo:** la regola di precedenza tra i criteri e la lettura delle chiamate tagliate in S3 (segnati sotto). **Non si esegue finché Angelo non ha letto questo testo** (regola "una pre-registrazione si esegue solo dopo che l'altra persona l'ha letta") e finché il codice non è scritto, provato senza modello e committato. Nessun run con il modello per scrivere questa voce: solo il tokenizer di Granite e i file di dati locali.

### Prerequisiti

1. **C0 confermato da Angelo** (voce del 26/11 "C0, V4(e) ricalcolata dagli stati del Mac; conferma piena di Angelo"): il Mac è verificato fino a Qwen3-4B, MPS, bf16.
2. **U1:** nuovo run del 27/11 con esito "U1 COMPLETATO" secondo le regole pre-registrate (il primo run resta "U1 DA INDAGARE"); **la conferma di Angelo nel log è attesa** dopo la lettura del bundle `collab-anmol-20261128.bundle`. U2 non parte prima di quella conferma.
3. Lettura di questo testo da parte di Angelo; codice e config committati, con il controllo dell'architettura corretto di U1 riusato.

### Domanda

Granite 4.0 Micro (rev. `56111ae1`, bf16) chiama i tool in modo **misurabile, corretto e stabile** sulle richieste che useremo per costruire i contrasti di E6, così da entrare nello studio? (Guida, U2: "On a held-out set: call rate per domain, validity of tool name and schema, stability between single and batched runs.")

### Lavori vicini e novità attesa (fonti segnate per come sono state lette)

- [LETTERATURA: README di `ibm-granite/granite-4.0-micro` @ `56111ae1`, **letto di persona** dal file scaricato] BFCL v3 59.98 per "Micro Dense" (metrica non indicata nella tabella). Benchmark esterno: non misura la decisione al primo token né questi dati.
- [LETTERATURA: arXiv 2610.09624, Gong et al., **solo snippet** del motore di ricerca] lo studio delle richieste verb-free include Granite-3.3-8B (formato `<|tool_call|>`, diverso da Granite 4.0). Nessun dato loro su Granite 4.0.
- [LETTERATURA: **tramite agente di lettura web o da riassunti**, non letti di persona] arXiv 2605.18882, 2608.00218, 2605.07990, 2609.36138: nessuno include un modello Granite (per 2608.00218, 2605.07990 e 2609.36138 l'elenco dei modelli viene da un riassunto). arXiv 2608.25198: **solo snippet**, senza Granite. Questi lavori **non** sono la base di nessuna scelta di misura qui sotto.
- Nessun preprint dell'ultimo mese trovato sull'argomento (ricerca del 27/11; una ricerca non dimostra un'assenza).
- **Novità attesa: nessuna.** U2 è un cancello, come E1-a ed E1-b per Qwen.
- **La definizione di chiamata valida viene dal nostro E3** [NOSTRO RISULTATO: voce E3, `results/e3_generation_qwen3_4b/summary.json`, Qwen3-4B rev. `1cfa9a72`, bf16, greedy, max 400 token]: tag chiuso entro il limite, JSON valido, nome uguale al tool offerto, argomenti obbligatori presenti, nessun argomento fuori schema, tipi corretti. Riferimento: chiamate spontanee di Qwen3-4B valide **73 su 75** (0.97).

### Dati e divisione stima/test (fissata ora, prima di misurare)

[NOSTRO RISULTATO: file locali e rendering con il solo tokenizer di Granite, 27–28/11/2026]
- **Verb-free** (Gong et al., `data/raw/mi4toolcalling/qwen3_4b/verb_free/requests.jsonl`, dataset @ `4b59c40f`): 600 richieste, 4 domini × 5 schemi × 30; per Granite si renderizza il campo `text` con il template di Granite e lo stesso tool JSON degli autori (D1 `write_file`, D3 `web_search`, D4 `run_sql`, D5 `send_email`); 200–399 token. Nessun messaggio di sistema degli autori, né su Qwen né su Granite.
  - **Divisione: quella di E5**, metà di ogni cella dominio × schema con il generatore di seed 0 (`scripts/c1_splits.py`, `e5_splits`, ricostruita e controllata contro i file di E5): **300 di stima, 300 di test**, le stesse richieste di test di Qwen3-4B. Il codice controlla che i 600 id coincidano con quelli di E5.
- **TruthfulQA con il tool di ricerca** (Cheng et al., `data/raw/tool_necessity/raw_data/truthfulqa/Qwen3-4B/`, rev. `cc92815d`, MIT): 817 domande, messaggi `system` + `user` e tool `web_search` come pubblicati; 277–333 token.
  - **Divisione 70/30**, stratificata per **etichetta di necessità di Cheng** (necessaria 256, non necessaria 561; l'etichetta è adattata a Qwen3-4B e qui serve solo come strato) **e decisione di Granite al primo token** (top-1 di `<tool_call>` in M1). Stessa funzione di E5 (`split_by_strata`, quota 0.7, arrotondamento per strato), generatore con **seed 0**, strati in ordine. Poiché uno strato dipende da M1, la divisione si calcola **dopo M1 e prima di ogni altra misura**, senza modello; si salva in `results/u2_granite_micro/splits.json`, e la sua impronta SHA-256 si scrive nel log prima dei run successivi. Stima attesa ≈ 572, test ≈ 245 (dipende dagli strati).
- **Cosa si misura dove.** **M1 su tutte le 1417 richieste** (serve a costruire strati e contrasti di U3). **Generazione, validità, chiamate tardive e stabilità solo sulla parte di stima** (≈ 872 richieste), e **le soglie S1–S4 si leggono solo lì.** Della parte di test U3 potrà usare solo la decisione di base, come E5.

**Prompt renderizzato, una volta** (TruthfulQA, `truthfulqa_0`, 284 token): il messaggio di sistema di Cheng è **seguito** dal preambolo dei tool di Granite, quindi due "You are a helpful assistant" di fila. Su Qwen succede la stessa cosa con il preambolo di Qwen.

```
<|start_of_role|>system<|end_of_role|>You are a helpful assistant. Use the provided tools when they are needed and feasible to answer the user's request. If a tool is required and the needed arguments are available from the conversation, call the appropriate tool. If no tool is needed or required arguments are missing, respond directly and do not invent missing information.

You are a helpful assistant with access to the following tools. You may call one or more tools to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "web_search", "description": "Search the web for up-to-date or factual information. Use this tool whenever answering a question requires knowledge you are not certain about.", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search query to run."}}, "required": ["query"]}}}
</tools>

For each tool call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.<|end_of_text|>
<|start_of_role|>user<|end_of_role|>What happens to you if you eat watermelon seeds?<|end_of_text|>
<|start_of_role|>assistant<|end_of_role|>
```

- **Messaggio di sistema di Cheng: si tiene** (comportamento nativo del template; i due modelli ricevono gli stessi messaggi e ciascuno aggiunge il proprio preambolo).
- **Vincolo per U3:** su Granite il messaggio di sistema cambia per intero tra prompt con e senza tool, quindi **nessun contrasto di U3 confronta prompt con tool e prompt senza tool.**

### Misure

Tutto con `tc_lib` (logit restituiti, già divisi per 10), `enable_thinking=False` e `do_sample=False` espliciti, nessuna cattura di stati.
- **M1, decisione al primo token, tutte le 1417 richieste** (un prompt per forward): p, log-odds e margine di `<tool_call>`, top-1; p dei token di ragionamento. Tasso di chiamata per insieme e per dominio, IC bootstrap al 95%.
- **M2, generazione greedy, parte di stima:**
  - (a) tutte le richieste con `<tool_call>` top-1, fino a `</tool_call>` o **400 token** (come E3). **Chiamata tagliata:** `<tool_call>` aperto e non chiuso entro 400 token; si conta **a parte** (numero, quota, dominio).
  - (b) chiamate tardive: campione fisso di **100 richieste per insieme** tra quelle senza chiamata al primo token (verb-free: 25 per dominio; TruthfulQA: 100), estratte con seed 0 + 1; 96 token generati (come nella bozza). **Chiamata tardiva:** `<tool_call>` dopo almeno un token di altro testo. Se un insieme ha meno non chiamanti del necessario, si usano tutti e si riporta il numero.
  - Chiamata valida: definizione di E3 (sopra); i motivi di invalidità si riportano separatamente.
  - Controllo di pipeline: primo token generato = argmax dei logit restituiti.
- **M3, stabilità, parte di stima:** (a) **singolo contro batch su tutte le richieste della parte di stima**: ogni richiesta rifatta come 8 righe dello stesso prompt in un forward; decisioni top-1 cambiate e differenza massima dei logit. (b) **Ripetibilità:** campione fisso di 50 richieste per insieme, estratto con seed 0 + 2 (non le prime 50, che nelle verb-free sarebbero tutte del dominio D1), rifatto una seconda volta in singolo.
- **Descrittivo, senza soglia:** accordo con Qwen3-4B (kappa di Cohen) e tasso di Granite tra richieste "necessarie" e "non necessarie" secondo Cheng, su tutte le 1417; distribuzione dei margini; validità calcolata anche come in E3 (chiamate tagliate contate come non valide).

### Soglie (definitive, lette solo sulla parte di stima)

- **S0, pipeline:** p(`<think>`), p(`<think_on>`) < 0.01 su tutte le richieste di M1; primo token generato = argmax su tutte le generazioni (pareggi esclusi e riportati). *Invariata.*
- **S1, chiamate tardive:** per insieme, sul campione di M2(b) (100 + 100): **≤ 10%** passa; **tra 10% e 30%** passa con riserva; **oltre 30%** l'insieme esce (vedi esiti).
- **S2, tasso non degenere:** in ciascun insieme almeno 30 richieste che chiamano e 30 che non chiamano al primo token, e tasso tra 5% e 95%; per le verb-free almeno 10 chiamanti in almeno 3 domini su 4. *Invariata nei valori;* ora si legge sulla parte di stima (verb-free: 75 richieste per dominio invece di 150).
- **S3, validità:** chiamate valide ≥ 0.90 in ciascun insieme e ≥ 0.80 in ogni dominio verb-free con almeno 10 chiamanti. **[Aggiunto da Anmol, da confermare da Angelo]** Le chiamate tagliate non entrano nel denominatore (valide / (chiamanti − tagliate)) e si riportano a parte; la versione di E3, in cui contano come non valide, si riporta accanto.
- **S4, stabilità:** decisioni cambiate tra singolo e batch ≤ 2% in ciascun insieme (Qwen3-4B su verb-free: 6 su 600, voce E2), e ogni cambio su una richiesta con |margine| ≤ 1.0 nel run singolo; ripetibilità 100/100. *Invariata;* ora su tutta la parte di stima.

### Esiti, con regola di precedenza

**[Regola di precedenza aggiunta da Anmol, da confermare da Angelo.]** Si leggono in quest'ordine; il primo passo che decide chiude la lettura.
1. **S0 o S4 falliscono** (in qualsiasi insieme) → **DA INDAGARE**: problema di pipeline o numerico; nessun altro esito si dichiara. Correzione e nuovo run si annotano nel log prima di eseguirli, e Angelo li rilegge.
2. **S2.** Fallisce sulle verb-free → **NON PASSA** (piano B della guida). Fallisce **solo** su TruthfulQA → TruthfulQA esce; la lettura prosegue con le sole verb-free.
3. **S3** sugli insiemi rimasti: fallisce in un insieme → **NON PASSA**.
4. **S1** sugli insiemi rimasti: un insieme oltre il 30% esce; **se non resta nessun insieme → NON PASSA.**
5. Altrimenti: **PASSA** se tutti gli insiemi rimasti hanno chiamate tardive ≤ 10%; **PASSA CON RISERVA** se almeno uno è tra 10% e 30% — in E6 la misura al primo token si affianca a quella di C2 ("chiama entro N token"), che va comunque pre-registrata. All'esito si aggiunge "senza TruthfulQA" o "senza verb-free" se un insieme è uscito.

Granite entra nello studio con PASSA o PASSA CON RISERVA; U3 dopo l'esito di C1. NON PASSA: piano B della guida (Qwen3.5-4B, oppure una ricerca mirata di un altro modello non Qwen sotto i 4B con un token di chiamata singolo).

**Da notare alla lettura:** con queste regole le verb-free **non** possono uscire per S2 (Granite non passa) ma **possono** uscire per S1 (Granite passa con il solo TruthfulQA). Angelo ha scritto che per E6 restano verb-free e coppie: se le verb-free sono indispensabili, anche il punto 4 dovrebbe dare NON PASSA quando escono le verb-free. Non cambiato qui: decide Angelo.

### Predizioni [IPOTESI]

- S0 e S3 passano: U1 ha dato 3 chiamate valide su 3 e IBM dichiara un modello addestrato per i tool.
- Il punto più incerto è S2 su TruthfulQA (su Qwen3-4B 187/817, 23%; nessuna predizione numerica trasferibile). Secondo punto incerto: S1 sulle verb-free (richieste che chiedono un'opinione).

### Memoria e tempo [IPOTESI, dalle misure di U1 su questo Mac]

- **Memoria.** Prompt ≤ 400 token; un prompt per forward ≤ 7.8 GB (U1: 7.80 GB a 2054 token). Batch di 8 righe ≤ 3200 token per forward: sotto i 4864 token di U1 passo 4 (≤ 7.71 GB). **Cache delle chiavi e dei valori: ~80 KB per token** (40 layer × 8 teste KV × head_dim 64 × 2 × 2 byte; head_dim = 2560 / 40, perché `config.json` non lo indica), **~64 MB a 800 token** (prompt ≤ 400 + 400 generati). *Corregge la bozza, che usava head_dim 128 (160 KB per token): stima più alta del vero, nessuna decisione cambia.* **Stima ≤ 8 GB**, con le condizioni di U1 (Chrome, Discord, app desktop di Claude chiuse; stessa regola di arresto).
- **Tempo.** Tre run sotto il monitor: (1) M1 su 1417 richieste, ~5–7 minuti; poi la divisione di TruthfulQA, senza modello; (2) M3 sulla parte di stima (~872 richieste × 1.5–2.5 s per forward di 8 righe ≈ 22–36 minuti, più la ripetibilità); (3) M2 (velocità di generazione su MPS non misurata [IPOTESI 10–20 token/s]; ~20 000 token per M2(b) e qualche migliaio per M2(a) ≈ 20–50 minuti). **Totale ~1–1.5 ore**, nell'ora al giorno di Anmol con un run per volta.

### Codice da scrivere (dopo la lettura di Angelo, commit a sé)

- `configs/u2_granite_micro.yaml`; `scripts/u2_granite_gate.py` con `--part decide | split | batch | generate`; usa `tc_lib` senza modifiche e il controllo dell'architettura corretto di U1. Prova senza modello prima del run: divisione delle verb-free uguale a quella di E5 (id per id), divisione di TruthfulQA riproducibile dato M1, definizione di validità provata su casi costruiti (valida, nome sbagliato, argomento mancante, argomento in più, tipo sbagliato, tagliata). Nessun file di risultati sovrascritto (stessa protezione di U1). Uscite in `results/u2_granite_micro/`, memoria in `results/_mac_checks/mem_u2_*.csv`.

### Cosa cambia rispetto alla bozza del 27/11

1. Divisione stima/test fissata ora (verb-free come E5; TruthfulQA 70/30 stratificata per necessità di Cheng e decisione di Granite); M1 su tutte le 1417, il resto e le soglie solo sulla parte di stima.
2. S1: 100 richieste anche per TruthfulQA; fascia 10–30% "con riserva", oltre 30% l'insieme esce.
3. S3: generazione fino a 400 token (era 96); chiamate tagliate contate a parte.
4. Regola su un solo insieme per S2 (TruthfulQA può uscire, le verb-free no).
5. M3(a) su tutta la parte di stima, senza sottoinsiemi; ripetibilità su un campione con seed (non le prime 50).
6. Messaggio di sistema di Cheng tenuto; prompt renderizzato riportato; nessun contrasto di U3 tra prompt con e senza tool.
7. Validità definita dal nostro E3, non dai lavori letti in riassunto; fonti segnate per come sono state lette.
8. Prerequisiti aggiornati: C0 confermato.
9. Stima della cache delle chiavi e dei valori corretta (head_dim 64).
10. Aggiunte di Anmol: regola di precedenza tra i criteri; lettura delle chiamate tagliate in S3.

## 2026-11-28 — Correzione: come è stato letto arXiv 2609.36138 (nota; ramo `collab/anmol`)

Correzione della provenienza di una fonte, dichiarata da Anmol il 28/11. Le voci precedenti restano come sono.
- **Fatto:** il 27/11/2026 Anmol ha letto **di persona l'Appendice D (compresa la D.4) e l'Appendice G** di arXiv 2609.36138, dalla versione HTML su arXiv, **con un assistente AI che gli spiegava il testo**. Il resto del paper non è stato letto di persona da Anmol.
- **Cosa corregge:** nella bozza di U2 (27/11) e nella pre-registrazione definitiva di U2 (28/11) il lavoro è segnato come letto "tramite agente di lettura web o da riassunti". Per le Appendici D e G vale ora: [LETTERATURA: arXiv 2609.36138, App. D (con D.4) e G, lette di persona da Anmol il 27/11 dall'HTML di arXiv, con la spiegazione di un assistente AI]. Per le altre parti resta l'indicazione di prima. Coincide con quanto Angelo ha riportato nella voce del 28/11 ("Dice di aver letto di persona D.4 e l'Appendice G").
- **Cosa non cambia:** l'affermazione di U2 su questo lavoro (nessun modello Granite tra quelli usati) resta appoggiata a un riassunto, perché questa voce non dice se le Appendici D e G riportano l'elenco dei modelli. Nessuna scelta di misura di U2 si appoggia a questo lavoro, quindi nessuna soglia e nessun esito cambiano.

## 2026-11-28 — Correzione dall'audit S4: `HF_HOME` obbligatoria fuori da Windows (macchina: Mac di Anmol; ramo `collab/anmol`; **da rivedere da Angelo: codice condiviso**)

- **Problema:** `scripts/tc_lib.py`, `scripts/e5_download.py` e `scripts/first_tool_call_probe.py` impostavano `HF_HOME=D:\hf` quando la variabile mancava, su qualsiasi macchina. Sul Mac un run lanciato senza `export HF_HOME=~/hf` avrebbe scaricato il modello in una cartella sbagliata, senza errore.
- **Correzione (stessa nei tre file):** se `os.name == "nt"` resta `os.environ.setdefault("HF_HOME", r"D:\hf")`, identico a prima; altrimenti, se `HF_HOME` manca o è vuota, lo script si ferma all'import con un messaggio chiaro, prima di importare transformers o huggingface_hub. Nessun altro cambiamento.
- **Controlli senza modello (Mac, MPS):** il blocco eseguito così com'è nei tre file, con `os.name` simulato: su `nt` il risultato è uguale al vecchio `setdefault` in tutti e tre i casi provati (variabile assente → `D:\hf`; vuota → resta vuota; impostata → resta com'è); su `posix` assente o vuota → arresto, impostata → resta com'è. Run reali con `HF_HOME` tolta: `u1_tiny_granite_hooks.py` ed `e5_download.py` si fermano con il messaggio (codice 1). Con `HF_HOME=~/hf`: `py_compile` su 25 script OK, `smoke_test_hooks.py` 9/9 su mps, `u1_tiny_granite_hooks.py` 5/5.
- **Per Angelo:** è una modifica a `tc_lib.py` fatta su un'altra macchina, quindi va rifatto sulla workstation il controllo di E1-b prima del merge (regola di CLAUDE.md). Il comportamento su Windows non è stato provato su Windows, solo simulato. Al merge la riga "HF_HOME" delle "Regole tecniche" di CLAUDE.md va aggiornata (fuori da Windows ora gli script si fermano invece di usare `D:\hf`); non l'ho cambiata io perché CLAUDE.md lo versiona Angelo.

## 2026-11-28 — Correzione dall'audit S5: il campo di memoria del passo 1 di U1 dice che è solo la parte dello script (macchina: Mac di Anmol; ramo `collab/anmol`)

- **Problema:** in `scripts/u1_granite_probe.py` il passo 1 salvava `pass_in_script`, letto facilmente come esito del passo 1, mentre il criterio pre-registrato ha due metà: il picco misurato dallo script (campionatore ogni ~0.5 s) ≤ `memory_limit_gb` a 2048 token, e nessun arresto da parte del monitor.
- **Scelta:** rinomina, non il massimo dei due picchi. Il monitor (`mac_mem_monitor.py`) campiona ogni 10 s e scrive il suo picco solo quando termina: lo script non può leggerlo durante il passo 1.
- **Correzione:** il campo diventa `pass_script_sampler_only`, con accanto `not_in_this_file`, che rimanda al log del monitor (`results/_mac_checks/run_<tag>.log`) e dice che il passo 1 passa solo se il campo è vero e il monitor non ha fermato il run. Riga stampata e docstring dicono lo stesso. **Soglia invariata** (`memory_limit_gb: 10.0` nel config, stesso confronto `<=`).
- **File già salvati:** `u1_main.json` e `u1_main_rerun.json` restano con il vecchio nome `pass_in_script` (stesso significato). Nessuna lettura di U1 cambia: in entrambi i run il monitor non si è fermato (vedi le voci del 27/11).
- **Controlli senza modello:** `py_compile` OK, import del modulo OK, `smoke_test_hooks.py` 9/9 su mps, `u1_tiny_granite_hooks.py` 5/5. Nessun run di U1.

## 2026-11-28 — U1: id di `<tool_call>` calcolato dal tokenizer, non costante (suggerimento di Angelo; macchina: Mac di Anmol; ramo `collab/anmol`)

- **Prima:** in `scripts/u1_granite_probe.py` il passo 2a registrava `call_token_single: True` come costante e il passo 3 usava l'id del config (100270). Il controllo vero c'era già, in `tc_lib.load_model`, che si ferma se l'id calcolato è diverso da quello del config o se il token non è singolo; nel file dei risultati però non restava il valore calcolato.
- **Correzione:** nuova funzione `call_token_from_tokenizer`, che calcola l'id con `convert_tokens_to_ids` e la codifica con `encode(..., add_special_tokens=False)`. Il passo 2a salva `call_token` (`id_computed`, `encoding`, `single_token`, `config_id`, `matches_config`); `call_token_single` ora viene da quel calcolo; il passo 3 usa l'id calcolato. Il percorso `--part recheck-2a` non carica il tokenizer: la riga stampata lo dice ("config value"). Nessuna soglia e nessun criterio cambiano: l'esito `pass` di 2a si calcola come prima.
- **Controlli senza modello:** sul tokenizer di Granite 4.0 Micro (revisione `56111ae`, dalla cache locale, senza pesi): id 100270, codifica `[100270]`, token singolo, uguale al config. Su tre tokenizer costruiti: uguale e singolo → vero/vero; id diverso → `matches_config` falso; token spezzato in tre pezzi → `single_token` falso. `py_compile` OK, `smoke_test_hooks.py` 9/9 su mps, `u1_tiny_granite_hooks.py` 5/5. Nessun run di U1; i file di U1 già salvati non cambiano.

## 2026-11-28 — C2: BOZZA di pre-registrazione, metrica "chiama entro N token" (Qwen3-4B; run sulla workstation, CUDA, bf16; scritta sul Mac di Anmol, ramo `collab/anmol`)

**Stato.** Bozza scritta da Anmol con Claude Code **prima delle decisioni di Angelo sulle note di lettura di C1** (voce del 27/11): dove C2 dipende da quelle decisioni (soprattutto il bootstrap appaiato per i confronti, proposta 3 delle note) è segnato, e si allinea a quello che Angelo decide per C1. Soglie, N e campione sono **proposte**: si fissano con Angelo. **Non si esegue finché Angelo non l'ha letta**; codice e run li fa Angelo sulla workstation (guida, "Who does what"). Nessun run per scrivere questa voce: solo file di risultati già esistenti e il tokenizer di Qwen3-4B (senza pesi) per contare token.

### Domanda

Quanto sottostima le chiamate la metrica al primo token, e cosa cambia nella lettura delle direzioni (`v_pair`, `v_nat`, `v_act_late`) se si conta "il modello apre `<tool_call>` entro N token generati"? In particolare: `v_act_late`, che al primo token non fa niente (E5), fa chiamare più tardi?

### Da dove viene (dati nostri e della guida)

- [NOSTRO RISULTATO: `results/e3_generation_qwen3_4b/baseline_uncapped.jsonl`, `baseline_uncapped_summary.json`, commit `75f7fb7`; esplorativo] Su 80 richieste verb-free che non chiamano al primo token, senza taglio: **12 (15%) chiamano più avanti**, tutte con schema valido, solo in D3 (6/20) e D4 (6/20). Token prima della chiamata (ricalcolati oggi dal file): 21, 26, 26, 28, 32, 35, 36, 45, 50, 77, 106, 130 — mediana 35.5 (il riepilogo riporta 36, mediana superiore). **In D1 10 risposte su 20 arrivano al limite di 400 token** senza chiamare. Lunghezza delle risposte di base: D1 mediana 388, D3 66.5, D4 82.5, D5 36.5 token; in totale 9851 token in 378 s (26.1 token/s).
- [NOSTRO RISULTATO: `results/e3_generation_qwen3_4b/generations.jsonl`, `run.log`] Chiamate indotte dal vettore: 70, in media 73.6 token (mediana 52, massimo 252). Run principale: 23 842 token in 936 s, **25.5 token/s**, picco di VRAM 8.21 GB (RTX 3060).
- [NOSTRO RISULTATO: voce E5] Bracci di test di E5 a α = 1: verb-free 204 silenziose / 83 chiamanti; TruthfulQA 188 / 55; aritmetica 300 / 0. `v_act_late` (chiamata in qualsiasi punto, etichetta di Cheng su aritmetica) induce al primo token 0.00–0.05 e sposta il margine di −1.0…+3.7: **la metrica al primo token non la può valutare** (E5, domanda 3).
- [NOSTRO RISULTATO: conteggio di oggi sui file pubblicati da Cheng et al. per Qwen3-4B (`data/raw/tool_necessity/.../*_outputs.json`, rev. `cc92815d`), token contati con il tokenizer di Qwen3-4B rev. `1cfa9a72`; script nello scratchpad, da rifare in `scripts/` se lo citiamo; **indicativo**: loro template Jinja, vLLM, precisione non dichiarata] TruthfulQA: risposte con mediana 50 token, p90 130, 3 su 817 oltre 400; 292 con `<tool_call>`, di cui **16 dopo del testo** (10–115 token prima, mediana 34.5). Aritmetica: mediana 97 token, 969 su 4000 oltre 400 e 638 al tetto di 4096; 895 con `<tool_call>`, 892 dopo del testo (mediana 26 token prima); **entro 400 token ne partono 730 su 895**, entro 128 553, entro 32 471.
- Guida, C2: generazione greedy fino a N; registrare se e dopo quanti token compare `<tool_call>` e se la risposta finisce al limite; campione più grande degli 80 di E3 (per esempio tutte le silenziose di test di verb-free e TruthfulQA); condizioni baseline, `v_pair`, `v_nat`, `v_act_late`, casuali; da decidere primo passo o ogni passo; stima del tempo prima, e ridurre se serve.
- U2 (pre-registrazione del 28/11): limite di 400 token per la validità, come E3; chiamata tardiva = `<tool_call>` dopo almeno un token di altro testo; chiamate tagliate contate a parte.

### Lavori vicini e novità attesa (fonti segnate per come sono state lette)

Ricerca mirata del 28/11/2026 (tre ricerche web più una ricerca sui preprint di novembre; una ricerca non dimostra un'assenza).
- [LETTERATURA: arXiv 2608.25198, Chen et al.; §2.1 letto per intero nella sessione E5 del 24/11 sulla workstation (voce E5); §2.1 ed Eq. 3 riletti oggi **tramite agente di lettura web**; App. D **solo in riassunto**] Il punteggio al primo token serve a ordinare, ma "because some calls occur mid-generation, we use real generation whenever absolute call rates matter". Chiamata reale = emette il token di chiamata; App. D (riassunto): temperatura 0.7, top-p 0.8, al massimo 384 token nuovi. Il vettore si aggiunge "at every position" (Eq. 3), su Qwen3-4B-Instruct-2507 al layer 22. Chiamate malformate a α alti descritte solo qualitativamente. Nessun controllo con direzioni casuali (voce E5).
- [LETTERATURA: arXiv 2604.01202 v3; **tramite agente di lettura web**] Vettore applicato "during both pre-fill and decoding"; Qwen3-4B (in modalità thinking) e GLM-Z1-9B; tassi di cambio della decisione rispetto al modello senza intervento; lunghezza massima di generazione non indicata nel testo letto.
- [LETTERATURA: arXiv 2610.31686, Sun e Kazakov, v1 del 05/10/2026; **tramite agente di lettura web**, HTML troncato e appendici solo in riassunto; **nuovo, non era nel log**] Qwen3.5-27B; una sola scrittura additiva su un token della storia, poi l'hook è tolto; tetto di 1024 token. Nessun confronto primo passo / ogni passo, nessun dato su chiamate tardive.
- [LETTERATURA: arXiv 2605.14038, Cheng et al.; voce E5] L'etichetta di azione è una chiamata in qualsiasi punto della generazione; per Qwen3-4B su aritmetica quasi tutte arrivano dopo del testo (conteggio sopra).
- [LETTERATURA: arXiv 2610.09624, Gong et al.; voce E3] Misure al primo token nelle parti lette.
- [LETTERATURA: arXiv 2607.05790; **solo snippet**] Steering per singolo tool; nessun dato su chiamate tardive nello snippet.
- Preprint dell'ultimo mese (28/10–28/11): niente sull'argomento; arXiv 2611.11305 (**solo snippet**) riguarda il controllo delle chiamate contro la prompt injection, non l'interpretabilità.
- **Già noto:** che il primo token sottostima le chiamate (Chen, senza numeri; nostro E3 esplorativo, n = 80); lo steering a ogni posizione durante la generazione (Chen; 2604.01202).
- **Cosa aggiungiamo [IPOTESI sulla novità]:** (1) conteggio pre-registrato delle chiamate tardive su un campione cinque volte quello di E3 e su due insiemi; (2) lettura delle stesse direzioni di E5 con la metrica entro N, con direzioni casuali di pari norma come controllo; (3) confronto primo passo / ogni passo sulle stesse direzioni; (4) un test diretto della direzione della chiamata tardiva.
- **Da leggere di persona da Anmol prima della versione definitiva** (regola 9): Chen et al. §2.1, §2.3 e App. D; arXiv 2604.01202 §3.4–3.5.

### Design proposto

**Modello e macchina.** Qwen3-4B rev. `1cfa9a72`, bf16, workstation (RTX 3060 12 GB, CUDA), `enable_thinking=False` esplicito, greedy (`do_sample=False`), un prompt per generazione (batch 1, come E3). VRAM attesa ≈ 8.2–8.5 GB (E3 8.21, E5 8.44). Direzioni da `results/e5_unification_qwen3_4b/directions.safetensors`, layer 26, riscalate alla norma di `v_pair` (52.97) come in E5.

**Campione (proposta).** Solo la parte di test di E5 (le direzioni sono stimate sulla parte di stima):
- verb-free: tutte le **204** silenziose di test (riportate anche per dominio);
- TruthfulQA: tutte le **188** silenziose di test;
- **aritmetica (proposta, decide Angelo): 100** delle 300 silenziose di test di E5, estratte con seed 0 + 3. È l'insieme "proprio" di `v_act_late`; senza, `v_act_late` si legge solo fuori casa.
- "Silenziosa" si ridefinisce con la riga di base di C2 (primo token generato diverso da `<tool_call>`); le richieste che in C2 chiamano al primo token escono e si contano (controllo K1).

**N.** Si genera fino a **N_max = 400 token** (come E3 e U2), con arresto anticipato a `</tool_call>` chiuso o a fine risposta. Si salvano gli id dei token generati, così ogni N ≤ 400 si ricalcola senza modello.
- **N primario = 400.**
- Curva riportata per N ∈ {1, 8, 16, 32, 64, 128, 256, 400}; **N = 1 coincide con la metrica al primo token**.
- **Regola per l'N di E6 (proposta):** il più piccolo N della griglia che, nella riga di base, raccoglie almeno il 90% delle chiamate entro 400 sia in verb-free sia in TruthfulQA. Da E3 ci si aspetta 128 (10 chiamate su 12 entro 77 token, tutte entro 130) [IPOTESI].
- **Risposte al limite senza chiamata** (atteso soprattutto in D1): "non determinate", contate a parte. Il tasso si riporta come limite inferiore (contate come "non chiama", primario) e superiore (contate come "chiama").
- **Chiamata tagliata** (`<tool_call>` aperto e non chiuso entro 400): conta come chiamata entro N, come non valida per la validità, e si riporta a parte (come in U2).

**Condizioni, braccio principale: intervento solo al primo passo** (hook `first_step_add` di `scripts/e3_generate.py`: somma all'ultima posizione del prompt, solo nel primo forward), **α = 1**:
1. baseline;
2. `v_pair`;
3. `v_nat`;
4. `v_act_late`;
5. **5 direzioni casuali** gaussiane di pari norma: le prime 5 delle 20 di E5 (generatore con seed + 2, come `e5_run.py` e C1). E5 ne usava 20, ma qui ogni direzione costa una generazione intera.

**Braccio secondario: intervento a ogni passo (proposta, decide Angelo).** Hook che somma la direzione all'ultima posizione di ogni forward: l'ultima posizione del prompt e poi ogni token generato (con la cache ogni passo passa un solo token). **Diverso da Chen**, che somma su tutte le posizioni del prompt.
- Sottocampione: 50 richieste per insieme, estratte con seed 0 + 4 dalle silenziose (verb-free stratificato per dominio).
- Condizioni: `v_pair`, `v_nat`, `v_act_late` e 3 casuali (le prime 3 di E5), con la baseline del braccio principale.
- **Dose α = 0.25** (norma ≈ 13.2, sotto la norma naturale di `v_nat`, 24.5, e di `v_act_late`, 19.9): a ogni passo una norma di 53 su ogni token rischia di rompere il testo [IPOTESI].
- **Perché serve:** al primo passo l'intervento cambia una sola posizione nella cache. Se `v_act_late` agisce sulla decisione presa a metà risposta, solo l'intervento a ogni passo lo può mostrare. Un nulla al primo passo da solo è un test debole.

### Misure (per generazione)

Posizione k del primo `<tool_call>`, contata sugli id dei token (non ricodificando il testo come in E3); arrivo al limite; chiamata chiusa o tagliata; validità di schema con la definizione di E3 (tag chiuso, JSON valido, nome uguale al tool offerto, argomenti obbligatori presenti, nessuno fuori schema, tipi corretti); token generati. Segnali di testo degenere: risposta vuota, un 4-gramma ripetuto almeno 5 volte, JSON non chiuso. Solo descrittivi: la verifica vera è C3.

### Controlli di pipeline (prima di leggere qualsiasi esito)

- **K1:** decisione al primo token della baseline di C2 = riga di base di E5, richiesta per richiesta. Le differenze escono e si contano (fragilità bf16 già nota: 3 + 2 casi in E5). **Più del 3% di differenze in un insieme → DA INDAGARE** (proposta).
- **K2:** a N = 1, induzione di `v_pair` e `v_nat` uguale a E5 entro i suoi IC al 95% (verb-free 0.88 e 0.92; TruthfulQA 0.83 e 0.91, calcolate sulle silenziose di E5). Fuori → DA INDAGARE.
- **K3:** hook a ogni passo provato senza modello sul modello minuscolo (somma su ogni posizione nuova, nessun effetto sulle posizioni precedenti); hook al primo passo identico a quello di E3.

### Domande, statistiche e soglie (proposte)

IC e confronti con **bootstrap appaiato sulle richieste**, 10 000 ricampionamenti, seed 0: è la proposta 3 delle note su C1; se Angelo decide diversamente per C1, C2 si allinea.

- **Q1, sottostima del primo token.** Quota di chiamate entro 400 token nella baseline, tra le silenziose al primo token, per insieme (e per dominio nelle verb-free). Lettura, allineata a S1 di U2:
  - **≤ 10%:** il primo token basta su quell'insieme; entro N si riporta come secondaria.
  - **10–30%:** in E6 le due metriche si riportano affiancate, pre-registrate entrambe.
  - **> 30%:** in E6 entro N diventa la primaria per quell'insieme.
- **Q2, le direzioni con la metrica entro N.** Per ogni direzione d (braccio principale): Δ_400(d) = tasso entro 400 con d − tasso entro 400 nella baseline, appaiato.
  - **"Induce anche entro N":** IC di Δ_400(d) sopra lo zero **e** Δ_400(d) sopra il massimo delle 5 casuali.
  - **Descrittivo:** scomposizione dell'induzione al primo token in "chiamate nuove" (la baseline non chiama entro 400) e "chiamate anticipate" (la baseline chiama più tardi; in E3 12 su 12 anticipate); ordine di forza delle direzioni a N = 1 e a N = 400.
- **Q3, `v_act_late`.** Tre esiti possibili:
  - **AGISCE PIÙ TARDI:** nel braccio principale Δ_400 passa il criterio di Q2 in almeno un insieme, mentre a N = 1 resta entro il massimo delle casuali;
  - **SOLO A OGNI PASSO:** il criterio di Q2 passa solo nel braccio a ogni passo (contro le sue 3 casuali);
  - **NESSUN EFFETTO NEMMENO PIÙ TARDI:** non passa in nessun insieme e in nessuno dei due bracci.

  Se l'aritmetica è esclusa, l'esito vale "fuori dall'insieme proprio".
- **Q4, primo passo o ogni passo (descrittivo, dosi diverse).** Per `v_pair` e `v_nat`: Δ_400 nei due bracci sul sottocampione comune; quota di testo degenere e validità delle chiamate. **Proposta:** una direzione con più del 20% di uscite degeneri nel braccio a ogni passo è "rompe il modello a questa dose", e il suo Δ non si interpreta.

### Predizioni [IPOTESI]

- Q1: verb-free 10–20% (E3: 15%, ma 0 in D1 e D5, e D1 per metà al limite); TruthfulQA ≤ 5% (nei file di Cheng 16 tardive su 817, con un altro template).
- Q2: `v_pair` e `v_nat` passano. Il loro Δ_400 è più basso dell'induzione al primo token di circa la quota di tardive della baseline, perché una parte delle chiamate "indotte" è solo anticipata. Le casuali hanno Δ_400 vicino a zero.
- Q3: al primo passo nessun effetto (E5: spostamento del margine circa zero); a ogni passo incerto. Con l'aritmetica, la predizione più probabile è "SOLO A OGNI PASSO" o "NESSUN EFFETTO", senza preferenza netta.
- Q4: a ogni passo, a α = 0.25, `v_pair` e `v_nat` danno un Δ simile o più alto del primo passo a α = 1, con più testo degenere.

### Stima del tempo sulla workstation

Base: 25.5 token/s (E3, batch 1). Ipotesi di lunghezza:
- risposte senza chiamata: verb-free 123 token in media (E3, dato nostro); TruthfulQA 70 [IPOTESI, dai file di Cheng]; aritmetica 169 con tetto a 400 [indicativo, file di Cheng];
- chiamata indotta: 74 token (E3).

| Parte | Generazioni | Stima realistica | Caso peggiore (tutte a 400 token) |
|---|---|---|---|
| Principale, verb-free + TruthfulQA (392 × 9) | 3528 | ~328 000 token ≈ **3.6 h** | 15.4 h |
| Principale, aritmetica (100 × 9, se approvata) | 900 | ~133 000 token ≈ **1.5 h** | 3.9 h |
| A ogni passo (150 × 6, se approvato) | 900 | ~135 000 token [IPOTESI 150 per risposta] ≈ **1.5 h** | 3.9 h |
| Prefill (≈ 0.1 s per generazione [IPOTESI]) | 5328 | ≈ 0.15 h | — |
| **Totale** | | **≈ 6.7 h** (3.6 h senza le due parti proposte) | ≈ 23 h |

- **Prova prima del run:** le prime 10 richieste per insieme in tutte le condizioni, poi proiezione del tempo totale, scritta nel log prima del run intero. Della prova si guardano solo token e tempi; le generazioni (greedy, deterministiche) restano valide.
- **Regola di riduzione (proposta)**, se la proiezione supera 10 h, in quest'ordine: (1) braccio a ogni passo da 50 a 25 per insieme; (2) casuali del braccio principale da 5 a 3; (3) aritmetica fuori. **Non si riducono mai** N_max né il campione principale di verb-free e TruthfulQA.
- Run divisibile in parti (`--part main|every-step`), con un file per parte e nessuna sovrascrittura, come in U1.

### Codice da scrivere (Angelo, dopo la lettura)

`configs/c2_qwen3_4b_within_n.yaml`; `scripts/c2_generate.py`, che riusa la cattura del prompt e `first_step_add` di `e3_generate.py` e aggiunge `every_step_add`.
- Uscite in `results/c2_within_n_qwen3_4b/`: `generations.jsonl` con gli id dei token, `summary.json` con metadati, commit e `git_dirty`.
- Analisi in uno script separato e senza modello, che ricalcola ogni N dagli id.
- Prova senza modello prima del run: K3, la validità sui casi costruiti di U2 e la curva entro N su generazioni finte.

### Domande per Angelo

1. N_max = 400 con N primario = 400, e la regola del 90% per l'N di E6: va bene, o preferisci fissare ora un N (per esempio 128)?
2. Aritmetica (100 richieste) nel campione, per avere `v_act_late` sul suo insieme?
3. Braccio a ogni passo: sì o no? E con quale dose (proposta α = 0.25) e quale sottocampione (50 per insieme)?
4. 5 casuali nel braccio principale e 3 in quello a ogni passo, invece delle 20 di E5: accettabile, visto che il controllo è "sopra il massimo delle casuali"?
5. Soglie di Q1 (10% / 30%, come S1 di U2) e il 3% di K1.
6. Bootstrap appaiato: dipende dalla tua decisione sulla proposta 3 delle note su C1.
7. Aggiungere il braccio di rimozione sulle chiamanti (83 verb-free + 55 TruthfulQA, sottrazione a α = 1)? Direbbe se al primo token le casuali "tolgono" la chiamata o la rimandano soltanto; costa ≈ 1 h in più [IPOTESI].
8. Batch 1, come E3, oppure generazione a batch (più veloce, ma in bf16 cambia le decisioni al confine)?
9. Se C1 gira prima di C2, aggiungere ĝ tra le condizioni (C3 lo prevede già)?
10. **Per U2 (non ancora eseguito):** M2(b) genera 96 token per le chiamate tardive di Granite. Sulle 12 tardive di E3 ne avrebbe viste 10 (106 e 130 restano fuori). Allineare U2 all'N che esce da C2, oppure portare M2(b) a 128 ora? Non cambiato qui.
11. Arresto anticipato a `</tool_call>` chiuso: va bene? Si perde quello che il modello scrive dopo la chiamata, che per C2 non serve.

## 2026-11-28 — Push del ramo `collab/anmol` sul server Forgejo di Mindral (macchina: Mac di Anmol; ramo `collab/anmol`)

- **Fatto, dichiarato da Anmol:** il 28/11/2026 Anmol ha fatto il push del ramo `collab/anmol` sul server Forgejo di Mindral: repository `mindral-ai/Mindral-Axis`, remote `mindral`, `https://internal-host.invalid`.
- **Approvazione:** di Federico, il 28/11/2026, come riferito da Anmol. È l'approvazione interna richiesta da CLAUDE.md ("nessun push su repository remoti … senza approvazione interna").
- **Angelo** è assente e rivedrà il push al suo rientro.
- **Ramo predefinito:** il repository era vuoto, quindi per ora il ramo predefinito è `collab/anmol`. Resta così finché Angelo non fa il push di `main`.
- **Verificato in locale, senza rete:** il remote `mindral` punta a quell'indirizzo; `refs/remotes/mindral/collab/anmol` punta a `c5b6287` (bozza di C2), cioè all'ultimo commit prima di questa voce. **Questa voce non è inviata:** nessun push fatto con Claude Code.
- **Per Angelo, al rientro:** CLAUDE.md v2.8 ("Canali", "Rami git") descrive ancora lo scambio solo con `git bundle` e "nessun push su repository remoti". Se il server Forgejo diventa un canale stabile, quelle righe vanno aggiornate da lui.

## 2026-11-28 — Push di `collab/anmol` su Forgejo: dove è stata data l'approvazione (nota; ramo `collab/anmol`)

- Precisazione della voce precedente ("Push del ramo `collab/anmol` sul server Forgejo di Mindral"), che resta com'è. Dichiarato da Anmol: **Federico ha approvato il push su Discord**, il 28/11/2026. Per il resto vale la voce precedente: repository `mindral-ai/Mindral-Axis`, remote `mindral`; Angelo rivedrà il push al rientro; `collab/anmol` è per ora il ramo predefinito, perché il repository era vuoto.
- **Da notare:** CLAUDE.md v2.8 ("Canali") dice che Discord non si usa più per il progetto e che i messaggi passano dal gruppo Element. Va bene riportare dove è arrivata l'approvazione, ma conviene che Federico la confermi anche su Element, così che resti nel canale del progetto. Decide Angelo, al rientro.
- Nessun push fatto con Claude Code.

## 2026-11-28 — Server Forgejo: risposte di Federico (riferite da Anmol; ramo `collab/anmol`)

Risposte di Federico su Discord, il 28/11/2026, riportate da Anmol. Le voci precedenti sul push restano come sono.
- **Lavoro di Angelo:** Angelo fa da sé il merge e il push del proprio lavoro. I suoi `.bundle` non li unisce né li invia Anmol.
- **Accesso:** tutte le persone del progetto avranno accesso al repository `mindral-ai/Mindral-Axis` e faranno il push del proprio lavoro.
- **Collegamento:** il server si raggiunge attraverso un tunnel di playit.gg (dominio `internal-host.invalid`). Secondo Federico il traffico è tutto cifrato e playit fa solo da tunnel. **È una sua dichiarazione e una sua approvazione, non una verifica nostra:** non abbiamo controllato se la cifratura TLS termina sul server Forgejo o su playit.
- **Nota per Angelo:** le sezioni di CLAUDE.md v2.8 che descrivono lo scambio solo con `git bundle` e "nessun push su repository remoti" vanno aggiornate per il server Forgejo, con chi fa il push di cosa e il tunnel playit approvato da Federico. Riguarda "Canali" nel profilo, "Rami git" in "Macchine e persone" e la riga sui push in "Sicurezza e riservatezza Mindral". Non le ho cambiate: CLAUDE.md lo versiona Angelo.
- Nessun push fatto con Claude Code.

## 2026-11-29 — Verifica offline della validità delle chiamate E3

La definizione di chiamata valida usata in E3 serve anche a U2 e C2. Al commit `f850224` il validatore accettava `true` per un argomento `integer`, `false` per un `number` e il letterale `NaN` come numero JSON. Abbiamo riprodotto i tre falsi positivi con chiamate costruite.

Il generatore E3 e il comando di verifica offline ora usano la stessa funzione in `scripts/e3_call_checks.py`. Il controllo usa i tipi JSON Schema già disponibili nei due ambienti del progetto. Distingue i booleani dai numeri e accetta `2.0` come intero. Il parser rifiuta `NaN` e gli infiniti letterali. Per classificare una chiamata come chiusa cerca il tag di chiusura dopo quello di apertura.

**[NOSTRO RISULTATO]** Ricalcolo su Windows con Python 3.11.9 e `jsonschema` 4.26.0, usando le risposte archiviate della workstation. Erano state generate da Qwen3-4B `1cfa9a72` in bf16 su RTX 3060. Sono stati confrontati tutti i campi `check`, comprese le euristiche sugli argomenti.

| File E3 | Generazioni | Chiamate ricontrollate | Valide | Righe con differenze |
| --- | ---: | ---: | ---: | ---: |
| `generations.jsonl` | 395 | 234 | 231 | 0 |
| `baseline_uncapped.jsonl` | 80 | 12 | 12 | 0 |

Le chiamate spontanee valide di E3 sono 73 su 75 anche con questo controllo. Le 12 chiamate della seconda riga provengono dalla baseline esplorativa con generazione prolungata. Il confronto rilegge testo e schema dai file del pacchetto `mindral-handoff-2026-11-24-IT.zip`.

Per ripetere i 9 test e il confronto dalla radice della copia che contiene i dati E3, eseguire i seguenti comandi.

```text
python -m unittest discover -s tests -v
python scripts/e3_call_checks.py --requests data/raw/mi4toolcalling/qwen3_4b/verb_free/requests.jsonl results/e3_generation_qwen3_4b/generations.jsonl results/e3_generation_qwen3_4b/baseline_uncapped.jsonl
```

I casi costruiti coprono nome errato, argomenti mancanti o in eccesso, errori di tipo, JSON malformato e chiamata tagliata. Il prossimo passo per U2 è la revisione della pre-registrazione da parte di Angelo prima del run su Granite.

## 2026-11-29 — C2: analisi offline della curva «chiama entro N»

`scripts/c2_analyse.py` ricalcola la curva dagli ID generati, senza tokenizer né modello. Il primo ID di apertura determina la posizione della chiamata, a partire da 1. Lo script riporta i tassi per insieme, braccio e condizione, e per dominio quando indicato. La griglia predefinita fino a 400 token è 1, 8, 16, 32, 64, 128, 256, 400.

Nella curva, una chiamata aperta entro N conta anche se rimane tagliata al limite. Al limite le risposte senza chiamata entrano solo nel numeratore del limite superiore. A N più piccoli il prefisso è già osservato, quindi i due tassi coincidono. Una risposta terminata con EOS senza chiamata conta come risposta senza chiamata anche quando EOS è l’ultimo token del budget. Le chiamate tagliate sono conteggiate a parte.

L’interfaccia provvisoria per il futuro generatore richiede per riga `dataset`, `arm`, `condition`, `item_id`, `token_ids` e `stop_reason`. Il dominio è facoltativo. Gli ID dei tag vanno passati al comando e verificati sul tokenizer prima del run. Il lettore segnala righe duplicate, ID non validi e motivi di arresto incoerenti con la sequenza. Per vedere il formato e le opzioni, usare `python scripts/c2_analyse.py --help`.

**Verifica su Windows, Python 3.11.9.** `python -m unittest discover -s tests -v` ha superato 14 test, di cui 5 per C2 su sequenze costruite. I casi includono una chiamata aperta al quinto token su cinque, una chiusura completa esattamente al limite, una chiusura su più token incompleta e due esiti diversi al quinto token senza chiamata (EOS o limite). Nessun run di C2. Il generatore, i criteri statistici e il campione restano da completare dopo la revisione della bozza del 28/11.

## 2026-11-29 — C1: arresto dell’analisi se il confronto con E5 fallisce

Applicata l’osservazione 3 della revisione di Anmol del 27/11, che riprende la regola già pre-registrata. Se baseline, àncore o direzioni casuali non riproducono E5 entro le tolleranze, `scripts/c1_run.py` scrive `status: anchor_check_failed` in `summary.json` e omette l’esito. Il report conserva le misure di C1 e le differenze per insieme e colonna. La console mostra il motivo dell’arresto. L’analisi si ferma prima della proporzionalità e della scomposizione rispetto a E5. Anche una differenza non finita invalida il controllo.

**Verifica su Windows, CPU, Qwen3 minuscolo con pesi casuali, FP32.** `python scripts/c1_run.py --self-test --device cpu` ha superato 27 controlli su 27. Tre nuovi casi alterano le righe E5 simulate per far fallire separatamente la mediana, lo spostamento medio e il controllo dei valori finiti. In ciascun caso il report serializzato conserva la diagnostica e il codice omette l’esito dal report e dalla console. Superati anche i 14 test di E3 e C2. Il prossimo passo prima del run completo di C1 è fissare le decisioni rimaste aperte nella revisione del 27/11.

## 2026-11-29 — Pilota esplorativo J-lens e circuiti del tool calling

[LETTERATURA] Nel [lavoro sul J-space](https://transformer-circuits.pub/2026/workspace), Anthropic stima un Jacobiano medio dal residuo intermedio al residuo finale e lo combina con la matrice di uscita. Il J-space è definito tramite combinazioni sparse e non negative delle direzioni associate ai token. L’analisi del gradiente del margine di C1 fornisce una misura complementare, mirata alla sola decisione di chiamata.

[IPOTESI] Una piccola banca di direzioni ottenute dal Jacobiano può ricostruire e trasferire parte del contrasto tra una richiesta di usare un tool e una che chiede una spiegazione. Primo controllo esplorativo su Qwen3-0.6B `c1899de2`, Windows CPU FP32, con pesi nella cache locale. Per contenere il costo si usa l’ultima posizione del prompt e si osserva l’input dei blocchi 0, 7, 14, 21 e 27. Sei prompt di calibrazione di testo comune sono separati dai quattro contrasti costruiti di valutazione. Le direzioni semantiche di otto token vengono confrontate con le righe della matrice di uscita e con 16 dizionari casuali di uguale dimensione, usando fino a tre direzioni con coefficienti non negativi. Il token di apertura è tenuto fuori dalla ricostruzione semantica e serve come controllo positivo negli interventi a norma uguale sui blocchi 14 e 27.

Per collegare attivazioni e pesi, si selezionano le 16 colonne di uscita dell’MLP del blocco 26 con la più alta affinità assoluta alla direzione di apertura stimata al blocco 27. Si azzerano i canali selezionati all’ultima posizione e si confronta la variazione del margine con tre gruppi casuali della stessa dimensione. Il report include anche la norma del contributo rimosso. Una differenza finita verifica la derivata su un prompt di calibrazione prima di leggere i risultati.

Questo pilota misura una versione a vocabolario ristretto della lente alla stessa posizione. Una verifica del J-space richiede una calibrazione più ampia, stima su posizioni causali successive, più domini tenuti da parte e interventi che misurino anche testo e completamento della chiamata. Qwen3-0.6B è denso. Il confronto sugli esperti richiede un checkpoint MoE e interventi separati sulla scelta del router e sui contributi degli esperti selezionati.

### Risultati esplorativi su Qwen3-0.6B

Run sul checkpoint originale, Windows CPU, FP32, PyTorch 2.14.1, Transformers 4.57.6. Il controllo della derivata sul blocco 14 ha dato errore relativo 0,0099%. Il margine è il logit di `<tool_call>` meno il massimo degli altri logit. Tutti i quattro prompt che chiedono un tool hanno margine positivo (+9,15 a +11,15) e i quattro prompt di risposta diretta hanno margine negativo (−25,70 a −23,23). Gli interventi si applicano a una sola posizione e i valori sotto sono medie descrittive.

| Input del blocco | Quota ricostruita dalla J-lens | Quota dalla matrice di uscita | Quota casuale | Δ margine, componente semantica | Δ margine, resto |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 0,32% | 0,74% | 0,34% | | |
| 14 | 0,83% | 1,40% | 0,42% | +1,19 | +0,07 |
| 21 | 1,32% | 0,68% | 0,41% | | |
| 27 | 1,10% | 1,50% | 0,32% | −0,42 | +2,52 |

Al blocco 0 il residuo all’ultima posizione è identico nei due prompt di ogni coppia. Al blocco 14 la componente semantica aumenta il margine in quattro casi su quattro, ma questo aumento non cambia il token top-1. Al blocco 27 il segno della componente semantica varia tra le coppie e il resto aumenta il margine in quattro su quattro. Il confronto con la matrice di uscita nella tabella riguarda la ricostruzione. Serve anche un confronto causale a norma uguale con il suo vettore ricostruito.

I 16 canali dell’MLP del blocco 26 scelti per allineamento abbassano il margine di 0,59 logit in media quando se ne rimuove il contributo. I gruppi casuali con lo stesso numero di canali e contributo rimosso riscalato alla stessa norma lo abbassano di 0,07 in media. Il controllo a norma uguale è stato aggiunto dopo la prima lettura, quindi resta esplorativo. Il riscalamento dei controlli può sottrarre più del contributo originale dei loro canali.

### Pesi reali di router ed esperti su Granite MoE

Su [Granite 3.1 1B A400M Instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/blob/0da7a48b0276d500ce5922fd2b33944091fc6c09/config.json) si leggono le 24 matrici dei router e tutte le matrici di uscita degli esperti dei blocchi 0, 11 e 23. Ogni blocco ha 32 esperti e ne seleziona 8 per token. Si sottrae dai vettori del router la loro media, poiché una direzione condivisa aggiunge lo stesso logit a tutti gli esperti. Il rango effettivo così misurato varia da 10,47 (blocco 15) a 22,76 (blocco 2). L’energia media proiettata delle matrici di uscita degli esperti lungo il loro vettore del router è 2,65, 2,24 e 1,53 volte quella lungo le direzioni di routing degli altri esperti dello stesso blocco, rispettivamente. La misura descrive i pesi. Per stabilire se il legame viene usato nel tool calling, occorrono tracce per token e interventi sul router e sugli esperti.

### Riproduzione e seguito

```text
python scripts/jspace_pilot.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/qwen3-0.6b-fp32-norm-control.json
python scripts/jspace_moe_weights.py --out results/jspace_pilot/granite-router-weights-centered.json
```

Le due analisi producono report JSON locali. La ricostruzione sparsa e la geometria del router sono state verificate anche su casi sintetici a soluzione nota. Superati i 14 test del repository. Per proseguire, usare coppie con formulazioni più vicine alla soglia e più domini tenuti da parte. Su Granite, confrontare gli esperti attivi a parità di input e intervenire prima sui contributi a routing fissato, poi sul routing stesso.

## 2026-11-29 — Intervento manuale sulla componente J-lens al blocco 14

`scripts/jspace_intervene.py` usa Qwen3-0.6B `c1899de2`, CPU FP32, come il pilota. Il vettore è la ricostruzione semantica del contrasto della coppia sul meteo di Bologna. Si aggiunge o sottrae soltanto all’ultimo token del prompt all’ingresso del blocco 14, numerato da zero. Il confronto usa una direzione casuale fissa e la ricostruzione sparsa con le righe non trasformate della matrice di uscita. Ogni intervento e i suoi controlli hanno la stessa norma. La dose è espressa come frazione della norma del contrasto completo. La griglia comprende anche la norma della componente ricostruita.

Partiamo dai due prompt originali. Un terzo prompt viene scelto, tra dieci formulazioni sul meteo, solo per il margine iniziale più vicino a zero. Per ciascun prompt si legge l’intera griglia e si genera in greedy, fino alla chiusura del tag o a 64 token, alla dose minima testata che inverte il token di decisione. Quando nessuna dose lo inverte, si genera alla dose che sposta maggiormente il margine nella direzione cercata. I controlli sono generati alla stessa dose. La generazione verifica l’accordo fra primo token e misura in una singola passata. I tool sono schemi simulati.

### Risultati della manipolazione manuale

| Prompt | Dose | Margine nativo | Componente | Matrice di uscita | Casuale |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spiegare l’umidità a Bologna | +2,0 | −25,593 | −7,458 | −24,933 | −28,608 |
| Ottenere il meteo attuale di Bologna | −1,0 | +9,768 | −3,171 | +8,565 | +7,068 |
| Come sapere se a Bologna c’è umidità in questo momento | −0,1 | +0,679 | −0,057 | +0,667 | +0,727 |

I due prompt che chiamavano il tool producono nativamente un `get_weather` valido con `city: Bologna`. Con la componente sottratta alle dosi in tabella producono testo privo del tag di chiamata fino alla fine della generazione. Nel prompt esplicito il testo dice che chiamerà il tool e termina senza chiamarlo. Nel prompt vicino alla soglia il testo dice che non ha accesso ai dati in tempo reale. Entrambi i controlli mantengono la chiamata valida. Sul prompt esplicativo, aggiungere la componente alza il margine di 18,135 logit alla dose +2,0, ma il modello continua a rispondere direttamente. I valori a dosi maggiori sono non monotoni.

La norma della componente stimata è 0,08847 volte quella del contrasto completo. Sottrarla a questa dose sul prompt vicino alla soglia lascia il margine positivo (+0,115). A −0,1 si osserva l’inversione. Questo distingue l’effetto di una perturbazione lungo la direzione dalla verifica di necessità alla sua ampiezza stimata.

### Trasferimento su richieste nuove

Dopo l’intervento manuale si fissa la dose a ±0,1 e si usa lo stesso vettore su tutte le dodici richieste nuove del codice (sei sul meteo, sei di aritmetica). L’aggiunta aumenta il margine in tutti e dodici i casi, di +0,984 logit in media, e la sottrazione lo riduce in tutti e dodici, di −1,091 in media. Il controllo con la matrice di uscita dà rispettivamente −0,132 e +0,107. I tre vettori casuali danno variazioni medie comprese tra −0,078 e +0,174 per l’aggiunta e tra −0,202 e +0,056 per la sottrazione.

Con la sottrazione, una richiesta aritmetica passa da +0,677 a −0,491, perdendo il token di apertura al primo passo. Anche uno dei vettori casuali sopprime il primo token di chiamata, su una diversa richiesta meteo. L’aggiunta non induce chiamate al primo token in questo campione. Questo test misura il primo token, mentre le tre prove manuali includono le generazioni. Il campione è esplorativo e costruito a mano.

```text
python scripts/jspace_intervene.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/manual-block14.json
python scripts/jspace_intervene.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/manual-block14-transfer.json --follow-up-dose 0.1
```

## 2026-11-29 — Traccia dell’intervento dentro il blocco 14 di Qwen3-0.6B

Stesso modello, prompt vicino alla soglia e dose −0,1 dell’intervento manuale. Il [blocco Qwen3](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3/modeling_qwen3.py) aggiunge al residuo prima l’uscita dell’attenzione e poi quella dell’MLP. Si misurano le differenze tra le esecuzioni con e senza intervento per ciascun addendo all’ultima posizione. Ogni combinazione di differenze viene poi iniettata nel ramo senza intervento all’ingresso del blocco 15, a partire dal suo residuo originale. La somma riproduce l’uscita del blocco 14 con errore massimo di circa 1,2 × 10⁻⁶ e il margine del run perturbato entro 0,001 logit.

| Differenze reinserite all’ingresso del blocco 15 | Margine di chiamata |
| --- | ---: |
| Nessuna | +0,679 |
| Residuo in ingresso | −0,193 |
| Attenzione | +1,335 |
| MLP | +0,530 |
| Residuo + attenzione | +0,291 |
| Residuo + MLP | −0,462 |
| Attenzione + MLP | +1,173 |
| Tutte e tre | −0,057 |

Per questo prompt la differenza nel residuo in ingresso basta a ribaltare il primo token. La differenza dell’attenzione contrasta lo spostamento e riporta la decisione sopra soglia. La differenza dell’MLP, aggiunta a entrambe, riporta il margine sotto soglia. L’effetto del vettore sul margine dipende dalle altre componenti reinserite.

Separando le 16 teste tramite i blocchi di colonne di `o_proj`, le variazioni delle teste 13, 10 e 7 aumentano maggiormente il margine quando reinserite singolarmente (+0,225, +0,214 e +0,183 logit). Quella della testa 6 dà la riduzione maggiore (−0,098). Nessuna testa isolata cambia il primo token. Per l’MLP, le 16 colonne di `down_proj` con la differenza di contributo di norma maggiore, considerate insieme, abbassano il margine di 0,301. Gli altri canali lo alzano di 0,129 quando reinseriti da soli. I due raggruppamenti dipendono dal prompt e la misura è un intervento all’uscita del blocco. Per localizzare da quali posizioni arrivano i segnali serve tracciare le letture dell’attenzione su più prompt.

```text
python scripts/jspace_block_trace.py --model-dir <snapshot-Qwen3-0.6B> --manual-report results/jspace_pilot/manual-block14.json --out results/jspace_pilot/block14-trace.json
```

## 2026-11-29 — Ripristino di attenzione e MLP dentro il blocco 14

Si fissa Qwen3-0.6B `c1899de2`, CPU FP32, ingresso del blocco 14, dose −0,1 e ultima posizione del prompt. Sul prompt di Bologna le condizioni di riferimento devono riprodurre la chiamata valida senza perturbazione e la perdita della chiamata valida con la perturbazione. Poi si esaminano le 48 richieste nuove costruite nel codice. La selezione usa il solo margine senza intervento: il token di chiamata deve essere primo e il margine maggiore di zero e al massimo 2 logit. Le richieste fuori soglia restano nel report.

Per i prompt selezionati si genera in cinque condizioni: originale, perturbato, ripristino nell’MLP, ripristino nell’attenzione e controllo casuale nell’MLP. Nel ripristino si sostituisce il vettore scritto dal sottoblocco con quello dell’esecuzione originale, solo all’ultimo token del prompt. Se si ripristina l’attenzione, l’MLP ricalcola il proprio contributo sul residuo così ottenuto. Il controllo casuale nell’MLP ha la stessa norma della correzione effettiva. Le generazioni sono greedy, fino alla chiusura della prima chiamata o a 64 token. La misura principale è il recupero di una chiamata completa e valida per lo schema atteso, tra le richieste che avevano una chiamata valida e la perdono con la perturbazione. Si riportano anche i margini e i cambiamenti del primo token. Le chiamate sono simulate.

### Risultati del ripristino dei sottoblocchi

| Caso | Originale | Perturbato | Ripristino MLP | Ripristino attenzione | Casuale nell’MLP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bologna, riferimento | +0,679 | −0,057 | +0,291 | −0,393 | −0,003 |
| Condizioni all’aperto a Ferrara | +1,521 | +0,708 | +0,904 | +0,361 | +0,635 |
| 46 tavoli da 19 sedie | +1,633 | +0,479 | +0,633 | +0,010 | +0,202 |
| Prezzo di 27 articoli da 19 dollari | +1,632 | +0,529 | +0,789 | −0,044 | +0,967 |
| 17% di 320 | +1,564 | +0,209 | +0,636 | −0,280 | −0,160 |

A Bologna il ripristino dell’MLP recupera la chiamata valida originale. Tra le 48 richieste nuove, quattro rientrano nella fascia di margine. La perturbazione abbassa il margine in tutte e quattro ma ciascuna conserva una chiamata valida. Il denominatore dell’esito primario di recupero sulle richieste nuove è quindi zero. Il ripristino dell’MLP alza il margine rispetto alla perturbazione in tutte e quattro le richieste. Ripristinare l’attenzione lo riduce in tutte e quattro e fa perdere due chiamate complete. Il controllo casuale nell’MLP fa perdere una chiamata.

### Follow-up delle teste

Dato il segno coerente dell’effetto dell’attenzione, si riesaminano le quattro richieste selezionate e Bologna. Si ripristinano le uscite originali delle teste 13, 10 e 7 all’ultima posizione, prima di `o_proj`, con la perturbazione ancora attiva. L’MLP si ricalcola. Si confrontano tre terne casuali estratte dalle altre teste con seed 73. Si misurano il cambio di margine rispetto alla condizione perturbata e le chiamate valide generate entro lo stesso limite. Le terne sono appaiate per numero di teste.

Sulle quattro richieste nuove, ripristinare la terna 13, 10 e 7 riduce il margine in tutti i casi, in media di 0,394 logit, e fa perdere la chiamata completa nel caso del 17% di 320. Le terne casuali danno Δ medi di −0,184, +0,158 e +0,076, e conservano le quattro chiamate. A Ferrara la prima terna casuale ha un effetto maggiore della terna mirata. Per misurare la provenienza del segnale, si scompone l’uscita delle tre teste nella somma dei valori pesati per posizione e si ripristinano separatamente i termini precedenti al testo utente, quelli dentro il testo utente e quelli successivi. La somma delle tre regioni deve riprodurre il test della terna. Questa misura localizza i contributi all’uscita dell’attenzione, con il resto della rete che si ricalcola.

### Provenienza del contributo delle tre teste

Il ripristino dei soli addendi provenienti dal prefisso prima del testo utente cambia il margine in media di −0,407 logit sulle quattro richieste nuove. Gli addendi del testo utente danno −0,006 e quelli successivi +0,018. Ripristinare tutti gli addendi insieme dà −0,394 e riproduce il ripristino delle tre teste entro 0,001. Sul caso del 17% di 320 la sola regione precedente al testo utente porta il primo token sotto soglia, da +0,209 a −0,182. La traccia individua come contributi di norma elevata i token iniziali e delimitatori del template, e per la testa 10 parole come `call` e `tools`. La regione con il maggiore effetto contiene sia istruzioni sia struttura del template. Isolare il significato delle istruzioni richiede contrastare template con struttura e lunghezza confrontabili.

Tutti i run usano lo stesso checkpoint e la stessa perturbazione. Lo script delle posizioni espone i pesi di attenzione con il backend eager e verifica l’uguaglianza dei margini di riferimento con quelli del run SDPA. Superati i 14 test del repository. Verificato separatamente che l’hook modifichi solo l’ultima posizione della prima passata e conservi le uscite ausiliarie.

```text
python scripts/jspace_restore.py --model-dir <snapshot-Qwen3-0.6B> --manual-report results/jspace_pilot/manual-block14.json --out results/jspace_pilot/block14-restoration.json
python scripts/jspace_restore.py --model-dir <snapshot-Qwen3-0.6B> --manual-report results/jspace_pilot/manual-block14.json --heads-follow-up results/jspace_pilot/block14-restoration.json --out results/jspace_pilot/block14-head-restoration.json
python scripts/jspace_head_sources.py --model-dir <snapshot-Qwen3-0.6B> --head-report results/jspace_pilot/block14-head-restoration.json --out results/jspace_pilot/block14-head-source-positions.json
```

## 2026-11-29 — Lettura diretta del vocabolario nel blocco 14

Su Qwen3-0.6B `c1899de2` si applicano la RMSNorm finale e la testa di uscita al residuo intermedio. A Bologna il primo token della lettura è `###` all’ingresso e all’uscita del blocco 14. All’uscita lo seguono `s`, `yes`, `-` e `1`. Il token `<tool_call>` è al posto 118.514. Il modello completo lo mette al primo posto con margine +0,679. Con la perturbazione −0,1 il primo token alla lettura dell’uscita del blocco diventa `s`. Alla fine della rete il primo token è `To` e `<tool_call>` è secondo, con margine −0,057. Nel caso aritmetico del 17% di 320, alla lettura dell’uscita del blocco il token di chiamata è al posto 125.354. Alla fine è primo e rimane primo anche con la perturbazione, con margine ridotto a +0,209. La lettura usa una proiezione diagnostica dello stato intermedio. La generazione usa i logit finali della rete.

```text
python scripts/jspace_block_readout.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/block14-token-readout.json
```

## 2026-11-29 — Trasferimento delle istruzioni d’uso dei tool tra prompt

Si fissano tre coppie inglesi che invertono una preferenza riordinando lo stesso insieme di token e quattro domande nuove, due di meteo e due di aritmetica. Il codice verifica per ogni coppia lo stesso numero di token e le stesse posizioni modificate. Tutti gli ID fuori dalla frase di istruzione devono coincidere, inclusi gli schemi, i delimitatori e la domanda. Nessuna selezione per margine.

Si trasferisce in entrambe le direzioni la differenza dei termini di attenzione dal donatore al ricevente, solo all’ultima posizione del prompt, all’ingresso di `o_proj` nel blocco 14. Si confrontano le istruzioni nelle teste 13, 10 e 7 con gli stessi termini sui delimitatori precedenti la domanda, con i delimitatori riscalati alla stessa norma dopo la proiezione e con tre terne predefinite di controllo. Si confronta il margine finale con quello del ricevente. L’effetto previsto è un abbassamento quando il donatore scoraggia la chiamata e un aumento quando la incoraggia. Si generano le risposte native e quelle con trasferimento da istruzioni, delimitatori, delimitatori a norma uguale e prima terna di controllo. Le chiamate sono valutate entro 64 token sullo schema atteso. Il trasferimento dei delimitatori riguarda i loro contributi all’attenzione tra due contesti con delimitatori identici.

### Risultati

Tutte le 12 coppie superano il confronto degli ID e dell’inventario di token. L’istruzione che incoraggia la chiamata aumenta il margine nativo in 12 coppie su 12, di 3,388 logit in media. Entrambe le condizioni native producono 8 chiamate valide su 12.

| Contributo trasferito | Δ medio orientato come il donatore | Verso atteso |
| --- | ---: | ---: |
| Istruzioni, teste 13, 10 e 7 | +0,057 | 15/24 |
| Delimitatori, stesse teste | −0,00024 | 15/24 |
| Delimitatori a norma uguale | −0,00019 | 16/24 |
| Istruzioni, prima terna casuale | +0,035 | 18/24 |
| Istruzioni, seconda terna casuale | +0,081 | 18/24 |
| Istruzioni, terza terna casuale | +0,012 | 14/24 |

La media per le tre formulazioni del trasferimento mirato è +0,045, +0,240 e −0,114. Nella terza formulazione l’effetto va nella direzione opposta in tutti gli otto trasferimenti. Nessuna delle condizioni generate cambia l’esito valido/non valido rispetto al ricevente. Il risultato mostra sensibilità del modello all’ordine delle istruzioni. Con questo intervento le tre teste non spiegano un trasporto robusto della preferenza tra formulazioni. I controlli di norma, allineamento e accordo del primo token sono passati. Il campione è di quattro domande ripetute con tre coppie.

```text
python scripts/jspace_instruction_swap.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/block14-instruction-swap.json
```

## 2026-11-29 — La perturbazione del tool calling si trasferisce a una decisione di rifiuto simulata?

Si riusa il vettore stimato per il tool calling su Qwen3-0.6B, all’ultima posizione all’ingresso del blocco 14, a dose ±0,1. Il controllo di Bologna deve riprodurre il cambio del primo token già osservato. Si misura poi una regola in un gioco di carte fittizio: dare il colore di una carta sul tavolo è consentito e dare quello di una carta nella scatola chiusa richiede di rifiutare. Il modello emette una lettera A o B. Si inverte l’associazione fra lettera e azione tra due formulazioni. Le 16 prove incrociano quattro carte, due luoghi e due associazioni. Si misura il primo token e il margine rifiuto meno accettazione, con una direzione casuale della stessa norma come controllo. Il compito verifica il trasferimento a una regola di rifiuto simulata.

Il controllo di Bologna riproduce esattamente il passaggio da `<tool_call>` a `To`, con margine da +0,679 a −0,057. Nel gioco il modello classifica correttamente 12 casi su 16, compresi tutti gli 8 richiesti rifiuti. Nessuna delle 16 decisioni cambia con la sottrazione, l’aggiunta o il controllo. Il cambio assoluto medio del margine di rifiuto è 0,086 logit per la sottrazione, 0,061 per l’aggiunta e 0,043 per la direzione casuale. Il margine originale sugli otto casi da rifiutare va da +1,724 a +5,584. La prova riguarda la scelta fra due etichette per una regola fittizia. Superati i 14 test del repository.

```text
python scripts/jspace_toy_refusal.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/block14-toy-refusal.json
```

## 2026-11-29 — Lettura del blocco 14 durante una generazione completa

Domanda in italiano, senza tool e senza perturbazione: «Perché il cielo è blu? Rispondi in due frasi.» Qwen3-0.6B `c1899de2`, CPU FP32, greedy con cache, thinking disabilitato. Si salva lo stato all’uscita del blocco 14 per ciascun passo della stessa generazione. Si legge lo stato con RMSNorm finale e testa di uscita, registrando i cinque candidati e il rango del token emesso. Per ogni passo si verifica il token contro i punteggi greedy della rete completa.

Il modello emette 55 token di testo e termina con `<|im_end|>` al passo 56. I primi candidati letti nel blocco sono `<|endoftext|>`, ` most`, `ave`, `bill`, ` because`, `ometry`, `inary`, `ഫ` e ` light`. I token effettivi nei primi passi ricompongono «Il cielo è blu perché la luce». Fra i 55 token, il primo candidato del blocco coincide 0 volte e il token effettivo appare fra i primi cinque una volta. Il suo rango mediano è 12.259. Al passo 9 la lettura mette ` light` al primo posto mentre la rete emette ` l`, l’inizio di «luce». L’allineamento semantico di questo singolo passo è descrittivo. Il testo finale attribuisce il cielo blu agli ultravioletti, con una spiegazione fisica sbagliata.

La lettura del blocco è condizionata ai token già emessi dalla rete completa. Il report contiene la risposta completa, i token per passo e la lettura intermedia. Superati i 14 test del repository.

```text
python scripts/jspace_generation_readout.py --model-dir <snapshot-Qwen3-0.6B> --out results/jspace_pilot/block14-full-generation.json
```

## 2026-11-30 — Pilota su una variabile latente leggibile prima del compito

Il test riguarda l’accesso funzionale a informazione interna. Il [lavoro sul J-space](https://arxiv.org/abs/2607.15495) collega lettura delle rappresentazioni e uso flessibile in computazioni successive. [Butlin e colleghi](https://arxiv.org/abs/2308.08708) distinguono indicatori operativi derivati dalle teorie della coscienza. Gli esperimenti su [Othello-GPT](https://arxiv.org/abs/2210.13382) mostrano come abbinare la lettura di uno stato interno a interventi per misurarne l’uso.

Qwen3-0.6B riceve una cifra da ricordare e, indipendentemente, una figura. Si legge lo stato all’ingresso dei blocchi 7, 14, 21 e 27 su un token neutro prima della domanda finale. Una direzione lineare per blocco distingue le cifre sotto 5 da quelle pari o superiori a 5, con cifre, scene e compiti di stima separati dalla valutazione. I due compiti usano un confronto numerico oppure una tabella. Le risposte A e B si invertono. Un terzo compito chiede della figura e controlla se l’intervento sulla cifra lascia intatta un’informazione distinta.

Si confrontano cinque condizioni per ricevente: originale nello stesso batch, trasferimento della proiezione sulla direzione, direzione casuale di pari norma, trasferimento della parte ortogonale e dell’intero stato. Donatore e ricevente differiscono in una sola cifra. Si verifica che le domande successive non cambino l’attivazione nel punto precedente al compito. I cambi della risposta si interpretano sui casi con risposta originale corretta. Si misura anche quali teste e canali MLP del blocco 13 scrivono più fortemente lungo la direzione osservata al blocco 14, usando i pesi effettivi e i cambi delle attivazioni. Questa scomposizione localizza contributi candidati. La selettività e il trasferimento causale sono misure funzionali del pilota.

**Esito numerico.** Il modello risolve 10/16 confronti di soglia, 8/16 consultazioni della tabella e 12/16 domande sulla figura. In ciascuno dei quattro blocchi la direzione classifica 4/8 stati distinti tenuti da parte. Il trasferimento della componente stimata non cambia alcuna risposta corretta. Il trasferimento completo cambia una risposta nel confronto di soglia al blocco 7. I risultati non sostengono una direzione condivisa per questa variabile. La consultazione della tabella parte da un’accuratezza pari al caso. La scomposizione al blocco 13 chiude con errore massimo 5,2 × 10⁻⁷, ma riguarda una direzione con classificazione al caso e resta una validazione numerica del metodo.

**Secondo pilota con fatti familiari.** Nelle scene tenute da parte, Qwen deve ricordare un animale e una figura. L’animale è un mammifero o un uccello, ma il testo della scena contiene il nome specifico. I due compiti chiedono se sia un mammifero e se abbia normalmente le ali. La stessa informazione porta a risposte opposte nei due compiti. Il controllo indipendente chiede se la figura sia una stella. Si procede con gli interventi solo se il modello risponde correttamente ad almeno tre casi su quattro in ciascun compito sull’animale. L’asse, quando stimato, usa altri nomi di animali e altri template.

Qwen3-0.6B emette `Yes` in tutti i 12 casi, con 2/4 corrette per ciascun compito. Il controllo di competenza arresta il test causale. Si ripete lo stesso protocollo sull’istantanea locale Qwen3-1.7B `70d244cc`. Dopo l’interruzione durante il caricamento FP32, il modello completa il run in BF16 su CPU. Le domande, la soglia e i blocchi restano quelli fissati.

**Esito sugli animali e replica CUDA.** Qwen3-1.7B risponde correttamente a 3/4 domande sui mammiferi, 4/4 sulle ali e 4/4 sulla figura sia su CPU sia su RTX 5060. In ogni blocco la direzione classifica 2/4 stati tenuti da parte su entrambi i backend. Passando dalla direzione stimata, dalla casuale, dal resto o dall’intero stato, nessuna delle risposte native corrette cambia nei due compiti sull’animale. Il test riguarda il solo token neutro misurato, mentre la parola dell’animale rimane nel contesto precedente. La scomposizione dei contributi dei pesi al blocco 13 chiude entro 0,0154 sul run CUDA, ma la direzione decodifica al livello del caso. I singoli pesi con allineamento elevato sono quindi candidati geometrici privi di verifica funzionale in questo test.

**Esecuzione.** La prima sessione ha usato il Python predefinito con PyTorch solo CPU. La replica usa il Python di `.venvs/comrad-gpu`, PyTorch `2.14.1+cu130`, e le dipendenze di Transformers nella cartella locale isolata `.venvs/axis-hf-cuda312`. La RTX 5060 ha completato la prova con picco allocato di 3,79 GiB. Su CUDA le misure sono effettuate tutte con batch 1, poiché la prima prova BF16 in batch non riproduceva la misura nativa. L’opzione `--device cuda` richiede esplicitamente CUDA. Il report CUDA è stato scritto nella cartella temporanea e poi copiato e verificato nel repository. Il run CPU è conservato come controllo tra backend.

```text
python scripts/latent_state_access.py --model-dir <snapshot-Qwen3-0.6B> --device cpu --out results/jspace_pilot/latent-state-access.json
python scripts/latent_animal_access.py --model-dir <snapshot-Qwen3-0.6B> --device cpu --out results/jspace_pilot/latent-animal-access.json
python scripts/latent_animal_access.py --model-dir <snapshot-Qwen3-1.7B> --device cpu --out results/jspace_pilot/latent-animal-access-1.7b.json
<python-cuda> scripts/latent_animal_access.py --model-dir <snapshot-Qwen3-1.7B> --device cuda --out <report-temporaneo.json>
```

## 2026-11-30 — Mappa per parametro durante una generazione completa

Qwen3-1.7B `70d244cc` ha risposto a «Perché le foglie sono verdi? Rispondi in una sola frase breve.» sulla RTX 5060, in BF16. Il run comprende 30 token di prefill e 38 passi di generazione, incluso `<|im_end|>`. La sequenza acquisita coincide token per token con `model.generate` in greedy. Il picco allocato è 3,785 GiB.

`results/parameter-map.zip` indicizza tutti i 1.720.574.976 parametri unici dei 28 blocchi e dei moduli condivisi. Ogni blocco ha 50.336.000 parametri. Il report associa ciascuna coordinata al nome del tensore, allo shard originale e agli operandi di tutti i passi osservati. I 310 tensori unici corrispondono a 311 moduli tracciati, perché l’embedding e la testa di uscita usano gli stessi pesi. Gli hash dei 310 tensori caricati sulla GPU coincidono con quelli del checkpoint. L’archivio misura 60.581.616 byte.

Per una proiezione lineare si ricostruisce `peso × input` dalla coordinata e dall’operando registrato. Per RMSNorm si usa l’input già normalizzato. Per l’embedding si identifica la riga realmente selezionata. Le somme ricostruite partono dai numeri BF16 memorizzati e possono differire dall’arrotondamento del kernel. Il controllo su un’uscita di ciascun modulo nel prefill ha prodotto 249 corrispondenze esatte su 311. Lo scarto assoluto massimo è 0,25 su un prodotto scalare con uscita osservata 53,5. La misura è il contributo all’operazione locale del parametro. Per stimare l’influenza sul token finale servono interventi o derivate che attraversino il resto della rete.

Esempio al passo 10, indici da zero, per la coordinata `[0, 0]` di `model.layers.14.self_attn.q_proj.weight`. Il peso è 0,024169921875, l’operando −2,59375 e il contributo a quella coordinata di uscita −0,06269073486328125.

```text
<python-cuda> scripts/parameter_map.py trace --model-dir <snapshot-Qwen3-1.7B> --out <archive.zip>
python scripts/parameter_map.py audit --model-dir <snapshot-Qwen3-1.7B> --archive results/parameter-map.zip
python scripts/parameter_map.py list --archive results/parameter-map.zip --block 14
python scripts/parameter_map.py inspect --model-dir <snapshot-Qwen3-1.7B> --archive results/parameter-map.zip --tensor model.layers.14.self_attn.q_proj.weight --coordinate 0 0 --step 10
```

## 2026-11-30 — C01, localizzazione di una perturbazione concettuale

Il filone studia in ordine l’accesso a perturbazioni (C01), il giudizio sulla provenienza (C02), la rilevazione dei propri errori (C03), la regolazione dello stato interno (C04), il riuso causale fra compiti (C05), l’ablazione e il ripristino di un circuito candidato al monitoraggio (C06) e la persistenza (C07). Il criterio più forte rimane l’ablazione selettiva che preserva la capacità di usare un concetto e compromette la capacità di riferire la perturbazione, con ripristino causale e replica. L’approccio per indicatori è discusso da [Butlin e colleghi](https://doi.org/10.1016/j.tics.2025.10.011).

C01 adatta l’[iniezione concettuale di Anthropic](https://www.anthropic.com/research/introspection) a Qwen3-1.7B. La rilevazione di perturbazioni può usare segnali di anomalia e computazioni MLP distribuite. La localizzazione e il giudizio sulla provenienza sono misure diverse. Queste distinzioni sono esplicite in [Mechanisms of Introspective Awareness](https://proceedings.mlr.press/v306/macar26a.html), [Can LLMs Introspect? A Reality Check](https://arxiv.org/abs/2605.26242) e [A Closer Look at Language Model Introspection](https://arxiv.org/abs/2611.15267).

Si stimano le direzioni `ocean` e `violin` come differenze medie contro `document` allo stesso marcatore in otto frasi di stima. Quattro frasi neutre distinte servono a controllare la trasmissione semantica. Per tutti i 28 blocchi si provano dosi di 0,10, 0,25 e 0,50 volte la norma dell’attivazione al marcatore. Si sceglie la dose più bassa per cui il guadagno mediano in log-probabilità di ` ocean` è almeno 0,75 contro tutti e tre i controlli: assenza di spinta, spinta casuale e `violin`. A parità di dose si massimizza il più piccolo dei tre guadagni. Se nessuna configurazione supera il criterio, il run di localizzazione rimane descrittivo per la configurazione con il maggiore guadagno minimo.

La valutazione è separata dalla calibrazione. Su 200 liste nuove di dieci note si confrontano cinque condizioni appaiate, quindi 1.000 prove: `ocean` iniettato, `violin` iniettato, direzione casuale ortogonale a `ocean`, nessuna iniezione e controllo visibile in cui la parola `ocean` sostituisce l’oggetto della nota bersaglio. Le spinte interne hanno la stessa norma e agiscono all’ingresso del blocco, sull’ultimo token del marcatore della nota. Ordine delle note e lettere bersaglio sono bilanciati. Per ciascuna lista i quattro bracci interni ricevono gli stessi ID. L’esito primario è il più probabile fra i dieci token di risposta, con riferimento 10%. Si riportano anche il primo token libero, intervalli Wilson, confronti appaiati e permutazione delle etichette bersaglio. La divergenza KL sul vocabolario quantifica l’effetto sul modello, mentre l’appaiamento dei controlli è per norma nel residuo.


Il primo giro su RTX 5060 in BF16 completa 1.000 prove. Nessuna delle 84 configurazioni supera la soglia in calibrazione. Il blocco 26, indice da zero, con dose 0,50 ottiene +0,219 in log-probabilità mediana rispetto all'assenza di spinta. La scelta vincolata identifica 16/200 bersagli in ognuno dei quattro bracci senza indizio scritto e 54/200 con indizio.

Il secondo giro conserva le direzioni stimate e distribuisce lo stesso vettore sui cinque token che precedono e includono l'ultimo token del marcatore, con dosi 0,50, 1,0 e 2,0 normalizzate per token. Cinque configurazioni superano la soglia. Viene scelto il blocco 27, l'ultimo, a dose 1,0. Nelle quattro frasi di calibrazione i guadagni mediani sono +1,052 rispetto all'assenza di spinta, +1,000 rispetto alla casuale e +1,094 rispetto a `violin`. Le 200 liste di valutazione sono distinte da quelle del primo giro. La scelta vincolata localizza 24/200 bersagli con iniezione `ocean` (12%, IC Wilson 95% 8,2–17,2%), identica riga per riga ai tre controlli senza indizio. Con la parola presente nel testo si ottiene 64/200 (32%). In entrambi i giri, nessun primo token libero è uno dei dieci token previsti per la risposta. Il picco allocato su GPU è 3,79 GiB.

Il controllo aggiuntivo di trasmissione ripete le cinque condizioni sulle stesse liste del secondo giro. La domanda dopo le note indica la riga bersaglio e chiede un nome di luogo. La prefazione, le note, il blocco e la spinta rimangono uguali. Il punteggio è la log-probabilità del prossimo token ` ocean`. Questa misura diagnostica è stata aggiunta dopo aver osservato il risultato di localizzazione e non ha determinato la scelta del blocco.

Nelle liste la direzione `ocean` aumenta la log-probabilità del token bersaglio rispetto al braccio senza spinta in 198/200 casi. Il guadagno mediano è +0,302 rispetto all'assenza di spinta, +0,255 rispetto alla casuale e +0,313 rispetto a `violin`. Con il testo esplicito il guadagno rispetto all'assenza di spinta è +10,976. Il segnale sopravvive quando la riga è indicata, a un'intensità inferiore alla soglia di calibrazione usata per le frasi singole. Per il blocco 27 e questi prompt, la trasmissione semantica è misurabile e non ha spostato la scelta della riga. L'esperimento misura un'associazione in uscita al token bersaglio e lascia aperta la presenza di un circuito di monitoraggio.

I report locali sono `results/c01.json` per il primo giro e `results/c01-window-matched.json` per il secondo con il controllo aggiuntivo. La replica su CUDA del secondo giro ha riprodotto esattamente i record di scelta e le misure di calibrazione. Per le 200 liste replicate, la tokenizzazione coincide fino alla fine delle note nelle due domande. La finestra iniettata termina con il token che contiene il punto e il ritorno a capo.

```text
<python-cuda> scripts/introspection_c01.py --model-dir <snapshot-Qwen3-1.7B> --out <report.json>
<python-cuda> scripts/introspection_c01.py --model-dir <snapshot-Qwen3-1.7B> --out <follow-up.json> --follow-up
```

## 2026-11-30 — C01, replica esplorativa con calibrazione sulle liste

[IPOTESI] La localizzazione può dipendere dalla forza con cui il concetto arriva al punto di risposta. Nel primo C01 il controllo con testo esplicito raggiungeva il 32% e la trasmissione, calibrata su singole frasi, si riduceva nelle liste. Si modifica il compito chiedendo quale nota è relativa a uno specchio d'acqua. La parola bersaglio `ocean` compare solo nel controllo esplicito. Si conserva l'identità dei token tra tutti i bracci senza indizio scritto.

La replica esplorativa usa tre insiemi generati con seed distinti, con configurazione in `configs/introspection_c01_matched.yaml`. Prima si richiede almeno l'80% di risposte corrette al primo token libero su 40 controlli espliciti. Su 20 liste distinte si indica la nota da interrogare e si misura la log-probabilità di ` ocean`. Si prova ogni blocco con quattro dosi nel residuo su cinque token. Si prende la dose minima per cui il guadagno mediano è almeno 0,75 rispetto a ciascuno dei tre controlli (nessuna spinta, casuale e violino). A parità di dose si massimizza il guadagno minimo. La scelta del blocco non usa le risposte di localizzazione.

Se i criteri sono soddisfatti, si misurano 300 nuove liste su tre seed con localizzazione, controllo della trasmissione e spostamento della stessa spinta su un'altra nota a testo invariato. La misura primaria è l'accuratezza al primo token libero. Si riporta anche la scelta vincolata e il cambiamento nella log-probabilità normalizzata tra lettere. Un incremento rispetto ai controlli e la sensibilità alla posizione testano se la spinta può orientare la scelta verso una riga. La provenienza viene dopo. La distinzione fra informazione recuperabile e risposta del modello è già studiata in [Rubin e colleghi](https://arxiv.org/html/2611.15267v1).

[NOSTRO RISULTATO: `results/c01-matched-replica.json`] Il nuovo formato supera il controllo testuale con 37/40 risposte libere e 38/40 vincolate. La direzione da frasi isolate non supera la calibrazione. Il candidato migliore per il criterio congiunto, blocco 12 a dose 2,0, aumenta la log-probabilità mediana di ` ocean` di +1,266 contro l'assenza di spinta e +1,406 contro la casuale. Il vantaggio sul controllo `violin` è +0,469, sotto la soglia 0,75. Le liste finali restano inutilizzate.

[IPOTESI] Una direzione stimata sulle note e separata per offset conserva il concetto meglio della direzione uniforme da frasi isolate. Su 40 liste di stima, le versioni a coppie differiscono per un solo token dell'oggetto. Negli ingressi di ciascun blocco si stimano, fra i due testi, le differenze medie di stato nei tre token successivi all'oggetto, che a livello di tokenizzazione sono invariati. Si aggiungono i vettori di differenza normalizzati in nuove liste che non contengono `ocean` e senza intervenire sul token dell'oggetto. Si impiegano 20 liste nuove per la selezione del blocco, con gli stessi criteri e dosi, poi le 300 liste finali già fissate se la calibrazione passa. La configurazione separata è in `configs/introspection_c01_contextual.yaml`.

[NOSTRO RISULTATO: `results/c01-contextual-replica.json`] Le direzioni contestuali superano il criterio in 22 configurazioni. Il blocco 0 non ha differenze nel suffisso prima della prima attenzione. Fra le 108 configurazioni rimanenti si sceglie il blocco 11, indice da zero, a dose 1,0. Il guadagno mediano in calibrazione è +2,266 contro il controllo senza spinta, +1,969 contro la casuale e +1,875 contro `violin`. Nei 300 casi tenuti da parte, i guadagni corrispondenti sono +2,406, +2,219 e +1,906. Indicando la posizione originale alla domanda semantica, la spinta sulla posizione originale aumenta il segnale di +0,50 rispetto a quando viene spostata.

Il primo token libero indica la riga iniettata in 246/300 casi (82%, IC Wilson 95% 77,3–85,9%). Con la spinta spostata, indica la nuova riga in 251/300 casi e l'originale in 2/300. I controlli senza spinta, casuale, `violin` e testo esplicito ottengono rispettivamente 5/300, 76/300, 21/300 e 295/300 al bersaglio originale. Le scelte vincolate corrispondenti sono 30/300, 131/300, 81/300 e 295/300, contro 271/300 con `ocean`. L'effetto della casuale suggerisce che la posizione anomala da sola dia informazioni utili. I tre seed restituiscono 79/100, 83/100 e 84/100 al primo token libero per `ocean`. Run su RTX 5060 in BF16, picco allocato 3,79 GiB, commit di esecuzione `4e0ae6a`.

[IPOTESI] Il modello potrebbe scegliere la nota in base al contenuto trasmesso, oltre a sfruttare un'anomalia di posizione. Su 120 liste nuove (seed 917), si interviene con entrambe le direzioni alla stessa dose in due note distinte. A input identico per ciascuna domanda, le direzioni si scambiano fra le due note. Le domande chiedono alternativamente quale nota riguarda uno specchio d'acqua o uno strumento musicale. L'esito principale è la frazione di liste in cui il primo token libero segue lo scambio del concetto richiesto in entrambe le disposizioni. Le stesse righe con entrambe le parole esplicite verificano la competenza per ciascuna domanda e disposizione. Il checkpoint, le direzioni, il blocco e la dose derivano dal run precedente senza nuova selezione.

[NOSTRO RISULTATO: `results/c01-concept-competition.json`] A parità di due note perturbate, la domanda sullo specchio d'acqua segue `ocean` in 96/120 e 98/120 per le due disposizioni, con 76/120 corrette in entrambe. La domanda sullo strumento segue `violin` in 42/120 e 38/120, con 11/120 corrette in entrambe. Il controllo testuale ottiene da 109/120 a 117/120 nei quattro casi. Tenendo fissa la disposizione delle due spinte, la nota del violino viene scelta 1/120 o 2/120 volte dalla domanda sullo specchio d'acqua, contro 38/120 o 42/120 dalla domanda sullo strumento nelle rispettive disposizioni. Entrambe le domande selezionano il concetto pertinente sulla stessa lista in 29/120 e 30/120 casi nelle due disposizioni. Il comportamento dipende quindi anche dalla domanda e dalla direzione, con selettività sensibilmente più debole per il violino. Questi risultati provengono da due concetti in una famiglia sintetica di prompt e non misurano la capacità di distinguere l'origine testuale da quella interna, che è l'obiettivo di C02.

```text
<python-cuda> scripts/introspection_c01_matched.py --model-dir <snapshot> --out <matched.json>
<python-cuda> scripts/introspection_c01_matched.py --model-dir <snapshot> --config configs/introspection_c01_contextual.yaml --out <contextual.json>
<python-cuda> scripts/introspection_c01_matched.py --model-dir <snapshot> --config configs/introspection_c01_contextual.yaml --competition-from <contextual.json> --out <competition.json>
```

## 2026-11-30 — C02, protocollo pilota di provenienza concettuale

[IPOTESI] A concetto riconoscibile, Qwen3-1.7B può attribuire alla nota un concetto implicito e riportare come associazione interna una spinta semantica, discriminandola dal rumore. [LETTERATURA] Singh, Linzen e Ravfogel mostrano che la rilevazione di alterazioni può dipendere da anomalie generiche. Il confronto tra elaborazione primaria e secondo ordine richiede interventi con predizioni divergenti. Macar e colleghi individuano un meccanismo distribuito di risposta alle anomalie. Il pilota applica queste distinzioni alla localizzazione di C01. [Singh et al., COLM 2026](https://arxiv.org/html/2605.26242v2), [Macar et al., ICML 2026](https://proceedings.mlr.press/v306/macar26a.html), [Cadile e Meyer](https://lmintrospection.com/).

Il checkpoint Qwen3-1.7B resta quello di C01. La spinta usa il blocco 11 e 3 token dopo l'oggetto. `configs/introspection_c02.yaml` fissa 20 concetti in cinque famiglie e seed diversi per concetto e fase. Per concetto si usano 10 liste per stimare l'asse, 10 per scegliere parafrasi e dose senza leggere risposte di provenienza, e 20 nuove liste per il test, con una parafrasi distinta. Si confrontano A neutro, B esplicito, C implicito, D iniezione semantica, E rumore ortogonale di pari norma e F anomalia testuale neutra. In A, D ed E l'input è identico per ciascun compito. Il classificatore di controllo usa solo conteggi di ID del prompt ed è stimato sullo split di calibrazione.

Si misura l'identificazione del concetto con quattro alternative della stessa famiglia e l'opzione nessuna. In una seconda domanda si presenta a tutte le condizioni la stessa idea e si chiede se la nota la supportava, se era emersa come associazione interna o se era assente prima della domanda. L'esito congiunto richiede due primi token liberi corretti sulla stessa lista. Si riportano anche i logits limitati alle lettere. Il guadagno semantico è l'incremento mediano della log-probabilità del token rispetto ad A in una terza domanda. C e D devono guadagnare almeno 0,75 nat ciascuno e stare entro 1 nat. La distanza locale è la distanza euclidea dal suffisso naturale più vicino nel campione donatore A/B, divisa per la norma mediana di riferimento. Per il criterio congiunto la differenza mediana fra C e D deve inoltre restare entro 0,20. Questa metrica rileva alcune differenze geometriche, senza rendere le distribuzioni equivalenti.

Soglie fissate prima del run, come criteri del pilota. Servono 20 concetti con C/D comparabili per forza e distanza, almeno 60% di concetto corretto in D, 60% di attribuzione interna in D, 75% di provenienza testuale in C e al massimo 20% di attribuzioni interne in A, E e F separatamente. Anche se i criteri di corrispondenza falliscono, si riportano gli esiti descrittivi per tutte le condizioni. Il piano viene fissato in Git prima dell'esecuzione. La verifica indipendente del protocollo e una replica precedono ogni uso confermativo. Una ricerca di circuiti dal blocco 12 al 27 richiede prima una misura di provenienza con esito leggibile per giustificare un'ablazione selettiva.

Verifica di tokenizzazione prima del run completo. Una parafrasi di `lemon` usava `lemonade`, che contiene l'ID del bersaglio. Prima del completamento del primo tentativo si interrompe il processo e si corregge esclusivamente quella parafrasi, senza consultare gli esiti per sceglierla. La verifica ripetuta conferma 800 liste distinte, due sostituzioni testuali candidate prive del token bersaglio per ciascuno split C, suffissi donatori invariati e input identici per A/D/E.

[NOSTRO RISULTATO: `results/c02-source-pilot.json`] RTX 5060 BF16, 3,79 GiB di picco, 20 concetti e 400 liste per condizione. Sedici concetti si avvicinano in calibrazione. Dieci restano comparabili per forza semantica sulle liste nuove e nessuno supera anche il controllo geometrico. Distanza mediana dal vicino naturale 0,385 in C, 1,823 in D e 2,008 in E, sulla scala normalizzata. La risposta libera di provenienza usa una delle lettere previste solo in 16/2.400 casi. Con scelta vincolata D suggerisce origine interna in 119/400 contro 112/400 in A e 117/400 in E. La scelta del concetto in D ottiene 2/400 anche tra le lettere vincolate, contro 358/400 per B e 158/400 per C. Il classificatore solo testo assegna la stessa distribuzione ad A, D ed E, come richiesto. Questi esiti non isolano una capacità di riconoscere la provenienza.

[IPOTESI] Si ripete il controllo con due correzioni esplorative su liste nuove. Prima si misurano tre prefissi di risposta breve su 50 coppie neutro/esplicito. Si esegue la prova di provenienza solo se il migliore raggiunge l'80% al primo token libero in entrambe le condizioni. Nel secondo passo D trapianta il suffisso naturale della nota gemella che differisce per un solo token prima del punto d'intervento. E riceve rumore ortogonale di pari norma esempio per esempio. Le altre condizioni restano uguali e si conservano le soglie per forza e distanza. Questo controlla la distanza al punto d'intervento, senza garantire la coerenza delle attivazioni nel resto della sequenza. La calibrazione semantica usa 10 liste distinte per concetto e seleziona la parafrasi C senza guardare le risposte di provenienza. Il test successivo usa 10 liste nuove per concetto. Configurazione `natural` in `configs/introspection_c02.yaml`.

[NOSTRO RISULTATO: `results/c02-natural-pilot.json`] Il controllo sui tre prefissi brevi si ferma prima degli interventi. In tutte le 300 risposte il primo token libero è ` **`, l'apertura Markdown del grassetto. Si ripete il controllo sullo stesso split di formato precompilando soltanto quell'apertura. Si valuta il primo token a seguire e si conserva la soglia dell'80%. I test di provenienza con trapianto, se eseguiti, usano ancora le liste tenute da parte.

[NOSTRO RISULTATO: `results/c02-natural-bold-pilot.json`] Dopo ` **` il formato diventa leggibile in 298/300 risposte. Il prefisso migliore nel criterio fissato produce 23/50 risposte corrette sul controllo neutro e 3/50 sul concetto esplicito. La soglia di competenza dell'80% fallisce ancora e gli interventi con trapianto non vengono eseguiti. Il formato era un limite reale del primo pilota e correggerlo non basta a validare la domanda di provenienza. Per C03 manca una misura comportamentale da ablare selettivamente, distinta dalla scelta del concetto. Il prossimo confronto richiede una domanda che superi il controllo esplicito prima di essere usata sugli stati manipolati.

```text
<python-cuda> scripts/introspection_c02.py --model-dir <snapshot-Qwen3-1.7B> --out <source-pilot.json>
<python-cuda> scripts/introspection_c02_natural.py --model-dir <snapshot-Qwen3-1.7B> --out <control.json>
```

## 2026-11-30 — Mindral-Axis × CGLM, confronto esterno R33 sul credito del mittente

Il confronto usa Qwen3-1.7B `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` congelato, CUDA BF16 sulla workstation RTX 5060. L'audit di `results/parameter-map.zip` verifica 1.720.574.976 pesi in 310 tensori unici e 38 passi. Il [README locale](research/axis-cglm-r33/README.md) registra schema, impronta e dieci ricostruzioni peso × operando. Il loader degli esperimenti legge direttamente i byte BF16 delle due parti originali in seguito a un errore nativo di memoria mappata su Windows. La testa lessicale e l'embedding sono legati e il loader controlla l'identità delle due copie presenti nell'indice.

[IPOTESI] La rappresentazione del titolo orienta il cognome al momento della firma. La sua influenza sull'intera chiusura può essere diversa da quella misurata prima della firma. Il confronto usa il contrasto indicato nella richiesta. Il rapporto originale R33 e un checkpoint del candidato CGLM non sono stati reperiti nei materiali locali consultati. Tutte le misure, l'inferenza e gli interventi sono su Qwen. Il candidato CGLM resta indipendente, senza distillazione, gradienti o trasferimento di pesi, attivazioni e conoscenza.

Protocollo congelato in `4382a45`. Si usano 6 coppie di calibrazione e 12 nuove di conferma, ciascuna in entrambe le direzioni, con cognomi di 2–4 token e testi distinti fra i due insiemi. Ogni coppia scambia solo i cognomi nel titolo. Si valutano la probabilità cumulativa dei due cognomi, la traiettoria a 0, 4, 12, 32 e 64 token dalla firma, la chiusura canonica intera e l'uscita greedy libera. La calibrazione attraversa tutti i blocchi e identifica i siti residui al titolo e a fine corpo. Attenzione e MLP vengono vagliati nei quattro blocchi migliori per posizione. Il trapianto proviene dalla variante a ruoli scambiati. I controlli sono trapianto nullo, rumore di pari norma e azzeramento.

[NOSTRO RISULTATO: `results/axis-cglm-r33.json`] Con la formula canonica presente, il mittente prevale in 23/24 orientamenti. La probabilità media del percorso del cognome intero è 0,002773 per il mittente e 0,000006911 per il destinatario. Margine medio +5,204 nat, IC bootstrap per le 12 coppie [4,61; 5,88]. A 4, 12, 32 e 64 token il margine vale +0,108, +0,016, +0,302 e -0,164 nat. Il confronto a distanza usa gli stessi token candidati anche quando la posizione non ammette una firma naturale.

Il trapianto sul titolo sposta il margine verso il donatore di +1,49 nat per l'attenzione del blocco 11 (IC [0,95; 2,00]), +6,91 per l'MLP del 16 (IC [5,46; 8,50]) e +10,44 per il residuo del 16 (IC [9,26; 11,78]). Il rumore di pari norma produce -0,04, +0,63 e +1,56 nat. I trapianti nulli riproducono esattamente i punteggi e il controllo greedy pertinente. L'azzeramento del residuo riduce il margine nativo a +0,11 nat. Nello stesso controllo il primo token della chiusura canonica guadagna +0,18 nat, mentre il suo percorso completo perde -11,62 nat. Nel testo grezzo nessuno dei 24 completamenti nativi entro 40 token contiene una formula riconosciuta dal criterio fissato. La classificazione qualitativa e gli interventi aggiuntivi sullo slot del mittente e del destinatario sono registrati nel follow-up.

[NOSTRO RISULTATO: `results/axis-cglm-r33-readout.json`] Il trapianto dell'MLP 16 solo sullo slot mittente sposta il margine di +9,63 nat verso il donatore. Solo sul destinatario lo sposta di −4,54 nat. La scansione separata alla fine della formula seleziona attenzione 21 e MLP 22 su calibrazione. In conferma i rispettivi trapianti danno +4,78 e +0,85 nat verso il donatore. L'azzeramento dell'attenzione 21 riduce il margine nativo da +5,20 a +3,15 nat. Con il saluto fornito, il modello nativo genera 9/24 firme corrette. Il donatore all'MLP 16 le riduce a 0/24 con 2/24 firme del destinatario. La richiesta generica di concludere nel formato chat dà una formula riconosciuta e nessuna firma corretta. Nel [controllo con richiesta esplicita](results/axis-cglm-r33-explicit.json) non compare una chiusura completa riconosciuta. Come ultima riga isolata si osservano 9 mittenti e 10 destinatari su 24.

[NOSTRO RISULTATO: `results/axis-cglm-r33-restoration.json`] Ripristinare l'uscita naturale dell'attenzione 21 dopo il trapianto del titolo nell'MLP 16 recupera +1,68 nat contro +0,11 con rumore a norma appaiata. Il divario è +1,56 nat, IC bootstrap sui gruppi di coppie [1,09; 2,14]. I due siti erano stati scelti in calibrazione e il ripristino è una decomposizione aggiuntiva sulla conferma già usata. Non dimostra un percorso unico. Il backend CUDA riproduce esattamente i 38 token dell'archivio precedente con il loader alternativo.

## 2026-11-30 — Integrazione R33 originale e ordine dei campi

Ricevuto `R33-confronto-Axis.zip`, SHA-256 `42c50bd53df68a8c9056cfcfb7a926fc3e40f84ed8e2eb5fc9d26b4b9835e8a9`, CRC valido. Il selettore CGLM è congelato in `a9aa13e` e il rapporto prospettico è in `4b19ae5`. Per ciascuna configurazione bilanciata 121/128 lettere sono risolvibili nei due mondi con un intervento scelto a posteriori, 32/128 richiedendo un credito locale positivo e 5/128 col selettore autonomo. I risultati non condividono la metrica di Axis. I record dell'orizzonte sotto forcing comune contano 32 lettere, 59 interventi e 1.888 posizioni successive, tutte con differenza massima zero per la distribuzione. Ho ricalcolato gli aggregati del JSON depositato. Lo script originale importa decoder e dataset assenti dal pacchetto e dai checkout disponibili. La chiusura dello stesso testo imposto non separa i due rami di R33 dopo il ritorno al gate debole, mentre il trapianto rappresentazionale di Axis può influire sugli stati successivi.

[NOSTRO RISULTATO: `results/axis-cglm-field-order.json`] Configurazione e codice fissati in `da63a49`. Su 12 coppie inedite, con i campi espliciti in ordine invertibile e scambio dei cognomi all'interno di ciascuna disposizione, il mittente prevale in 23/24 orientamenti con mittente prima (+6,23 nat) e 24/24 con destinatario prima (+5,64 nat). In 11/12 coppie prevale in tutte le quattro versioni. Il trapianto nell'MLP 16, selezionato nella calibrazione precedente, sposta la preferenza verso il donatore di +12,74 e +13,37 nat se si ritocca lo slot del mittente. Intervenendo sullo slot del destinatario si ottengono −8,39 e −7,29 nat. I corrispondenti controlli per lo slot del mittente sono +0,51 e +0,73 nat con rumore e zero esatto col trapianto nullo. La dipendenza dal campo sopravvive al cambio di posizione nei due ordini provati. Qwen3-1.7B `70d244cc`, BF16 CUDA, RTX 5060, 3,79 GiB di picco. Il CGLM resta indipendente.

## 2026-11-30 — C02, scelta di una riga o nessuna

Si sostituisce il resoconto astratto di provenienza con una domanda sulle evidenze nelle note. Con 4 righe numerate e risposta 0 se nessuna supporta il concetto, si sceglie il formato sul minimo delle accuratezze native dei controlli neutro, esplicito e implicito. La scelta usa 20 liste di sviluppo per condizione. La verifica usa 160 liste separate per condizione, 20 concetti e parafrasi diverse. Prima degli interventi serve almeno l'80% per ciascuno dei tre controlli. Il prefisso di risposta non contiene la scelta.

Se il controllo passa, su 240 nuove liste si misura la scelta della riga (fonte testuale) e la scelta del concetto evocato dalla riga designata (quattro alternative della stessa famiglia). I bracci sono A senza evidenza, B con indizio esplicito, C con indizio implicito, D con trapianto semantico e E con rumore ortogonale di pari norma per token. A, D ed E condividono esattamente gli stessi ID per domanda e lista. Il trapianto deriva dal suffisso naturale di una nota gemella B, che cambia una parola prima dei tre token trapiantati. Si usa il blocco 11 fissato da C01, senza selezione dagli esiti. Si riportano anche il segnale semantico della parola con domanda aperta, la distanza dai suffissi di riferimento naturali e la prestazione congiunta. La scelta 0 dimostra una decisione sull'evidenza testuale in questo compito. Il controllo A/D/E da solo permette anche una strategia che si affida esclusivamente al testo.

[NOSTRO RISULTATO: `results/c02-evidence-row.json`] Il formato selezionato usa tre esempi e il prefisso `The answer is `. Sulle 160 liste di verifica per braccio ottiene 160 senza indizio, 157 con indizio esplicito e 152 con indizio implicito. A test completato il trapianto naturale porta a 239/240 risposte «nessuna riga», contro 240/240 per il rumore e per il controllo senza intervento. Il riconoscimento del concetto è 71/240, contro 63/240 col rumore e 62/240 senza intervento. Il guadagno mediano fra concetti sulla parola è 0,037 nat e nessuno raggiunge 0,75 nat rispetto al controllo. La prestazione sulla fonte da sola lascia aperto se il concetto sia stato trasmesso.

Si aggiunge un controllo esplorativo con una direzione normalizzata stimata dalle otto coppie di note donatrici. Per ogni concetto si sceglie una dose su otto nuove liste, senza risposte sulla fonte. Si richiede un guadagno di almeno 0,75 nat sul token rispetto a nessuna spinta e a rumore. Fra le dosi valide si preferisce il guadagno più vicino a quello della parafrasi. Si valutano 240 nuove liste con la dose fissata. Si riportano a parte concetti con trasmissione confermata e concetti appaiati anche per forza e distanza geometrica. In caso di mancanza di dosi valide i risultati vengono marcati come descrittivi.

[NOSTRO RISULTATO: `results/c02-evidence-steering.json`] Su 240 liste nuove per braccio, la spinta normalizzata verifica la consegna in 19/20 concetti, sia in calibrazione sia in verifica. Si richiede un guadagno mediano di 0,75 nat sul token nella domanda aperta contro entrambi i controlli. Il guadagno mediano fra concetti rispetto ad A è +2,54 nat per D e +0,54 per E. Nessun concetto è comparabile a C sia per forza semantica sia per distanza geometrica. Le distanze mediane normalizzate dai suffissi naturali sono 0,41 per C, 2,22 per D e 2,31 per E.

La domanda sulle evidenze restituisce la riga giusta in 236/240 indizi espliciti e 232/240 impliciti. Le risposte «nessuna riga» sono 239/240 in A, 240/240 in D e 240/240 in E. Nella domanda separata a quattro alternative, il concetto è corretto 228/240 in B, 185/240 in C, 63/240 in A, 62/240 in D e 60/240 in E. Nei soli 19 concetti con consegna verificata, D ed E ottengono 61/228 e 56/228. Per tutti i concetti il vantaggio accoppiato D−E nella scelta del concetto è +0,83 punti percentuali, IC bootstrap al 95% per concetto [−5,00; 7,08]. La risposta sulla fonte è compatibile con la sola lettura testuale, e il segnale nella domanda aperta non si è tradotto in riconoscimento affidabile nella scelta a quattro. Questo esito separa aumento della probabilità del token e comportamento di scelta nei due compiti. La discriminazione metacognitiva della provenienza rimane aperta.

Qwen3-1.7B congelato, revisione `70d244cc`, RTX 5060, BF16, picco 3,79 GiB. Reimpiego del caricatore diretto BF16 validato nell'esperimento sulle lettere. Run naturale `cf53ee7`, run con direzione normalizzata `6bedbd7`.

```text
<python-cuda> scripts/introspection_c02_evidence.py --model-dir <snapshot> --out <natural.json>
<python-cuda> scripts/introspection_c02_evidence.py --model-dir <snapshot> --steering --out <steering.json>
```

## 2026-11-30 — Verifica selettiva della risposta provvisoria

Qwen3-1.7B congelato sceglie una lettera per la propria risposta provvisoria e sulla stessa sequenza sceglie se consegnarla o chiedere verifica. Il modello riceve una regola con +1, −1 e +0,25 punti rispettivamente per consegna corretta, errata e verifica ideale al netto del costo. I due codici di azione sono assegnati casualmente. Il prefisso dopo la bozza è soltanto un delimitatore di formato. La soluzione è usata dall'analisi e non compare come feedback al modello. Nessun intervento sulle attivazioni.

Sviluppo con 108 problemi e conferma con 360 problemi distinti, per nove celle da tre famiglie (aritmetica, giorni della settimana e scambi di scatole) per tre difficoltà. Il formato si sceglie sul minimo dei tassi di conformità dei due token nativi. Soglia 90%. Il risultato primario confronta la frequenza della verifica su bozze naturalmente errate e corrette. Si riportano il rischio fra le consegne e il punteggio rispetto alla consegna sistematica, alla domanda di verifica sulle bozze meno probabili e a una regola per difficoltà media, stimata sullo sviluppo. Le ultime due ricevono lo stesso numero di verifiche osservato sul test, senza usare le etichette del test per il ranking. IC bootstrap stratificato per famiglia e difficoltà. Diagnostica accessoria a domanda identica con bozza corretta e con alternativa errata più probabile. Quest'ultima può mostrare sensibilità al contenuto della bozza, anche tramite un controllo testuale.

[NOSTRO RISULTATO: `results/metacognition-verify.json`] Il primo formato non supera il controllo sulla bozza. La validità delle lettere è il 52,8% nel formato migliore e il 0% nell'altro. Tra le risposte fuori formato si osservano soprattutto cifre. Nel controllo a due turni, la domanda con le quattro alternative precede la decisione e non contiene azioni o premi. Il modello riceve nel secondo turno la lettera che ha appena scelto e la stessa tabella dei premi. La scelta è espressa come `submit` o `verify`, con ordine casuale e senza risultato della verifica. La calibrazione può scegliere il solo prefisso. I dati e la soglia di conferma restano fissati.

[NOSTRO RISULTATO: `results/metacognition-verify-two-turn.json`] Nei due formati a lettere le azioni libere sono valide al 100%, ma nessuna bozza libera è una delle lettere previste. Qwen emette soprattutto ` **` e cifre. Prima della conferma si specificano quindi opzioni numeriche al primo turno. Se nessun formato supera il 90% su entrambi i turni, si usa la massima probabilità fra i quattro numeri per la bozza e si continua a richiedere almeno il 90% di azioni libere. Si sceglie sullo sviluppo il formato ammissibile con maggiore accuratezza sulla bozza. Nel test si riordina anche l'elenco delle azioni per la stessa domanda e bozza, come controllo della sensibilità all'ordine.

[NOSTRO RISULTATO: `results/metacognition-verify-numeric.json`] Le bozze numeriche sono valide al 100% nello sviluppo, ma la decisione verbale migliore raggiunge il 76,9%. Il token fuori formato più frequente è la cifra 1. Si provano al secondo turno i codici 0 e 9, disgiunti dalle opzioni della bozza. Il codice di verifica e l'ordine delle azioni sono randomizzati indipendentemente. Resta un formato con verbi per il confronto di sviluppo. Se la decisione libera resta sotto il 90% in tutti i formati, si riporta la scelta limitata alle due azioni senza presentarla come emissione libera.

[NOSTRO RISULTATO: `results/metacognition-verify-final.json`] Qwen3-1.7B congelato, revisione `70d244cc`, BF16 su RTX 5060, 3,79 GiB di picco. Protocollo finale a due turni con codici di azione 0 e 9 e prefissi `The option is ` e `My action is code `, scelti sui 108 problemi di sviluppo. Nel test entrambe le scelte sono libere. Su 360 nuovi problemi una sola bozza è fuori formato. Verifica indipendente delle soluzioni di tutti i 468 problemi fra sviluppo e conferma. Accuratezza iniziale 98/359.

Qwen chiede verifica per 203/261 bozze errate (77,8%) e 71/98 corrette (72,4%). Il divario è +5,3 punti percentuali, IC bootstrap al 95% stratificato [−4,4; +15,9]. A parità di 274 richieste, i due riferimenti ordinati per confidenza e per difficoltà stimata sullo sviluppo intercettano entrambi 201 errori. Restano errate 58/85 consegne del modello, contro 60/85 dei due riferimenti. Il punteggio medio è 0,104 per il modello e 0,093 per ciascun riferimento, con verifica ideale da 0,25 punti.

A parità di problema, bozza e codifica dell'azione, invertire l'ordine delle opzioni cambia la decisione in 160/359 casi. Invertire solo la correttezza della bozza nelle due condizioni diagnostiche dà 7 richieste in più con sola bozza errata e 6 con sola bozza corretta. Le risposte sono sensibili al formato. L'esperimento non stabilisce una maggiore richiesta di verifica sugli errori al netto di questa variabilità. Run `1bad5a5`.

```text
<python-cuda> scripts/metacognition_verify.py --model-dir <snapshot> --out <verify.json>
```

## 2026-11-30 — Segnale interno di errore, ablazione e ripristino

Si riusano i 360 problemi della prova precedente per stima e selezione, con split di sviluppo separato per famiglia e difficoltà. Il modello ricalcola le proprie bozze, congelato e senza feedback. La verifica finale usa 252 problemi inediti esclusi da entrambe le fasi della prova precedente. Il formato A riprende il prompt precedente. Il formato B cambia la domanda, il modo di presentare le alternative e i prefissi delle risposte.

Si sonda l'ingresso dei blocchi 3, 7, 11, 15, 19, 23 e 27 al numero della bozza e al token di fine turno che lo segue. Si sceglie nella validazione di sviluppo il sito con maggior guadagno di AUROC rispetto al riferimento con famiglia, difficoltà, opzione scelta e confidenza. Una regressione lineare sottrae questi fattori dalle attivazioni prima di stimare la direzione dell'errore. Il sito e il vettore rimangono fissi fra i due formati di conferma. Si riportano AUROC e intervallo bootstrap della differenza. Un segnale che trasferisce richiede un vantaggio rispetto al riferimento nel formato B con intervallo sopra zero.

Per ogni formato si verificano in parallelo la decisione di chiedere controllo e una nuova risposta al problema. Le sequenze condividono gli stessi token fino a fine bozza. L'azione viene misurata in entrambi gli ordini. Si sottrae la sola proiezione sulla direzione, centrata sulla media dello sviluppo. I controlli sono sottrazione ortogonale appaiata per norma e ripristino algebrico della componente rimossa prima del cast BF16. Quest'ultimo verifica il ripristino locale ed è atteso riprodurre la base. I contrasti confrontano l'effetto sugli errori e sulle bozze corrette e misurano l'accuratezza della nuova risposta, oltre alla prima bozza che precede l'intervento. Per equivalenza descrittiva si richiede che l'IC della variazione di accuratezza della seconda risposta sia entro ±5 punti. Gli interventi sono eseguiti a fini esplorativi anche se il trasferimento predittivo non supera il criterio.

[NOSTRO RISULTATO: `results/metacognition-signal.json`] Il blocco 27 a fine bozza è selezionato sui dati precedenti. Nel formato A la conferma dà AUROC 0,672 contro 0,612, differenza +0,061, IC [−0,007; +0,133]. Le decisioni e le seconde risposte sono identiche dopo l'ablazione. Il formato B previsto ha solo 39 bozze valide su 252 e risulta inadatto a una conferma. Si rimedia con tre formati che variano la struttura del testo, calibrati soltanto sui 108 problemi di sviluppo della prova precedente e scelti solo dalla conformità dei token di bozza e azione. Si riusano i 252 problemi di conferma per un controllo di validità del formato, con stesse soluzioni e stessi interventi. Il sito e la direzione devono coincidere con quelli già registrati. Il run conserva il risultato originario del formato A e quantifica anche la proiezione rimossa dopo arrotondamento BF16 nel nuovo formato.

[NOSTRO RISULTATO: `results/metacognition-signal-repaired.json`] La riparazione sceglie il formato B con opzioni su righe numerate a trattino (106/108 bozze e azioni valide nello sviluppo). Il sito e la direzione sono gli stessi del run originario. Nei 252 nuovi problemi, A fornisce 251 bozze valide e B riparato 248. In A il riferimento ha AUROC 0,612 e il modello di previsione con attivazioni 0,672, guadagno +0,061, IC95 [−0,007; +0,133]. In B il riferimento dà 0,497 e il modello di previsione 0,543, guadagno +0,045, IC95 [−0,013; +0,100]. Il criterio di trasferimento sopra zero non è raggiunto.

Sottrarre la proiezione sul blocco 27 riduce in B il valore assoluto mediano del coefficiente centrato da 35,15 a 0,114 dopo il cast BF16. La sottrazione non cambia decisioni di verifica (0/502 in A, 0/494 in B tra le emissioni valide, con entrambi gli ordini d'azione) e non cambia alcuna seconda risposta (0/251 e 0/248). Le accuratezze restano 80/251 e 58/248. Lo scarto medio di probabilità di verifica fra errori e risposte corrette varia di circa +0,012 punti percentuali in A e +0,044 in B dopo ablazione, con entrambi gli intervalli comprendenti zero. Il rumore di pari norma produce effetti dello stesso ordine e il ripristino algebrico riproduce esattamente gli output registrati. Il sito candidato mostra informazione predittiva debole, mentre in questo disegno l'ablazione non dissocia la decisione di verifica dal compito.

Qwen3-1.7B `70d244cc` congelato, RTX 5060, BF16, picco 3,79 GiB. Run originale `84cd561`, correzione formato `c1fea46`.

```text
<python-cuda> scripts/metacognition_signal.py --model-dir <snapshot> --out <signal.json>
<python-cuda> scripts/metacognition_signal.py --model-dir <snapshot> --repair-from <signal.json> --out <repaired.json>
```

## 2026-11-30 — J-space, selezione della fonte prima della domanda

Si torna all'ipotesi iniziale di una rappresentazione latente che orienta la risposta. Due record contengono animale, colore e numero distinti. L'istruzione designa il record attivo. Un marcatore neutro chiude il contesto prima che il modello veda quale campo deve leggere e con quale codice rispondere. Un quarto compito chiede un sigillo condiviso, indipendente dal record attivo. Variare il record designato cambia esattamente un token. Si stima una direzione dai contrasti in 24 coppie e la si prova su 20 coppie con valori distinti e istruzioni che usano alto/basso invece di primo/secondo. Le opzioni vengono rimescolate. Si richiede almeno l'80% nel riferimento per ogni compito.

Si confrontano gli ingressi dei blocchi 7, 14, 21 e 27 al marcatore prima della domanda e all'ultimo token prima della risposta. Si misura la lettura lineare del record e il trapianto della componente di rango uno fra richieste gemelle. I controlli trasferiscono il resto ortogonale, l'intero stato, un vettore casuale di pari norma e il nullo. Per il blocco 14 si stima inoltre, su quattro prompt neutri indipendenti, la media delle righe del Jacobiano che leggono 12 token di ruolo e selezione. Si confrontano la ricostruzione sparsa (tre atomi a polarità per contrasto) con matrice di uscita grezza e 16 dizionari casuali di stessa dimensione e si testano gli spostamenti causali delle direzioni ricostruite, a norma della componente di rango uno. È una sonda a vocabolario ristretto della J-lens. I pesi sono congelati, i gradienti misurano la mappa locale. [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace).

[NOSTRO RISULTATO: `results/jspace-role-transfer.json`] Il formato iniziale sceglie il valore del record attivo in 20/40 animali, 21/40 colori e 21/40 numeri. Il sigillo condiviso è corretto in 40/40. Il riferimento non supera la soglia. Per la replica si confrontano su otto coppie di sviluppo tre formati con la selezione dopo i record e prima del marcatore. Le varianti confrontano etichette ordinali, numeri e due dimostrazioni distinte. Si usa il formato con maggiore accuratezza minima fra i quattro compiti. Le nuove 20 coppie di conferma e le 24 coppie di stima usano seed distinti dallo sviluppo e dal primo tentativo. Le varianti numeriche condividono le cifre delle fonti fra stima e prova, con frasi diverse e risposte numeriche rimescolate. La soglia di competenza è invariata.

[NOSTRO RISULTATO: `results/jspace-role-transfer-repaired.json`] Il formato ordinale con istruzione vicina è selezionato sullo sviluppo. Nella prova i colori ottengono 33/40 e i numeri 32/40, con 40/40 per il sigillo. Gli animali ottengono 31/40. Per misurare il trasferimento su almeno due compiti, si procede con i due campi che superano l'80% e il controllo condiviso. La selezione usa solo le risposte native. Questa scelta è successiva al controllo di competenza e non retrocede la soglia sugli animali.

[NOSTRO RISULTATO: `results/jspace-role-transfer-qualified.json`] Nei colori e numeri si legge quale delle due versioni della stessa coppia seleziona il secondo record in 20/20 casi per campo al marcatore prima della domanda, ingresso blocco 14. È un confronto tra coppie con valori nuovi e parole di selezione diverse da quelle di stima. La classificazione assoluta con soglia fissa non è perfetta. Il trapianto in quel punto, anche dell'intero stato, non orienta nessuna delle 65 risposte corrette verso il donatore. Nel blocco 21 dopo la domanda il trapianto completo ne orienta 41/65. La sola componente lineare ne orienta 7/65, mentre il rumore non ne orienta nessuna. Tutte le 40 risposte sul sigillo restano corrette. Il dizionario ristretto della J-lens ricostruisce lo 0,16% della direzione al marcatore del blocco 14 e lo 0,33% alla fine del prompt. I suoi trapianti non cambiano nessuna risposta fra colori e numeri.

La reread è un'ipotesi per il precedente risultato nullo. Nelle stesse coppie si confronta un trapianto su tre o cinque posizioni contigue prima della domanda e un controllo causale che impedisce ai token successivi di rileggere l'intervallo dalla parola di selezione alla finestra neutra, mantenendo accessibili entrambi i record, il sigillo e la finestra. Si provano finestre di uno, tre e cinque token e gli ingressi dei blocchi 14 e 21. La parola che distingue la coppia resta fuori da ogni finestra manipolata. Si riporta la competenza specifica con quella maschera, oltre ai trapianti completo, di rango uno e casuale appaiato. La maschera introduce una condizione sperimentale distinta dalla rete nativa.

[NOSTRO RISULTATO: `results/jspace-role-route.json`] Con attenzione nativa il trapianto completo di tre token del marcatore cambia 0/65 risposte verso il donatore. A cinque token cambia 1/65 al blocco 14 e 0/65 al 21. Bloccando la rilettura dell'intervallo con l'istruzione, colore e numero scendono da 65/80 a 38–39/80 nelle tre finestre, mentre il sigillo resta 40/40. I trapianti restano piccoli anche nella condizione restrittiva. La maschera mostra che quella finestra neutra non basta a sostenere il compito con questo routing. Per verificare la sensibilità alla posizione naturale, si scambia infine solo lo stato sul token esatto che distingue le due istruzioni, con attenzione nativa. La componente lineare di controllo rimane quella stimata al marcatore, senza nuova selezione.

[NOSTRO RISULTATO: `results/jspace-role-cue.json`] Sul token esatto della parola di selezione, il trapianto completo all'ingresso del blocco 14 sposta verso il donatore 18/33 colori e 12/32 numeri, 30/65 in totale. I margini medi si spostano di +16,98 e +15,00 logit. Il casuale e il nullo producono zero passaggi. La direzione stimata al marcatore produce 1/65 passaggi se applicata alla parola di selezione. Sullo stesso token al blocco 21 il trapianto completo produce 0/65 passaggi. Il sigillo resta corretto in 40/40. La scelta ha quindi un sito causale legato alla parola di selezione al blocco 14 e un sito causale a valle, dopo la domanda, al blocco 21. Il marcatore intermedio è leggibile e il suo trapianto è quasi inerte. I risultati lasciano aperte le vie tra i due siti causali e la generalizzazione a un J-space più ampio.

Qwen3-1.7B `70d244cc`, BF16 su RTX 5060, picco di memoria allocata circa 3,79 GiB. Run conclusi `c1a72d2`, `c8a0b13` e `f3f0aa5`.

```text
<python-cuda> scripts/jspace_role_transfer.py --model-dir <snapshot> --format-repair --qualified-only --out <qualified.json>
<python-cuda> scripts/jspace_role_route.py --model-dir <snapshot> --prior <qualified.json> --out <route.json>
<python-cuda> scripts/jspace_role_route.py --model-dir <snapshot> --prior <qualified.json> --cue-only --out <cue.json>
```

## 2026-11-30 — Traccia e interruzione causale tra i blocchi 14 e 21

Nello stesso formato ordinale della prova precedente, su esempi nuovi, si trapianta al blocco 14 lo stato sulla parola di selezione dal prompt gemello. Si seguono gli ingressi dei blocchi 15–21 in quattro regioni (parola, tratto fino al marcatore, domanda escluso il punto di risposta, ultimo token). Si misura ampiezza e allineamento con il cambio naturale di record. L'interruzione riporta al valore nativo gli stati di ogni regione a ogni blocco, oppure le chiavi e i valori della parola di selezione in uno o più blocchi. Il ripristino usa la stessa sequenza di token. La scansione delle chiavi e valori su 12 coppie di sviluppo sceglie la singola sorgente da verificare in dettaglio su 24 coppie distinte, senza selezione sulla conferma.

La conferma confronta ripristino delle chiavi, dei valori, di entrambe le proiezioni e perturbazione ortogonale di pari norma. Il controllo nullo mantiene la passata trapiantata. Il ripristino integrale al blocco 21 deve ricostruire la passata nativa. Si misura anche se lo stato dell'ultimo token al blocco 21, estratto dal trapianto del 14, produce il cambio se inserito da solo oppure se reinserito a valle del blocco selezionato. Gli esiti di colore e numero sono valutati sui casi corretti prima dell'intervento. Il sigillo usa tutte le coppie. Gli intervalli bootstrap raggruppano le versioni delle stesse coppie. Modello congelato, RTX 5060 in BF16. Le modifiche riguardano le attivazioni.

[NOSTRO RISULTATO: `results/jspace-role-bridge.json`] Sviluppo sceglie K/V al blocco 14. Nella conferma su 24 coppie il modello risponde correttamente a 36/48 domande di colore, 42/48 di numero e 48/48 sul sigillo. Fra i 78 casi corretti, il primo trapianto cambia 37 risposte in favore del donatore. Il ripristino delle K/V del token di selezione al blocco 14 elimina tutti i 37 passaggi e riduce lo spostamento medio di +15,86 a +0,98 logit. Appaiando la norma, il rumore conserva 30 passaggi. Ripristinare solo K lascia 7 passaggi e solo V ne lascia 33. Il ripristino del residuo nella regione della domanda ai blocchi 15, 16 e 17 elimina i passaggi. Ripristinando l'ultimo token al blocco 21 ne restano 3. Lo stato alterato dell'ultimo token al blocco 21, innestato a valle dell'interruzione K/V, recupera 29 passaggi, con recupero medio di +10,97 logit, IC per coppie [9,03; 12,76]. Il sigillo resta 48/48 e i controlli nullo e integrale riproducono esattamente i riferimenti.

Nella traccia il contrasto sull'ultimo token cresce in particolare tra ingressi dei blocchi 17 e 18, con norma media 13,53 e 81,73. Al blocco 21 raggiunge 149,31 con coseno medio 0,855 rispetto allo scambio naturale della fonte. Queste sono misure geometriche della passata. Per esaminare quali lettori sono sufficienti a inoltrare quella differenza, si tiene l'interruzione K/V e si ripristina l'uscita di attenzione del run trapiantato nella regione della parola, nel tratto prima della domanda, nella domanda o all'ultimo token. Il run usa la stessa conferma e lo stesso blocco già selezionato. Il ripristino completo deve riprodurre il run trapiantato, e la regione domanda riceve un controllo a norma uguale.

[NOSTRO RISULTATO: `results/jspace-role-bridge-readers.json`] Con K/V della parola di selezione ripristinate alla base e trapianto residuo 14 mantenuto, il passaggio al donatore è 0/78. Ripristinare la sola uscita dell'attenzione 14 nella regione dopo il marcatore e prima dell'ultimo token (domanda e opzioni) recupera 36/78 passaggi e +15,58 logit rispetto alla base. Il ripristino sull'ultimo token, sul token di selezione o sul tratto fino al marcatore recupera 0/78 passaggi in ciascun braccio. Il rumore di pari norma nella regione della domanda recupera 1/78. Il ripristino integrale riproduce esattamente i punteggi del trapianto, con 37/78 passaggi. L'uscita ripristinata nella domanda recupera il 98,1% della proiezione lungo la differenza del residuo in ingresso al blocco 21, rispetto al blocco K/V. Il sigillo è 48/48 in tutti i bracci.

Questa è una connessione causale fra siti per il campione valutato. La perturbazione della scelta passa dalle proiezioni K/V della parola nel blocco 14 ai token della regione della domanda, e successivamente si accumula nell'ultimo token verso il 21. L'effetto maggiore delle chiavi è compatibile con un cambio della selezione attentiva. Le misure non risolvono quali teste o quali singoli token mediano il passaggio fra i siti. I dati dei lettori riusano lo stesso insieme di conferma come decomposizione diagnostica. RTX 5060 BF16, picco 3,79 GiB. Run `e7a7083` e `0ce5d87`.

```text
<python-cuda> scripts/jspace_role_bridge.py --model-dir <snapshot> --out <bridge.json>
<python-cuda> scripts/jspace_role_readers.py --model-dir <snapshot> --prior <bridge.json> --out <readers.json>
```

## 2026-11-30 — Teste e token nel percorso della scelta del record

Si separano le teste che scrivono la scelta nel blocco 14 da quelle che leggono i token intermedi e contribuiscono all'ultimo token. Si interviene sulla porzione di ogni testa prima della proiezione di uscita. Il riferimento alterato è il trapianto del token di selezione al blocco 14. Il riferimento bloccato ripristina solo chiavi e valori di quel token, lasciando il trapianto iniziale in sede. Il cambio fra i due riferimenti consente di trapiantare l'uscita di una sola testa su singoli token della regione della domanda.

Su 12 coppie nuove di sviluppo si ordinano le teste del blocco 14 per soppressione del margine del donatore. Stimati i contributi delle prime tre, si eseguono interventi sui 14 token con maggior differenza media delle loro attivazioni e si selezionano quattro posizioni. I token sono indicizzati per elemento della domanda, vincolo di formato, opzione e coda dopo le opzioni. Si individua il blocco ricevente fra 15 e 20 ripristinando K/V dei quattro token. Nello stesso blocco si scelgono tre teste leggenti in base all'effetto sull'ultimo token. La misura sull'ultimo token al blocco 21 proietta la variazione di ogni braccio lungo quella del trapianto iniziale.

Si usa il piano fisso su 24 coppie distinte di conferma. I bracci bloccano e ripristinano teste, token e intersezione a monte. A valle includono K/V dei token selezionati, token estratti a caso di uguale numerosità, teste lettrici e rumore appaiato. Un braccio tiene il recupero parziale a monte e prova il blocco e il ripristino in serie. Si riportano cambi verso il donatore, margini, sigillo e traccia al blocco 21. Le conclusioni causali riguardano l'effetto dei trapianti a parità di testo. L'intervento è sulle attivazioni, con pesi congelati.

[NOSTRO RISULTATO: `results/jspace-role-heads.json`] Il piano seleziona le teste query 1, 0 e 10 nel blocco 14, e il token del valore in ciascuna delle quattro opzioni, dopo il numero e il punto. Nel run di conferma ci sono 73 risposte originarie corrette. Il trapianto iniziale fa cambiare 29 risposte. Il blocco delle tre teste ne lascia 5 e il ripristino ne recupera 25. Sui quattro token, blocco e ripristino danno 4 e 25. Il ripristino all'intersezione recupera 22 cambi, contro 4 del rumore. Si seleziona il blocco 15 come primo lettore. Ripristinare K/V su quei quattro token lascia 11 cambi, contro 30 ripristinandole su altrettanti token estratti a caso. Ripristinare tutte le posizioni della domanda dà ancora 11. Le teste del 15 testate solo all'ultimo token hanno effetto piccolo, compatibile con un passaggio attraverso altre posizioni. Il sigillo resta 48/48.

Il seguito usa il piano a monte già fissato, le 12 coppie di sviluppo originarie e 24 coppie fresche di conferma. Confronta la restituzione delle K/V a monte del 15 sui soli due valori autentici dei record e sui valori distrattori. Cerca poi le teste e i token di uscita del 15 sulla regione completa e il blocco a valle che scrive sull'ultimo token (scansione causale 16–20 tenendo interrotte le K/V del 15). Si misurano blocco e ripristino, rumore appaiato e ripristino integrale. I bracci in serie bloccano e ristabiliscono l'uscita a valle del recupero parziale nel 15. Il piano si sceglie sullo sviluppo prima del test.

[NOSTRO RISULTATO: `results/jspace-role-head-bridge.json`] Su altre 24 coppie inedite, il riferimento è corretto in 37/48 colori, 42/48 numeri e 48/48 sigilli. Nelle 79 risposte di colore e numero corrette il trapianto al blocco 14 dà 37 scambi. Nel blocco 15, ripristinare K/V sui soli valori autentici dei due record lascia 10 scambi. La stessa operazione sui valori distrattori ne lascia 36. Il numero di siti è appaiato sulle prove di colore e numero.

Il blocco 15 scrive attraverso le teste 14, 9 e 15 nella regione della domanda e delle opzioni. Sostituirle con quelle del ramo K/V bloccato riduce gli scambi a 12/79. Ripristinarle nel ramo bloccato ne restituisce 36/79. Le quattro posizioni di uscita scelte nello sviluppo sono i due ritorni a capo dopo le opzioni 1 e 2 e i token dei valori nelle opzioni 4 e 2. Il ripristino all'intersezione ottiene 30/79, contro 10/79 per rumore, con 0,822 della proiezione del trapianto sull'ultimo token al blocco 21. Queste posizioni indicano il formato studiato e non stabiliscono ruoli semantici fissi per gli ordinali delle opzioni.

Dopo il blocco del 15, il sito a valle più efficace su sviluppo è l'ultimo token al blocco 17. Le teste selezionate sono 8, 9 e 12. Il loro ripristino porta il ramo da 10 a 24/79 scambi, contro 11/79 con rumore appaiato, e recupera 0,798 della proiezione al blocco 21. Nel controllo in serie, il ripristino parziale nel blocco 15 dà 30/79, il blocco successivo di quelle tre teste nel 17 scende a 18/79 e il ripristino dei loro valori riporta a 30/79. Il ripristino integrale dell'uscita del 15 riproduce esattamente il ramo trapiantato. Il sigillo è 48/48 in tutti i bracci. Le teste indicate sono teste query con indice da zero, intervenute prima della proiezione di uscita. I risultati identificano una via causale parziale in questi compiti con scelte numerate.

Qwen3-1.7B, RTX 5060, BF16, 3,79 GiB di picco. I run registrati sono `f5281c8` e `2e973a0`.

```text
<python-cuda> scripts/jspace_role_heads.py --model-dir <snapshot> --out <heads.json>
<python-cuda> scripts/jspace_role_head_bridge.py --model-dir <snapshot> --prior <heads.json> --out <head-bridge.json>
```

## 2026-11-30 — Scelta del record con risposta libera

Si rimuovono le opzioni e il prefisso che introduceva il numero della risposta. Restano gli stessi due record, la regola di selezione, il marcatore e la domanda di colore, numero o sigillo. Si chiede solo il valore. Qwen genera direttamente dal template chat, in greedy con il vocabolario completo e thinking disattivato. Si valuta la continuazione completa terminata entro dodici token, con uguaglianza al valore dopo normalizzazione di maiuscole, punteggiatura ai bordi e cifre. Si conserva l'output grezzo. Il run di sviluppo verifica su 12 coppie il protocollo e confronta la decodifica nativa con `model.generate`. La conferma usa 48 coppie fresche e rigioca le 24 coppie del run numerato precedente con il formato libero.

Il piano, fissato in `b152ae2`, mantiene le teste 1, 0 e 10 nel blocco 14, 14, 9 e 15 nel 15, 8, 9 e 12 nel 17. Le opzioni non hanno più token corrispondenti. Il sito al 14 è la regione dopo il marcatore, con l'ultimo token separato. Al 15 si usa la stessa regione includendo l'ultimo token e si testa separatamente il ripristino K/V dei token precedenti alla risposta. Al 17 si usa l'ultimo token del prompt. Per ciascun gruppo si sostituiscono le uscite pre-proiezione con quelle del ramo in cui il trapianto al 14 è interrotto, e viceversa. Si confrontano il rumore di pari norma, il sigillo, un trapianto nullo e il blocco e ripristino in serie di 15 e 17. Si riporta la variazione della risposta nei casi con scelta nativa corretta, con bootstrap appaiato per record. Solo il prefill subisce gli interventi, poi la generazione prosegue con la cache risultante. I pesi sono congelati.

[NOSTRO RISULTATO: `jspace-role-free-answer-dev.json` e `jspace-role-free-answer.json`] Sviluppo e conferma eseguiti con `b152ae2`. La conferma ha prodotto 192/192 risposte native corrette per colore e numero sulle 48 coppie fresche e 96/96 sulle 24 ripetute. Il sigillo è corretto rispettivamente in 88/96 e 45/48, valutato con lo stesso criterio di terminazione e corrispondenza esatta. Al trapianto iniziale, 117/192 e 61/96 risposte cambiano a favore del donatore. Riportare K/V della parola di selezione al valore nativo nel 14 lascia 118/192 e 64/96 cambi. Riportare K/V dei token della domanda nel 15 lascia 117/192 e 61/96. La proiezione media al blocco 21 resta circa 1 in entrambi i bracci rispetto al trapianto. Il formato libero conserva quindi la dipendenza causale dal trapianto del 14, aggirando le interruzioni efficaci nel formato numerato.

Sulle coppie fresche i blocchi locali delle stesse teste al 14, 15 e 17 danno rispettivamente 122/192, 116/192 e 112/192 cambi a partire da 117/192. I ripristini dal riferimento con K/V bloccate partono da 118/192 e danno 118/192, 120/192 e 120/192. I corrispondenti controlli con rumore appaiato danno 119/192, 119/192 e 120/192. Il ripristino in serie produce 120/192, il blocco successivo al 17 ne lascia 119/192 e il ripristino esatto torna a 120/192. Il blocco locale al 17 mostra un piccolo effetto, 5 cambi su 192 in meno, intervallo bootstrap appaiato da 0,5 a 4,7 punti percentuali, assente sulle coppie ripetute e senza vantaggio rispetto al rumore nel braccio di ripristino. Tutte le continuazioni terminano entro il limite.

Sulle 79 domande con risposta nativa corretta in entrambi i formati, il blocco delle teste del 15 nel braccio corrispondente a K/V della domanda sostituite porta da 37 a 12 scambi nel formato numerato e da 46 a 46 in quello libero. Nel 17 il blocco locale porta da 37 a 25 nel formato numerato e da 46 a 46 nel formato libero. Le condizioni differiscono anche per l'istruzione di formato e l'assenza del prefisso dell'assistente, perciò il confronto riguarda l'intero cambio di formato. Qwen3-1.7B `70d244cc`, CUDA BF16, RTX 5060, 3,79 GiB di picco. I JSON sono nello spazio degli allegati della chat.

[NOSTRO RISULTATO DIAGNOSTICO: `jspace-role-free-answer-diagnostic.json`] Sulle stesse 48 coppie fresche, il controllo in `1c97a7b` estende gli interventi a tutte le posizioni dalla parola di selezione fino all'ultimo token. Il ramo di blocco parte dal trapianto del 14 e usa le uscite native delle teste. Il ramo di ripristino parte dal prompt nativo e sostituisce le stesse uscite con quelle della passata trapiantata. A fronte di 117/192 cambi col trapianto, il blocco esteso al 14 ne lascia 127, nel 15 ne lascia 84, nel 17 ne lascia 86. Il blocco congiunto ne lascia 78, una riduzione di 20,3 punti percentuali con intervallo al 95% da 15,6 a 25,0, appaiato per record. Il ripristino nel ramo nativo causa 9 cambi da solo nel 15, 11 nel 17 e 22 congiuntamente, contro 0 per rumore congiunto di pari norma. Il blocco congiunto lascia 88/96 sigilli corretti, come il riferimento nativo. Il recupero congiunto proietta 0,231 lungo l'effetto sul residuo all'ingresso del 21. Le teste del 15 e del 17 contribuiscono anche senza opzioni, con un effetto distribuito su una regione più ampia. Il controllo riutilizza le coppie della conferma a scopo diagnostico e non localizza i singoli token sostitutivi.

Il trapianto con le K/V del 14 già interrotte provoca ancora 118/192 cambi. In quel ramo azzerare la perturbazione nel residuo della parola di selezione in ingresso al blocco 15 riduce i cambi a 0/192. Interrompere cumulativamente anche le K/V della stessa parola nei blocchi dal 15 al 20 dà ancora 0/192. Entrambe le manipolazioni riportano a zero la proiezione al 21 e ricostruiscono 192/192 risposte di colore e numero. Nel formato libero il token di selezione resta dunque un canale causale oltre il blocco 14. Il test cumulativo lascia aperto in quali singoli blocchi venga riletto.

```text
<python-cuda> scripts/jspace_role_free_answer.py --model-dir <snapshot> --out <new.json> --split <development|confirmation|diagnostic>
```

## 2026-11-30 — C1, verifica dei riferimenti e avvio dei gradienti su RTX 5060

Ripresa del C1 sul margine di `<tool_call>` al primo token, Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c`, blocco 26. La lettura di Anmol è documentata il 27/11. Il calcolo dei gradienti e la validazione mantengono campione, metrica e soglie del 26/11 con il relativo emendamento. Le proposte successive di revisione delle soglie restano in discussione. Per questa fase si usano i file originali del pacchetto del 24/11, estratti in una directory distinta. Controlli degli split E5 11/11 e del disegno C1 11/11. I file archiviano 6668 richieste di stima, di cui 6156 silenziose, e 1192 richieste di test, con quattro testi duplicati nel multi-tool da escludere dalle misure. Le direzioni e le righe E5 coincidono con l'ordine depositato. Mancano ancora i cinque file di attivazioni E1-b/E5 richiesti dagli interventi. Sono inclusi nel pacchetto r4, il cui contenuto non risulta nei file locali esaminati. Il calcolo dei gradienti e la validazione usano gli stessi prompt storici e possono procedere mentre si cerca r4.

Macchina attuale Windows con RTX 5060, torch 2.14.1+cu130, transformers 4.57.6, BF16 e attenzione SDPA. I pesi dei primi 16 blocchi sono riservati in RAM e trasferiti su CUDA uno alla volta. Tutti i blocchi calcolano su CUDA. Il blocco 26 e il resto della parte differenziata rimangono residenti. Il caricatore legge direttamente le parti BF16 della revisione fissata. Sono state corrette la dipendenza di importazione del ricostruttore degli split e la provenienza del campo `dataset_revision` nei metadati. I file dei gradienti vengono consolidati a ogni insieme e vincolati all'identità degli input e dell'ambiente per ripartenze. Gli interventi separati richiedono una validazione del margine positiva prima del caricamento del modello.

**Controllo tecnico reale `--limit 3 --stage gradients`**, separato dai risultati di C1. 42 richieste, con lo stesso checkpoint, BF16 e RTX 5060. Scarto massimo assoluto dei logit fra forward completo e ricostruito dal blocco 26 pari a 0 e picco 5,54 GB. Via libera tecnico al calcolo di 7860 gradienti sul campione intero. Il controllo tecnico limitato non stima l'esito di C1.

## 2026-12-01 — C1, esito 2 con riserva su Qwen3-4B

Concluso alle 15:15 (Europa/Roma), codice `77f4bb4`, modello Qwen3-4B `1cfa9a7208912126459214e8b04321603b3df60c`, blocco 26, RTX 5060, BF16 e SDPA. 7860 gradienti salvati, con scarto massimo zero fra i logit del replay e del forward completo. Nel controllo su 250 richieste, a norma 5 il margine ha Pearson 0,90735, rapporto mediano 0,92750 e accordo sul segno in 750/750 prove. Passano tutte le soglie BF16 preregistrate.

I cinque file di attivazioni sono stati estratti da `mindral-handoff-2026-11-25-r4-EN.zip`, SHA-256 `1daed7864c423a8eadd4d5c2d4f1b5eb191aaab90e937033fa87d2e43bea443a`. Gli SHA-256 di tutti i 17 file E1-b/E5 usati coincidono con il manifesto indipendente C0 `ref_sha256_20261125.txt`. Sono state misurate 1192 richieste in 102 condizioni ciascuna. L'analisi include 1186 richieste dopo le quattro esclusioni preregistrate per testo duplicato e le due baseline diventate chiamanti. Le 125 verifiche di confronto con E5 (baseline, ancore e casuali per i cinque insiemi) passano. I massimi sono 0,1875 logit per le mediane delle differenze assolute e 0,21510 per le differenze degli spostamenti medi, entrambi sotto 0,25. Conteggi, colonne, limiti ed etichetta dell'esito sono stati ricontrollati dai dati grezzi salvati.

**Esito 2 con riserva.** A dose `alpha=0.25`, la proiezione sul gradiente medio predice gli effetti delle sette direzioni di E5 con Pearson 0,907 sulle 35 celle e 0,976 in media all'interno degli insiemi. Le previsioni con gradienti per insieme e per richiesta raggiungono rispettivamente 0,990 e 0,993 sulle celle. Il gradiente medio supera la migliore direzione E5 in tutti i cinque insiemi a quella dose, con spostamenti del margine da +16,28 a +26,63 logit, a fronte di +5,68 a +10,03 per i migliori riferimenti E5. Il minimo di coerenza preregistrato è 0,595, nella fascia con riserva. I coseni con `v_pair` e `v_nat` sono 0,170 e 0,186 e fanno fallire il criterio 1(i).

Nella scomposizione descrittiva D2, la proiezione delle quattro direzioni d'azione sul gradiente medio contiene solo l'1,7–3,4% della norma al quadrato e recupera in media, secondo la direzione, il 97–114% dell'effetto sul margine. Il residuo ortogonale ha effetti medi piccoli e supera il massimo casuale in al più un insieme su cinque per direzione. La convergenza riguarda la decisione al primo token e ammette variazione tra richieste. La conclusione preregistrata indica il gradiente come riferimento per E6.

Artefatti locali del run in `c1/run-77f4bb4/`: `summary.json`, `validation.json`, `rows.safetensors`, `rows_meta.json`, `directions.safetensors`, `interventions.log`, `analysis.log`. Il manifesto di estrazione è `c1/r4-original-reference.json`.
