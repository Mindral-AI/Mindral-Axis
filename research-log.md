# Research log — Mindral "chiamate tool modelli"

Stato fasi: **Fase 0 completata il 24/11/2026** per i passi 1–9 di CLAUDE.md (setup, smoke test, primo script). Il criterio del mega-prompt §8 ("un risultato noto si riproduce") non è ancora soddisfatto: è stato fuso nel primo esperimento della Fase 1 (replica del vettore di tool-call), per decisione presa con l'utente.
Ultimo backup di `D:\mindral` su secondo disco: **mai**. Copia locale sullo stesso disco: `D:\mindral\_backup\2026-11-25\` (25/11/2026, commit `d11f0b6`); protegge da cancellazioni ed errori, non da un guasto del disco.
Versione di riferimento di `mega-prompt.md`: v2.5 (30/11/2026).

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

**Stato.** Scritta sulla workstation dal responsabile con Claude Code, partendo dalla bozza del collaboratore (voce del 25/11, commit `2c88415`) e dalle "Proposte del responsabile per i punti aperti di C1" (25/11), con le scelte del responsabile del 26/11. **Non si esegue finché (1) il collaboratore non l'ha letta e (2) il responsabile non ha deciso i tre punti segnati [DA DECIDERE PRIMA DEL RUN].** Il codice esiste ed è provato solo su un modello minuscolo a pesi casuali; su Qwen3-4B non è stato eseguito niente di C1. Macchina del run: workstation, RTX 3060, CUDA, bf16. **[Emendata il 26/11/2026, pomeriggio: i tre punti da decidere sono stati decisi e la pre-registrazione cambia in quattro punti, segnati qui sotto; vedi la voce "decisioni di Angelo su C1 ed emendamento" del 26/11, pomeriggio. Il testo originale è lasciato com'è.]** **[Emendata una seconda volta il 30/11/2026, prima di ogni run: vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026. Il testo qui sotto resta com'è.]**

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

**Controllo delle àncore e delle casuali.** Le 20 direzioni casuali si rigenerano con le stesse operazioni di `e5_run.py` (generatore con seed 0 + 2): E5 non le ha salvate, quindi "identiche" si verifica sugli effetti. Per la riga di base, le 4 àncore e le 20 casuali si confrontano i margini di questo run con le righe salvate di E5, richiesta per richiesta: differenza assoluta mediana ≤ 0.25 logit e differenza tra gli spostamenti medi ≤ 0.25 logit, in ogni colonna e insieme. Se non torna, i confronti con E5 delle misure (c) e degli esiti non valgono: ci si ferma e si cerca la causa. **[Emendato il 30/11/2026: con il controllo fallito non si dichiara nessun esito e le misure si salvano lo stesso; vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punto 3.]**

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
  - (ii) ρ di Spearman ≥ 0.79 tra i sette coseni cos(ĝ, d) e l'ordine di forza di E5 (spostamento medio del margine sui cinque insiemi a α = 1: `v_nat` 21.05, `v_pair` 19.15, `v_act_tqa` 14.82, `v_prop` 10.91, `v_need_tqa` 4.57, `v_need_arith` 4.07, `v_act_late` 1.30); **[Emendato il 30/11/2026: l'ordine di forza è questo, fissato nel config, e la soglia diventa ρ ≥ 11/14, cioè Σd² ≤ 12; vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punti 1 e 2.]**
  - (iii) a α = 1, ĝ riscalata a 52.97 sposta il margine almeno il 60% della direzione migliore di E5 su quell'insieme in almeno 4 insiemi su 5, e più del massimo delle 20 casuali (misurate in questo run) in tutti e 5. **[Emendato il 30/11/2026: si decide con l'estremo inferiore di un bootstrap appaiato della differenza per richiesta; vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punto 6.]**
  Conseguenza: E6 come previsto, con ĝ come direzione di riferimento.
- **Esito 2 — l'asse è g.** Non vale l'esito 1, e:
  - (i) P_globale a α = 0.25 ha r di Pearson ≥ 0.9 sulle 35 celle e media delle correlazioni dentro gli insiemi ≥ 0.8;
  - (ii) a α = 0.25, lo spostamento medio prodotto da ĝ è almeno pari a quello di ciascuna delle sette direzioni (righe di E5, stesse richieste) in almeno 4 insiemi su 5. **[Emendato il 30/11/2026: si decide con l'estremo inferiore di un bootstrap appaiato della differenza per richiesta; vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punto 6.]**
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
- Esito 1(iii) ed esito 2(ii) confrontano stime puntuali, senza intervalli. **[Superato dal secondo emendamento del 30/11/2026, punto 6.]**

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
2. Coerenza sotto 0.4 (il più basso tra i cinque R_s e i dieci coseni tra insiemi): gli esiti 1 e 2 **non si dichiarano** e l'esito è il 3. La sotto-diagnosi si legge con le regole già scritte (3a, 3b, "non diagnosticato"): non è 3a d'ufficio. **[Emendato il 30/11/2026: con affidabilità a metà campione di almeno 0.95 e la condizione 2(i) su P_globale, gli esiti 1 e 2 si dichiarano con riserva; vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punto 5.]**
3. Caso nuovo, che quelle regole non coprivano: coerenza sotto 0.4 **e** le condizioni dell'esito 1 o dell'esito 2 varrebbero. Nome: **esito 3, "asse medio che prevede gli effetti, senza coerenza tra richieste"**. Vuol dire: la direzione media ĝ funziona come riferimento per gli effetti medi, ma i gradienti delle singole richieste puntano in direzioni diverse, quindi non è un asse che ogni richiesta condivide. Conseguenza: quella dell'esito 3.
4. Coerenza tra 0.4 e 0.7: come prima, esiti 1 e 2 con riserva.
Perché: gradienti poco allineati tra richieste sono una risposta alla domanda, non un guasto della misura.

**c. La scomposizione (D2) entra in C1 come misura secondaria, fuori dalle soglie degli esiti.** (D3) resta fuori. La descrizione del 25/11 ("per le quattro direzioni di azione, effetto della parte parallela a g e del resto ortogonale, ciascuno alla sua norma") non bastava a fissare la misura: mancavano quali sono le quattro direzioni, la dose, il controllo casuale e la regola di lettura. **L'ho completata così, e Angelo e Anmol devono leggerla prima del run:**
- **Direzioni:** le quattro direzioni di azione al primo token di E5: `v_pair`, `v_nat`, `v_prop`, `v_act_tqa`. Restano fuori `v_act_late` (non è stimata al primo token e in E5 sposta il margine di 1.3) e le due di necessità.
- **Dose:** α = 0.25, cioè norma 13.24 per il vettore intero. È la dose a cui la regola del 25/11 leggeva il resto ortogonale, ed è la dose delle soglie dell'esito 2.
- **Colonne (8):** per ogni direzione d, riscalata a 13.24, la **parte lungo ĝ**, (d·ĝ)ĝ, e il **resto ortogonale**, d − (d·ĝ)ĝ, ciascuno alla sua norma. Le due colonne sommate danno il vettore intero. L'effetto del vettore intero viene dalle righe di E5 a α = 0.25 (per `v_pair` e `v_nat` c'è anche l'àncora rimisurata).
- **Controlli casuali (40 colonne):** le 20 direzioni casuali di E5 e le 20 Σr (casuali con la forma della covarianza dei dati), rese ortogonali a ĝ e riscalate a 13.24. La norma è quella del vettore **intero**, più lunga di ciascuna delle due parti: il confronto è prudente (una parte che supera il massimo dei controlli lo fa pur essendo più corta). Il resto ortogonale si confronta con tutti e due i gruppi; la parte lungo ĝ con il primo. La regola di lettura usa le 20 casuali isotrope, che sono il controllo standard del progetto; le Σr sono il controllo più severo e più vicino a quello di arXiv 2608.22985 (che usa casuali con la covarianza delle attivazioni).
- **Cosa si riporta, per direzione e insieme:** spostamento medio del margine della parte lungo ĝ e del resto; la loro quota dello spostamento del vettore intero; la somma delle due quote (1 se gli effetti si sommano, cioè se a questa dose la risposta è lineare); la **quota di norma al quadrato** lungo ĝ, cos²(d, ĝ), e nel resto; se il resto supera il massimo dei controlli. **[Emendato il 30/11/2026: quote non definite quando lo spostamento del vettore intero è sotto 1.0 logit; vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punto 4.]**
- **Come si legge** (descrittivo, non cambia l'esito): con le soglie già usate in E4 per la stessa scomposizione: *asse condiviso* se la parte lungo ĝ dà almeno 0.6 dell'effetto e il resto al più 0.3; *assi distinti* se il resto dà almeno 0.6; *misto* altrimenti. In più, la regola del 25/11: se il resto ortogonale sposta il margine più del massimo delle casuali già a α = 0.25, quella direzione agisce anche fuori da ĝ.
- **Confronto con arXiv 2608.22985.** Loro riportano due numeri per la direzione CAA: quota di norma al quadrato dentro il sottospazio dei gradienti (15.4%) e quota dell'effetto conservata dalla proiezione (96.3%); per il resto 84.6% e 1.0%. Noi riportiamo gli stessi due numeri per ognuna delle quattro direzioni. Tre differenze da dichiarare: (1) loro proiettano su un sottospazio di rango 4–16, noi su una sola direzione, quindi la nostra proiezione è più stretta e ci si aspetta una quota di effetto più bassa; (2) dose e compito diversi; (3) modelli diversi. Per rendere confrontabile almeno la geometria si aggiunge una misura **senza interventi**: la quota di norma al quadrato di ogni direzione dentro il sottospazio generato dalle prime r direzioni dei gradienti normalizzati (r = 1, 2, 4, 8, 16; decomposizione ai valori singolari dei gradienti delle richieste silenziose di stima, con peso uguale per insieme), e la quota di norma dei gradienti delle richieste di test che quel sottospazio cattura. Interventi con proiezioni di rango maggiore di 1 non si fanno in C1.

Nessuna delle tre decisioni è incompatibile con il resto del piano.

### Correzione trovata applicando le decisioni

P_prompt usava i gradienti di tutte le richieste di test, mentre le celle misurate usano solo le richieste silenziose anche in questo run (e ora senza le quattro escluse). Corretto: P_prompt si calcola sulle stesse richieste delle celle. Nessun dato era stato prodotto con la versione precedente.

### Da discutere alla lettura (Anmol e Angelo). Queste soglie non sono state cambiate

**[I tre punti sono stati decisi: vedi la voce "C1, secondo emendamento alla pre-registrazione" del 30/11/2026, punti 5, 2 e 6, con le note di lettura di Anmol del 27/11. Il testo resta com'è.]**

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

## 2026-11-28 — Workstation: decisioni di Angelo su U2 e su U1 sulla workstation

Macchina: workstation. Nessun run, nessun download. Decisioni date da Angelo in chat il 28/11/2026, dopo la voce "lettura dei file di Anmol del 27/11"; Angelo le comunica ad Anmol su Element.

### Decisioni di Angelo del 28/11/2026 sulle cinque domande di U2

Sono le proposte della voce precedente, accettate così come sono.
1. **Insiemi.** Le divisioni si fissano ora, nella pre-registrazione di U2 e prima di misurare: per le verb-free quella di E5 (metà di ogni cella dominio × schema, seed 0); per TruthfulQA 70/30 con seed fisso, stratificata per necessità di Cheng e decisione di Granite al primo token. La decisione al primo token (M1) si misura su tutte le 1417 richieste. Generazione, validità, chiamate tardive e stabilità si misurano solo sulla parte di stima, e le soglie S1–S4 si leggono solo lì. Della parte di test U3 potrà usare solo la decisione di base.
2. **Soglie.** S0, S2 e S4 come nella bozza. S1: 10%, con 100 richieste anche per TruthfulQA. S3: 0.90 e 0.80. Se S2 fallisce solo su TruthfulQA, Granite passa senza TruthfulQA; se fallisce sulle verb-free, non passa.
3. **Stabilità a batch:** su tutte le richieste della parte misurata, senza sottoinsiemi.
4. **Chiamate tardive:** "passa con riserva" fino al 30% in un insieme, con la metrica di C2 affiancata a quella al primo token in E6; oltre il 30% quell'insieme esce; se escono tutti e due, non passa.
5. **TruthfulQA:** si tiene il messaggio di sistema di Cheng, seguito dal preambolo dei tool di Granite (comportamento nativo del template). Nessun contrasto di U3 confronta prompt con tool e prompt senza tool; il prompt renderizzato si riporta per esteso una volta.

### Correzioni alla bozza di U2, decise da Angelo

1. Generazione fino a **400 token** per le richieste che chiamano al primo token (come in E3), con le chiamate tagliate dal limite contate a parte.
2. Scritto in anticipo il caso di **un solo insieme che fallisce** (punti 2 e 4 sopra).
3. La definizione di **validità** si appoggia al nostro E3 (chiamate spontanee di Qwen3-4B valide 73 su 75), non ai lavori letti in riassunto.
4. La **ripetibilità** si misura su un campione estratto con seed, non sulle prime 50 richieste di ogni insieme.

La versione definitiva di U2 la scrive Anmol; per la regola di `CLAUDE.md` va riletta da Angelo prima del run.

### U1 sulla workstation

**Sì**, ma dopo che Anmol ha chiuso U1 con il controllo corretto, in parallelo a U2 e non come condizione di U2. **Oggi non si scarica niente.** Prima del run andranno scritti nel log la tolleranza per il confronto con i valori del Mac e l'adattamento dello script (che oggi parte solo su MPS).

### Riferito da Angelo (non verificato da noi)

Anmol ha scritto su Element che (a) è passata sui valori salvati, che sta eseguendo (b) con il controllo corretto e che manderà un bundle unico con il risultato di U1, le sue note di lettura su C1 e il merge del nostro `main`. U1 resta "DA INDAGARE" nel nostro log fino alla lettura di quel bundle.

### Consegna

Nessun bundle nuovo: ad Anmol va `main-20261128.bundle` (punta a `271aa9b`), che non contiene questa voce. Le decisioni gli arrivano da Angelo su Element; questa voce viaggerà con il prossimo bundle.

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

## 2026-11-30 — Workstation: dichiarazioni e decisioni di Angelo del 30/11/2026

Macchina: workstation. Nessun run, nessun download. Voce scritta e committata prima di ogni altro passo della sessione, dal prompt `results/_handoff/PROMPT-workstation-2026-11-30.txt` (preparato dalla chat del progetto su richiesta di Angelo, dato da Angelo in chat). Quello che è marcato "riferito" non è verificato da noi. Nessuna voce precedente è stata toccata.

### a. Stato della workstation (dichiarato da Angelo, controllato qui)

Dopo il commit `2f6e966` (28/11/2026, 00:48) sulla workstation non è stato fatto niente. Il file `PROMPT-workstation-2026-11-28-b.txt`, preparato il 28/11 con le decisioni di Angelo sulle note di lettura di Anmol su C1, **non è stato eseguito**. Quindi: **U1 non è confermato nel log, il secondo emendamento di C1 non è scritto, C1 non è mai stato eseguito sulla workstation.**

Controllato qui prima di scrivere: `main` è a `2f6e966`, albero pulito, nessun remoto configurato; `results/c1_gradient_qwen3_4b` non esiste; gli unici file del progetto più recenti di quel commit sono in `results/_handoff/` (non tracciata): `collab-anmol-20261127d.bundle` e `u1-rerun-mac-results-20261127.zip` (28/11, 00:51), `PROMPT-workstation-2026-11-28-b.txt` (28/11, 00:55), i tre prompt del 30/11 (22:37). `SHA256SUMS.txt` ha ora dieci righe (erano sette): due sono per `collab-anmol-20261127.bundle` e `collab-anmol-20261127c.bundle`, che in `results/_handoff/` non ci sono. Nessuno di questi file era stato aperto prima di questa voce, a parte il prompt di oggi.

### b. Forgejo

[Riferito da Anmol nel suo brief del 30/11.] Il 28/11 Anmol ha fatto il push di `collab/anmol` sul repository `mindral-ai/Mindral-Axis`, sul server Forgejo di Mindral, con l'approvazione di Federico. Le risposte di Federico sono nel log di Anmol (commit `f850224`): ognuno fa il push del proprio lavoro. Finché non c'è `main`, lì il ramo predefinito è `collab/anmol`.

**Decisione di Angelo, con Federico:** da oggi codice e log si scambiano su quel repository; i `git bundle` restano come ripiego. Regole: push solo su quel repository; Angelo su `main`, Anmol su `collab/anmol`, Federico sui suoi rami; niente force push; nessun altro remoto. Server e tunnel sono infrastruttura di Mindral, gestita e approvata da Federico: per questo progetto non sono un punto aperto.

Questa decisione sostituisce, per quel solo repository, la regola "nessun push su repository remoti" di `CLAUDE.md` (che si aggiorna al passo C4 di oggi). L'URL lo dà Angelo in chat; l'autenticazione la fa Angelo; nessun token in file, log, commit o comandi.

### c. Messaggi e file grandi

Si usa Element; Discord è ammesso quando capita (le approvazioni di Federico del 28/11 sono arrivate lì [riferito]). **Decisione di Angelo, con Federico:** sostituisce "Discord non si usa più" del 26/11. I file grandi (attivazioni, zip di risultati) non vanno su git: NAS quando è pronto; intanto il canale lo sceglie Federico, oppure la chat Element con la riga di nota del 28/11, oppure a mano.

### d. Federico nel progetto

Federico è entrato nel progetto e lavora sul suo PC (RTX 5060 da 8 GB) [riferito]. Dal suo brief del 30/11 [riferito, non verificato]:
- sta eseguendo C1 sul suo PC: alle 22:02 del 30/11 aveva salvato 2060 gradienti su 7860; per chiudere il confronto chiede le attivazioni originali di E1-b ed E5 della workstation;
- ha tre linee sue, fuori dal piano di questo progetto: circuiti interni su Qwen3-1.7B, introspezione (sigle C01 e C02), confronto con CGLM (sigla R33).

**Fatti nostri, scritti accanto** [NOSTRO RISULTATO: codice e log di questo repository].
1. `scripts/c1_run.py` legge all'avvio file di E1-b e di E5 che non sono in git, perché `results/` è ignorata (`.gitignore`): `states.safetensors` della cartella del cancello, e `rows_meta.json`, `rows.safetensors`, `states_<insieme>.safetensors`, `directions.safetensors`, `explore.json` della cartella di E5. Da dove vengono quelli di Federico non lo sappiamo. (Dal pacchetto r4 esistono copie della workstation solo dentro `results/_workstation_ref/`.)
2. Sulla workstation il picco di C1 è 8.79 GB allocati (controllo tecnico del 25/11: pesi 8.10 GB, 8.88 GB riservati), più degli 8 GB di quella scheda: come è caricato il modello sul suo PC non lo sappiamo.
3. 7860 è il numero di gradienti della nostra pre-registrazione (6668 prompt di stima più 1192 di test, voce del 26/11): il conteggio riferito è coerente con lo stesso problema, e non dice altro.

Le prime due cose le chiede Angelo a Federico.

### e. Decisioni di Angelo del 30/11/2026 su C1

Angelo dichiara di prenderle **senza conoscere nessuna misura di C1**: sulla workstation C1 non è mai stato eseguito, e del run di Federico conosce solo il conteggio dei gradienti salvati.

1. **Il run ufficiale di C1 è quello della workstation**, come scrive la pre-registrazione (RTX 3060, CUDA, bf16). Gli esiti di C1 si leggono solo lì.
2. **Il run di Federico è una replica su una seconda macchina e non entra negli esiti di C1.** Conta come replica solo se: (i) la sua macchina supera la verifica, con i controlli e le soglie di C0 (V1, V3, V4, V5) scritti nel suo log prima di eseguirli; (ii) il modello è per intero sulla GPU in bf16, senza quantizzazione e senza parti su CPU; (iii) commit, stato dell'albero e provenienza dei file di E1-b ed E5 sono dichiarati; (iv) l'analisi è fatta con il codice del secondo emendamento. Con quali file di E5 si fa la replica e come si confronta con il run ufficiale lo scriviamo nel log prima di aprire i suoi risultati.
3. **Deroga da annotare:** il run di Federico è partito prima che il secondo emendamento fosse nel log e senza la lettura prevista dalla regola sulle pre-registrazioni. Per il run ufficiale non cambia niente.

Conseguenza per questa sessione (dal prompt): non si aprono risultati né voci di log di Federico su C1; dei suoi rami si elencano solo punta e data.

### f. Decisioni di Angelo sul resto

1. Le tre linee di Federico restano fuori dal paper di questo progetto almeno fino alla fine di E6. Stanno su un suo ramo e in un suo file di log, con sigle che non si confondono con le nostre (C0–C4, U1–U3, E1–E6). I numeri del suo brief su quelle linee non entrano nel nostro log.
2. Compiti di Federico in questo progetto, oltre alla replica: sede e scadenza del paper, endorser arXiv, autori e affiliazione, approvazione alla pubblicazione; NAS e backup. C3 e C4 restano da assegnare.
3. La divisione tra Angelo e Anmol non cambia: i run su Qwen3-4B li fa Angelo sulla workstation; Anmol prepara Granite sul Mac (U2, poi U3) e scrive le pre-registrazioni; il run finale di E6 è di Angelo.
4. Percorso verso il 24/12: C1, U2, U3, E6, con C2 in parallelo.

### g. Prompt del 30/11 in `results/_handoff/`

La chat del progetto ha messo in `results/_handoff/` il prompt di questa sessione e i prompt per Anmol e per Federico [riferito]. Impronte SHA-256 calcolate qui:

| file | SHA-256 |
|---|---|
| `PROMPT-workstation-2026-11-30.txt` | `c2ce343b30c061aa63e0f26adf629320354f3988ab61116e6bea67d68a3d3012` |
| `PROMPT-anmol-2026-11-30.txt` | `ff2830205e383459204d1c32a8e15d9e2459f62dece8694b8dd2c0482406ecd2` |
| `PROMPT-federico-2026-11-30.txt` | `7a96331da81d8963ef008f05efbd69a929a74dcc0136126385623d9bbf460176` |

La copia del prompt della workstation che Angelo ha dato in chat (dalla sua cartella dei download) ha la stessa impronta di quella in `results/_handoff/`. I prompt per Anmol e per Federico non sono stati letti qui: se ne registra solo l'impronta.

## 2026-11-30 — Decisioni di Angelo del 30/11/2026 (riferite da Angelo il 30/11/2026; ricevute sul Mac di Anmol prima che arrivino con `main`; ramo `collab/anmol`)

Testo ricevuto da Anmol con le istruzioni della sessione. Finché queste decisioni non arrivano con `main`, valgono come **riferite da Angelo il 30/11/2026**. Nessun modello caricato, nessun download.

1. **Stato della workstation.** Dopo il commit `2f6e966` (28/11) lì non è stato fatto nulla. Il prompt con le decisioni di Angelo sulle note di lettura di C1 (`8fbffcd`) era pronto dal 28/11 ma non era stato eseguito. Lo esegue ora una nuova sessione: conferma di U1, secondo emendamento di C1, lettura della pre-registrazione definitiva di U2 e della bozza di C2.
2. **C1, secondo emendamento.** I sei punti delle note di lettura sono accettati come proposti:
   1. l'ordine di forza per 1(ii) è quello scritto nella pre-registrazione, fissato nel config; l'ordine ricalcolato si riporta accanto, solo come dato descrittivo;
   2. soglia di 1(ii): ρ di Spearman ≥ 0.786, cioè Σd² ≤ 12 con sette valori;
   3. controllo delle àncore fallito: nessuna etichetta di esito, misure salvate comunque;
   4. scomposizione (D2): quote "non definite" quando lo spostamento del vettore intero in un insieme è sotto 1.0 logit;
   5. coerenza sotto 0.4: l'esito 1 o 2 si dichiara "con riserva" solo se l'affidabilità a metà campione di ĝ è almeno 0.95 **e** la condizione 2(i) vale su P_globale; altrimenti resta il primo emendamento;
   6. condizioni 1(iii) e 2(ii): bootstrap appaiato della differenza per richiesta (10 000 ricampionamenti, intervallo al 95%, seed fisso), con l'estremo inferiore per tutte.

   I tre valori lasciati aperti (0.95, 1.0 logit, estremo inferiore) li ha scelti Angelo il 28/11. Altre due decisioni del 30/11: i 20 controlli ortogonali Σ-r restano nella scomposizione; la fase degli interventi non cambia (nessun salvataggio per insieme; si prova invece il percorso di ripresa). Niente di tutto questo cambia ciò che si esegue sul modello: cambiano solo l'analisi e le regole di esito.
3. **Quale run conta.** Il run ufficiale di C1 è quello della workstation, come dice la pre-registrazione; Angelo lo lancia dopo il commit e il push dell'emendamento. Federico sta eseguendo C1 sul suo PC (RTX 5060, 8 GB): quel run è una replica su una seconda macchina e non entra negli esiti di C1. Conta come replica solo se:
   - la sua macchina supera i controlli di C0 con le soglie di C0;
   - il modello è tutto sulla GPU in bf16;
   - commit e file di ingresso sono dichiarati;
   - l'analisi usa il codice emendato.

   Angelo ha preso queste decisioni senza conoscere alcuna misura di C1.
4. **Le altre tre linee di Federico** (circuiti su Qwen3-1.7B, introspezione, confronto con CGLM) restano fuori dal paper di questo progetto almeno finché E6 non è finito: ramo suo, file di log suo, etichette che non si possano confondere con le nostre.
5. **Canali.** Codice e log passano ora dal repository Forgejo (`mindral-ai/Mindral-Axis`):
   - Angelo fa il push di `main`, Anmol di `collab/anmol`, Federico dei propri rami;
   - nessun force push;
   - Element per i messaggi; Discord è ammesso quando capita;
   - i file grandi (attivazioni, zip di risultati) non vanno in git.
6. **Correzioni dall'audit di Anmol.** S4 (`0d1f0e5`) tocca `scripts/tc_lib.py`, quindi si unisce solo dopo il controllo di E1-b sulla workstation, che Angelo fa dopo C1. Oggi `main` prende il ramo di Anmol fino al commit prima di `0d1f0e5`; S4, S5 (`f1c79ab`), `bdc21ff` e `f850224` seguono dopo quel controllo.
7. **Divisione del lavoro:** invariata. Percorso fino al 24/12: C1, U2, U3, E6, con C2 in parallelo.

**Nota sul fetch del 30/11:**
- `main` non è ancora su Forgejo. I rami remoti sono `mindral/collab/anmol` e un nuovo `mindral/collab/codex-e3-validation`, il cui ultimo commit è `0ff07e8` di Federico, del 29/11. Il ramo contiene commit su C1 ("Stop C1 outcome reporting when E5 anchors fail") e su C2 ("Measure C2 tool calls within token horizons offline").
- Il ramo di Federico non è stato letto né unito, ma tocca il punto 3 del secondo emendamento e la metrica di C2. Lo segnalo ad Angelo, perché non ci siano due versioni dello stesso cambiamento.

## 2026-11-30 — U2: codice pronto, provato senza il modello vero; procedura e comandi del run (macchina: Mac di Anmol, MPS, bf16; ramo `collab/anmol`; **non eseguito**)

**Stato.** U2 **non si esegue**: aspetta la conferma di Angelo sulle due aggiunte di Anmol (regola di precedenza e lettura delle chiamate tagliate in S3), che arriva su Element e poi con `main`, e la sua conferma di U1 nel log. Questa voce prepara solo il run: nessun peso di Granite caricato, solo il tokenizer dalla cache locale.

**Codice** (commit `5b3de12`):
- `configs/u2_granite_micro.yaml`: soglie e valori della pre-registrazione definitiva (`57f9a21`). La lettura di S3 senza chiamate tagliate è un'opzione esplicita (`cut_calls_out_of_s3_denominator: true`): se Angelo la cambia, si cambia quella riga prima del run.
- `scripts/u2_granite_gate.py`, con cinque parti: `--part decide` (M1), `split` (senza modello), `batch` (M3), `generate` (M2), `report` (senza modello).
  - Usa `tc_lib` senza modifiche.
  - Ripete il controllo dell'architettura corretto di U1 (`check_architecture`) e si ferma se fallisce.
  - Rifiuta di sovrascrivere i propri file; un nuovo run va in una cartella nuova (`--output-dir`), annotata prima nel log.
- `scripts/u2_tiny_test.py`, **26/26 su MPS**:
  - validità come in E3 su sette chiamate costruite: valida (due), nome sbagliato, argomento mancante, argomento in più, tipo sbagliato, tagliata;
  - le due letture di S3: 8/9 senza le tagliate, 8/10 come in E3;
  - divisione delle verb-free uguale a `c1_splits.e5_splits`, id per id, e i 600 id nell'ordine di E5;
  - divisione di TruthfulQA riproducibile, 572/245, ogni strato al 70%;
  - la regola degli esiti su dieci casi costruiti, uno per ramo;
  - tutte le parti di fila su un Granite 4.0 minuscolo a pesi casuali, con il tokenizer vero di Granite e 6 richieste per insieme. Un hook usato solo nel test fa chiamare circa metà dei prompt, così che anche il percorso delle chiamate giri.
- **Controlli senza modello:** `py_compile` su 27 script, `smoke_test_hooks.py` 9/9 su MPS, `u1_tiny_granite_hooks.py` 5/5.

**Scelte di implementazione che la pre-registrazione non fissa** (scritte qui prima del run; Angelo le può cambiare):
1. **M3(a):** le 8 righe di ogni richiesta della parte di stima si confrontano con la decisione di M1, che è il "run singolo" di S4. Nello stesso processo si fa anche un forward singolo della stessa richiesta. Serve per la differenza massima su tutti i logit tra batch e singolo, e per la ripetibilità.
2. **M3(b):** la ripetibilità si legge, come pre-registrato, sul campione fisso di 50 richieste per insieme (seed 0 + 2): stessa decisione top-1 di M1, 100/100. Sulle altre richieste della parte di stima lo stesso confronto è solo descrittivo. Costo in più: un forward singolo per richiesta, circa +10–20% sul tempo di M3.
3. **Ordine delle estrazioni:**
   - campione delle chiamate tardive con un solo generatore (seed 0 + 1): D1, D3, D4, D5 (25 ciascuno), poi TruthfulQA (100);
   - campione di ripetibilità con un solo generatore (seed 0 + 2): verb-free, poi TruthfulQA.

   Le due estrazioni si fanno nella parte `split`, insieme alla divisione, quindi sono fissate prima di M2 e M3 e coperte dall'impronta di `splits.json`.
4. **Arresto della generazione:** M2(a) si ferma a `</tool_call>` (token singolo 100271) o a `<|end_of_text|>`, con un massimo di 400 token. M2(b) si ferma agli stessi token, con un massimo di 96, quindi conserva anche il testo delle chiamate tardive.
5. **S0, primo token = argmax:** si confronta con l'argmax dei logit di M1. M1 è un forward senza cache; la generazione fa un prefill con cache. Una differenza vicina a un pareggio in bf16 farebbe fallire S0 ("DA INDAGARE"). Se succede, si guarda prima il margine di M1 di quella richiesta.
6. **S3 non definito:** se in un insieme tutte le chiamate sono tagliate, il tasso senza le tagliate è 0/0 e S3 si conta come fallito.
7. **Tool delle verb-free:** il JSON letto dal blocco `<tools>` del prompt Qwen degli autori, passato al template di Granite.
8. **Kappa con Qwen3-4B:** si calcola sulle decisioni top-1 di E5 (`items_verb_free.jsonl`, `items_tqa.jsonl`), che sono dati della workstation. È solo descrittiva.

**Procedura del run (quando arriva la conferma di Angelo).** Un run per volta, ognuno sotto il monitor con la regola di arresto di C0.
1. Chiudere Chrome, Discord e l'app desktop di Claude e verificarlo con `pgrep -il "chrome|discord|claude"`. Si aspetta "apps closed".
2. Registrare lo stato iniziale della memoria:
   `{ date; vm_stat; sysctl vm.swapusage; memory_pressure; } > results/_mac_checks/mem_baseline_u2_<data>.txt`
3. Comandi, dalla radice del progetto, con l'albero pulito:
```
export HF_HOME=~/hf
.venv/bin/python scripts/mac_mem_monitor.py --tag u2_decide -- .venv/bin/python scripts/u2_granite_gate.py --part decide
.venv/bin/python scripts/u2_granite_gate.py --part split
.venv/bin/python scripts/mac_mem_monitor.py --tag u2_batch -- .venv/bin/python scripts/u2_granite_gate.py --part batch
.venv/bin/python scripts/mac_mem_monitor.py --tag u2_generate -- .venv/bin/python scripts/u2_granite_gate.py --part generate
.venv/bin/python scripts/u2_granite_gate.py --part report
```
4. Dopo `split` si scrive nel log l'impronta SHA-256 di `splits.json`, che lo script stampa, e si fa il commit **prima** di `batch` e `generate`.
5. Uscite in `results/u2_granite_micro/`; memoria in `results/_mac_checks/mem_u2_*.csv` e `run_u2_*.log`.
6. Tempo stimato come nella pre-registrazione (~1–1.5 ore in tutto) più il forward singolo di M3 [IPOTESI].

## 2026-11-30 — U3: BOZZA di pre-registrazione, contrasti per Granite 4.0 Micro (scritta sul Mac di Anmol, senza modello; ramo `collab/anmol`; **BOZZA: nessuna soglia definitiva prima dell'esito di C1 nel log**)

**Stato.** Bozza di lavoro, scritta prima di U2 e prima dell'esito di C1.
- Non si esegue nulla.
- Nessuna soglia di questa voce è definitiva: lo diventano solo dopo l'esito di C1 nel log, e dopo che Angelo ha letto il testo.
- Fatti senza modello: file locali, codice di terzi in `third_party/` e il tokenizer di Granite già usato in U2.
- Guida, sezione U3: "Contrasts for Granite (after C1)"; conseguenze di C1: esito 1 "build the contrasts as above", esito 2 "add the gradient as reference direction", esito 3 "stop and redesign E6 before investing in the pairs".

### Lavori vicini e novità attesa

Ricerca del 30/11/2026 (quattro ricerche web, comprese quelle mirate ai preprint di novembre 2026). Le fonti sono segnate per come sono state lette. **Nessuna è stata letta di persona per questa bozza, salvo il codice di Gong et al.:** prima della versione definitiva vanno lette le parti da cui dipende il design (regola 9).
- [LETTERATURA: arXiv 2610.09624, Gong et al.; **codice letto di persona** in `third_party/MI4ToolCalling`]
  - I dati del vettore esistono per sette modelli, tra cui `granite_3p3_8b`, non per Granite 4.0 (`data/raw/mi4toolcalling/README.md`).
  - Per Granite 3.3-8B il marcatore è `<|tool_call|>` (`run_native_localization.py`, riga 56), diverso da `<tool_call>` di Granite 4.0. I layer di formazione sono 31–34 e quello di decisione è 35, su 40 (`measure_mlp_attn_and_max_attn.py`, righe 61–67). Per Qwen3-4B il layer usato era 26 su 36.
  - Le coppie sono specifiche per modello: 500 per modello, 300 di stima e 200 tenute fuori, con quote per coppia di verbi (`scripts/build_qwen3_8b_dataset.py`). Il nostro E1-a ha mostrato che le coppie di Qwen3-4B non passano il cancello su Qwen3-1.7B.
- [LETTERATURA: arXiv 2605.07990, "Tool Calling is Linearly Readable and Steerable", **solo snippet**] Il vettore per *quale* tool chiamare non si trasferisce tra famiglie: "a Gemma vector applied directly to Qwen gives 0% switching" (App. A.8, secondo lo snippet). I modelli sono Gemma 3, Qwen 3, Qwen 2.5 e Llama 3.1, senza Granite.
- [LETTERATURA: arXiv 2608.25198, Chen et al., **solo snippet**] La ricetta della propensione funziona su cinque modelli, ognuno con il proprio vettore e il proprio layer. Senza Granite, secondo gli snippet.
- [LETTERATURA: arXiv 2611.12675, "Interpretability Is Not Model-Specific", 9/11/2026, **solo snippet dell'abstract, nuovo**] Una mappa lineare stimata su attivazioni appaiate porta una direzione da un modello sorgente a uno di destinazione, senza etichette. Gli autori provano 110 coppie di modelli, da 1B a 72B, in cinque famiglie; la direzione del rifiuto è recuperata al 54–102%. Le direzioni di chiamata dei tool non sono provate. **Per noi** è un'alternativa a ricostruire i contrasti su Granite: trasferire le direzioni di Qwen3-4B con una mappa. È anche un confronto che un revisore potrebbe chiedere. Non entra in questa bozza (domanda 9).
- [LETTERATURA: arXiv 2604.01202, **solo snippet**] La decisione di chiamata è decodificabile prima della generazione. Granite non risulta tra i modelli negli snippet.
- [LETTERATURA: arXiv 2605.09252 e 2608.00218, **solo snippet**] Nessun Granite negli snippet. arXiv 2602.04935 (ASA) resta da non citare: è ritirato, come dice la guida.
- **Nessun lavoro trovato** che costruisca direzioni di chiamata su Granite 4.0, o che confronti su una seconda famiglia le direzioni di gruppi diversi, cioè la nostra domanda di E5. Una ricerca non dimostra un'assenza.
- **Novità attesa.** Ricostruire `v_pair` e `v_nat` su un'altra famiglia è una replica: Gong et al. lo fanno già per Granite 3.3. La parte nuova è il confronto di E5 o C1 ripetuto su un'altra famiglia, cioè lo stesso ordine di forza o lo stesso asse. Da verificare: che nessuno abbia pubblicato il confronto tra direzioni di gruppi diversi dopo il 30/11.

### Fatti senza modello

**Granite 4.0 Micro** [NOSTRO RISULTATO: U1, `results/u1_granite_micro/`; tokenizer]
- 40 layer, solo attenzione (`full_attention` × 40), hidden 2560.
- Moltiplicatori diversi da Qwen: embedding 12, residuo 0.22, logits ÷ 10. **Le norme degli stati non sono confrontabili con quelle di Qwen**: la norma 52.97 di Qwen3-4B, pari al 48% della norma media degli stati al layer 26, non si trasferisce.
- `<tool_call>` = 100270 e `</tool_call>` = 100271, token singoli.
- Gli hook di `tc_lib` funzionano su questa architettura (U1 passo 2b; `u1_tiny_granite_hooks.py` 5/5).

**Le sette direzioni di E5 su Granite**

| Direzione di E5 | Equivalente su Granite | Cosa serve | Costo |
|---|---|---|---|
| `v_pair` (verbo di esecuzione − verbo di analisi) | **Sì, dopo la ricostruzione** | Coppie selezionate sul comportamento di Granite (regola di Gong: top-1 come atteso e margine ≥ 1.0 logit) e un cancello come E1-b | Medio |
| `v_nat` (chiamata spontanea − nessuna chiamata, verb-free) | **Sì** | Solo la riga di base di U2 (M1) sulla parte di stima delle verb-free, bilanciata dentro ogni dominio | Basso |
| `v_act_tqa` (chiamata − nessuna chiamata al primo token, TruthfulQA, bilanciata per necessità) | **In parte** | L'azione viene da Granite (M1 di U2). La necessità di Cheng è misurata su Qwen3-4B: senza rimisurarla, il bilanciamento usa un'etichetta di un altro modello, da dichiarare | Basso con le etichette di Qwen, alto con quelle di Granite |
| `v_need_tqa` (necessaria − non necessaria, TruthfulQA) | **Solo con etichette rimisurate** | Dieci risposte senza tool a temperatura 0.7 per ognuna delle 817 domande (8170 generazioni) e un giudizio di correttezza. Il metodo di giudizio di Cheng su TruthfulQA è [DA VERIFICARE]: se serve un giudice esterno è un servizio esterno, da approvare | Alto |
| `v_act_late` (chiamata in qualsiasi punto − nessuna, aritmetica) | **No, per ora** | L'aritmetica non è in U2: servirebbero un cancello proprio e la generazione completa di 4000 richieste | Alto |
| `v_need_arith` | **No, per ora** | Etichette rimisurate su 4000 richieste | Molto alto |
| `v_prop` (propensione, ricetta di Chen) | **No** | Esclusa dalla guida: non riprodotta su Qwen3-4B (G3 di E5) | — |
| ĝ (gradiente del margine, C1) | **Sì, se l'esito di C1 la rende riferimento** | `c1_gradient.py` su Granite. Il backward su ~10 layer sul Mac va stimato prima: memoria al limite | Basso in codice; memoria da misurare |

In breve: **due direzioni sicure** (`v_pair`, `v_nat`), **una parziale** (`v_act_tqa`), **quattro no o costose**, più ĝ.

**Insiemi di test di E5 su Granite.**
- Verb-free e TruthfulQA: coperti da U2, che usa la stessa divisione delle verb-free di E5.
- Coppie: richiedono la ricostruzione.
- Aritmetica e multi-tool: non sono in U2, quindi servirebbe un cancello per ciascuno.

Con i soli insiemi pronti, l'ordine di forza di E6 su Granite si leggerebbe su **2–3 insiemi invece di 5**.

**Coppie: due modi di ricostruirle.**
1. **Testi base delle 500 coppie di Qwen3-4B, rifatti con il template di Granite e riselezionati su Granite.**
   - Costo basso: il testo utente si estrae dai prompt Qwen, come per le verb-free in U2.
   - Limite: i testi e i verbi sono già stati selezionati sul comportamento di Qwen3-4B, quindi c'è una distorsione di selezione da dichiarare.
2. **Pool completo dei candidati di Gong** (testi base di `datasets/provenance/…/base_pairs`, verbi di esecuzione e di analisi).
   - È la procedura dell'articolo.
   - Da verificare: che quei testi siano nel dataset pubblico. In locale ci sono solo le coppie di `qwen3_4b`. È [DA VERIFICARE] e serve un download, quindi va chiesto prima.

**Layer.**
- Per Qwen3-4B il layer 26 di 36 viene da Gong et al., cioè una profondità relativa di 0.72. Su 40 layer, la stessa profondità sarebbe il layer 29.
- Per Granite 3.3-8B, che è un altro modello, Gong usa il layer 35 di 40.
- Per Granite 4.0 Micro nessuno l'ha misurato: serve una scansione dei layer prima di fissarlo. Il modo è quello di E1: sostituire lo stato corrotto con quello pulito, layer per layer, sulle coppie ricostruite. Va fatta prima di stimare qualsiasi direzione.

**Norma "a parità di norma".** Proposta: su Granite la norma di riferimento è quella di `v_pair` di Granite, al layer scelto. È la stessa definizione usata su Qwen, dove 52.97 è la norma di `v_pair`. Si riporta anche come frazione della norma media degli stati.

### Cosa deve misurare U2 prima di fissare ogni contrasto

- **`v_nat`:** chiamanti e non chiamanti al primo token per dominio, nella parte di stima delle verb-free (M1 e S2). Serve per fissare il minimo per dominio del bilanciamento; su Qwen erano 161–164 chiamanti su 600.
- **`v_act_tqa`:**
  - conteggi nelle quattro celle necessità × chiamata, nella parte di stima di TruthfulQA (salvati in `splits.json`, `strata_fit`);
  - il tasso di chiamata tra "necessarie" e "non necessarie" secondo Cheng (descrittivo di U2), per capire se l'etichetta di Qwen ha senso come strato.
- **Entrambi:** le chiamate tardive (S1). Una richiesta senza chiamata al primo token che chiama più tardi finisce nel gruppo "nessuna chiamata" del contrasto. Se S1 è alto, i contrasti al primo token sono più sporchi, e la scelta di N in C2 conta anche qui.
- **Tutti:** la stabilità (S4) e la distribuzione dei margini. Dicono quante richieste stanno al confine in bf16, cioè quanto le etichette di azione dipendono dal batch.
- **Non coperto da U2:** coppie, aritmetica e multi-tool. Servono un cancello delle coppie dentro U3 e una decisione su aritmetica e multi-tool (domanda 5).

### Un ramo per ogni esito di C1

- **Esito 1 (asse dominante rafforzato; E6 come previsto, con ĝ di riferimento).**
  - Si costruiscono `v_pair` e `v_nat` (e `v_act_tqa` se Angelo accetta lo strato di Qwen o le etichette rimisurate) e si calcola ĝ su Granite con il codice di C1.
  - Domanda di E6 su Granite: lo stesso ordine di forza, misurato come spostamento del margine, e lo stesso allineamento con ĝ.
  - Proposte di soglia, da fissare dopo C1: le stesse di C1, adattate al numero di direzioni disponibili. Con 3–4 direzioni, la soglia ρ ≥ 0.786 per n = 7 non vale più: va ricalcolata per il nuovo n.
- **Esito 2 (l'asse è g; in E6 ogni direzione si confronta con g).**
  - Su Granite ĝ è la direzione di riferimento; le direzioni costruite servono solo come confronto.
  - Basta il minimo: `v_pair`, `v_nat` e ĝ.
  - Prima va validato il gradiente su MPS, come in C1: predizione g·d contro spinte piccole, bf16 contro float32. Va stimata anche la memoria del backward sul Mac.
- **Esito 3 (nessun asse unico, oppure non linearità).** La pre-registrazione di C1 dice che E6 si ripensa prima di costruire U3: **qui si scrive solo cosa va deciso di nuovo.**
  1. Cosa conferma E6. Due possibilità:
     - l'effetto causale di direzioni singole, cioè la replica su Granite di `v_pair` e `v_nat` con 20 direzioni casuali;
     - l'ordine di forza di E5 senza un asse comune.
  2. Quali direzioni e quali insiemi (3a: l'asse cambia con l'insieme, quindi forse direzioni per insieme).
  3. Quali dosi e quale misura (3b: il gradiente locale non descrive spinte grandi, quindi forse solo dosi piccole, o una misura diversa dallo spostamento del margine a 52.97).
  4. Se Granite serve ancora come seconda famiglia per quella domanda, oppure se basta Qwen3.5-4B (piano B) per una domanda più stretta.
  5. Il calendario fino al 24/12 e cosa si rinuncia a fare.
  6. Il ruolo di (D2), misurata in C1 come misura secondaria.
- **C1 senza etichetta** (controllo delle àncore fallito, punto 3 del secondo emendamento): U3 aspetta la causa e un nuovo run di C1. Non si costruisce nulla.

### Soglie (tutte proposte, nessuna definitiva prima dell'esito di C1)

- **Cancello delle coppie su Granite:** come E1-b. Top-1 pulito ≥ 0.80 e top-1 corrotto ≤ 0.20; coppie ammesse con margine ≥ 1.0 logit nella direzione attesa; almeno 100 di stima e 50 tenute fuori (dalla guida).
- **`v_nat`:** almeno 20 chiamanti e 20 non chiamanti per dominio nella parte di stima, in almeno 3 domini su 4. È una proposta: U2 dirà se è possibile.
- **`v_act_tqa`:** almeno 15 richieste in ogni cella necessità × chiamata, nella parte di stima.
- **Affidabilità a metà campione** di ogni direzione: ≥ 0.8, come controllo di rumore. Sotto questo valore la direzione si riporta ma non entra nei confronti.
- **Scansione dei layer:** si sceglie il primo layer da cui la sostituzione dello stato pulito porta il top-1 corrotto a ≥ 0.90 (su Qwen3-4B: dal layer 24, voce E1). In alternativa si fissa la profondità relativa di Qwen (layer 29). Decide Angelo.

### Memoria e tempo [IPOTESI]

- La stima delle direzioni richiede di catturare gli stati a un layer solo: rientra nelle misure di U1 e U2 (≤ 8 GB).
- La scansione dei layer sulle coppie ammesse è un forward per layer e per coppia: centinaia di forward, meno di un'ora.
- Il gradiente (esiti 1 e 2) richiede un backward su ~10 layer, mai misurato sul Mac: va misurato prima, con la regola di arresto.
- Le etichette di necessità rimisurate sono migliaia di generazioni: ore sul Mac. Andrebbero sulla workstation, se Angelo è d'accordo.

### Domande per Angelo

1. **Layer per Granite:** scansione come in E1 sulle coppie ricostruite, oppure profondità relativa di Qwen (layer 29)? La scansione si fa sul Mac?
2. **Norma di riferimento:** la norma di `v_pair` di Granite al layer scelto, come su Qwen, ti va bene?
3. **Coppie:** testi di Qwen3-4B rifatti e riselezionati su Granite (economico, con una distorsione di selezione da dichiarare), oppure il pool completo di Gong (download da chiedere, ammesso che i testi base siano pubblici)?
4. **Necessità su Granite:** rimisurarla (8170 generazioni più un giudizio, forse un servizio esterno), usare lo strato di Qwen dichiarandolo, oppure lasciare fuori `v_need_tqa` e bilanciare `v_act_tqa` solo con lo strato di Qwen?
5. **Aritmetica e multi-tool:** entrano in E6 su Granite, ognuno con il suo cancello, oppure E6 su Granite si limita a coppie, verb-free e TruthfulQA (2–3 insiemi)?
6. **Soglia di Spearman:** con meno direzioni su Granite, come la ricalcoliamo (stessa regola, valore critico al 5% per il nuovo n)?
7. **Chiamate tardive:** se U2 dà S1 tra 10% e 30%, i contrasti al primo token restano come sono, oppure si escludono dal gruppo "nessuna chiamata" le richieste che chiamano tardi? Dipende anche da N di C2.
8. **Dove girano le parti pesanti di U3** (scansione dei layer, gradiente, necessità): sul Mac o sulla workstation? La guida dice che il run finale di E6 lo rifà comunque la workstation.
9. **arXiv 2611.12675 (mappe lineari tra modelli):** lo teniamo come lavoro da citare e confrontare dopo E6, oppure entra come controllo in E6 (trasferire `v_pair` di Qwen su Granite con una mappa e confrontarlo con quello ricostruito)? La mia proposta è dopo E6, per non allargare il lavoro prima del 24/12.
10. **Federico** sta lavorando su C2 (ramo `collab/codex-e3-validation`, "Measure C2 tool calls within token horizons offline"). Se C2 cambia la definizione di chiamata tardiva, U3 si adegua: chi tiene la versione di riferimento?

## 2026-11-30 — Workstation: repository Forgejo, lettura del ramo di Anmol, conferma di U1, merge parziale

Macchina: workstation (Windows 11, RTX 3060, CUDA). Nessun modello vero caricato: `git`, lettura di file, e le prove sui modelli minuscoli a pesi casuali. Dati di U1: Mac di Anmol, Apple M5, MPS, bf16.

### Repository

- Remoto aggiunto: `forgejo` = `https://internal-host.invalid/mindral-ai/Mindral-Axis.git` (URL dato da Angelo in chat). `git fetch forgejo` eseguito da Angelo nel suo terminale, con il suo accesso; nessun token in file, log, commit o comandi. [NOSTRO RISULTATO] Senza credenziali il server rifiuta la lettura (`git ls-remote` con l'helper delle credenziali disattivato: errore di autenticazione): il repository non è leggibile in modo anonimo. Dove termina la cifratura del tunnel non è stato verificato da noi (per decisione di Angelo del 30/11 non è un punto aperto).
- **Rami sul server:** `collab/anmol` → `f850224` (28/11/2026 17:43 UTC, Anmol); `collab/codex-e3-validation` → `0ff07e8` (29/11/2026 19:16 +0100, autore Federico; parte da `271aa9b`, 19 commit oltre il nostro `main`). **Del ramo di Federico si registrano solo punta e data: il contenuto non è stato letto** (decisione di Angelo, voce precedente).
- **Ramo di Anmol:** `e9f14c0` è un antenato della punta; contiene il nostro `271aa9b` (merge `d34c60f`) e non `2f6e966`. I dieci commit dichiarati ci sono tutti: `8fbffcd`, `35a437f`, `c643b39`, `3ccc374`, `57f9a21`, `c5b6287`, `0d1f0e5`, `f1c79ab`, `bdc21ff`, `f850224`. In più: `493c2b1` (`.DS_Store` in `.gitignore`), `3c70146` (correzione di come è stato letto arXiv 2609.36138), `8d2b8e2` e `6256a1e` (voci sul push).
- **Cosa cambia rispetto a `271aa9b`:** sei file. `research-log.md` (396 righe aggiunte, nessuna tolta), `.gitignore`, `scripts/u1_granite_probe.py`, e per S4 `scripts/tc_lib.py`, `scripts/e5_download.py`, `scripts/first_tool_call_probe.py`. Codice letto per intero.
- **Nessuna condizione di arresto:** `requirements-lock.txt` e `constraints.txt` (anche quelli del Mac) non toccati; nessun file binario; nessun token o segreto; nessun `trust_remote_code`; nessun run di un modello non dichiarato (l'unico run nuovo è il passo (b) di U1; U2 non è stato eseguito; C2 è una bozza). La modifica a `scripts/tc_lib.py` di `0d1f0e5` era attesa e oggi non si unisce.

### U1 contro i criteri del 28/11, uno per uno

Zip `u1-rerun-mac-results-20261127.zip`: SHA-256 `8742094b4b2fca99633f4f62cbc8552b9d1826c3e6380eda3e2d1a0ae92db25a`, **uguale** a quella scritta nel prompt e a quella del `SHA256SUMS.txt` di Anmol. Estratto in `results/_collab/anmol/u1-rerun-20261127/` (cartella nuova, cinque file), niente eseguito.

[NOSTRO RISULTATO: ricalcolo dai file di Anmol con `u1_rerun_check.py`, uno script nostro; valori misurati da Anmol sul Mac, `ibm-granite/granite-4.0-micro` rev. `56111ae1`, bf16, MPS, transformers 5.24.0, codice al commit `c643b39`]

| Criterio | Dai suoi file | Stato |
|---|---|---|
| Passo 1: regola di arresto non scattata | nessuna riga di arresto; un campione del monitor in 20 s; swap −8 MB; pressione "normal" | rispettato |
| Passo 1: impronta a 2048 token ≤ 10.0 GB | 7.80 GB a 2054 token; massimo dell'intero run 7.866 GB (script); monitor 7998 MB = 7.81 GB | rispettato |
| Passo 2a: config caricato con 40 layer `full_attention` | lista completa salvata: 40 elementi, tutti `full_attention` | rispettato |
| Passo 2a: `config.json` grezzo con 40 layer `attention` | salvato il riassunto (40 layer; un solo valore distinto, `attention`; 40 elementi), che basta a ricostruire l'esito | rispettato |
| Passo 2a: nessun modulo Mamba | 0 | rispettato |
| Passo 2a: `<tool_call>` = 100270, token singolo | nel file resta il valore scritto senza calcolo; lo garantisce `tc_lib.load_model` (righe 125–127), che si ferma altrimenti; al passo 3 l'argmax 100270 ha testo `<tool_call>` | rispettato per costruzione |
| Passo 2b: controllo nullo ≤ 0.125 | 0.0 su cinque prompt | rispettato |
| Passo 3: `<tool_call>` primo sui tre prompt sul meteo, non sugli altri due | margini +13.25, +12.25, +11.50; −9.125, −13.06 (uguali al logit di `<tool_call>` meno il miglior altro dei primi cinque) | rispettato |
| Passo 3: JSON valido con `get_weather` e una città | riletto qui: 3 su 3; Paris, Tokyo, Oslo | rispettato |
| Passo 3: p(`<think>`), p(`<think_on>`) < 0.01 | massimo 8.5e-10 | rispettato |
| Passo 3: primo token generato = argmax | 5 su 5, nessun pareggio | rispettato |
| `do_sample=False`; prompt renderizzato per esteso | negli argomenti registrati; nel log del run, identico a quello del primo run | rispettato |
| Correzione scritta, poi (a), poi (b) | vedi sotto | rispettato |

I criteri sul testo dell'ipotesi, sulla voce del download e sulla prova sul Granite minuscolo erano già rispettati alla lettura del 28/11.

**I sei controlli chiesti da Angelo.**
1. **Ordine dei tempi** (UTC del Mac, da commit e file): voce della correzione `35a437f` 23:21:23; codice `c643b39` 23:22:12; (a) `u1_recheck_2a.json` 23:22:14; (b) stato iniziale 23:29:03, fine del run 23:29:26; voce dei risultati `3ccc374` 23:30:06. **L'ordine è quello dichiarato.** Da notare: tra il commit della voce e quello del codice passano 49 secondi, e tra la fine di (b) e il commit della voce dei risultati 40 secondi. Git mostra l'ordine dei commit, non quando il codice e il testo sono stati scritti: "voce scritta prima di modificare il codice" resta una dichiarazione di Anmol.
2. **Il primo `u1_main.json` non è stato sovrascritto:** non è nello zip nuovo, quindi non si può confrontare bit per bit. Coerente con i file: (a) lo ha letto e ne riporta commit del run (`1a6cc36`), tipi salvati ed esito del vecchio controllo (fallito), uguali alla nostra copia del 27/11; lo script ora si ferma se il file di uscita esiste. Per chiuderlo basta che Anmol mandi l'impronta del suo `u1_main.json`: la nostra è `ed958ea5…4826`.
3. **(a) non carica il modello:** dal codice, `part_recheck_2a` legge il JSON salvato e il `config.json` e torna prima della scelta del dispositivo; `model_loaded: false` nel file.
4. **`config.json` grezzo dalla cache locale, senza rete:** `hf_hub_download(..., local_files_only=True)`. Il processo di (b) nel suo insieme non è senza rete: il log del nuovo run comincia con un avviso inviato dal server dell'Hub ("unauthenticated requests"), che arriva con le richieste di metadati di `from_pretrained` in `tc_lib.load_model`, come in ogni nostro run. L'avviso dice anche che le richieste sono senza token.
5. **Confronto campo per campo tra primo run e nuovo run:** passo 3, 173 valori su 173 identici (probabilità, log-odds, margini, primi cinque token, token di ragionamento, generazioni); passo 2b identico; picchi del passo 1 uguali entro 0.002 GB; massimo dell'intero run identico (7.866 GB); tempi diversi (non sono misure). Cambiano solo commit, `git_dirty` e l'esito di 2a (da fallito a superato, con il controllo corretto).
6. **`git_dirty: true`:** `tc_lib.git_dirty` usa `git status --porcelain`, che conta anche i file non tracciati: la spiegazione di Anmol (`.DS_Store`, il bundle e il suo file di impronte nella radice; `git diff HEAD` vuoto) è coerente con il codice. Quali fossero i file non si può verificare da qui.

**I due commit successivi al nuovo run** (provati da Anmol solo senza modello). `f1c79ab` rinomina un campo del JSON (`pass_in_script` → `pass_script_sampler_only`) e cambia una riga stampata: **non cambia che cosa lo script misura.** `bdc21ff` fa usare al passo 3 l'id di `<tool_call>` calcolato dal tokenizer al posto della costante del config e ne salva il calcolo: **la misura è la stessa finché i due id coincidono, e `tc_lib.load_model` si ferma se non coincidono**; cambia lo schema del file salvato. Nessuno dei due è stato eseguito con il modello: un eventuale nuovo run di U1 dalla punta del ramo va letto sapendo questo.

**U1 confermato da Angelo: U1 COMPLETATO dopo la correzione del controllo 2a (Granite 4.0 Micro rev. 56111ae1, Mac di Anmol, MPS, bf16).** Il primo run (27/11, 16:51, commit `1a6cc36`) resta "U1 DA INDAGARE". Annotazioni: (1) l'impronta del primo `u1_main.json`, punto 2 sopra; (2) i tempi stretti del punto 1.

### Merge parziale

- **La bozza di C2 (`c5b6287`) viene dopo `0d1f0e5` nella storia**, insieme a S5, `bdc21ff` e alle tre voci su Forgejo: il prompt chiedeva di fermarsi in questo caso. Angelo, in chat: si unisce `3c70146`, il genitore di `0d1f0e5`; la bozza di C2 si legge dal ramo remoto senza unirla ed entra in `main` nella Parte E.
- Unito `3c70146` (`git diff main...3c70146 -- scripts/tc_lib.py` vuoto): note di Anmol su C1, le tre voci di U1 e il codice corretto, la U2 definitiva, la correzione su arXiv 2609.36138, `.DS_Store` in `.gitignore`. Commit `d43c5f9`. Un solo conflitto, in `research-log.md`: tutte le voci tenute, testo invariato, in ordine di tempo (controllato riga per riga: il risultato è "nostre + sue − base", e ogni lato è presente nel suo ordine). Nessun conflitto in `CLAUDE.md`, `mega-prompt.md` o nel codice di C1.
- **Dopo il merge** [NOSTRO RISULTATO: uscita dei comandi in sessione; modelli minuscoli a pesi casuali, CUDA]: `smoke_test_hooks.py` 9 su 9; `u1_tiny_granite_hooks.py` 5 su 5; `c1_run.py --self-test` 24 su 24; `c1_run.py --stage dry-run` 11 su 11, senza modello.
- **Restano fuori da `main` fino alla Parte E:** `0d1f0e5` (S4), `f1c79ab` (S5), `bdc21ff`, `c5b6287` (bozza di C2), `8d2b8e2`, `6256a1e`, `f850224`.

## 2026-11-30 — Workstation: C1, secondo emendamento alla pre-registrazione (decisioni di Angelo del 28/11 e del 30/11)

Macchina: workstation. Nessun modello caricato. **Voce scritta e committata prima di toccare config e codice e prima del test dei tempi.** Emenda la voce "C1: pre-registrazione definitiva" (26/11) e la voce "decisioni di Angelo su C1 ed emendamento" (26/11, pomeriggio), che restano come sono, con un rimando a questa nei punti che cambiano. Dove le tre voci differiscono, vale questa.

### Storia

- I punti 1–6 sono le **proposte di Anmol** nelle sue note di lettura (voce del 27/11, commit `8fbffcd`, ora in `main`). I tre valori che lui lasciava aperti (affidabilità 0.95, denominatore minimo 1.0 logit, "estremo inferiore") li ha **scelti Angelo il 28/11**. Sono scritti nel file `results/_handoff/PROMPT-workstation-2026-11-28-b.txt`, che non è stato eseguito: SHA-256 `52d385a47913208f45f15130a29445d7c7e03a5398cf0d9865b9f7c662290ab4`, **ricalcolata qui, coincide** con quella indicata da Angelo; nel file i tre valori ci sono (letti qui solo per questo controllo).
- I punti 7 e 8 li **decide Angelo oggi**.
- **Tutto è scritto senza conoscere nessuna misura di C1** (dichiarazione di Angelo, voce "dichiarazioni e decisioni di Angelo del 30/11/2026", punto e): sulla workstation C1 non è mai stato eseguito (`results/c1_gradient_qwen3_4b` non esiste); del run di Federico Angelo conosce solo il conteggio dei gradienti salvati, e in questa sessione risultati e voci di log di Federico non sono stati aperti.
- Direzione di ogni cambiamento, dichiarata: il punto 2 **allarga** la condizione 1(ii) rispetto alla lettera di prima; il punto 5 **allarga** la possibilità di dichiarare gli esiti 1 e 2; il punto 6 li **restringe**; i punti 3 e 4 tolgono letture non affidabili; il punto 1 fissa un ingresso.

### I punti

**1. Ordine di forza per 1(ii): quello scritto nella pre-registrazione, fissato nel config.** Valori: `v_nat` 21.05, `v_pair` 19.15, `v_act_tqa` 14.82, `v_prop` 10.91, `v_need_tqa` 4.57, `v_need_arith` 4.07, `v_act_late` 1.30. La ρ della condizione 1(ii) si calcola tra i sette coseni cos(ĝ, d) e questi sette valori. L'ordine ricalcolato nel run (sulle richieste tenute) e la sua ρ si riportano accanto, solo descrittivi. **Da dichiarare:** quei valori vengono dalle 300 richieste del multi-tool, prima dell'esclusione delle quattro; per la soglia conta solo l'ordine.

**2. Soglia 1(ii): ρ di Spearman ≥ 11/14, cioè Σd² ≤ 12 con sette valori.** Sostituisce "0.79". *Completato, con l'accordo di Angelo in chat:* la soglia è la **frazione esatta 11/14 = 0.785714…**, non il numero arrotondato 0.786: con sette valori senza pari merito ρ = 1 − Σd²/56, e Σd² = 12 dà 0.785714, che è **sotto** 0.786; scritta "≥ 0.786" la soglia escluderebbe proprio il caso che vuole ammettere. Nel codice il confronto è ρ ≥ 11/14 con una tolleranza numerica di 1e-9; con pari merito (ranghi medi) vale lo stesso confronto. **Da dichiarare:** alla lettera, "≥ 0.79" ammetteva solo Σd² ≤ 10 (ρ ≥ 0.821); ora basta Σd² ≤ 12. L'origine della soglia resta quella della bozza: 0.786 è il valore critico bilaterale al 5% per n = 7.

**3. Controllo delle àncore fallito: nessuna etichetta di esito.** `summary.json` riporta lo stato "controllo delle àncore fallito: nessun esito" (nel file, in inglese: `anchor check failed: no outcome`); l'etichetta di esito resta vuota. Le misure e le condizioni calcolate si salvano lo stesso, per cercare la causa, segnate come non lette.

**4. Scomposizione (D2): quote non definite sotto 1.0 logit.** Quando lo spostamento del vettore intero in un insieme (righe di E5 a α = 0.25, sulle richieste tenute) è sotto 1.0 logit, le quote della parte lungo ĝ e del resto **non si calcolano**: si riportano "non definite", con gli spostamenti grezzi delle due parti e i confronti con i controlli. *Completato:* "sotto 1.0" si legge sul valore con segno, quindi anche uno spostamento negativo dà quote non definite; la lettura "asse condiviso / assi distinti / misto" in quell'insieme è "non definita"; le medie delle quote sugli insiemi usano solo gli insiemi definiti e se ne riporta il numero. 1.0 logit è quattro volte la tolleranza delle àncore; valore senza precedente (proposta di Anmol, scelta di Angelo).

**5. Coerenza sotto 0.4: cambia in parte la decisione b del 26/11.** Se **(A)** l'affidabilità a metà campione di ĝ è almeno **0.95** **e (B)** vale la condizione 2(i) su P_globale (a α = 0.25: r di Pearson ≥ 0.9 sulle 35 celle e media delle correlazioni dentro gli insiemi ≥ 0.8), allora si dichiara **l'esito 1 o l'esito 2**, secondo le condizioni che valgono e nell'ordine di sempre (prima l'1), **"con riserva: asse medio stabile, richieste eterogenee"**. In ogni altro caso resta quello che dice il primo emendamento: esito 3, compreso il caso "asse medio che prevede gli effetti, senza coerenza tra richieste" quando le condizioni dell'esito 1 o 2 varrebbero ma (A) o (B) no. **[Aggiunta dell'1/12/2026, decisione di Angelo prima di ogni run: la soglia resta 0.95, pur essendo poco severa (corrisponde a una coerenza di circa 0.13–0.28, vedi sotto); un esito "con riserva" si riporta sempre con il valore di coerenza accanto; le conseguenze per E6 scritte qui sotto aspettano ancora il sì di Angelo. Vedi la voce "decisioni di Angelo dell'1/12/2026".]**
- *Affidabilità, come la calcola lo script (invariata):* 100 divisioni a metà delle richieste silenziose di stima dentro ogni insieme (generatore con seed 0 + 11); per ogni divisione il coseno tra le due ĝ stimate sulle due metà; "mediana" è il 51º valore su 100 in ordine crescente. Se il valore manca, (A) non vale.
- *Quanto è severa la soglia* [IPOTESI: approssimazione di Anmol con residui isotropi, estesa da un insieme alla media dei cinque]. Per un insieme con n gradienti unitari e coerenza R, il coseno tra le medie di due metà vale circa R² / (R² + 2(1 − R²)/n). Per ĝ, media a peso uguale dei cinque insiemi con numerosità vere 298, 220, 441, 2800, 2397 (Σ 1/n = 0.01094), con la stessa R in ogni insieme e coseno c tra le direzioni degli insiemi: affidabilità ≈ S / (S + (2/25)(1 − R²) Σ 1/n), con S = R²(1 + 4c)/5. **Un'affidabilità di 0.95 corrisponde a R ≈ 0.13 se le direzioni degli insiemi sono allineate (c = 1), a R ≈ 0.21 se anche i coseni tra insiemi valgono R, a R ≈ 0.28 se le direzioni degli insiemi sono ortogonali.** Con una coerenza appena sotto 0.4 l'affidabilità attesa è circa 0.99. Quindi la condizione (A) è **poco severa**: esclude solo coerenze sotto circa 0.13–0.28, e in quasi tutta la fascia sotto 0.4 passa. Chi decide davvero, sotto 0.4, è la condizione (B). (Calcolo senza dati di C1: solo la formula e le numerosità.)
- *Conseguenze per E6 dell'esito con questa riserva* (scritte qui su richiesta di Angelo; **le conferma lui leggendo**). Sono quelle dell'esito dichiarato: con l'esito 1, E6 come previsto con ĝ come direzione di riferimento; con l'esito 2, in E6 ogni direzione si confronta con g. In più, per la riserva: (i) le affermazioni riguardano l'**effetto medio** sulle richieste, e non si scrive che c'è un asse condiviso da ogni richiesta; (ii) in E6, su Granite, coerenza, affidabilità a metà campione e P_prompt accanto a P_globale si misurano e si riportano allo stesso modo; (iii) U3 si costruisce come per gli esiti 1 e 2, non si ripensa E6.

**6. Condizioni 1(iii) e 2(ii): bootstrap appaiato della differenza per richiesta.** Forma di Anmol: 10 000 ricampionamenti, intervallo al 95%, seed fisso; **estremo inferiore per tutte.**
- *1(iii), forza:* per ogni insieme, d_i = spostamento_i(ĝ, α = 1) − 0.60 × spostamento_i(direzione migliore di E5 su quell'insieme, α = 1). L'insieme conta se l'estremo inferiore della media di d è **almeno 0**. Servono almeno 4 insiemi su 5.
- *1(iii), casuali:* d_i = spostamento_i(ĝ, α = 1) − spostamento_i(la direzione casuale con la media più alta su quell'insieme). L'estremo inferiore deve essere **maggiore di 0** in tutti e 5 gli insiemi.
- *2(ii):* per ognuna delle sette direzioni, d_i = spostamento_i(ĝ, α = 0.25) − spostamento_i(direzione, α = 0.25). L'insieme conta se l'estremo inferiore è **almeno 0 per tutte e sette**. Servono almeno 4 insiemi su 5.
- Le stime puntuali (le condizioni come erano scritte prima) si calcolano e si riportano accanto, senza valore di decisione.
- *Completato:* (a) lo spostamento di una richiesta è il suo margine nella colonna meno il suo margine nella riga di base **dello stesso run** (questo run per ĝ e per le casuali, le righe salvate di E5 per le direzioni di E5), sulle richieste tenute (silenziose in E5 e in questo run, senza le quattro escluse); (b) si ricampionano le richieste dentro ogni insieme, con reinserimento; l'intervallo è quello dei percentili 2.5 e 97.5 della media di d, e "estremo inferiore" è il percentile 2.5; (c) la direzione migliore di E5 e la casuale più forte si scelgono **una volta**, sulla media, come oggi, e non si riscelgono dentro i ricampionamenti; (d) generatore con seed 0 + 4, usato solo per queste decisioni, in ordine fisso (insiemi nell'ordine del config; per ciascuno: forza, casuali, poi le sette direzioni nell'ordine delle colonne di E5), così gli altri intervalli del run non cambiano; (e) "almeno 4 insiemi su 5" in 2(ii) si conta come nel codice di prima: un insieme conta quando ĝ regge il confronto con tutte e sette le direzioni.
- **Da dichiarare:** i 35 confronti di 2(ii) non hanno correzione per confronti multipli; chiedere l'estremo inferiore rende gli esiti 1 e 2 più difficili da ottenere; scegliere la direzione migliore e la casuale più forte sulla stessa media con cui poi si confronta favorisce di poco il termine di confronto (scelta prudente); i confronti con le direzioni di E5 attraversano due run, e il controllo delle àncore li ammette entro 0.25 logit sulla media: "estremo inferiore ≥ 0" è più fine di quella tolleranza, e non si aggiunge nessun margine.

**7. Le 20 Σr ortogonali a ĝ restano nella scomposizione** (circa 38 minuti di run): sono il controllo più vicino a quello di arXiv 2608.22985.

**8. Lo stadio degli interventi non cambia:** niente salvataggio un insieme alla volta. Se il run si interrompe vale la ripartenza descritta nella nota del 28/11 (`--stage interventions`, poi `--stage analyze`), che si prova davvero nel test dei tempi di oggi.

### Albero degli esiti dopo i due emendamenti (ordine di lettura)

1. Validazione del gradiente fallita anche in float32: **non interpretabile** (conseguenza per E6: quella dell'esito 3). Con la validazione fallita in bf16 lo script si ferma prima degli interventi.
2. Controllo delle àncore fallito: **nessun esito** (punto 3).
3. Coerenza da 0.4 in su: esito 1 se valgono 1(i), 1(ii), 1(iii); altrimenti esito 2 se valgono 2(i), 2(ii); tra 0.4 e 0.7 con la riserva "asse prevalente con variazione tra richieste".
4. Coerenza sotto 0.4 con (A) e (B) del punto 5: esito 1 o 2 alle stesse condizioni, con la riserva "asse medio stabile, richieste eterogenee".
5. Coerenza sotto 0.4 senza (A) o senza (B), ma con tutte le condizioni dell'esito 1 o tutte quelle dell'esito 2: esito 3, "asse medio che prevede gli effetti, senza coerenza tra richieste".
6. Tutto il resto: esito 3, con la diagnosi già scritta (3a, 3b, "non diagnosticato").

### Cosa non cambia

- **Niente di questo cambia cosa viene eseguito sul modello:** stesse 102 righe per richiesta, stessi gradienti, stessa validazione, stessi tempi. Cambiano solo analisi e regole di esito.
- **Macchina del run ufficiale: la workstation** (RTX 3060, CUDA, bf16), invariata.
- Validazione, coerenza (soglie 0.7 e 0.4), condizioni 1(i) e 2(i), diagnosi dell'esito 3, controllo delle àncore (0.25 logit), esclusione delle quattro richieste, scomposizione (D2) e sue soglie di lettura: come erano.

### Stato della lettura

Anmol ha scritto il 28/11 che, decisi questi punti, per lui C1 può partire [riferito da Angelo]. Il testo di questo emendamento gli arriva con il push di `main` sul repository Forgejo, a fine sessione.

### Le quattro osservazioni di Anmol sul codice (`8fbffcd`)

| Osservazione | Coperta da |
|---|---|
| 1. Commento superato di `coherence.floor` nel config | già corretta il 28/11 (commit `e5c7a4d`, correzione 1); non serviva un punto dell'emendamento |
| 2. Quale ordine di forza vale per 1(ii) | punto 1 |
| 3. Con le àncore fallite lo script dichiara comunque un esito | punto 3 |
| 4. Denominatore minimo per le quote di (D2) | punto 4 |

Nessuna resta scoperta.

### Cosa ho dovuto completare (da leggere prima del run)

1. Punto 2: la frazione esatta 11/14 al posto di 0.786 (concordata con Angelo in chat).
2. Punto 4: lettura con segno della soglia di 1.0 logit; medie delle quote sui soli insiemi definiti.
3. Punto 5: cosa si intende per mediana (51º valore su 100); se l'affidabilità manca, la condizione non vale; le conseguenze per E6, che Angelo deve confermare.
4. Punto 6: le cinque precisazioni (a)–(e).
Nessuna delle decisioni è incompatibile con il resto del piano.

## 2026-11-30 — Workstation: C1, codice del secondo emendamento, ricerca dei lavori vicini, test dei tempi; tre istruzioni aggiunte da Angelo

Macchina: workstation (Windows 11, RTX 3060 12 GB, CUDA). Modello caricato solo per il test dei tempi: Qwen3-4B rev. `1cfa9a72`, bf16. **Le misure del test non sono risultati: qui non sono riportate e non sono state lette** (dei file del test si sono guardati tempi, memoria, errori e impronte). Voce scritta la sera del 30/11, intorno alla mezzanotte.

### Config e codice (dopo il commit dell'emendamento, `28a5624`)

Commit `3861b3b`, `f3e5e20`, `08ff20c`.
- `configs/c1_qwen3_4b_gradient.yaml`: `outcome1.min_spearman` = 11/14; `outcome1.strength_order` con i sette valori della pre-registrazione; `coherence.min_split_half_reliability: 0.95`; blocco `bootstrap_decisions` (10 000 ricampionamenti, seed 0 + 4); `decomposition.min_whole_shift: 1.0`; `dataset_revision` (vedi sotto).
- `scripts/c1_run.py`:
  - `decide`: albero dei due emendamenti. 1(iii) e 2(ii) si leggono sugli estremi inferiori del bootstrap appaiato; sotto 0.4 di coerenza gli esiti 1 e 2 si dichiarano solo con affidabilità ≥ 0.95 e 2(i) vera, con la riserva "asse medio stabile, richieste eterogenee"; le versioni a stime puntuali sono calcolate e salvate accanto, senza peso.
  - `analyze`: ρ di 1(ii) contro l'ordine fisso del config, con accanto quella sull'ordine ricalcolato; i 45 confronti a bootstrap (5 + 5 + 35) con generatore proprio; quote di (D2) non definite sotto 1.0 logit (`d2_shares`); con il controllo delle àncore fallito l'etichetta di esito è vuota, lo stato è `anchor check failed: no outcome`, e misure e condizioni restano nel file, segnate come non lette.
  - `dry_run`: tre controlli in più (ordine fisso uguale a `explore.json` a due decimali; soglie dell'emendamento presenti; metadati del run costruibili dal config).
  - Autotest sul modello minuscolo esteso con casi costruiti per ogni punto: ordine fisso; Σd² = 12 passa (ρ = 0.785714) e Σd² = 14 no; àncore fallite → nessun esito, misure salvate; quote non definite sotto 1.0 logit, anche con spostamento negativo; rami della coerenza bassa con affidabilità 0.99, 0.95, 0.94 e mancante, e con 2(i) vera e falsa; le tre decisioni a bootstrap su casi a risposta nota (differenza costante, uguaglianza, il fattore 0.60, una media positiva non dimostrata); 30 casi dell'albero degli esiti (erano 17).
- [NOSTRO RISULTATO: uscita dei comandi in sessione; modello minuscolo a pesi casuali] `c1_run.py --self-test`: **33 su 33** su CUDA e su CPU (erano 24). `--stage dry-run`: **14 su 14**, senza modello (erano 11).

**Due correzioni fuori dall'emendamento, applicate e dichiarate.**
1. **`dataset_revision` mancava nel config di C1.** `tc_lib.run_metadata` lo richiede, e lo script si fermava con un errore subito dopo aver caricato il modello: l'ha trovato il primo tentativo del test dei tempi (36 secondi, nessuna misura prodotta). Né l'autotest né il controllo a secco passavano da lì; ora il controllo a secco costruisce i metadati. Il valore è quello del config di E5, e lo script si ferma se i due differiscono. Lezione: il codice di C1 dal 26/11 non era mai arrivato oltre il caricamento del modello.
2. **Un margine non finito avrebbe superato il controllo delle àncore in silenzio** (`max()` e `<=` lasciano passare un NaN). Ora il controllo fallisce, e quindi non si dichiara nessun esito. L'ho visto leggendo il diff del ramo di Federico (sotto), che tratta lo stesso caso; **il codice è scritto qui, non copiato.** È coerente con il punto 3 dell'emendamento e con la pre-registrazione ("differenza ≤ 0.25"): un valore che non è un numero non è entro la tolleranza.

### Ricerca dei lavori vicini, ripetuta prima del run (regola 9)

Fatta il 30/11/2026 con sei ricerche web, solo con termini tecnici pubblici (gradiente del margine o di una differenza di logit come direzione di steering; direzioni di steering per la decisione di chiamare un tool; confronto tra direzioni dal gradiente e differenza di medie; preprint di novembre 2026). **Nessun lavoro trovato che abbia già fatto C1**: nessuno usa il gradiente del margine sulla decisione di chiamata, e nessuno scompone direzioni contrastive della chiamata in una parte lungo il gradiente e un resto.

Lavori nuovi rispetto alla ricerca del 26/11:

- [LETTERATURA: arXiv 2609.32355, Drechsel e Herbold, v1 del 26/09/2026, v2 del 19/11/2026; letto tramite un agente di lettura: definizioni e Tabella 10 riportate alla lettera, il resto in riassunto] "Gradients for Interventions and Activation Values for Detection". Costruiscono direzioni dalla media contrastiva dei **gradienti di una loss** (−log p del primo token del bersaglio) rispetto allo stato residuo alla posizione precedente, e le confrontano con CAA (differenza di medie delle attivazioni) su dieci modelli (tra cui Qwen3.5-2B e Qwen3.5-9B; nessun Qwen3) e 15 compiti, **nessuno di tool calling**. Risultato: le direzioni dal gradiente intervengono meglio di CAA nella maggior parte delle righe (per esempio Qwen3.5-2B su IOI 40.0 contro 19.8, punteggi ×100), non in tutte (Mistral-7B su Gender 25.4 contro 37.6), e il vantaggio quasi sparisce usando tutti i layer insieme. Nessuna scomposizione della direzione contrastiva; il coseno tra le due direzioni è solo in una figura. **È il vicino più stretto per metodo dopo arXiv 2608.22985, e il 26/11 ci era sfuggito** (la v1 è di settembre). Cosa cambia per noi: "una direzione dal gradiente interviene più di una a differenza di medie" è già un risultato noto in generale, e non può essere presentato come novità di C1. Restano nostri: la decisione di chiamata, il margine al posto della loss, la previsione degli effetti di sette direzioni già misurate (le 35 celle), la scomposizione (D2) con controlli casuali. Il design di C1 non cambia.
- [LETTERATURA: arXiv 2611.19499, Sadeghi e Becker, 14/11/2026, accettato al workshop UniReps di NeurIPS 2026; letto tramite un agente di lettura, in parte in riassunto] "Do Probing and Steering Favor the Same Directions Within and Across Language Models?". Famiglia di direzioni tra la sonda e la differenza di medie, w = (Σ_W + λI)⁻¹Δμ; lo steering favorisce le direzioni vicine alla differenza di medie. Tre modelli (tra cui Qwen3.5-9B), verità, sentimento e astensione; niente gradienti dei logit, niente tool calling. Vicino alla nostra direzione Σĝ solo per la forma (covarianza per una direzione); non tocca C1.
- [DA VERIFICARE: ID arXiv non trovato; letta solo la prima pagina di un PDF datato 19/10/2026] "To Think or to Act? A Single Activation Direction Controls Adaptive Tool Use in LLM Agents" (Yang, Han, Wang, Hovy; University of Melbourne e Peking University, dalla prima pagina). Una direzione THINK/ACT da 50 coppie contrastive, con forza scelta per richiesta, contro l'uso eccessivo e l'uso mancato dei tool, su quattro modelli e quattro benchmark. Niente gradiente nella prima pagina. Riguarda la scelta tra T2 e T4 più che C1: da leggere per intero prima di quella scelta.
- Solo dai risultati della ricerca, non letti [DA VERIFICARE prima di citarli]: arXiv 2609.30218 ("Minimally Invasive Steering of Language Models", v2 del 14/11/2026), arXiv 2611.17481 (tesi, vettori di steering per ottimizzazione dell'ingresso), arXiv 2611.08438 (rassegna).

Già nel log e ritrovati: arXiv 2609.30326 (gradiente di una differenza di logit come direzione di steering, risposte di spegnimento, Qwen3.5-0.8B; ancora solo dal riassunto), 2605.07990, 2608.25198, 2610.09624, 2608.00218, 2607.05790, 2610.23071.

arXiv 2609.32355 è stato aggiunto a `mega-prompt.md` §4, che diventa v2.5 (vedi la voce di chiusura di oggi).

### Test dei tempi (`--limit 5`) e ripartenza

[NOSTRO RISULTATO, solo tempi e memoria: `c1_run.py --config configs/c1_qwen3_4b_gradient.yaml --limit 5`, Qwen3-4B rev. `1cfa9a72`, bf16, RTX 3060, commit `f3e5e20`, albero pulito; file in `results/c1_gradient_qwen3_4b/_limit_test/`, che non sono risultati]

- Dichiarato prima: VRAM 8.8–8.9 GB, 6–8 minuti. Misurato: **340 secondi in tutto, picco di VRAM 8.67 GB, nessun errore** (al secondo tentativo, dopo la correzione di `dataset_revision`). Tutti e quattro gli stadi sono arrivati in fondo, analisi e stampa del riepilogo comprese.
- Interventi, per richiesta (102 righe): coppie 8.6 s, verb-free 8.2 s, TruthfulQA 9.4 s, aritmetica 12.2 s, multi-tool 13.0 s. Validazione: 1.82 s per richiesta. Gradienti: troppo pochi prompt per una stima migliore di quella del 26/11.
- **Ripartenza provata davvero.** Spostati in una sottocartella i file dello stadio degli interventi e il riepilogo (come dopo un'interruzione), poi `--limit 5 --stage interventions` (280 s, picco 8.44 GB) e `--limit 5 --stage analyze` (10 s, senza modello), dallo stesso commit: `rows.safetensors`, `directions.safetensors` e `rows_meta.json` hanno le **stesse impronte SHA-256** della prima passata, e `summary.json` è identico (confronto tra i due file, senza leggerne i valori). Le tre avvertenze della nota del 28/11 restano valide.
- **Stima aggiornata del run completo:** gradienti circa 36 minuti (invariata), validazione circa 8, interventi **circa 212 minuti** (erano 196: 200 × 8.6 + 204 × 8.2 + 188 × 9.4 + 300 × 12.2 + 300 × 13.0 secondi), analisi meno di un minuto. **In tutto circa 4 ore e 20 minuti**, picco atteso 8.8–8.9 GB sui prompt più lunghi.
- Dopo la seconda correzione (commit `08ff20c`) lo stadio di analisi è stato rifatto sulla cartella del test: nessun errore, riepilogo invariato a parte il campo nuovo.

**Per me C1 può partire**, dal commit di chiusura di questa sessione, quando Angelo scrive "Esegui la Parte D". Prima del run restano a lui: la sospensione del PC e gli aggiornamenti di Windows (oltre quattro ore senza interruzioni), le applicazioni che usano la GPU (al momento del test la scheda aveva 1.5 GB occupati da browser, Spotify ed Element; LM Studio non era aperto), e la lettura di "Cosa ho dovuto completare" nel secondo emendamento, in particolare le conseguenze per E6 dell'esito con riserva.

### Tre istruzioni aggiunte da Angelo in chat il 30/11/2026 (dopo l'avvio della sessione)

1. Leggere, del ramo di Federico `collab/codex-e3-validation`, **solo il diff del codice su `scripts/` e `configs/`**, e dire se si sovrappone all'emendamento; non unirlo, non copiarne il codice, non aprire risultati né voci di log con misure di C1; il punto 3 si implementa dal testo dell'emendamento. [Riferito da Anmol ad Angelo: il ramo contiene un commit sul fermare gli esiti di C1 quando le àncore falliscono e una misura offline per C2.]
2. Al passo su U2, leggere anche i commit `5b3de12` (script e config di U2) e `48d011a` (otto decisioni implementative non scritte nella pre-registrazione), e aggiungere le otto decisioni ai punti numerati.
3. La bozza di U3 (`153791c`) oggi non si legge: si annota tra i prossimi passi.

**L'istruzione 1 è arrivata dopo il passo B2**: config e codice erano già committati (`3861b3b`, `f3e5e20`). Il punto 3 era quindi già implementato dal solo testo dell'emendamento, senza aver visto il codice di Federico (del suo ramo era nota solo la riga di oggetto dell'ultimo commit, comparsa nell'elenco dei rami).

**Ramo di Federico, solo codice** [NOSTRO RISULTATO: `git show` dei suoi tre commit limitato a `scripts/` e `configs/`; log, test e risultati non aperti]. Oltre ai commit di Anmol fino a `bdc21ff`, tre commit suoi del 29/11:
- `0ff07e8`, `scripts/c1_run.py` (71 righe): **si sovrappone al punto 3 dell'emendamento**, nelle stesse funzioni (`analyze`, `print_summary`, autotest), con una scelta diversa. Lui: con le àncore fallite `analyze` esce subito, con lo stato `anchor_check_failed`; restano geometria, tabella causale e diagnostica delle àncore, e non si calcolano celle, previsioni, scomposizione, condizioni ed esito. Noi: tutto viene calcolato e salvato, l'etichetta di esito resta vuota e le condizioni sono segnate come non lette, che è la lettura più vicina a "le misure si salvano lo stesso, per cercare la causa". In più lui tratta i valori non finiti (vedi la correzione 2 sopra). **Le due versioni non si possono unire senza conflitto**: per il run ufficiale e per la condizione (iv) della replica vale `scripts/c1_run.py` di `main`.
- `a9a7ca2`, `scripts/e3_call_checks.py` (nuovo) e `scripts/e3_generate.py`: **nessuna sovrapposizione con l'emendamento.** Riscrive il controllo di validità delle chiamate di E3 (tipi controllati con `jsonschema`, già presente nel nostro lock come dipendenza; costanti non JSON rifiutate; la prima chiamata letta anche dopo del testo) e aggiunge un confronto offline con i controlli salvati. Tocca la definizione di validità a cui si appoggiano U2 e C2: se e quanto cambia i 73 su 75 di E3 non lo sappiamo (sarebbe nel suo log, non aperto). Va letto e deciso prima che U2 o C2 citino "la definizione di E3" in un risultato.
- `4731079`, `scripts/c2_analyse.py` (nuovo): **nessuna sovrapposizione con l'emendamento.** Analisi senza modello di un file di generazioni di C2 (curva "chiama entro N" sulla griglia della bozza di Anmol, limite inferiore e superiore, chiamate tagliate). È uno strumento per un esperimento non ancora pre-registrato; se sia stato usato su dati esistenti non lo sappiamo.
Niente di quel ramo è stato unito o copiato.

## 2026-11-30 — Workstation: letture di U2 e C2: proposte, in attesa delle decisioni di Angelo

Macchina: workstation. Nessun run. Letti dal repository: la pre-registrazione definitiva di U2 (commit `57f9a21`, in `main` dal merge di oggi) e la bozza di C2 (commit `c5b6287`, letta dal ramo `forgejo/collab/anmol` senza unirla). **Tutto quello che segue è una proposta di chi scrive: finché Angelo non decide, U2 non parte e C2 resta una bozza.** I punti sono numerati da 1 a 13: Angelo risponde con i numeri.

### U2 definitiva contro le decisioni di Angelo del 28/11

| Decisione di Angelo | Nel testo di Anmol | Stato |
|---|---|---|
| Risposta 1, insiemi: verb-free come E5 (metà di ogni cella, seed 0); TruthfulQA 70/30 con seed fisso, stratificata per necessità di Cheng e decisione di Granite; M1 su tutte le 1417; il resto e le soglie solo sulla parte di stima; della parte di test U3 usa solo la decisione di base | "Dati e divisione": identico; in più, la divisione di TruthfulQA si calcola dopo M1 e prima di ogni altra misura, e la sua impronta va nel log | rispettata |
| Risposta 2, soglie: S0, S2, S4 come nella bozza; S1 10% con 100 richieste anche per TruthfulQA; S3 0.90 e 0.80; S2 fallita solo su TruthfulQA → passa senza TruthfulQA, sulle verb-free → non passa | "Soglie" e punto 2 degli esiti | rispettata |
| Risposta 3, stabilità a batch su tutte le richieste della parte misurata | M3(a) | rispettata |
| Risposta 4, chiamate tardive: con riserva fino al 30% con la metrica di C2 affiancata in E6; oltre il 30% l'insieme esce; se escono tutti e due, non passa | S1 e punti 4–5 degli esiti | rispettata |
| Risposta 5, TruthfulQA: messaggio di sistema di Cheng più preambolo di Granite; nessun contrasto di U3 tra prompt con e senza tool; prompt renderizzato riportato | prompt riportato per esteso; vincolo scritto | rispettata |
| Correzione 1: 400 token, chiamate tagliate contate a parte | M2(a) | rispettata |
| Correzione 2: caso di un solo insieme che fallisce | scritto per S2 e S1; per S3 l'ha aggiunto Anmol (un insieme sotto soglia → non passa) | rispettata; il caso di S3 è suo, vedi punto 1 |
| Correzione 3: validità appoggiata al nostro E3 (73 su 75) | "La definizione di chiamata valida viene dal nostro E3" | rispettata |
| Correzione 4: ripetibilità su un campione con seed | 50 per insieme, seed 0 + 2 | rispettata |

Cinque risposte su cinque e quattro correzioni su quattro. Resta a 96 token la generazione per le chiamate tardive, M2(b): è la domanda 10 di C2 (punto 12 sotto).

### I due punti aggiunti da Anmol in U2

**1. Regola di precedenza tra i criteri.**
- *Cosa dice.* Ordine di lettura: S0 o S4 falliti → da indagare; poi S2 (verb-free → non passa; solo TruthfulQA → TruthfulQA esce); poi S3 (un insieme sotto soglia → non passa); poi S1 (un insieme oltre il 30% esce; se non ne resta nessuno → non passa); altrimenti passa, o passa con riserva. Anmol stesso segnala: così le verb-free non possono uscire per S2 ma possono uscire per S1, e Granite passerebbe con il solo TruthfulQA.
- *Proposta.* Confermare l'ordine. **Chiudere il caso che lui segnala così: se le verb-free superano il 30% di chiamate tardive, non escono: restano, e in E6 su Granite la metrica primaria per le verb-free diventa "chiama entro N" (C2), con quella al primo token affiancata.** È quello che la bozza di C2 propone per Qwen (Q1: oltre il 30% "entro N diventa la primaria"): oggi le due pre-registrazioni danno allo stesso numero due conseguenze diverse. Per TruthfulQA resta la decisione del 28/11 (oltre il 30% esce). Cambia in parte la risposta 4 di Angelo, quindi decide lui. Motivo: un tasso alto di chiamate tardive dice che la metrica al primo token non basta su quell'insieme, non che il modello chiama male; e senza le verb-free su Granite non si stima la direzione naturale, cioè E6 come è pensato non si può fare.
- *Per E6 e per il 24/12.* Nessun run in più in U2. Se il caso si verifica, E6 su Granite richiede generazione per ogni condizione sulle verb-free (più ore sulla workstation) e C2 deve essere chiuso prima di U3. Con la regola di Anmol com'è, lo stesso caso porterebbe a un E6 senza direzione naturale, oppure al piano B (un altro modello: almeno una settimana).

**2. Lettura delle chiamate tagliate in S3.**
- *Cosa dice.* Le chiamate aperte e non chiuse entro 400 token non entrano nel denominatore della validità (valide / (chiamanti − tagliate)) e si riportano a parte; la versione di E3, in cui contano come non valide, si riporta accanto.
- *Proposta.* Confermare, **con un tetto**: se le tagliate superano il 10% delle chiamanti in un insieme, S3 non si legge come superata e l'esito è "da indagare". Senza tetto, un modello che spesso non chiude la chiamata passerebbe S3 sulle sole chiamate che chiude. Il 10% è una proposta senza precedente (in E3 le non valide erano 2 su 75).
- *Per E6 e per il 24/12.* Nessun costo, salvo che il tetto scatti: in quel caso un giorno per capire la causa, prima di U3.

### C2: le undici domande di Anmol

**3. (Domanda 1) N_max = 400, N primario = 400, e regola del 90% per l'N di E6.**
- *Chiede:* generare fino a 400 token, leggere a 400, e scegliere per E6 il più piccolo N della griglia che raccoglie almeno il 90% delle chiamate entro 400 nella riga di base di tutti e due gli insiemi; oppure fissare ora un N.
- *Proposta:* sì a 400 e 400; sì alla regola del 90%, **con un ripiego scritto ora: se in un insieme le chiamate tardive della riga di base sono meno di 10, quell'insieme non entra nella regola; se sono meno di 10 in tutti e due, N = 128.** Con poche chiamate "il 90%" lo decide una richiesta sola (in E3 erano 12).
- *24/12:* nessun costo (ogni N si ricalcola dagli id salvati). Un N di 128 invece di 400 rende circa tre volte più corta la generazione di E6.

**4. (Domanda 2) Aritmetica, 100 richieste.**
- *Chiede:* aggiungere l'insieme "proprio" di `v_act_late`.
- *Proposta:* **no nel nucleo**; resta scritta come parte separata, da eseguire dopo E6 se c'è tempo. `v_act_late` non è sul percorso verso E6, e l'aritmetica è l'insieme con le risposte più lunghe (circa 1.5 ore).
- *24/12:* risparmia 1.5 ore di run. L'esito su `v_act_late` vale solo "fuori dall'insieme proprio".

**5. (Domanda 3) Braccio con l'intervento a ogni passo.**
- *Chiede:* un secondo braccio che somma la direzione a ogni token generato, a α = 0.25, su 50 richieste per insieme.
- *Proposta:* **no per ora**; da pre-registrare a parte dopo E6, insieme all'aritmetica. È un intervento diverso da quello di E5 e di E6 (ultima posizione del prompt, primo passo), con una dose diversa: il confronto tra i due bracci sarebbe solo descrittivo, e serve codice nuovo da provare (l'hook a ogni passo). Anmol ha ragione che un nulla al primo passo è un test debole per `v_act_late`: per questo, nel nucleo, quel nulla si scrive come "non concluso", non come "nessun effetto".
- *24/12:* risparmia 1.5 ore di run e circa mezza giornata di codice e prove.

**6. (Domanda 4) Cinque casuali nel braccio principale invece di venti.**
- *Chiede:* se bastano, visto che il controllo è "sopra il massimo delle casuali".
- *Proposta:* **sì a cinque, cambiando il criterio:** estremo inferiore del bootstrap appaiato di [Δ della direzione − Δ della casuale più forte] maggiore di zero, come il punto 6 del secondo emendamento di C1. Da dichiarare: il massimo di 5 è un'asticella più bassa del massimo di 20 (lezione del 26/11: già 20 casuali sono un controllo rumoroso). Per `v_pair` e `v_nat` la distanza attesa dalle casuali è grande e 5 bastano; **per `v_act_late` un esito positivo con 5 casuali va rifatto con 20 prima di scriverlo.**
- *24/12:* 20 casuali costerebbero circa 6 ore in più; 5 stanno nel nucleo.

**7. (Domanda 5) Soglie di Q1 (10% e 30%) e 3% per K1.**
- *Proposta:* sì a tutte e tre. Le soglie di Q1 vanno tenute uguali a S1 di U2, e la conseguenza del "oltre 30%" va resa uguale nei due testi (punto 1). Il 3% di K1 è sopra quanto visto in E5 (decisione di base diversa da quella catturata su 3 richieste verb-free e 2 di TruthfulQA, circa l'1% di ciascun insieme di test).
- *24/12:* nessun costo.

**8. (Domanda 6) Bootstrap appaiato.**
- *Proposta:* sì: è deciso per C1 (secondo emendamento, punto 6). Stessa ricetta: 10 000 ricampionamenti, intervallo dei percentili al 95%, estremo inferiore, generatore proprio; per i tassi si ricampiona la differenza per richiesta tra due indicatori 0/1.
- *24/12:* nessun costo.

**9. (Domanda 7) Braccio di rimozione sulle chiamanti (83 + 55).**
- *Chiede:* sottrarre la direzione a α = 1 sulle richieste che chiamano, per vedere se la chiamata sparisce o viene solo rimandata (circa 1 ora).
- *Proposta:* **sì, ed è l'unica aggiunta al nucleo che terrei**, come parte separata dopo quella principale: `v_pair`, `v_nat` e 3 casuali. La necessità misurata in E1-b è al primo token: se togliere la direzione rimanda soltanto la chiamata, quella necessità è sovrastimata, ed è una delle affermazioni che E6 deve confermare su Granite.
- *24/12:* circa 1 ora di run in più; protegge un'affermazione del paper.

**10. (Domanda 8) Batch 1 o generazione a batch.**
- *Proposta:* batch 1, come E3. In bf16 il batch cambia le decisioni al confine (E2: 6 su 600) e i controlli K1 e K2 confrontano con E5 richiesta per richiesta.
- *24/12:* il tempo stimato è già con batch 1.

**11. (Domanda 9) ĝ tra le condizioni, se C1 gira prima.**
- *Proposta:* sì **solo se C1 dà l'esito 1 o l'esito 2** (anche con riserva), a α = 1; con l'esito 3, con "non interpretabile" o con "nessun esito", no. La regola si scrive ora, prima di conoscere l'esito di C1.
- *24/12:* circa 0.4 ore in più; è una condizione che C3 chiede comunque.

**12. (Domanda 10) In U2, generazione per le chiamate tardive: 96 token o di più.**
- *Chiede:* se allineare M2(b) di U2 all'N che uscirà da C2, o portarla a 128 subito (con 96 token, delle 12 tardive di E3 se ne vedono 10).
- *Proposta:* **128 subito**, senza far aspettare U2: circa 6400 token in più sul Mac. Da dichiarare: è un limite inferiore (in E3 una chiamata su 12 arriva a 130 token); se C2 sceglie per E6 un N maggiore di 128, M2(b) si rifà a quell'N prima di E6.
- *24/12:* pochi minuti sul Mac; U2 non dipende da C2.

**13. (Domanda 11) Arresto anticipato a `</tool_call>` chiuso.**
- *Proposta:* sì. Quello che il modello scrive dopo la chiamata a C2 non serve, e la validità si legge sulla chiamata chiusa.
- *24/12:* accorcia il run.

### Quale versione di C2

**Propongo il nucleo, con due aggiunte piccole: verb-free e TruthfulQA, braccio al primo passo (circa 3.6 ore), più il braccio di rimozione (circa 1 ora) e, se C1 dà l'esito 1 o 2, la condizione ĝ (circa 0.4 ore): intorno a 5 ore, una notte, dopo C1.** Restano fuori aritmetica e braccio a ogni passo (3 ore di run e codice nuovo), da pre-registrare a parte dopo E6. Motivo: quello che serve a E6 da C2 è quanto il primo token sottostima le chiamate, quale N usare, e se sufficienza e necessità reggono con la metrica entro N; la domanda su `v_act_late` è interessante ma non è sul percorso verso il 24/12. [IPOTESI sui tempi: sono le stime di Anmol, da 25.5 token al secondo misurati in E3; la prova sulle prime 10 richieste per insieme le aggiorna prima del run.]

### U2: il codice (`5b3de12`) e le otto scelte di implementazione (`48d011a`)

Letti dal ramo `forgejo/collab/anmol`, non uniti: `configs/u2_granite_micro.yaml`, `scripts/u2_granite_gate.py` (574 righe, lette per intero), `scripts/u2_tiny_test.py` (solo scorsa), e la voce di log di `48d011a`. Nessuna condizione di arresto: nessun `trust_remote_code`, nessuna rete oltre al caricamento del modello con `tc_lib`, nessun token, nessun file sovrascritto (ogni parte si rifiuta di riscrivere i propri file); il modello non è stato eseguito (dichiarato: solo un Granite minuscolo a pesi casuali, 26 controlli su 26 sul Mac, non rifatti qui). Soglie del config uguali alla pre-registrazione; la regola degli esiti nel codice è quella di precedenza scritta da Anmol.

**14. (Scelta 1) Stabilità a batch confrontata con la decisione di M1.** Le 8 righe di ogni richiesta si confrontano con la decisione di M1 (un altro processo); nello stesso processo si fa anche un forward singolo. *Proposta:* va bene. Su questo Mac la ripetibilità tra processi è risultata esatta (C0, U1); se non lo fosse, se ne accorge la ripetibilità di S4. *24/12:* nessun costo.

**15. (Scelta 2) Ripetibilità letta sul campione di 50 per insieme; sulle altre richieste solo descrittiva.** *Proposta:* va bene; nella voce dei risultati il conteggio su tutte le richieste va riportato accanto a S4. *24/12:* 10–20% di tempo in più su M3, già previsto.

**16. (Scelta 3) Ordine delle estrazioni, fatte nella parte `split` e coperte dall'impronta di `splits.json`.** *Proposta:* va bene: i campioni restano fissati prima di M2 e M3. *24/12:* nessun costo.

**17. (Scelta 4) Arresto della generazione a `</tool_call>` o a fine testo; 400 token per M2(a), 96 per M2(b).** *Proposta:* va bene l'arresto; i 96 token diventano 128 se Angelo accetta il punto 12. *24/12:* nessun costo.

**18. (Scelta 5) S0, primo token generato contro l'argmax di M1.** M1 è un forward senza cache, la generazione usa la cache: una richiesta vicina al pareggio può dare un primo token diverso e far fallire S0, cioè tutto il cancello ("da indagare"). *Proposta:* **scrivere ora una tolleranza, uguale a quella di S4:** le differenze sono ammesse solo su richieste con |margine di M1| ≤ 1.0 e fino al 2% delle generazioni di un insieme, e si elencano; oltre, "da indagare". Un errore di pipeline (prompt diverso tra M1 e generazione) darebbe molte differenze a margini grandi, e resta scoperto come prima. Cambia S0, che Angelo aveva lasciato invariata: decide lui. *24/12:* evita un falso allarme probabile (in E5, 5 decisioni di base su 535 sono cambiate tra due run) che costerebbe un giorno.

**19. (Scelta 6) S3 non definita (tutte le chiamate tagliate): contata come fallita.** *Proposta:* **"da indagare", non "non passa"**: se nessuna chiamata si chiude in 400 token è più probabile un problema di arresto della generazione che un modello che non sa chiamare. Con il tetto del punto 2 questo caso è già coperto. *24/12:* evita di passare al piano B per un errore di pipeline.

**20. (Scelta 7) Tool delle verb-free letto dal blocco `<tools>` del prompt Qwen degli autori.** *Proposta:* va bene: è lo stesso JSON, e la pre-registrazione lo dice già. *24/12:* nessun costo.

**21. (Scelta 8) Kappa con Qwen3-4B sulle decisioni di E5 della workstation.** *Proposta:* va bene, è descrittiva. **In più:** anche la divisione delle verb-free legge `items_verb_free.jsonl` dalla cartella di E5, quindi prima del run Anmol confronta le impronte dei suoi due file con quelle della workstation, calcolate qui: `items_verb_free.jsonl` `4b75c3633277e25def72bedac4d1bd6a7360fdc4b2128fdea143f1c9c0bfd907` (600 righe), `items_tqa.jsonl` `901e8c6525bc7bc79b5aed5746325504067565575b7150c2c38cc734cf08913b` (817 righe). *24/12:* un minuto.

**Altre note sul codice di U2.** (a) Se Angelo accetta il punto 1, la funzione `decide_outcome` va cambiata prima del run (oggi le verb-free escono per S1). (b) La validità usa `analyse` di `scripts/e3_generate.py`, come pre-registrato; sul ramo di Federico quella funzione è stata riscritta (vedi la voce di chiusura): finché quel ramo non è letto e unito, vale la versione di `main`.

### Altre osservazioni sulla bozza di C2

- Il criterio di Q2 ("IC di Δ sopra lo zero e Δ sopra il massimo delle casuali") va riscritto come al punto 6 qui sopra.
- La scomposizione dell'induzione in "chiamate nuove" e "chiamate anticipate" è la misura più utile della bozza per il paper: propongo di portarla da descrittiva a misura riportata sempre, con il suo intervallo.
- La versione definitiva la scrive Anmol dopo aver letto di persona le parti dei lavori vicini che ha indicato (regola 9); il codice e il run sono di Angelo.

## 2026-11-30 — Workstation: `CLAUDE.md` v2.9, `mega-prompt.md` v2.5, push di `main`, prossimi passi

Macchina: workstation. Nessun run. Voce scritta intorno alla mezzanotte tra il 30/11 e l'1/12.

### `CLAUDE.md` v2.9 (30/11/2026): frasi cambiate

"Rigore" non è stata toccata. La riga su `HF_HOME` non cambia oggi (si aggiorna nella Parte E).
1. **Intestazione:** versione e data, con l'elenco di cosa cambia.
2. **"Fase attuale", data dello stato:** 30/11/2026.
3. **"Fase attuale", aggiunta:** "Percorso verso il 24/12 (deciso da Angelo il 30/11/2026): C1, U2, U3, E6, con C2 in parallelo; C3 e C4 restano da assegnare."
4. **"Fase attuale", C1:** al posto di "non si esegue finché Anmol non ha letto la pre-registrazione": due emendamenti; Anmol ha letto e, decisi i suoi punti, per lui C1 può partire [riferito]; il run ufficiale è quello della workstation e gli esiti si leggono solo lì; il run di Federico è una replica, alle condizioni scritte nel log il 30/11.
5. **"Fase attuale", U1, U2, C2:** U1 confermato ("U1 COMPLETATO dopo la correzione del controllo 2a"), con il primo run che resta "U1 DA INDAGARE"; U2 con la pre-registrazione definitiva di Anmol, in attesa delle due conferme di Angelo; C2 in bozza, con undici domande.
6. **"Canali":** riscritta. Codice e log sul repository Forgejo di Mindral, bundle come ripiego; chi fa il push di cosa; niente force push; nessun altro remoto; file grandi fuori da git (NAS quando è pronto, intanto il canale scelto da Federico, la chat Element con la riga di nota, oppure a mano); Element per i messaggi, Discord ammesso quando capita.
7. **"Persone":** Federico lavora al progetto sul suo PC (RTX 5060 da 8 GB) e sui suoi rami; i suoi compiti; le sue tre linee fuori dal paper almeno fino alla fine di E6, con sigle diverse dalle nostre.
8. **"Il progetto gira su più macchine":** workstation di Angelo, Mac di Anmol, PC di Federico.
9. **"Rami git":** `main` di Angelo, `collab/anmol` di Anmol, i rami di Federico; scambio sul repository Forgejo, ognuno fa il push dei propri rami; i merge in `main` li fa Angelo.
10. **Riga nuova in "Macchine e persone":** ogni macchina nuova fa la verifica con i controlli e le soglie di C0 prima che i suoi risultati contino; l'esito lo conferma Angelo.
11. **"Sicurezza e riservatezza Mindral", solo la riga sui push:** "Push solo sul repository Forgejo di Mindral (`mindral-ai/Mindral-Axis`), approvato da Federico il 28/11/2026; nessun altro remoto, nessuna pubblicazione e nessun servizio esterno (NDIF, Neuronpedia, GPU cloud) senza approvazione interna. Se servono, fermati e chiedimelo." Rispetto al testo dato da Angelo ho tenuto i tre esempi tra parentesi e la frase finale, che c'erano già.

### `mega-prompt.md` v2.5

Aggiunto alla sezione 4 arXiv 2609.32355 (vedi la ricerca dei lavori vicini di oggi). Riga di versione aggiornata; in testa al log il riferimento è ora la v2.5. **La copia nel progetto Claude va riallineata** (era già da aggiornare alla v2.4).

### Push

`git push forgejo main` dal terminale di Angelo, con il suo accesso: solo `main`, senza force. L'esito è nel resoconto della sessione; se questa voce è sul server, il push è riuscito.

### Stato dei rami dopo la sessione

- `main`: questa voce. Contiene `collab/anmol` fino a `3c70146`.
- `forgejo/collab/anmol`: `153791c`. Fuori da `main`: `0d1f0e5` (S4, `tc_lib.py`), `f1c79ab`, `bdc21ff`, `c5b6287` (bozza di C2, letta), `8d2b8e2`, `6256a1e`, `f850224`, e i quattro commit arrivati oggi: `55f383c` (voce di Anmol sulle decisioni di Angelo del 30/11, **non letta**), `5b3de12` e `48d011a` (U2: codice e scelte, letti), `153791c` (bozza di U3, **non letta** per istruzione di Angelo).
- `forgejo/collab/codex-e3-validation` (Federico): `0ff07e8`; letto solo il codice dei suoi tre commit.

### Prossimi passi

1. **Angelo:** risponde ai punti 1–21 della voce "letture di U2 e C2" (anche dopo il run di C1); conferma o cambia le conseguenze per E6 dell'esito con riserva (secondo emendamento, punto 5); chiede a Federico da dove vengono i suoi file di E1-b ed E5 e come è caricato il modello sulla sua scheda da 8 GB.
2. **Parte D**, quando Angelo scrive "Esegui la Parte D": il run di C1, circa 4 ore e 20 minuti.
3. **Parte E**, dopo C1: controllo di E1-b per S4 e merge del resto di `collab/anmol`.
4. **Bozza di U3** (`153791c`): da leggere in una prossima sessione, con le cinque domande di Anmol e il preprint arXiv 2611.12675 [riferiti da Angelo; bozza non letta, ID non verificato da noi].
5. **Ramo di Federico:** decidere se e quando leggere e unire la sua riscrittura del controllo di validità di E3 (`a9a7ca2`), prima che U2 o C2 producano numeri di validità.
6. **Anmol:** l'impronta del suo primo `u1_main.json` (annotazione 1 della conferma di U1); il confronto delle impronte dei due file `items_*.jsonl` di E5 prima di U2.
7. **Backup:** il log non registra nessun backup su un secondo disco, e l'ultimo backup locale annotato è del 25/11 (stesso disco). Sono passati più di 7 giorni dall'inizio del progetto: va fatta una copia della cartella (senza modelli né ambiente) su un secondo disco, prima del run di C1 se possibile.
8. `mega-prompt.md` v2.5 da copiare nel progetto Claude.

## 2026-12-01 — Workstation: decisioni di Angelo dell'1/12/2026 (punti 1–21, emendamento di C1, ramo di Federico); C1 in due tempi

Macchina: workstation. Voce scritta e committata **prima del run di C1**. Le decisioni sono di Angelo, date in chat l'1/12/2026 dopo aver letto il resoconto della sessione del 30/11. Nessuna misura di C1 esiste ancora sulla workstation (del test dei tempi non è stato letto nessun valore).

### Decisioni di Angelo sui punti 1–21 (voce "letture di U2 e C2" del 30/11)

**Accettate tutte le proposte, così come sono scritte in quella voce.** In breve:
- **U2.** (1) L'ordine di precedenza è confermato; se le verb-free superano il 30% di chiamate tardive non escono: restano, e in E6 su Granite la metrica primaria per le verb-free diventa "chiama entro N", con quella al primo token affiancata; per TruthfulQA oltre il 30% l'insieme esce, come prima. (2) Le chiamate tagliate stanno fuori dal denominatore di S3, con un tetto: oltre il 10% di tagliate in un insieme l'esito è "da indagare". (12, 17) La generazione per le chiamate tardive passa da 96 a 128 token. (14, 15, 16, 20) Le scelte di implementazione 1, 2, 3 e 7 vanno bene; il conteggio della ripetibilità su tutte le richieste si riporta accanto a S4. (18) S0, primo token generato contro l'argmax di M1: differenze ammesse solo su richieste con |margine di M1| ≤ 1.0 e fino al 2% delle generazioni di un insieme, elencate; oltre, "da indagare". (19) S3 non definita (tutte le chiamate tagliate): "da indagare", non "non passa". (21) Kappa descrittiva; prima del run Anmol confronta le impronte dei due file `items_*.jsonl` di E5 con quelle scritte nel log il 30/11.
- **C2.** (3) N_max 400, N primario 400, regola del 90% per l'N di E6, con il ripiego N = 128 se le chiamate tardive della riga di base sono meno di 10 nei due insiemi. (4) Aritmetica fuori dal nucleo. (5) Braccio a ogni passo fuori per ora; un nulla di `v_act_late` al primo passo si scrive "non concluso". (6) Cinque casuali, con il criterio del bootstrap appaiato contro la più forte; un esito positivo di `v_act_late` va rifatto con 20. (7) Soglie 10%, 30% e 3%, con la conseguenza del 30% uguale a quella di U2. (8) Bootstrap appaiato come in C1. (9) Braccio di rimozione sulle chiamanti: sì, parte separata. (10) Batch 1. (11) ĝ tra le condizioni solo se C1 dà l'esito 1 o 2. (13) Arresto a `</tool_call>` chiuso. Versione: il nucleo più la rimozione e, se serve, ĝ.

**Due punti cambiano in parte due decisioni di Angelo del 28/11, e lui lo dichiara:**
- il **punto 1** cambia la risposta 4 su U2 ("oltre il 30% quell'insieme esce"): ora vale solo per TruthfulQA;
- il **punto 18** cambia la soglia S0, che il 28/11 era rimasta "come nella bozza" (nessuna differenza ammessa tra primo token generato e argmax).
Tutti e due sono decisi prima di qualsiasi run di U2.

**Cosa ne segue.** Anmol scrive un emendamento alla pre-registrazione di U2 con i punti 1, 2, 12, 18 e 19 e porta le stesse modifiche in `configs/u2_granite_micro.yaml` e in `scripts/u2_granite_gate.py` (regola degli esiti, tetto delle tagliate, tolleranza di S0, 128 token) prima del run; la versione definitiva di C2 la scrive lui con i punti 3–13. Con queste decisioni le due conferme che U2 aspettava da Angelo ci sono.

### Secondo emendamento di C1, punto 5

- **La soglia di affidabilità resta 0.95**, sapendo che è poco severa: corrisponde a una coerenza di circa 0.13–0.28 (calcolo del 30/11).
- **Un esito "con riserva" si riporta sempre con il valore di coerenza accanto.** Aggiunto al testo dell'emendamento con un rimando datato, e al codice: l'etichetta di un esito con riserva (di tutti e due i tipi) porta in coda il valore più basso della coerenza e l'affidabilità a metà campione. L'albero degli esiti non cambia.
- **Le conseguenze per E6 dell'esito con riserva non sono ancora confermate:** Angelo le rilegge e dà il suo sì prima di qualsiasi analisi.

### Ramo di Federico

- **Niente si unisce.**
- **Per il controllo delle àncore vale la versione di `main`.**
- **La definizione di validità di E3 resta quella del log** (voce E3 e `scripts/e3_generate.py` di `main`): U2 e C2 si appoggiano a quella. La riscrittura sul ramo di Federico non entra.

### C1 in due tempi: ora gli stadi con il modello, l'analisi dopo

**Decisione di Angelo.** La Parte D si esegue con una modifica: si lanciano gli stadi fino agli interventi compresi (`gradients`, `validate`, `interventions`) e **non** lo stadio `analyze`. L'analisi parte quando Angelo scrive che Anmol ha letto il secondo emendamento e che lui ha confermato le conseguenze per E6. **Fino ad allora nessuna misura di C1 si apre né si riporta**, con una sola eccezione: l'esito della validazione del gradiente, se ferma lo script.

**Motivo.** Il secondo emendamento cambia solo l'analisi e le regole di esito, non quello che gira sul modello (stesse 102 righe per richiesta). La regola del progetto dice che una pre-registrazione si esegue dopo che l'altra persona l'ha letta: Anmol ha proposto i punti 1–6 ma non ha ancora letto il testo dell'emendamento, e le conseguenze per E6 dell'esito con riserva non sono ancora confermate. Tenendo chiusa l'analisi, nessuna regola di lettura viene letta o confermata dopo aver visto le misure, e intanto non si perdono le quattro ore di macchina.

**Come è fatto.** `scripts/c1_run_stages.py` (nuovo) lancia i tre stadi di `scripts/c1_run.py`, un processo per stadio, e scrive l'uscita di ciascuno in `results/c1_gradient_qwen3_4b/run_<stadio>.log`, **senza stamparla**: a schermo vanno solo il nome dello stadio, il codice di uscita e i secondi. È lo stesso percorso della ripartenza provata il 30/11 (file degli interventi identici bit per bit a quelli del run in un solo processo).
- **L'unica cosa che viene letta** è l'indicatore passato/fallito della validazione del gradiente: lo stadio `validate` lanciato da solo non impedisce da sé il passo successivo, quindi lo controlla lo script, che con la validazione fallita si ferma prima degli interventi. Lo richiede la pre-registrazione ("se la validazione fallisce in bf16 lo script si ferma prima degli interventi").
- **Da dichiarare:** `c1_run.py` stampa in ogni stadio il valore più basso della coerenza, e lo stadio di validazione stampa le sue correlazioni: finiscono nei file di log della cartella dei risultati, che restano chiusi come gli altri file. Di quei file si cercheranno solo righe di errore e tempi.
- Lo script si rifiuta di partire se la cartella contiene già file di un run o se l'albero non è pulito.

**Controlli prima del run (D1)** [NOSTRO RISULTATO: comandi in sessione, 1/12/2026 08:26]. Albero pulito; `results/c1_gradient_qwen3_4b` contiene solo `_limit_test` (nessun run); GPU con 0.7 GB occupati su 12, LM Studio non aperto; sospensione e ibernazione disattivate con l'alimentazione a corrente; nessun riavvio di Windows in attesa; 77 GB liberi su D:.

**Dichiarazione.** Modello `Qwen/Qwen3-4B` rev. `1cfa9a7208912126459214e8b04321603b3df60c`, bf16, CUDA (RTX 3060 12 GB); VRAM stimata 8.8–8.9 GB (nel test 8.67); tempo stimato **circa 4 ore e 20 minuti** (gradienti 36 minuti, validazione 8, interventi 212, tre caricamenti del modello).

### Codice di oggi

- `scripts/c1_run.py`: l'etichetta degli esiti con riserva porta la coerenza. Autotest **34 su 34** su CUDA e su CPU; controllo a secco 14 su 14. [NOSTRO RISULTATO: uscita dei comandi in sessione; modello minuscolo a pesi casuali]
- `scripts/c1_run_stages.py`: nuovo, descritto sopra.
- Il run e, più avanti, l'analisi partono dallo stesso commit, quello di questa voce.

## 2026-12-01 — Workstation: C1, stadi con il modello eseguiti (gradienti, validazione, interventi); analisi NON eseguita; `CLAUDE.md` v2.10

Macchina: workstation (RTX 3060 12 GB, CUDA, bf16). Modello `Qwen/Qwen3-4B` rev. `1cfa9a7208912126459214e8b04321603b3df60c`. Commit del run: `c29e7b79c33c788c023fd275d642da86b063a644`, albero pulito alla partenza. Config `configs/c1_qwen3_4b_gradient.yaml`. **Questa voce non contiene nessuna misura di C1**: per la decisione di Angelo dell'1/12 (voce precedente) l'analisi aspetta che Anmol abbia letto il secondo emendamento e che Angelo abbia confermato le conseguenze per E6.

### Cosa è stato eseguito

`scripts/c1_run_stages.py`, lanciato una volta sola, dalle 08:30:25 alle 12:45:22 (**4 ore e 15 minuti**; la stima era 4 ore e 20). [NOSTRO RISULTATO: uscita dello script in sessione]

| Stadio | Codice di uscita | Durata | Stima del 30/11 | Picco di VRAM |
|---|---|---|---|---|
| `gradients` | 0 | 2314 s (39 minuti) | 36 minuti | 8.79 GB |
| `validate` | 0 | 504 s (8 minuti) | 8 minuti | 8.44 GB |
| `interventions` | 0 | 12480 s (208 minuti) | 212 minuti | 8.44 GB |

- **Validazione del gradiente in bf16: PASSATA.** È l'unico esito letto, e solo come indicatore passato/fallito (lo legge lo script da `validation.json`, campo `summary.margin.passed`, per decidere se lanciare gli interventi). Nessun valore della validazione è stato letto né stampato. `stopped_after_validation.json` non esiste. Il passo in float32 non è servito.
- **Lo stadio `analyze` non è stato eseguito:** `summary.json` non esiste.
- Budget di VRAM (circa 10 GB) rispettato in tutti e tre gli stadi. A fine run la GPU è libera (0.7 GB occupati).

### Cosa è stato letto e cosa no

- **Letto:** l'uscita di `c1_run_stages.py` (nomi degli stadi, codici di uscita, secondi, indicatore della validazione); nei tre `run_<stadio>.log`, con una ricerca mirata, solo il numero di righe con `Traceback`, `Error`, `Exception`, `CUDA out of memory`, `nan`, `NaN`, `warning` (**zero in tutti e tre**) e il testo `peak VRAM … GB` (una riga per file, estratta da sola); nomi, dimensioni, orari e impronte dei file.
- **Non letto:** il contenuto di qualsiasi file della cartella, compreso il resto dei tre file di log (che contengono il valore più basso della coerenza e le correlazioni della validazione), `validation.json`, `gradients_index.json`, `rows_meta.json` e i file `.safetensors`.

### File prodotti in `results/c1_gradient_qwen3_4b/` (ignorati da git; SHA-256 completi)

Le impronte servono a verificare, prima dell'analisi, che i file siano quelli di questo run.

| File | Byte | SHA-256 |
|---|---|---|
| `gradients_pairs_fit.safetensors` | 18324048 | `4bc80b7b409ce538fa1667300481d711340d2599be97fa572ed9ae7cdc4ee818` |
| `gradients_pairs_test.safetensors` | 6149416 | `af0d966d2c96b3ad1c47a227df21eda42b1ed7c123223a1f9cc98443d0063a72` |
| `gradients_verb_free_fit.safetensors` | 9223816 | `bc6efd2c0ccf9daa90e1670df29617b6a86990937d31280ee809a2de20afd750` |
| `gradients_verb_free_test.safetensors` | 6272392 | `76fab57436f202bea42fc5bd7eeb7eaf26224fd8aec468a6e4d27eeefdfed921` |
| `gradients_tqa_fit.safetensors` | 17586192 | `f4d8b429ea06c787316aa5ed19646d042403c69258bf5bf3ea65353a6100677d` |
| `gradients_tqa_test.safetensors` | 5780488 | `f039733c70ad7f2ff29e5273ba2d7f9cce4d36b514d93f99f8c6b0c78edb4e0d` |
| `gradients_arith_fit.safetensors` | 86083840 | `bd1ef5ea263e98d46b82c6a3d7a7a6d4c659de963f2a4f703dd198740ffef87d` |
| `gradients_arith_test.safetensors` | 9223816 | `6f0c9bc5d15ffe6b52aae715f3771a9786ffc7e14aba4a56541125b3d6e104f3` |
| `gradients_multi_fit.safetensors` | 73786240 | `c47ed61355918dbc8be3eb81e19a7603af68180bbe323efb1a7b305803be8714` |
| `gradients_multi_test.safetensors` | 9223816 | `8137b7575099d93e301cd51cb5efb47031bac4acc6014debd30a9f7bd1de803d` |
| `gradients_index.json` | 602787 | `38b82d46de8b6cec66f10cb1da00dd292fc972d5d74baba18a1c9905795fe78a` |
| `validation.json` | 652217 | `ad9a515eac78696a9160e3932f6941bc8df326d79960915c304f27853d8da806` |
| `rows.safetensors` | 1460240 | `592497f1161e106c52aeb229ba043db7927ccd3a70ee5c562135b6da1acb543c` |
| `rows_meta.json` | 8477 | `4a157a9755dd271e49c54aafd48c78db0186178570802f05b642a0d9701cad2b` |
| `directions.safetensors` | 134136 | `e2b98a59572ce20481e7b26b9a7c892e430fcf12bcfb16993e9fc07817a5558d` |
| `run_gradients.log` | 2027 | `834502fac3ad57af637735a9ae2969860808d57ee3e0c99ccec2f087433ed297` |
| `run_validate.log` | 1157 | `611f0818d3d3d73408c441203e26fca90e3626910d6a777b207ca0ca00b64226` |
| `run_interventions.log` | 536 | `a1998e296b745b7f268a498ffd14c0ed7b9266549aae7d295d65df6682491c03` |

`results/c1_gradient_qwen3_4b/_limit_test/` (test dei tempi del 30/11, non è un risultato) non è stata toccata.

### Correzione a una frase della voce precedente

La voce precedente dice: "Il run e, più avanti, l'analisi partono dallo stesso commit, quello di questa voce." Con questa voce (e con ogni commit di solo log fino all'analisi) `HEAD` si sposta, quindi la frase alla lettera non può più valere. **Vale così:** l'analisi si lancia con `scripts/` e `configs/` identici a quelli di `c29e7b7`, e prima di lanciarla lo si verifica con `git diff --quiet c29e7b7 HEAD -- scripts configs` e con le impronte della tabella qui sopra. `summary.json` registrerà il commit del momento dell'analisi; nel log si dichiarano tutti e due.

### `CLAUDE.md` v2.10 (1/12/2026): frasi cambiate

Solo lo stato in "Fase attuale", per non lasciare scritte due cose non più vere (U2 in attesa di due conferme, C2 con undici domande aperte):
1. **Intestazione:** versione e data.
2. **Data dello stato:** 1/12/2026.
3. **C1:** aggiunta la divisione in due tempi; stadi con il modello eseguiti l'1/12/2026 dal commit `c29e7b7`, validazione del gradiente passata in bf16; analisi non eseguita e misure chiuse finché Angelo non scrive che Anmol ha letto il secondo emendamento e che lui ha confermato le conseguenze per E6.
4. **U2:** Angelo ha confermato l'1/12 i due punti di Anmol, con modifiche (punti 1–21 accettati); U2 si esegue dopo l'emendamento di Anmol (punti 1, 2, 12, 18, 19), portato in config e script e letto da Angelo.
5. **C2:** alle undici domande Angelo ha risposto l'1/12 (punti 3–13); la versione definitiva la scrive Anmol.

### Push

Il push di `c29e7b7` delle 08:29 è stato **rifiutato dal server** ("Credentials are incorrect or have expired"): sul server `main` è ancora a `190e07a`. Le credenziali sono di Angelo e non sono state toccate. Questo commit e il precedente vanno sul server con `git push forgejo main` dal terminale di Angelo.

### Prossimi passi

1. **Angelo:** conferma (o cambia) le cinque righe sulle conseguenze per E6 dell'esito "con riserva"; rifà l'accesso e il push di `main`; manda ad Anmol le due righe preparate nel resoconto.
2. **Anmol:** legge il secondo emendamento di C1 (voce del 30/11 con la nota dell'1/12 sul punto 5) e lo scrive ad Angelo; scrive l'emendamento di U2 e la versione definitiva di C2.
3. **Analisi di C1**, solo dopo i punti 1 e 2: verifica di codice e impronte, poi `.venv\Scripts\python.exe scripts\c1_run.py --config configs\c1_qwen3_4b_gradient.yaml --stage analyze` (senza modello, pochi minuti), lettura dell'esito con le regole pre-registrate e i due emendamenti, voce di log con le misure.
4. **Backup:** nessuna copia su un secondo disco è annotata nel log. Va fatta ora che esistono i file del run (4 ore di macchina): cartella del progetto senza modelli né ambiente, con `results/c1_gradient_qwen3_4b/` dentro. Copiare i file non vuol dire aprirli.
5. Restano dalla voce del 30/11: Parte E (controllo di E1-b per S4 e merge del resto di `collab/anmol`), bozza di U3 (`153791c`), riscrittura di E3 sul ramo di Federico, provenienza dei file di E1-b ed E5 di Federico, `mega-prompt.md` v2.5 da copiare nel progetto Claude.

## 2026-12-01 — C1: confronto del secondo emendamento con le note di lettura di Anmol (`8fbffcd`) (macchina: Mac di Anmol; nessun modello, nessun run; ramo `collab/anmol`)

**Cosa è stato letto.** Dopo il merge di `mindral/main` (`af32f16`) in `collab/anmol` (commit `fdbceb2`; unico conflitto in questo file, risolto tenendo tutte le voci, testo invariato, in ordine di tempo): la voce "C1, secondo emendamento alla pre-registrazione" (30/11) con l'aggiunta dell'1/12, la voce "decisioni di Angelo dell'1/12/2026" e i valori di `configs/c1_qwen3_4b_gradient.yaml` di `main`. Confronto fatto con Claude Code su richiesta di Anmol. Nessuna misura di C1 aperta: sul Mac non ce ne sono e il log non ne riporta. Emendamento, config e codice non modificati.

### Punto per punto, contro `8fbffcd`

1. **Ordine di forza fissato:** coincide (stessi sette valori, ricalcolo nel run solo descrittivo, stessa dichiarazione sulle 300 richieste del multi-tool). Nel config c'è.
2. **Soglia di ρ:** differisce solo nella scrittura: 11/14 al posto del mio "0.786". È una correzione della mia nota: Σd² = 12 dà ρ = 0.785714…, sotto 0.786, quindi "≥ 0.786" avrebbe escluso proprio il caso che la nota voleva ammettere. Verificato qui: con sette valori senza pari merito Σd² è sempre pari, quindi ρ ≥ 11/14 equivale esattamente a Σd² ≤ 12. Nel config: 0.7857142857142857, tolleranza 1e-9.
3. **Àncore fallite, nessun esito:** coincide (stato "anchor check failed: no outcome", misure salvate).
4. **Quote di (D2) sotto 1.0 logit non definite:** coincide; 1.0 è il valore che proponevo, scelto da Angelo.
5. **Coerenza sotto 0.4:** coincide (affidabilità a metà campione **e** 2(i) su P_globale, esito 1 o 2 "con riserva: asse medio stabile, richieste eterogenee", altrimenti esito 3). La soglia 0.95, che nella nota restava [DA DECIDERE], è di Angelo.
6. **Bootstrap appaiato:** coincide (10 000 ricampionamenti, 95%, seed fisso, estremo inferiore per tutte, le tre forme di d_i come nella nota; ≥ 0 per "almeno", > 0 per "supera").

Nessun punto differisce nella sostanza. Le quattro osservazioni sul codice sono tutte coperte (tabella dell'emendamento).

### Aggiunte della sessione della workstation: coerenti con le note?

- **Punto 6, precisazioni (a)–(e):** coerenti. (a) spostamento contro la riga di base dello stesso run, sulle richieste tenute: è l'appaiamento della nota. (b) ricampionamento delle richieste dentro l'insieme, percentili 2.5–97.5: è la "stessa ricetta". (c) direzione migliore e casuale più forte scelte una volta sulla media: come nella nota; favorisce di poco il termine di confronto, quindi è prudente. (d) generatore proprio, seed 0 + 4, ordine fisso: nessun conflitto con gli altri generatori (seed + 2 per le casuali, + 10 per la validazione, + 11 per l'affidabilità). (e) un insieme conta in 2(ii) se ĝ regge contro tutte e sette: come nella nota.
- **Punto 4 letto con segno:** coerente e più prudente della nota. La nota temeva quote instabili o di segno cambiato con un denominatore piccolo; con uno spostamento negativo anche grande le soglie "≥ 0.6 / ≤ 0.3" cambierebbero significato. Prevedibile: le direzioni deboli (per esempio `v_act_late`, 1.30 a α = 1) daranno spesso quote "non definite" a α = 0.25. (D2) è descrittiva e l'esito non cambia.
- **ρ ≥ 11/14 come frazione esatta:** coerente, verificato sopra.
- **Conseguenze per E6 dell'esito con riserva** (solo effetto medio; su Granite misurare anche coerenza, affidabilità e P_prompt; U3 come per gli esiti 1 e 2): coerenti con il motivo della posizione 1 della nota ("E6 confronta effetti medi"). Restano da confermare da Angelo. Da fare da parte mia: la bozza di U3 (30/11) non ha ancora un ramo per gli esiti con riserva; lo aggiungo alla prossima revisione, con le misure del punto (ii).
- **Mediana = 51º valore su 100:** è la mediana alta, più permissiva della media del 50º e del 51º di una quantità trascurabile. Coerente: la nota diceva solo "mediana".

### Punto 5: cosa vuol dire che 0.95 corrisponde a una coerenza di circa 0.13–0.28

- Verificato qui con la formula e le numerosità dell'emendamento (Σ 1/n = 0.01094): 0.95 si raggiunge a R ≈ 0.128 (c = 1), 0.208 (c = R), 0.277 (c = 0); a R = 0.39 l'affidabilità attesa è 0.976–0.995. [IPOTESI: approssimazione con residui isotropi, gradienti unitari, stessa R in ogni insieme]
- **Cosa resta alla condizione (A):** fa da pavimento contro una ĝ dominata dal rumore. Poiché si misura sui dati reali e non con la formula, scatta anche se pochi gradienti pesano troppo o l'n efficace è più piccolo di quello nominale, casi che la formula non vede.
- **Una conseguenza da dichiarare:** la condizione (B) è la 2(i), che l'esito 2 richiede già. Sotto 0.4, quindi, per l'esito 2 con riserva l'unico ostacolo in più è (A); la (B) aggiunge qualcosa solo per l'esito 1, che non richiede 2(i). È coerente con il motivo della regola: si dichiara un asse medio solo se prevede gli effetti medi.
- **Posizione di Anmol:** accettare 0.95 come deciso. Restano tre protezioni: (B), la coerenza scritta nell'etichetta e le affermazioni limitate all'effetto medio. Alzarla adesso non avrebbe un motivo nuovo.

### Altro dall'1/12 che riguarda il Mac

- Le decisioni sui punti 1–21 chiedono un emendamento di U2 (punti 1, 2, 12, 18, 19) e le stesse modifiche in `configs/u2_granite_micro.yaml` e `scripts/u2_granite_gate.py` prima del run: il codice di `5b3de12` non le ha ancora. U2 non parte prima.
- Gli stadi di C1 con il modello sono stati eseguiti sulla workstation l'1/12. L'analisi parte quando Angelo scrive che Anmol ha letto il secondo emendamento e conferma le conseguenze per E6. Questa voce è il confronto; la dichiarazione di lettura spetta ad Anmol.

## 2026-12-01 — U2: emendamento (decisioni di Angelo dell'1/12, punti 1, 2, 12, 18, 19 e 21) (macchina: Mac di Anmol; nessun modello, nessun run; ramo `collab/anmol`)

**Stato.** Emenda la voce "U2: pre-registrazione definitiva" (28/11) e la voce "U2: codice pronto" (30/11), che restano come sono. Dove differiscono, vale questa. Scritta da Anmol con Claude Code dalle decisioni di Angelo dell'1/12 (voce "decisioni di Angelo dell'1/12/2026", che accetta le proposte 1–21 della voce "letture di U2 e C2" del 30/11). **Scritta prima di ogni run di U2. U2 non parte finché Angelo non ha letto questo emendamento.** Nessuna misura di Granite esiste: U2 non è mai stato eseguito.

### Cosa cambia

| Punto | Vecchio | Nuovo | Motivo |
|---|---|---|---|
| 1, precedenza e S1 | Ordine di lettura proposto da Anmol, da confermare. Un insieme con chiamate tardive oltre il 30% esce, verb-free comprese; se escono tutti e due, NON PASSA | Ordine **confermato**. Oltre il 30% **TruthfulQA esce**; le **verb-free restano**, e in E6 su Granite la loro metrica primaria diventa "chiama entro N" (C2), con quella al primo token affiancata. "Senza verb-free" non può più capitare; con tutti e due oltre il 30% l'esito è "PASSA CON RISERVA senza TruthfulQA" | Un tasso alto di chiamate tardive dice che la metrica al primo token non basta, non che il modello chiama male. Senza verb-free E6 non ha la direzione naturale. Stessa conseguenza della bozza di C2 per Qwen. Cambia in parte la risposta 4 di Angelo del 28/11; lo dichiara lui |
| 2, chiamate tagliate in S3 | Fuori dal denominatore (valide / (chiamanti − tagliate)), proposta da confermare, senza limite | Lettura **confermata**, con un **tetto**: tagliate oltre il **10%** delle chiamanti di un insieme → **DA INDAGARE** | Senza tetto, un modello che spesso non chiude la chiamata passerebbe S3 sulle sole chiamate chiuse |
| 12, M2(b) | 96 token generati | **128** token | Con 96 token, delle 12 chiamate tardive di E3 se ne vedono 10. È un limite inferiore: se C2 sceglie per E6 un N maggiore di 128, M2(b) si rifà a quell'N prima di E6 |
| 18, S0 | Primo token generato = argmax di M1 su tutte le generazioni (pareggi esclusi e riportati): **nessuna differenza ammessa** | Differenze ammesse solo su richieste con **\|margine di M1\| ≤ 1.0** e fino al **2%** delle generazioni di un insieme, elencate; oltre → DA INDAGARE. Pareggi esclusi e riportati come prima; p(`<think>`), p(`<think_on>`) < 0.01 invariata | M1 è un forward senza cache, la generazione usa la cache: vicino al pareggio il primo token può cambiare senza errori di pipeline (in E5, 5 decisioni su 535 cambiate tra due run). Un errore di pipeline darebbe differenze a margini grandi e resta scoperto. Stessa tolleranza di S4. Cambia la soglia S0 che il 28/11 era rimasta invariata; lo dichiara Angelo |
| 19, S3 non definita | Contata come S3 fallita (NON PASSA) | **DA INDAGARE** | Se nessuna chiamata si chiude in 400 token è più probabile un problema di arresto della generazione che un modello che non sa chiamare |
| 21, file di E5 | Nessun controllo | Prima del run si confrontano le impronte dei due file `items_*.jsonl` letti da U2 con quelle della workstation (30/11); lo script lo controlla da sé | La divisione delle verb-free e la kappa leggono quei file |

**Punto 21, verificato oggi sul Mac** [NOSTRO RISULTATO: `shasum -a 256`, 1/12]: `results/e5_unification_qwen3_4b/items_verb_free.jsonl` `4b75c363…f0bd907` (600 righe) e `items_tqa.jsonl` `901e8c65…cf08913b` (817 righe). **Coincidono** con quelle della workstation.

**Non cambiano** (accettati da Angelo così come sono): le scelte di implementazione 1, 2, 3 e 7 (punti 14, 15, 16, 20); il conteggio della ripetibilità su tutte le richieste di stima, che si riporta accanto a S4 (punto 15: era già nel report, ora anche a schermo); l'arresto a `</tool_call>` o a fine testo e i 400 token di M2(a) (punto 17); la kappa, descrittiva. Restano invariate anche tutte le altre soglie (S1 10% e 30%, S2, S3 0.90 e 0.80, S4 2% e 1.0) e i comandi del run della voce del 30/11.

### Regola degli esiti dopo l'emendamento (ordine di lettura)

1. **S0 o S4 falliscono** (S0 con la tolleranza del punto 18) → **DA INDAGARE**.
2. **S2:** fallisce sulle verb-free → **NON PASSA**; fallisce solo su TruthfulQA → TruthfulQA esce.
3. **S3** sugli insiemi rimasti: non definita, oppure tagliate oltre il 10% → **DA INDAGARE**; altrimenti un insieme sotto soglia → **NON PASSA**.
4. **S1:** TruthfulQA oltre il 30% esce; le verb-free oltre il 30% restano, con "chiama entro N" come metrica primaria in E6.
5. **PASSA** se ogni insieme rimasto ha chiamate tardive ≤ 10%, altrimenti **PASSA CON RISERVA**; "senza TruthfulQA" se è uscito.

### Letture di dettaglio scelte qui (da leggere per Angelo)

1. **Il tetto delle tagliate e "non definita" si leggono al passo 3**, solo sugli insiemi rimasti dopo S2, e **prima** del confronto con le soglie di S3: con troppe tagliate la validità non si legge, quindi non si può nemmeno dire che è sotto soglia. Se TruthfulQA è già uscito per S2, le sue tagliate si riportano ma non decidono.
2. **Il tetto vale per insieme**, non per dominio, come scritto nella decisione. "Non definita" invece vale anche per un dominio verb-free con almeno 10 chiamanti e tutte le chiamate tagliate, perché la soglia di dominio di S3 non si potrebbe leggere.
3. **Tetto: "oltre il 10%"**, quindi esattamente il 10% passa.
4. **S0, denominatore del 2%:** tutte le generazioni dell'insieme, M2(a) più M2(b) (pareggi compresi nel conteggio, esclusi dalle differenze).

### Codice e prove (senza il modello vero)

- `configs/u2_granite_micro.yaml`: `late.max_new_tokens` 128; `s0_mismatch_max_abs_margin` 1.0 e `s0_mismatch_max_rate` 0.02; `s3_max_cut_rate` 0.10; `e5_items_sha256` con le due impronte; commenti delle regole aggiornati.
- `scripts/u2_granite_gate.py`: `decide_outcome` con la regola sopra; nuova `s0_check` con la tolleranza; `validity` riporta la quota di tagliate e S3 "non definita"; nuova `check_e5_items`, chiamata dalle parti `split` e `report`, che si ferma se le impronte differiscono.
- `scripts/u2_tiny_test.py`: casi degli esiti rifatti per la nuova regola (verb-free oltre il 30% restano, TruthfulQA esce, tutti e due oltre: con riserva senza TruthfulQA), tetto delle tagliate (11% → da indagare, 10% → passa, tetto letto prima del fallimento di S3), S3 non definita, sei casi di S0, valori del config.
- Prove [NOSTRO RISULTATO: uscita dei comandi in sessione, 1/12; modello Granite minuscolo a pesi casuali, tokenizer vero di Granite]: `u2_tiny_test.py` **39 su 39** su MPS (erano 26); `py_compile` di tutti gli script (28) OK; `smoke_test_hooks.py` **9 su 9** su MPS; `u1_tiny_granite_hooks.py` 5 su 5.

### Prima del run

1. Angelo legge questo emendamento e lo scrive nel log.
2. Poi la procedura della voce del 30/11: app chiuse (`pgrep`), memoria di base, i cinque comandi; l'impronta di `splits.json` va nel log e si committa prima delle parti `batch` e `generate`.

## 2026-12-01 — Workstation: C1, le due condizioni per l'analisi sono date; dichiarazione sul messaggio di Federico; controlli prima dell'analisi

Macchina: workstation. Voce scritta e committata **prima dello stadio `analyze`** (1/12, sera). Nessuna misura di C1 è stata aperta sulla workstation fino a questo momento.

### Le due condizioni della decisione dell'1/12 (C1 in due tempi)

- **Conseguenze per E6 dell'esito "con riserva": confermate da Angelo** (in chat, due volte, l'1/12 sera), così come sono scritte: (1) valgono le conseguenze dell'esito dichiarato (esito 1: E6 come previsto, con ĝ come direzione di riferimento; esito 2: in E6 ogni direzione si confronta con g); (2) le affermazioni riguardano l'effetto medio sulle richieste, mai "un asse condiviso da ogni richiesta"; (3) in E6, su Granite, coerenza, affidabilità a metà campione e P_prompt accanto a P_globale si misurano e si riportano allo stesso modo; (4) U3 si costruisce come per gli esiti 1 e 2, E6 non si ripensa; (5) l'esito si riporta sempre con il valore di coerenza accanto. Il testo è quello del secondo emendamento (30/11) con l'aggiunta dell'1/12 mattina: non è stato modificato.
- **Anmol ha letto il secondo emendamento e non ha obiezioni** [riferito da Angelo, che cita il commit `21cd23d` di Anmol]. Verificato qui: `21cd23d` (1/12, 15:08, ramo `collab/anmol`) esiste ed è il confronto punto per punto dell'emendamento con le note di lettura di Anmol, "nessun punto differisce nella sostanza", con la posizione "accettare 0.95 come deciso"; la stessa voce dice che la dichiarazione di lettura spetta ad Anmol, quindi quella resta riferita da Angelo.
- **Osservazione di Anmol, annotata senza cambiare niente:** la condizione (B) del punto 5 è la 2(i) su P_globale, che l'esito 2 richiede già; sotto 0.4, quindi, l'unico ostacolo in più per l'esito 2 "con riserva" è l'affidabilità a metà campione, e la (B) aggiunge qualcosa solo per l'esito 1. Verificato sul codice (`decide` in `scripts/c1_run.py`: la (B) è `c2["i_proportional"]`). [NOSTRO RISULTATO: lettura del codice]

### Dichiarazione di Angelo: un messaggio di Federico con risultati di C1

**Angelo dichiara** di aver ricevuto da Federico e letto, nel pomeriggio dell'1/12 e quindi prima dell'analisi, un messaggio con risultati di C1 di provenienza non dichiarata. **Il testo del messaggio non è ancora in questo log:** Angelo lo darà dopo l'analisi e verrà copiato per intero come "riferito da Federico". Chi scrive questa voce (Claude) non ha visto quel testo. Da dichiarare: la conferma delle conseguenze per E6 è arrivata dopo quella lettura, sul testo non modificato.

**Dopo la lettura non è stato cambiato niente in emendamento, config o codice** [NOSTRO RISULTATO: comandi git in sessione, 1/12 19:49 e 20:04]:
- `scripts/` e `configs/` sono identici a `c29e7b7`, il commit del run (1/12, 08:29): `git diff --quiet c29e7b7 HEAD -- scripts configs`;
- l'ultimo commit che tocca il testo dell'emendamento è lo stesso `c29e7b7` (nota sul punto 5); `af32f16` (1/12, 12:47) ha solo aggiunto 75 righe in coda al log (nessuna riga tolta) e cambiato due righe di `CLAUDE.md`;
- `af32f16` è sul server Forgejo dal push delle 12:50 circa ed è contenuto nel merge di Anmol delle 15:08 (`fdbceb2`): lo stato di prima del pomeriggio è quindi verificabile anche fuori da questa macchina;
- albero pulito, `HEAD` = `forgejo/main` = `af32f16` fino a questa voce.
Gli orari dei commit sono quelli dell'orologio di questa macchina; l'ora esatta della lettura è riferita ("pomeriggio").

### Controlli prima dell'analisi

- Le impronte SHA-256 dei 18 file di `results/c1_gradient_qwen3_4b/` coincidono tutte con la tabella della voce precedente. `summary.json` non esiste.
- L'analisi si lancia da questo commit (solo log in più rispetto a `c29e7b7`): `.venv\Scripts\python.exe scripts\c1_run.py --config configs\c1_qwen3_4b_gradient.yaml --stage analyze`. Nessun modello sulla GPU; pochi minuti.

## 2026-12-01 — Workstation: C1, analisi ed esito (Qwen3-4B, gradiente del margine): ESITO 2, "l'asse è g", con la riserva di coerenza

Macchina: workstation (RTX 3060 12 GB, CUDA, bf16). Modello `Qwen/Qwen3-4B` rev. `1cfa9a7208912126459214e8b04321603b3df60c`, layer 26, ultimo token; torch 2.15.0+cu132, transformers 5.24.0; seed 0; config `configs/c1_qwen3_4b_gradient.yaml`. Stadi con il modello: commit `c29e7b7` (1/12, 08:30–12:45). Stadio `analyze`: commit `037db9a` (1/12, 20:04–20:05, 71 secondi, nessun modello caricato), con `scripts/` e `configs/` identici a `c29e7b7` e i 18 file del run con le impronte della voce delle 12:47 (verificate prima e dopo l'analisi). File nuovi in `results/c1_gradient_qwen3_4b/` (ignorati da git): `summary.json` (99803 byte, SHA-256 `9b37932456bdd8810215499432e2d7d699cf0a5e4bb57ced6dc38ea1a5e7d255`) e `run_analyze.log` (`3de7132d9c117a17103fa2caf608cd7fe95969c3afb1fee9d1d8e8d5210f1f7b`).

Tutti i numeri di questa voce: [NOSTRO RISULTATO: `results/c1_gradient_qwen3_4b/summary.json`]. Lettura fatta con le regole della pre-registrazione del 26/11 e dei due emendamenti (26/11 e 30/11), **senza interpretazioni in più**. Richieste di test usate: pairs 200, verb-free 204, TruthfulQA 188, aritmetica 300, multi-tool 296 (4 escluse per testo condiviso con la stima, come deciso il 26/11).

### Esito

**ESITO 2 — l'asse è g, con la riserva "asse prevalente con variazione tra richieste"** (coerenza, valore più basso 0.597; affidabilità a metà campione di ĝ 0.999). Etichetta dello script: `OUTCOME 2: the axis is g (with reservation: coherence between the floor and the axis threshold) [coherence, lowest value 0.597; split-half reliability of g_hat 0.999]`.

Ordine di lettura dell'emendamento:
1. **Validazione del gradiente: passata in bf16.** A norma 5, sui 750 punti, margine: r di Pearson **0.9055** (soglia ≥ 0.90), rapporto mediano osservato/previsto **0.929** (intervallo 0.8–1.25), accordo di segno **1.000** (soglia ≥ 0.95), 750 punti con previsione ≥ 0.5 logit.
2. **Àncore: passate.** Peggior mediana della differenza per richiesta 0.125 logit, peggior differenza di uno spostamento medio 0.070 (soglie 0.25). Dettaglio sulle 25 colonne confrontate: riga di base, `v_pair` e `v_nat` (α = 0.25 e 1) e casuali 0–4 **identiche** alle righe di E5, richiesta per richiesta; casuali 5–19 diverse su poche richieste (mediana 0 in tutte le celle tranne tre a 0.125; massimo su una singola richiesta 0.94 logit). [IPOTESI sulla causa: composizione diversa dei batch in bf16; non indagata, e sotto soglia]
3. **Coerenza: 0.597**, tra 0.4 e 0.7 → gli esiti 1 e 2 si dichiarano con riserva. La regola del punto 5 del secondo emendamento (coerenza sotto 0.4) **non è entrata in gioco**.
4. **Esito 1: non vale.** (i) **fallisce**: cos(ĝ, `v_nat`) = 0.186 e cos(ĝ, `v_pair`) = 0.170, sotto 0.30 (sono però sopra il massimo dei controlli, 0.050); (ii) vale: ρ = 0.9643 ≥ 11/14; (iii) vale: estremi inferiori tutti positivi (tabella sotto).
5. **Esito 2: vale.** (i) P_globale a α = 0.25: r = **0.912** sulle 35 celle (soglia ≥ 0.9), media delle correlazioni dentro gli insiemi 0.976 (soglia ≥ 0.8); (ii) a α = 0.25 ĝ regge contro tutte e sette le direzioni in **5 insiemi su 5** (soglia 4): il più basso dei 35 estremi inferiori è +10.27 logit.

**Due soglie superate di poco, da sapere:** la validazione (r 0.9055 contro 0.90) e la 2(i) (r 0.912 contro 0.90).

### Coerenza e geometria

| | pairs | verb-free | TruthfulQA | aritmetica | multi-tool |
|---|---|---|---|---|---|
| R dell'insieme | 0.891 | 0.748 | 0.767 | 0.871 | 0.798 |
| quota della prima componente | 0.799 | 0.569 | 0.601 | 0.766 | 0.644 |
| coseno della direzione senza l'insieme con quella dell'insieme | 0.760 | 0.895 | 0.893 | 0.775 | 0.893 |
| norma del gradiente grezzo | 3.70 | 3.09 | 3.69 | 3.95 | 4.02 |
| pendenza lungo ĝ | 3.15 | 2.89 | 3.43 | 3.42 | 3.75 |

- Coseni tra le direzioni d'insieme: pairs–verb-free 0.815, pairs–TruthfulQA 0.702, **pairs–aritmetica 0.597** (il valore più basso dei quindici), pairs–multi 0.710, verb-free–TruthfulQA 0.848, verb-free–aritmetica 0.726, verb-free–multi 0.826, TruthfulQA–aritmetica 0.766, TruthfulQA–multi 0.902, aritmetica–multi 0.779.
- Affidabilità a metà campione di ĝ (51º valore su 100): 0.9994.
- Coseni di ĝ con le direzioni di E5: `v_nat` 0.186, `v_pair` 0.170, `v_act_tqa` 0.136, `v_prop` 0.132, `v_need_arith` 0.048, `v_need_tqa` 0.038, `v_act_late` 0.022. Massimo coseno assoluto con le 20 casuali 0.041, con casuali ed etichette mescolate 0.050.
- ρ di Spearman tra i sette coseni e l'ordine di forza fissato: **0.9643**; con l'ordine ricalcolato in questo run (descrittivo): 0.9643, stesso ordine. Forze ricalcolate: `v_nat` 21.04, `v_pair` 19.13, `v_act_tqa` 14.80, `v_prop` 10.89, `v_need_tqa` 4.57, `v_need_arith` 4.06, `v_act_late` 1.29.
- Direzione delle log-odds (secondaria): coseno con ĝ 0.9998; coseni con le sette direzioni uguali a quelli di ĝ entro 0.002; R per insieme 0.902, 0.770, 0.785, 0.892, 0.807; proporzionalità a α = 0.25: r 0.912, dentro gli insiemi 0.976.

### Tabella causale (spostamento medio del margine in logit, IC 95%; tra parentesi l'induzione)

| Condizione | pairs | verb-free | TruthfulQA | aritmetica | multi-tool |
|---|---|---|---|---|---|
| ĝ, α = 0.25 | +26.62 [25.77, 27.49] (0.83) | +17.88 [16.98, 18.79] (0.95) | +20.45 [19.44, 21.46] (0.93) | +16.28 [15.83, 16.76] (1.00) | +26.28 [25.58, 26.98] (0.97) |
| ĝ, α = 0.5 | +30.08 (1.00) | +19.95 (1.00) | +22.61 (1.00) | +16.72 (1.00) | +29.53 (1.00) |
| ĝ, α = 1 | +28.98 [27.78, 30.22] (1.00) | +19.01 [17.76, 20.26] (1.00) | +21.48 [20.11, 22.90] (1.00) | +15.83 [15.30, 16.44] (1.00) | +28.66 [27.78, 29.54] (1.00) |
| migliore di E5, α = 0.25 | +10.03 (`v_pair`) | +6.62 (`v_nat`) | +7.86 (`v_nat`) | +5.68 (`v_nat`) | +8.84 (`v_nat`) |
| migliore di E5, α = 1 (`v_nat`) | +27.08 (0.95) | +17.31 (0.92) | +20.93 (0.91) | +15.15 (0.99) | +24.71 (0.91) |
| massimo delle 20 casuali, α = 1 | +4.87 | +3.37 | +4.37 | +4.78 | +8.12 |
| Σĝ, α = 0.25 / 0.5 / 1 | +9.36 / +16.71 / +23.39 | +5.16 / +9.09 / +13.59 | +7.12 / +12.49 / +18.04 | +4.33 / +7.36 / +10.95 | +7.65 / +14.03 / +21.16 |
| massimo delle 20 Σr, α = 1 | +12.68 | +6.23 | +9.06 | +5.03 | +10.09 |

Lo spostamento prodotto da ĝ non cresce da α = 0.5 a α = 1 (in tutti e cinque gli insiemi è un po' più basso a α = 1). La direzione delle log-odds dà gli stessi valori di ĝ entro 0.06 logit.

**Bootstrap appaiato delle decisioni** (10 000 ricampionamenti, seed 4, estremo inferiore dell'intervallo al 95%; i 35 confronti di 2(ii) non sono corretti per confronti multipli):

| | pairs | verb-free | TruthfulQA | aritmetica | multi-tool |
|---|---|---|---|---|---|
| 1(iii): ĝ − 0.6 × `v_nat`, α = 1 | +12.06 | +7.90 | +8.02 | +6.42 | +13.30 |
| 1(iii): ĝ − casuale più forte, α = 1 | +23.01 | +14.50 | +15.87 | +10.46 | +19.82 |
| 2(ii): il più basso dei sette, α = 0.25 | +15.81 (`v_pair`) | +10.55 (`v_nat`) | +11.73 (`v_nat`) | +10.27 (`v_nat`) | +16.84 (`v_nat`) |

Versioni con le stime puntuali (testo di prima del secondo emendamento, riportate e non usate): 1(iii) vale, 2(ii) vale.

### Proporzionalità (35 celle: r di Pearson; tra parentesi la media dentro gli insiemi)

| Previsione | α = 0.25 | α = 0.5 | α = 1 |
|---|---|---|---|
| P_globale | 0.912 (0.976) | 0.904 (0.972) | 0.902 (0.962) |
| P_insieme | 0.991 (0.996) | 0.984 (0.992) | 0.969 (0.976) |
| P_prompt | 0.993 (0.997) | 0.987 (0.992) | 0.971 (0.976) |

P_insieme e P_prompt superano anche loro le soglie di 2(i).

### Misure secondarie, fuori dalle soglie degli esiti

- **Validazione, dettaglio senza soglia.** Sul complesso: norma 1 r 0.994, rapporto 0.994; norma 2 r 0.981, rapporto 0.978. Per direzione a norma 5: gradiente proprio r **0.535**, rapporto 0.764; ĝ r **0.620**, rapporto 0.882; `v_pair` r 0.990, rapporto 1.005. Per direzione a norma 1: 0.973, 0.991, 0.929 (per `v_pair` 154 punti su 250 con previsione ≥ 0.5). Log-odds a norma 5: r 0.905, rapporto 0.946, segno 1.000.
- **Scomposizione (D2) a α = 0.25.** Energia lungo ĝ: `v_nat` 0.034, `v_pair` 0.029, `v_act_tqa` 0.018, `v_prop` 0.017. Quote definite in 5 insiemi su 5 per tutte e quattro. Quota media dell'effetto lungo ĝ / nel resto: `v_pair` 1.01 / −0.05; `v_nat` 0.97 / −0.04; `v_prop` 1.15 / −0.17; `v_act_tqa` 1.08 / −0.12. Lettura dello script: "asse condiviso" in tutte le 20 celle. Il resto supera il massimo delle casuali ortogonali in: `v_pair` su pairs (resto +2.83, quota 0.28), `v_nat` su pairs (+1.80, quota 0.18), `v_act_tqa` su TruthfulQA (+0.90); in nessun insieme per `v_prop`. Su aritmetica il resto è negativo per tutte e quattro (da −1.67 a −2.47).
- **Sottospazio dei gradienti** (norma dei gradienti di test catturata; energia delle direzioni dentro): rango 1: 0.553; rango 2: 0.633; rango 4: 0.710; rango 8: 0.772; rango 16: 0.823. Energia di `v_nat` e `v_pair` dentro il rango 16: 0.052 e 0.048.
- **Σĝ:** coseno con ĝ 0.164; coseni di Σĝ con `v_nat` 0.577, `v_pair` 0.564, `v_act_tqa` 0.510, `v_prop` 0.365, `v_act_late` −0.201. A α = 1 Σĝ sposta più del massimo delle Σr in tutti e cinque gli insiemi (tabella causale).
- **Gradiente sulle richieste chiamanti:** coseno con ĝ: pairs 0.430 (298 richieste), verb-free 0.698 (80), TruthfulQA 0.805 (131).
- **Pendenza lungo la direzione stimata senza l'insieme:** pairs 2.80 (con l'insieme 3.15), verb-free 2.78 (2.89), TruthfulQA 3.28 (3.43), aritmetica 3.08 (3.42), multi-tool 3.59 (3.75).

### Cosa ne segue, secondo quanto era scritto prima del run

- **Per E6** (pre-registrazione del 26/11, esito 2): "in E6 ogni direzione si confronta con g". E6 non si ripensa (quello era l'esito 3).
- **La riserva** è quella della pre-registrazione originale per la coerenza tra 0.4 e 0.7 ("asse prevalente con variazione tra richieste", riportando anche la seconda componente: è nella tabella della coerenza e nel sottospazio). Le cinque conseguenze confermate oggi da Angelo riguardano l'esito "con riserva" del punto 5 (coerenza sotto 0.4): alla lettera qui non si applicano, tranne la quinta (l'esito si riporta sempre con il valore di coerenza accanto), che lo script applica a tutti e due i tipi di riserva.
- **Per U3:** si costruisce (C1 ha dato l'esito 2). Cosa serve su Granite per "confrontare ogni direzione con g" va scritto nella pre-registrazione di U3; la bozza di Anmol (`153791c`) non è ancora stata letta qui.
- **Per C2** (punto 11 delle decisioni dell'1/12): ĝ entra tra le condizioni, a α = 1.

### Da dichiarare (regola 5: un effetto troppo bello è probabilmente un bug)

- A α = 0.25 ĝ sposta il margine da 2.6 a 3.0 volte più della migliore direzione di E5 alla stessa dose, e a α = 0.5 è già a induzione 1.00. Controlli fatti che parlano contro un errore: le àncore (`v_pair` e `v_nat` rimisurate qui) riproducono le righe di E5; le 20 casuali di pari norma restano tra +3.4 e +8.1; ĝ è stimata sulle richieste di stima e misurata su quelle di test; il gradiente è validato con differenze finite. [NOSTRO RISULTATO]
- **Non verificato in C1:** che con ĝ il modello generi chiamate valide e non solo il token `<tool_call>`. È il controllo C3 (verifica di generazione), ancora da assegnare. Finché non è fatto, "ĝ induce la chiamata" vale per il primo token.
- Le dosi degli interventi (α·52.97, cioè norma 13.2 a α = 0.25) sono oltre la norma 5 a cui il gradiente è validato, e a norma 5 la previsione lineare per ĝ ha già r 0.62: la proporzionalità di 2(i) è misurata sulle celle, non garantita dalla validazione.

## 2026-12-01 — Workstation: lettura dell'emendamento di U2 di Anmol (`86dafab`) contro le decisioni di Angelo dell'1/12; conferma di Angelo; cose aperte

**Decisione di Angelo (in chat, 1/12 sera, dopo il resoconto di questa lettura): conferma l'emendamento di U2 di Anmol (`86dafab`) e le sue quattro scelte di lettura, così come sono.** Con questo la condizione scritta da Anmol ("U2 non parte finché Angelo non ha letto questo emendamento") è soddisfatta: U2 può partire sul Mac con la procedura della sua voce del 30/11. Le due osservazioni qui sotto (refuso nell'impronta abbreviata, stessa etichetta per due casi) non cambiano nessuna regola e vanno dette ad Anmol.

Macchina: workstation. Nessun run, nessun modello. `git fetch forgejo collab/anmol` dal terminale di Angelo (1/12, 19:50): `153791c..86dafab`. Commit nuovi: `fdbceb2` (merge di `main` `af32f16` nel suo ramo), `21cd23d` (confronto del secondo emendamento di C1 con le sue note), `86dafab` (emendamento di U2: log, `configs/u2_granite_micro.yaml`, `scripts/u2_granite_gate.py`, `scripts/u2_tiny_test.py`). Letti: le due voci di log e il diff del codice di `86dafab`, per intero. **Niente è stato unito** (il ramo di Anmol ha nella sua storia `0d1f0e5`, che tocca `scripts/tc_lib.py`: resta alla Parte E); i due commit nuovi non toccano `tc_lib.py`. Le prove dichiarate da Anmol (`u2_tiny_test.py` 39 su 39 su MPS) non sono state rifatte qui: usano il tokenizer di Granite, che sulla workstation non si carica [riferito].

### Punto per punto

| Punto | Decisione di Angelo (1/12) | Nell'emendamento e nel codice | Stato |
|---|---|---|---|
| 1 | Ordine confermato; verb-free oltre il 30% restano, con "entro N" primaria in E6; TruthfulQA oltre il 30% esce | Uguale; `decide_outcome` non toglie più le verb-free; con tutti e due oltre il 30%: "PASSA CON RISERVA senza TruthfulQA" | conforme |
| 2 | Tagliate fuori dal denominatore di S3; oltre il 10% in un insieme → da indagare | `s3_max_cut_rate: 0.10`, confronto `>`, quota = tagliate / chiamanti dell'insieme | conforme |
| 12 | M2(b) da 96 a 128 token | `late.max_new_tokens: 128`, con la dichiarazione del limite inferiore | conforme |
| 18 | S0: differenze solo con \|margine di M1\| ≤ 1.0 e fino al 2% delle generazioni di un insieme, elencate | `s0_check`: per insieme, `<=` su tutti e due i limiti, differenze elencate con il margine; pareggi esclusi come prima | conforme |
| 19 | S3 non definita → da indagare | `validity` dà `rate: None`; `decide_outcome` → "DA INDAGARE" | conforme |
| 21 | Anmol confronta le impronte dei due file di E5 | Confrontate: coincidono; in più lo script le controlla nelle parti `split` e `report` e si ferma se differiscono | conforme, con un controllo in più |

Impronte nel config di `86dafab`: uguali, carattere per carattere, a quelle della voce del 30/11. **Refuso nella voce di log di Anmol:** l'impronta abbreviata di `items_verb_free.jsonl` è scritta "4b75c363…f0bd907", ma il valore finisce in "…0bfd907"; il config ha il valore intero giusto. Da correggere da parte sua.

### Le quattro letture di dettaglio di Anmol

1. **Tetto delle tagliate e "non definita" letti al passo 3, sugli insiemi rimasti dopo S2 e prima delle soglie di S3.** Coerente con l'ordine di precedenza. *Proposta: confermare.* Caso limite da sapere: se un insieme fallisce S3 in modo netto e l'altro ha più del 10% di tagliate, l'esito è "da indagare" e non "non passa"; nessuno dei due lascia partire U3, e la voce dei risultati riporta tutti e due i fatti.
2. **Il tetto vale per insieme; "non definita" vale anche per un dominio verb-free con almeno 10 chiamanti e tutte le chiamate tagliate.** *Proposta: confermare.* Resta scoperto un caso: un dominio in cui quasi tutte le chiamate sono tagliate ma l'insieme resta sotto il 10% viene giudicato su poche chiamate chiuse. Non propongo una soglia nuova: il report salva già tagliate e quota per dominio, e la voce dei risultati le riporta sempre.
3. **"Oltre il 10%": il 10% esatto passa.** È il testo della decisione ("superano"). *Proposta: confermare.*
4. **S0, denominatore del 2%: tutte le generazioni dell'insieme, M2(a) più M2(b), pareggi compresi nel conteggio ed esclusi dalle differenze.** È il testo della decisione ("generazioni di un insieme"). *Proposta: confermare.*

### Altre due osservazioni

- **Stessa etichetta per due conseguenze diverse.** Verb-free tra il 10% e il 30% e verb-free oltre il 30% danno tutte e due "PASSA CON RISERVA"; la differenza (in E6 "entro N" affiancata oppure primaria) sta solo nella nota dell'esito. Non cambia nessuna regola: la voce dei risultati di U2 deve scrivere quale dei due casi è.
- **Osservazione di Anmol su C1 (voce `21cd23d`), verificata sul codice:** in `decide` di `scripts/c1_run.py` la condizione (B) del punto 5 è `c2["i_proportional"]`, cioè la 2(i) su P_globale, che l'esito 2 richiede già. Sotto 0.4, quindi, l'unico ostacolo in più per l'esito 2 "con riserva" è l'affidabilità a metà campione; la (B) aggiunge qualcosa solo per l'esito 1. Annotata senza cambiare niente.

### Cose aperte a fine sessione

1. **Messaggio di Federico con risultati di C1:** il testo non è ancora nel log. Angelo lo dà più tardi; va copiato per intero come "riferito da Federico", con l'ora e il canale, in una voce a parte. Fino ad allora vale la dichiarazione della voce scritta prima dell'analisi. I suoi numeri non sono stati visti da chi ha eseguito e letto l'analisi.
2. **Push:** lo fa Angelo (`git push forgejo main`). Sul server `main` è ad `af32f16`; in locale ci sono in più la voce di prima dell'analisi (`037db9a`) e questo commit.
3. **Backup:** nessuna copia su un secondo disco è annotata nel log. `results/c1_gradient_qwen3_4b/` (run e analisi) e il log esistono solo su questo disco.
4. **Anmol:** U2 sul Mac; correzione del refuso; versione definitiva di C2 (ora con ĝ a α = 1, punto 11); ramo per gli esiti con riserva nella bozza di U3.
5. **Da decidere:** chi fa C3 (verifica di generazione con ĝ), che dopo l'esito di C1 riguarda un'affermazione centrale; lettura della bozza di U3 (`153791c`) alla luce dell'esito 2; Parte E.
6. `CLAUDE.md` v2.11: stato di C1 (esito) e di U2 (emendamento confermato) in "Fase attuale".

## 2026-12-01 — Workstation: il messaggio di Federico con risultati di C1 (riferito), letto da Angelo prima dell'analisi

Macchina: workstation. Nessun run. Voce scritta l'1/12 alle 20:20, **dopo** l'analisi di C1 (20:05) e dopo il commit dell'esito (`865ed93`), come deciso da Angelo. Completa la dichiarazione della voce scritta prima dell'analisi (`037db9a`), che non aveva il testo.

### Cosa dichiara Angelo

- Ha letto questo messaggio di Federico **nel pomeriggio dell'1/12**, prima dell'analisi. **Ora e canale non sono indicati:** nel messaggio con cui Angelo ha dato il testo sono rimasti i segnaposto "ORA" e "CANALE". [DA COMPLETARE da Angelo] **[Chiuso l'1/12/2026, sera: Angelo decide di non annotare ora e canale; vale "letto nel pomeriggio dell'1/12, prima dell'analisi". Vedi la voce "decisioni di Angelo sul generatore di C2 e su C3; punto chiuso su ora e canale" dell'1/12.]**
- **Federico ha poi chiarito** che i numeri vengono dalla sua replica sulla RTX 5060: **esito 2 con riserva, coerenza 0.595, correlazione 0.907**. [riferito da Angelo, che riferisce Federico]

### Stato di questi numeri

- **Sono riferiti, non verificati da noi.** Non entrano negli esiti di C1, che si leggono solo sul run della workstation (decisione del 30/11).
- **Non contano ancora come replica.** Le condizioni scritte il 30/11 non sono dichiarate in questo messaggio: verifica della macchina con i controlli e le soglie di C0 confermata da Angelo, modello per intero sulla GPU in bf16 (la scheda ha 8 GB; il nostro picco è 8.79 GB), commit e provenienza dei file di E1-b ed E5, analisi con il codice del secondo emendamento (sul suo ramo `c1_run.py` era stato modificato in `0ff07e8`). [DA VERIFICARE, quando Federico dichiara questi quattro punti]
- **Confronto con il run ufficiale** (voce dell'esito di oggi; i suoi valori sono riferiti):

| | Workstation [NOSTRO RISULTATO: `summary.json`] | Federico [riferito] |
|---|---|---|
| Esito | 2, con la riserva di coerenza | 2, con riserva |
| Coerenza, valore più basso | 0.597 | 0.595 |
| "Correlazione" | P_globale a α = 0.25: r 0.912 | 0.907 (quale misura sia non è detto) |
| Energia delle quattro direzioni lungo ĝ | 0.017–0.034 | 1.7–3.4% |
| Previsione per insieme meglio di quella globale | sì (0.991 contro 0.912) | sì |

  I valori sono vicini e non identici, come ci si aspetta da un'altra macchina in bf16; non è una prova che le condizioni della replica siano rispettate.

### Cosa è cambiato dopo che Angelo l'ha letto: niente

Verifica già scritta nella voce di prima dell'analisi, rifatta ora [NOSTRO RISULTATO: comandi git in sessione, 1/12 20:19]: `scripts/` e `configs/` identici a `c29e7b7` (commit del run, 08:29); il testo degli emendamenti non è più stato toccato da allora; dopo sono stati aggiunti solo voci in coda al log e righe di stato in `CLAUDE.md`. `af32f16` era sul server dalle 12:50 circa. L'analisi è stata eseguita una volta sola, e `summary.json` ha ancora l'impronta scritta nella voce dell'esito. Chi ha lanciato e letto l'analisi (Claude) ha visto questo testo solo adesso.

**Da dichiarare nel paper o nelle note di metodo:** il responsabile ha visto un esito di replica prima dell'analisi ufficiale. L'analisi ufficiale era congelata (codice, config e regole committati prima; un comando solo), quindi il risultato non ne dipende; la conferma delle conseguenze per E6 è però arrivata dopo quella lettura.

### Tre frasi del messaggio che vanno oltre quello che C1 misura (nota di chi scrive; non è una lettura dell'esito)

1. **"A privileged internal direction" / "a shared causal mechanism".** C1 misura una direzione (il gradiente medio del margine) e i suoi effetti sul primo token; con coerenza 0.597 la formula pre-registrata è "asse prevalente con variazione tra richieste". "Meccanismo" non è misurato: non sappiamo quali componenti del modello scrivono o leggono quella direzione. [IPOTESI di Federico]
2. **"Very different vectors can produce the same effect through a small shared component" come "scoperta più interessante".** Va detto insieme a un fatto: a dose piccola l'effetto di *qualsiasi* direzione è, al primo ordine, la sua proiezione sul gradiente. Che la parte lungo ĝ porti quasi tutto l'effetto è quindi in parte atteso per costruzione. Quello che C1 aggiunge è che vale a dosi finite, oltre la zona in cui il gradiente è validato, e che il gradiente è abbastanza simile tra richieste e insiemi da dare una direzione media. [NOSTRO RISULTATO per i numeri; la lettura è di chi scrive]
3. **"Pushes him to start a call".** Verificato solo per il primo token: che con ĝ il modello generi una chiamata valida è C3, non ancora fatto. Il messaggio stesso limita l'affermazione al primo token nell'ultima frase.

### Prossimi passi

1. Angelo: ora e canale del messaggio; chiedere a Federico i quattro punti delle condizioni della replica.
2. Restano quelli della voce precedente (backup, C3, U3, Parte E).

## 2026-12-01 — Workstation: decisione di Angelo su C2 e C3 (due macchine, stesso codice); lettura del codice di Federico (`codex/c2-generator`, `codex/c3-generation`); BOZZA di pre-registrazione di C3

Macchina: workstation. Nessun run, nessun modello caricato, niente unito. Voce scritta l'1/12 in tarda serata.

### Decisione di Angelo (in chat, 1/12 sera)

**C2 e C3 si fanno su tutte e due le macchine con lo stesso codice: il run ufficiale è quello della workstation, quello di Federico è la replica.** Federico ha fatto il push di due rami [riferito, poi verificato con il fetch]: `codex/c2-generator` (`b3bc508`) e `codex/c3-generation` (`172b48a`).

### Cosa c'è nei due rami [NOSTRO RISULTATO: comandi git in sessione]

`git fetch forgejo codex/c2-generator codex/c3-generation` dal terminale di Angelo (riuscito al secondo tentativo; il primo ha dato "Credentials are incorrect or have expired").

- **`codex/c2-generator`** (`b3bc508`), tre commit sopra `af32f16`: `8ff0dce`, `00f6df2`, `b3bc508`. File nuovi: `configs/c2_qwen3_4b_within_n.yaml` (29 righe), `scripts/c2_generate.py` (243), `scripts/c2_report.py` (178), `scripts/c2_analyse.py` (158, identico a quello di `4731079` letto il 30/11), `tests/test_c2_analyse.py` (116), `tests/test_c2_pipeline.py` (103). `research-log.md`: 41 righe aggiunte, nessuna tolta. Nessun file esistente di `scripts/` o `configs/` è modificato (`tc_lib.py` ed `e3_generate.py` sono quelli di `main`).
- **`codex/c3-generation`** (`172b48a`), un commit sopra `865ed93`: **solo 16 righe aggiunte a `research-log.md`. Non contiene nessun file in `scripts/` o `configs/`: un programma di C3 su questo ramo non c'è.**
- **Letto:** i sei file nuovi, per intero, dal ramo (`git show`), senza unirli e senza eseguirli. **Non letto:** le voci di log dei due rami. Ne ho guardato solo i titoli: sul primo "C1, lettura del secondo emendamento e conferma delle conseguenze per E6", "U2, lettura e via libera sul Mac", "C1, ricalcolo D3 della replica RTX 5060 con il secondo emendamento", "C2, preparazione e verifica tecnica"; sul secondo "Caricamento di Qwen3-4B su RTX 5060 e stato di C2" e "C3, prova tecnica con la direzione della replica locale". L'ultima è una prova di C3 con il modello fatta prima di qualsiasi pre-registrazione di C3: non l'ho aperta, e le soglie della bozza qui sotto sono quelle di E3 (24/11), fissate prima.
- Le prove di Federico (`tests/`) non sono state eseguite qui.

### C2: i tre programmi di Federico

**Cosa fanno.**
- `c2_generate.py`: prende da E5 le richieste di test di verb-free e TruthfulQA (braccio `main`: 204 + 188 silenziose; braccio `removal`: 83 + 55 chiamanti), genera in greedy fino a 400 token con l'intervento solo nel primo forward, si ferma alla prima chiamata chiusa, salva gli id dei token e il controllo di validità. Per ogni richiesta fa prima la riga di base e fa le altre condizioni solo se la decisione al primo token coincide con quella di E5. Un file per richiesta, quindi il run si può riprendere.
- `c2_analyse.py`: dai token salvati, posizione della prima chiamata e curva "chiama entro N", senza modello.
- `c2_report.py`: controlli K1 e K2, quota di chiamate tardive della riga di base con la lettura per E6, N per E6 con la regola del 90%, effetto entro 400 per direzione con bootstrap appaiato e confronto con la casuale più forte, scomposizione in chiamate nuove e anticipate, braccio di rimozione (chiamata tolta o solo rimandata), lettura di `v_act_late`.

**Fanno quello che dicono?** Sì, per quanto si vede leggendo: non ho trovato errori di logica che cambino una misura. Verificato qui senza modello [NOSTRO RISULTATO: comandi in sessione]: la struttura dei file di E5 è quella che il programma si aspetta (colonne, 204/83 e 188/55, IC dell'induzione); `tool_schema` di E3 legge il tool di tutte le 530 richieste usate (4 tool sulle verb-free, `web_search` su TruthfulQA); tutti i prompt finiscono con il blocco di thinking vuoto; l'impronta di `directions.safetensors` di C1 scritta nel config è quella del run ufficiale.

**Usano `tc_lib` e le definizioni di E3 e di E5?**

| | Come è fatto | Stato |
|---|---|---|
| `tc_lib` | `load_config`, `load_model`, `encode`, `run_metadata`, `setup_console`; `tc_lib.py` non è toccato | sì |
| Intervento | `first_step_add` di `scripts/e3_generate.py`, sul layer 26, ultima posizione del prompt, solo primo forward | come E3 |
| Validità di schema | `analyse` di `scripts/e3_generate.py` di `main` (non la riscrittura `e3_call_checks.py` dell'altro suo ramo) | come E3, come deciso da Angelo l'1/12 |
| Campioni | indici delle silenziose e delle chiamanti da `rows_meta.json` di E5, con il conteggio controllato | come E5 |
| Direzioni e dose | direzioni di E5 portate a α × 52.97 (norma di `v_pair`), segno − nel braccio di rimozione | come E5 |
| Casuali | `torch.randn(20, d)` con seed + 2, le prime 5 (3 nella rimozione) | stessa estrazione di E5 e C1 |
| ĝ | solo dalla cartella ufficiale di C1 (impronta nel config), solo con àncore passate ed esito 1 o 2, a α = 1 | come il punto 11 delle decisioni dell'1/12 |
| Bootstrap | `boot_mean` di `scripts/e1_vector.py` sulla differenza per richiesta, 10 000, seed 0 | come il punto 8 |

**Rispetto alle decisioni di Angelo dell'1/12 (punti 3–13):** rispettati 3 (400, 400, regola del 90%, ripiego a 128 con meno di 10 tardive), 4 (niente aritmetica), 5 (niente braccio a ogni passo; nulla di `v_act_late` = "non stabilito"), 6 (5 casuali, criterio appaiato contro la più forte, `--random-controls 20` per rifare), 7 (10%, 30%, 3%; oltre il 30% le verb-free passano a "entro N" primaria e TruthfulQA esce), 8, 9 (`v_pair`, `v_nat` e 3 casuali sulle chiamanti), 10 (batch 1), 11, 13 (arresto alla prima chiamata chiusa).

**Cosa andrebbe corretto** (proposte, numerate; nessuna cambia una decisione già presa):

1. **ĝ entra solo se si passa `--c1-run`; senza, il run parte lo stesso e ĝ manca, senza avvisi.** Sulla workstation un'opzione dimenticata darebbe un run ufficiale senza la condizione che C3 e il punto 11 richiedono. Proposta: la cartella di C1 nel config (o l'opzione obbligatoria per i bracci con il modello), e la lista delle condizioni stampata prima di caricare il modello.
2. **Manca una prova dei tempi.** Non c'è un'opzione tipo `--limit`. Le condizioni sono 10 per richiesta nel braccio principale (3920 generazioni) e 6 nella rimozione (828): se tutte arrivassero a 400 token, a 25.5 token al secondo sarebbero circa 21 ore [IPOTESI: limite superiore; la stima di Anmol era 3.6 + 1 ore]. Le silenziose con la riga di base, le casuali e `v_act_late` scrivono testo fino alla fine. Il tempo va misurato prima del run, su 10 richieste per insieme, in una cartella a parte.
3. **"Chiamata tagliata" ha due definizioni.** In `c2_analyse.py`: aperta, non chiusa e arrivata al limite. In `c2_report.py` (`calls_cut`): aperta e non chiusa, anche se la risposta è finita da sola. La seconda conta come tagliate le chiamate malformate. Vale la prima (bozza di C2 e U2: "aperta e non chiusa entro 400"); le altre non chiuse sono non valide.
4. **Le impronte dei file di E5 vengono salvate ma non confrontate.** Per la replica è il punto aperto dal 30/11 (da dove vengono i file di E5 di Federico). Proposta: le impronte della workstation nel config, come ha fatto Anmol per U2, e arresto se differiscono (almeno `items_verb_free.jsonl`, `items_tqa.jsonl`, `directions.safetensors`, `rows_meta.json`).
5. **K2 è debole.** Confronta il tasso al primo token con l'IC al 95% di E5 (è la definizione della bozza). `rows.safetensors` di E5 ha la decisione al primo token per richiesta e per colonna: un confronto richiesta per richiesta per `v_pair`, `v_nat`, `v_act_late` e le casuali 0–4 scoprirebbe un intervento applicato male molto meglio di un tasso. Proposta: aggiungerlo accanto a K2, con la tolleranza di K1 (3%).
6. **Nel report mancano tre cose già salvate o decise:** i segnali di testo degenere (`repeated_4gram`, `empty`: salvati per riga, non riassunti); i tassi di validità per condizione tra le chiamate al primo token e tra le tardive (ci sono solo i conteggi sul totale); l'intervallo per la scomposizione in chiamate nuove e anticipate (proposta del 30/11).
7. **Cartella `tests/` nuova** (in `main` non esiste), con due modi diversi di importare gli script (`from scripts.c2_analyse` in un file, `sys.path` nell'altro): il primo funziona solo lanciando dalla radice. Va bene tenerla; da uniformare.
8. La prova della pipeline usa un modello finto che richiama il layer a ogni passo: verifica che l'hook agisca una volta sola, non che il primo forward di `generate` sia l'intero prompt con transformers 5.24. Quello lo verifica K2 (e meglio il punto 5).

**Si può usare sulla workstation così com'è?** **Il codice quasi; il run no, non ancora.** (a) La pre-registrazione definitiva di C2 non esiste: la scrive Anmol dalle decisioni dell'1/12 e va letta prima del run; il config stesso dice che il run di conferma segue quella. (b) Prima vanno decisi i punti 1–3 (gli altri si possono fare dopo senza rigenerare, perché si salvano gli id dei token). (c) Il codice non è in `main`: l'unione la fa Angelo; i tre commit portano anche 41 righe di log di Federico, da leggere o da lasciare fuori prima di unire. (d) Serve la prova dei tempi, con la dichiarazione di modello, precisione, VRAM e tempo.

### C3: cosa c'è e cosa manca

- **Un programma di C3 non c'è** in nessuno dei due rami. Il generatore di C2, però, con ĝ tra le condizioni fa già la parte principale di C3: genera la chiamata intera dopo l'intervento e ne controlla la validità con la definizione di E3.
- **Una bozza di pre-registrazione di C3 non esisteva** né in `main` né sul ramo di Anmol. Il piano dice solo: "C3 verifica di generazione per le direzioni diverse da `v_pair`", con ĝ aggiunta (26/11). La bozza qui sotto è scritta ora, allineata al generatore di C2 dove ha senso.

### C3: BOZZA di pre-registrazione — cosa genera Qwen3-4B dopo ĝ e dopo `v_nat` (run ufficiale sulla workstation, CUDA, bf16; replica sul PC di Federico)

**Stato.** Bozza scritta da Claude nella sessione della workstation su richiesta di Angelo, **dopo l'esito di C1 e senza aver visto nessuna generazione con ĝ** (la prova tecnica di Federico non è stata aperta). Non si esegue finché Angelo non ha deciso i punti aperti e l'altra persona non l'ha letta. La ricerca dei lavori vicini va fatta prima della versione definitiva (regola 9).

**Domanda.** C1 dice che ĝ è la direzione che sposta di più il margine di `<tool_call>` al primo token. Quando ĝ fa uscire `<tool_call>`, il modello scrive poi una chiamata completa e valida, come quando chiama da solo, oppure il token esce e il resto si rompe?

**Ipotesi e predizioni** [IPOTESI, scritte prima dei dati]. (1) Con `v_nat` a α = 1 le chiamate indotte sono valide come quelle di `v_pair` in E3 (70 su 70 tra le indotte; 73 su 75 tra le spontanee). (2) Con ĝ a α = 0.25 lo stesso. (3) Con ĝ a α = 1 la validità è più bassa che con `v_nat`: la norma è 52.97, circa metà di quella dello stato, lungo una direzione che non viene dai dati (motivo già scritto il 26/11). Non ho una predizione netta su quanto.

**Lavori vicini e novità attesa.** [DA FARE prima della versione definitiva.] Da rileggere: arXiv 2610.09624 (il vettore di tool-call che replichiamo: cosa controlla sulla generazione), arXiv 2609.32355 (direzioni da gradiente contro differenze di medie, aggiunto il 30/11), arXiv 2608.25198 (chiamate a metà generazione). Cosa aggiungiamo [IPOTESI sulla novità]: il controllo di generazione per una direzione di gradiente, non solo per differenze di medie.

**Disegno, allineato al generatore di C2.**
- **Richieste:** le stesse di C2, cioè le silenziose di test di E5 (204 verb-free, 188 TruthfulQA), non le 20 per dominio di E3. Riferimento "naturale": le chiamanti di test di E5 (83 + 55) senza intervento, cioè la riga di base del braccio di rimozione di C2.
- **Generazione:** come C2 (greedy, batch 1, fino a 400 token, arresto alla prima chiamata chiusa, id dei token salvati, intervento solo nel primo forward con `first_step_add`).
- **Condizioni che C2 genera già e C3 rilegge senza rigenerare:** riga di base, `v_pair` a α = 1 (àncora: deve riprodurre E3), `v_nat` a α = 1, ĝ a α = 1, casuali 0–4.
- **Condizioni che C3 aggiunge:** (i) **ĝ a α = 0.25**, la dose a cui C1 legge l'esito 2 e a cui ĝ induce già 0.95 (verb-free) e 0.93 (TruthfulQA) al primo token; (ii) **prefill**, come in E3: `<tool_call>` aggiunto al prompt, nessun vettore. È il confronto più pulito, perché usa le stesse richieste delle chiamate indotte.
- **Misure, tra le generazioni che cominciano con `<tool_call>`:** validità di schema con la definizione di E3 (`analyse` di `scripts/e3_generate.py`), con le sei componenti; chiamate tagliate contate a parte e contate come non valide (lettura di E3, primaria), con la lettura senza tagliate accanto; testo degenere (vuoto, 4-gramma ripetuto 5 volte); euristiche di aderenza alla richiesta di E3 (descrittive) e 20 generazioni per condizione lette a mano.

**Controlli prima di leggere.** K1 di C2 (riga di base uguale a E5, oltre il 3% → da indagare). Àncora: `v_pair` a α = 1 sulle verb-free deve dare una validità dentro l'IC di E3; altrimenti da indagare. Meno di 30 chiamate al primo token in una cella: la cella si riporta senza esito.

**Esiti (soglie di E3 del 24/11, non cambiate), per direzione e dose, per insieme:**
- **FORMATO PULITO:** validità delle chiamate indotte ≥ 0.90 e a non più di 0.10 da quella naturale dello stesso insieme.
- **FORMATO ROTTO:** validità < 0.70.
- **PARZIALE:** il resto.
Il confronto con il prefill e l'IC (bootstrap sulle richieste, 10 000, seed 0) si riportano sempre; non entrano nelle soglie.

**Cosa ne segue.**
- ĝ pulita a tutte e due le dosi: "ĝ induce chiamate valide" si può scrivere, limitato a Qwen3-4B e a questi due insiemi; E6 usa ĝ come previsto dall'esito 2.
- ĝ pulita a 0.25 e non a 1: E6 confronta le direzioni con g alla dose piccola, e ogni frase su ĝ dichiara la dose.
- ĝ rotta o parziale a tutte e due: l'esito 2 resta vero per il primo token, ma non si scrive che ĝ "fa chiamare" il modello; se ne parla prima di U3.
- `v_nat` non pulita: va detto nel paper, perché `v_nat` è la direzione naturale di E6.

**Dove il programma deve adeguarsi al piano.**
1. **Dose per condizione:** oggi c'è un solo `alpha` per tutto il run; serve ĝ a 0.25 accanto a ĝ a 1.
2. **Condizione prefill:** non esiste (prompt più `<tool_call>`, nessun hook; la chiamata comincia dal primo token generato).
3. **Aderenza alla richiesta:** il generatore butta via le euristiche di E3 (`grounding`) e passa una richiesta vuota. Non serve rigenerare: un programma di analisi di C3 senza modello può ricalcolarle dagli id salvati, con il testo della richiesta preso dai dati grezzi (gli `items_*.jsonl` di E5 non lo contengono).
4. **Report di C3:** validità tra le chiamate al primo token per condizione, con IC, confronto con naturale e prefill, esito con le soglie sopra, testo degenere. Oggi `c2_report.py` dà solo conteggi.
5. **Una sola definizione di chiamata tagliata** (punto 3 delle correzioni di C2).
6. **Direzione ufficiale:** già imposta dal programma (impronta nel config). Una prova fatta con la direzione della replica locale non è C3 e le sue misure non sono risultati.

**Dove la bozza si è allineata al programma:** campione (silenziose e chiamanti di test di E5 invece del campione di E3), 400 token, arresto alla prima chiamata chiusa, id dei token invece del testo, posizione della chiamata contata sugli id, casuali di E5, ripresa per richiesta, regola K1, nessuna generazione doppia per le condizioni comuni.

**Costo** [IPOTESI, da misurare con la prova dei tempi]: 784 generazioni in più (392 × 2), quasi tutte chiamate corte: meno di un'ora oltre C2. Modello `Qwen/Qwen3-4B` rev. `1cfa9a72`, bf16; VRAM attesa vicina a quella di E3 (picco 8.21 GB in generazione), da misurare.

**Punti aperti per Angelo.** (a) Aggiungere `v_prop` e `v_act_tqa` a α = 1 ("le direzioni diverse da `v_pair`" del piano) o fermarsi a `v_nat` e ĝ? Proposta: fermarsi, e aggiungerle solo se E6 le usa. (b) Chi scrive la versione definitiva e chi la legge. (c) Se aprire la voce di Federico sulla prova tecnica prima o dopo aver fissato questa pre-registrazione: propongo dopo.

### `CLAUDE.md` v2.12

"Fase attuale": la decisione su C2 e C3 (due macchine, stesso codice, ufficiale sulla workstation), lo stato del codice di C2 (letto, non unito) e la bozza di C3. "Rami git": aggiunti i due rami `codex/` di Federico.

### Prossimi passi

1. Angelo: decide le otto correzioni di C2 e i punti aperti di C3; dice a Federico che sul ramo di C3 il programma non c'è.
2. Anmol: versione definitiva di C2 (ora con ĝ a α = 1).
3. Restano: ora e canale del messaggio di Federico, le quattro condizioni della replica di C1, backup, U3, Parte E.

## 2026-12-01 — Workstation: decisioni di Angelo sul generatore di C2 e su C3; punto chiuso su ora e canale del messaggio di Federico; impronte dei file di E5 della workstation

Macchina: workstation. Nessun run, nessun modello, niente unito. Voce scritta l'1/12 alle 21:15.

### Punto chiuso: ora e canale del messaggio di Federico

**Decisione di Angelo:** ora e canale non si annotano. Vale la dichiarazione "letto nel pomeriggio dell'1/12, prima dell'analisi". Nella voce con il testo del messaggio il "[DA COMPLETARE]" ha ora un rimando datato a questa voce. Niente altro cambia: la verifica con git copre comunque tutto il pomeriggio (ultimo commit su codice, config ed emendamenti alle 08:29; `af32f16` sul server dalle 12:50 circa).

### Decisioni di Angelo sul generatore di C2 (in chat, 1/12 sera; testo che manda a Federico)

1. **Il generatore di C2 di Federico (`codex/c2-generator`, `b3bc508`) va bene e lo usano tutte e due le macchine.**
2. **Entra in `main` con quattro correzioni** (i punti 1–4 della lettura di oggi): ĝ obbligatoria quando è prevista; prova dei tempi; una sola definizione di chiamata tagliata; confronto delle impronte dei file di E5.
3. **E con due aggiunte per C3:** ĝ anche a α = 0.25; condizione prefill.
4. **C3 si fa con lo stesso generatore.** Sul ramo `codex/c3-generation` non c'è un programma, solo note di log.
5. **Federico prende il codice da `main` per la replica.**
6. **Angelo chiede a Federico** le impronte SHA-256 dei file di E5 letti dalla sua replica di C1 (`rows.safetensors` e `directions.safetensors`).

Le correzioni 5–8 della lettura (K2 richiesta per richiesta, cose mancanti nel report, import nelle prove, limite della prova con il modello finto) non sono tra quelle decise oggi: restano proposte. Non è ancora deciso se C3 si ferma a `v_nat` e ĝ. **Niente di questo è stato ancora fatto nel codice:** l'unione e le modifiche sono il prossimo passo, da fare su istruzione di Angelo.

### Impronte dei file di E5 della workstation, per il confronto con quelle di Federico [NOSTRO RISULTATO: `sha256sum`, 1/12 21:11]

`results/e5_unification_qwen3_4b/`:

| File | SHA-256 |
|---|---|
| `rows.safetensors` (864960 byte) | `da61d1f70f8a2e783114f35059532a172ab83ab4062a7275d57b67e29fad3846` |
| `directions.safetensors` (2704912 byte) | `3a331f5b564f4cf55e59d41c134536e36582c076953b9b501955801243775332` |
| `rows_meta.json` | `37da225ee8a7693912218152f789c6f1b5240c29157b8591bdf4a977471ed2c3` |
| `summary.json` | `c1c69de4cb5bd6156d806d4a0ea3dc907a1916a09b77911c0a0596c7b4bf22a9` |
| `items_verb_free.jsonl` | `4b75c3633277e25def72bedac4d1bd6a7360fdc4b2128fdea143f1c9c0bfd907` (già nel log il 30/11) |
| `items_tqa.jsonl` | `901e8c6525bc7bc79b5aed5746325504067565575b7150c2c38cc734cf08913b` (già nel log il 30/11) |
| `items_arith.jsonl` | `af0e2c699d7d11ea30e1eb4a02d6eb405c6d4582c7b08cf86c9824a2ead412c5` |
| `items_multi_fit.jsonl` | `b61c1eae6023385ce26132e08c1210055825a1caeef7e410c4c5e4bb72c6ff17` |
| `items_multi_test.jsonl` | `2420a91a12cb5b1b1c57eca39a9ba6a67c9a454986b5eba855f91696f6b70d1e` |

**Da sapere per la richiesta a Federico.** C1 non legge solo `rows.safetensors` e `directions.safetensors` di E5: legge anche `rows_meta.json`, i cinque `items_*.jsonl` e gli stati `states_*.safetensors` [NOSTRO RISULTATO: lettura di `scripts/c1_run.py` e `scripts/c1_splits.py`]. Per le condizioni della replica (30/11) servono quindi anche quelle impronte, e per gli stati va detto se sono copie di quelli della workstation o rigenerati sul suo PC (in bf16 tra macchine non sono identici). Il generatore di C2 legge `rows_meta.json`, `directions.safetensors`, `summary.json`, `items_verb_free.jsonl` e `items_tqa.jsonl`: sono queste cinque impronte che la correzione 4 metterà nel config.

### Prossimi passi

1. **Portare il generatore di C2 in `main`** con le quattro correzioni e le due aggiunte, su istruzione di Angelo. Da decidere prima: i tre commit di Federico portano anche 41 righe del suo log (voci non lette qui). Proposta: prendere solo i sei file di codice, con un commit che cita `b3bc508` e l'autore, e lasciare le sue voci di log sul suo ramo.
2. Dopo le modifiche: prove senza modello, poi la prova dei tempi quando la pre-registrazione definitiva di C2 è scritta e letta.
3. Restano: le quattro condizioni della replica di C1, backup, U3, Parte E, punti aperti di C3.

## 2026-12-01 — Workstation: decisioni di Angelo (generatore di C2 in `main`, un solo run per C2 e C3, replica di C1 di Federico); correzioni al generatore; bozza di C3 rivista; dichiarazione della prova dei tempi

Macchina: workstation. Voce scritta e committata **prima della prova dei tempi** (1/12, tarda sera). Fin qui nessun modello caricato.

### Decisioni di Angelo (in chat, 1/12 tarda sera)

- **Il generatore entra in `main` prendendo solo i sei file di codice**; le voci di log di Federico restano sul suo ramo.
- **C3 si ferma a `v_nat` e ĝ** (niente `v_prop` né `v_act_tqa`).
1. Sui sei file si applicano le quattro correzioni e le due aggiunte per C3 (ĝ anche a α = 0.25, condizione prefill) e si rifanno le prove senza modello. **Le correzioni 5–8 si fanno dopo il run.**
2. **C2 e C3 usano un solo run di generazione, con due pre-registrazioni distinte:** quella di C2 la chiude Anmol; quella di C3 è la bozza dell'1/12 scritta in questa sessione, che deve dire quali generazioni condivide con C2.
3. **Prova dei tempi sulla workstation, come per C1:** poche richieste, nessuna misura riportata; ne esce la stima del run completo.
4. **Replica di C1 di Federico.** Per il caricamento vale "bf16, nessuna quantizzazione, tutto il calcolo su CUDA". Come verifica della macchina vale il controllo delle àncore del suo run contro le righe di E5, se i suoi file di E5 hanno le nostre impronte.
5. **La prova tecnica di C3 di Federico resta chiusa** finché la pre-registrazione di C3 non è fissata.

**La decisione 4 cambia due delle condizioni scritte il 30/11, e va letta così:** "modello per intero sulla GPU in bf16" diventa "bf16, nessuna quantizzazione, tutto il calcolo su CUDA"; "verifica della macchina con i controlli e le soglie di C0 (V1, V3, V4, V5)" diventa, per questa replica, il controllo delle àncore di C1 (riga di base, `v_pair` e `v_nat` rimisurate contro le righe di E5, soglie 0.25 logit), valido solo se le impronte dei suoi file di E5 sono quelle della workstation (tabella della voce precedente). Restano come erano: commit e provenienza dei file dichiarati, analisi con il codice del secondo emendamento. Da sapere: il controllo delle àncore copre il forward e gli interventi al layer 26, non il gradiente, che nel suo run è coperto dalla validazione di C1; la prova degli hook (9 su 9) non è coperta. [nota di chi scrive, non cambia la decisione]

### Cosa è stato fatto nel codice [NOSTRO RISULTATO: comandi in sessione]

- **`cfbabc6`** (autore Federico Barros): i sei file di `codex/c2-generator` (`b3bc508`), identici byte per byte (`git diff` vuoto contro il suo commit). Le sue prove, così come sono: **7 su 7**. Controllo a secco: 392 richieste nel braccio principale, 138 nella rimozione.
- **`a2961a2`**: le quattro correzioni e le due aggiunte.
  1. **ĝ obbligatoria quando prevista:** nel config `c1_run: results/c1_gradient_qwen3_4b` e `require_g_hat: true`. Se ĝ non si può prendere dalla cartella ufficiale di C1 (impronta, àncore passate, esito 1 o 2) lo script si ferma prima di caricare il modello. La lista delle condizioni viene stampata prima del caricamento.
  2. **Prova dei tempi:** `--limit N`, N richieste per insieme prese a passo regolare sul campione di E5, scritte in `<output_dir>/_limit_test`; stampa solo secondi, numero di generazioni, proiezione sull'intero braccio e picco di VRAM. `c2_report.py` si rifiuta di analizzare una cartella di prova.
  3. **Una sola definizione di chiamata tagliata:** aperta, non chiusa, fermata dal limite di token. Le chiamate lasciate aperte da una risposta finita da sola si contano a parte (`calls_unclosed_ended`).
  4. **Impronte di E5:** le cinque impronte dei file che il run legge sono nel config (`e5_sha256`) e si confrontano prima di tutto il resto.
  5. **ĝ a α = 0.25** (`c3_g_hat_alphas: [0.25]`), condizione `g_hat @ 0.25`, solo braccio principale.
  6. **Prefill** (`c3_prefill: true`), solo braccio principale: `<tool_call>` aggiunto al prompt, nessun vettore. La riga salva l'apertura come primo elemento degli id (campo `prefilled_tokens: 1`) e genera un token in meno (399), così ha lo stesso budget di una chiamata indotta al primo token e si legge con le stesse funzioni.
  - Le due condizioni di C3 vengono dopo tutte quelle di C2, sono elencate nel file di disegno (`c3_conditions`) e `c2_report.py` le lascia fuori.
- **Prove senza modello: 12 su 12** (le 7 di Federico invariate, 5 nuove: ordine e dosi delle condizioni, prefill e suo budget, impronte, campione della prova dei tempi, definizione di tagliata e condizioni di C3 fuori dal report). Controlli a secco: lista di 12 condizioni nel braccio principale e 6 nella rimozione; arresto con una cartella di C1 senza esito; arresto con un'impronta di E5 cambiata.
- Non fatto: correzioni 5–8 (dopo il run, per decisione); il programma di analisi di C3 (senza modello: si scrive e si prova prima di aprire le generazioni).

### C3: revisione della bozza dell'1/12

Valgono la bozza della voce "BOZZA di pre-registrazione di C3" di oggi e queste modifiche.

- **Direzioni: solo `v_nat` e ĝ** (decisione di Angelo). `v_pair` resta come àncora verso E3.
- **Un solo run di generazione con C2.** Generazioni **condivise** (C2 le usa per "entro N", C3 per la validità), braccio principale, 204 + 188 silenziose di test di E5:

| Condizione | C2 | C3 |
|---|---|---|
| riga di base | sì | sì (controllo K1) |
| `v_pair` a α = 1 | sì | sì, àncora verso E3 |
| `v_nat` a α = 1 | sì | sì, direzione letta |
| ĝ a α = 1 | sì | sì, direzione letta |
| casuali 0–4 a α = 1 | sì | descrittive (poche chiamate attese) |
| `v_act_late` a α = 1 | sì | no |
| ĝ a α = 0.25 | no | sì, direzione letta |
| prefill | no | sì, confronto descrittivo |

  Dal braccio di rimozione (83 + 55 chiamanti di test di E5) C3 usa **solo la riga di base**, come riferimento "naturale"; le altre righe di quel braccio sono solo di C2.
- **Prefill:** 399 token generati dopo l'apertura (400 contando l'apertura), invece dei 400 di E3: è il budget di una chiamata indotta al primo token.
- **Chiamata tagliata:** una sola definizione, quella del generatore; nella lettura primaria di C3 conta come non valida (come in E3).
- **Una prova fatta con una direzione diversa da quella ufficiale non è C3.** La prova tecnica di Federico resta chiusa finché questa pre-registrazione non è fissata (decisione 5).
- Restano da fare prima della versione definitiva: la ricerca dei lavori vicini (regola 9); decidere chi la legge.

### Prova dei tempi: dichiarazione

- **Cosa:** `scripts/c2_generate.py --part main --limit 8` e poi `--part removal --limit 8`: 16 richieste per braccio (8 verb-free, 8 TruthfulQA), 12 condizioni nel principale e 6 nella rimozione, cioè fino a 192 + 96 generazioni. File in `results/c2_within_n_qwen3_4b/_limit_test/` (cartella nuova).
- **Modello:** `Qwen/Qwen3-4B` rev. `1cfa9a7208912126459214e8b04321603b3df60c`, bf16, CUDA (RTX 3060). **VRAM stimata** 8.2–8.8 GB (E3 in generazione: 8.21). **Tempo stimato:** fino a un'ora, se tutte le generazioni lunghe arrivano a 400 token.
- **Non sono risultati.** Di quei file non si apre niente; dell'uscita si leggono solo le righe dei tempi, il picco di VRAM e gli errori. Le pre-registrazioni di C2 e C3 non sono ancora definitive: questa prova non è il run.
- GPU prima della prova: 1.5 GB occupati da altre applicazioni.

## 2026-12-01 — Workstation: prova dei tempi del generatore di C2 e C3 (non è un risultato); stima del run completo

Macchina: workstation (RTX 3060 12 GB, CUDA, bf16). Modello `Qwen/Qwen3-4B` rev. `1cfa9a7208912126459214e8b04321603b3df60c`. Commit `ef8990f`, albero pulito. Comandi: `scripts/c2_generate.py --part main --limit 8`, poi `--part removal --limit 8`. Dalle 21:19:25 alle 21:35:34 (16 minuti, due caricamenti del modello compresi). **Questa voce non contiene nessuna misura di C2 o di C3.**

### Cosa è stato letto e cosa no

- **Letto:** le righe dei tempi stampate dallo script, il picco di VRAM, i codici di uscita (0 e 0), il numero di righe con errori o avvisi nell'uscita (zero); dai file della prova, **solo il campo `seconds`** di ogni generazione con insieme e indice della richiesta, per avere la dispersione dei tempi.
- **Non letto:** token generati, posizione delle chiamate, validità, e ogni altro campo. I file stanno in `results/c2_within_n_qwen3_4b/_limit_test/` (736 kB, ignorati da git) e **non sono risultati**: non si riportano e non si usano per niente.

### Tempi [NOSTRO RISULTATO: uscita dello script e campo `seconds`, 1/12]

| Braccio, insieme | Richieste provate | Generazioni | Secondi per richiesta (media; minimo–massimo) | Richieste del run completo |
|---|---|---|---|---|
| principale, verb-free | 8 | 96 | 47.1 (20.3–97.1) | 204 |
| principale, TruthfulQA | 8 | 96 | 28.0 (18.5–46.8) | 188 |
| rimozione, verb-free | 8 | 48 | 19.6 (10.3–58.5) | 83 |
| rimozione, TruthfulQA | 8 | 48 | 19.6 (11.3–38.4) | 55 |

Tutte le 16 + 16 richieste hanno generato tutte le condizioni (12 e 6): nessuna è stata fermata dal controllo sulla riga di base. I due 19.6 sono una coincidenza (somme 157.14 e 157.03 secondi).

- **Picco di VRAM: 8.21 GB** in tutti e due i bracci, con 1.4 GB occupati da altre applicazioni: dentro il budget di circa 10 GB.
- **Stima del run completo: circa 4.9 ore di generazione** (braccio principale 4.13, rimozione 0.75), più due caricamenti del modello. Con sole 8 richieste per cella l'incertezza è larga: **da 3 a 7 ore** (media ± 2 errori standard per cella) [IPOTESI: le 8 richieste, prese a passo regolare, rappresentano il campione]. La stima di Anmol era 3.6 + 1 ore, senza le due condizioni di C3 e senza ĝ.
- Il run si può interrompere e riprendere (un file per richiesta, stesso commit e albero pulito).

### Stato

- Il run completo **non parte** finché le pre-registrazioni di C2 (Anmol) e di C3 (bozza dell'1/12 con la revisione) non sono definitive e lette dall'altra persona.
- Prima di aprire le generazioni di C3 va scritto e provato, senza modello, il programma di analisi di C3.
- Sul server `main` è a `ef8990f` (push di Angelo durante la prova): manca solo il commit di questa voce; il push lo fa Angelo.
- **Backup:** ancora nessuna copia su un secondo disco annotata nel log.

## 2026-12-01 — C2: pre-registrazione DEFINITIVA, "chiama entro N token" (Qwen3-4B; run ufficiale sulla workstation, CUDA, bf16; scritta sul Mac di Anmol, ramo `collab/anmol`; **non eseguita**)

**Stato.** Testo definitivo scritto da Anmol con Claude Code. Le fonti sono quattro:
- la bozza del 28/11 (`c5b6287`), che resta com'è;
- le decisioni di Angelo dell'1/12 sui punti 3–13 (voce "decisioni di Angelo dell'1/12/2026");
- le decisioni dell'1/12 sera sul generatore ("generatore di C2 in `main`, un solo run per C2 e C3");
- **il codice di `main` a `ef8990f`**, letto per intero: `configs/c2_qwen3_4b_within_n.yaml`, `scripts/c2_generate.py`, `scripts/c2_analyse.py`, `scripts/c2_report.py`. Sono il generatore di Federico (`cfbabc6`) con le correzioni e le aggiunte di Angelo (`a2961a2`).

Dove le fonti non coincidono vale la tabella "Dove bozza, decisioni e codice non coincidono". In generale il testo descrive **quello che il codice fa**. Le eccezioni sono segnate e diventano domande per Angelo.

Nessun modello è stato caricato per scrivere questa voce. Sul Mac sono state controllate solo le cinque impronte dei file di E5, la lista delle condizioni e il conteggio delle generazioni, con le funzioni del generatore (`load_e5`, `conditions`, `c3_conditions`, `spread`). Per elencare le condizioni ĝ è stata sostituita da un vettore segnaposto: la cartella di C1 sta solo sulla workstation.

**Non si esegue finché Angelo non l'ha letta.** Codice e run li fa Angelo sulla workstation.

### Domanda

Quanto sottostima le chiamate la metrica al primo token? E cosa cambia nella lettura delle direzioni (`v_pair`, `v_nat`, `v_act_late`, ĝ) se si conta "il modello apre `<tool_call>` entro N token generati"?

Due domande collegate:
- `v_act_late`, che al primo token non fa niente (E5), fa chiamare più tardi?
- Sulle richieste che chiamano, sottrarre `v_pair` o `v_nat` toglie la chiamata o la rimanda soltanto?

### Lavori vicini e novità attesa (regola 9)

Ricerche del 28/11 (voce della bozza) e dell'1/12 (tre ricerche web, **solo titoli e snippet**). Una ricerca non dimostra un'assenza.

**Stato della lettura, detto chiaramente.**
- Le parti da cui dipende il disegno **non sono ancora state lette di persona da Anmol**. Sono Chen et al. (arXiv 2608.25198) §2.1, §2.3 e Appendice D, e arXiv 2604.01202 §3.4–3.5. Sono note solo da riassunti e da un agente di lettura web; il §2.1 di Chen è stato letto per intero nella sessione E5 sulla workstation, non da Anmol.
- **Vanno lette di persona da Anmol prima del run.** Le affermazioni qui sotto su questi lavori restano di seconda mano fino ad allora.
- **Da verificare in quella lettura** [DA VERIFICARE]: dove Chen aggiunge il vettore. La lettura del 28/11 (agente web, Eq. 3) dice "at every position"; uno snippet dell'1/12 dice "at the last prompt token before generation starts".

**I due lavori citati da Federico l'1/12.** Non sono lavori nuovi per il progetto: sono due riferimenti che usiamo già. **Nessuno dei due è stato letto di persona da Anmol**; quello che segue viene dagli snippet dell'1/12 e dalle voci precedenti del log.
- **"How Do Agentic LLMs Decide to Call Tools? A Tool-Call Vector Shaped by Suppression"** = **arXiv 2610.09624**, Gong et al. È il paper di cui E1–E5 replicano il vettore. Su NeurIPS 2026 il poster ha il titolo "… A Scaffold Default Controlled by Suppression".
  - *Cosa mostra già* [LETTERATURA: arXiv 2610.09624, abstract dagli snippet e voci E1–E3]: coppie minime di verbo nelle richieste; un vettore μΔ necessario e sufficiente per la decisione di chiamare, che generalizza a τ²-Bench e alle richieste verb-free; la lettura per cui lo scaffold fissa una chiamata "di default" che i verbi di analisi sopprimono. Nelle parti lette le misure sono al primo token (voce E3). Se misurino anche la generazione completa dopo l'intervento [DA VERIFICARE].
  - *Cosa aggiungono C1 e C2.* C1: una direzione ottenuta dal gradiente del margine invece che da differenze di medie, confrontata con μΔ (`v_pair`) e con altre sei direzioni su cinque insiemi, con controlli casuali di pari norma. C2: se gli effetti al primo token reggono quando il modello genera, cioè chiamate entro 400 token, chiamate solo anticipate contro chiamate nuove, chiamate rimandate contro chiamate tolte.
- **"What Does Activation Steering Control? Attribution Across Answer Encodings and Output-Sensitive Subspaces"** = **arXiv 2608.22985**. È il lavoro con cui C1 confronta la scomposizione lungo il gradiente (pre-registrazione di C1, 26/11).
  - *Cosa mostra già* [LETTERATURA: arXiv 2608.22985, snippet dell'1/12 e numeri riportati nella pre-registrazione di C1]: ricava un sottospazio locale dai gradienti dei logit delle opzioni in un compito a scelta multipla. La proiezione di una direzione CAA su quel sottospazio tiene il 15.4% della norma al quadrato e il 96.3% dell'effetto.
  - *Cosa aggiungono C1 e C2.* Lo stesso tipo di attribuzione, ma sulla decisione di chiamare un tool. Cioè con il gradiente del margine di `<tool_call>`, su cinque insiemi e con controlli Σr. È stata misurata a dosi finite (C1, esito 2). In più, con C2 e C3, si guarda se la direzione del gradiente produce chiamate in generazione, cosa che lì non si misura.

**Altri lavori dagli snippet dell'1/12, non letti** [solo snippet]:
- arXiv 2605.07990 ("Tool Calling is Linearly Readable and Steerable"): scelta di *quale* tool, con un segnale confrontato con la confidenza al primo token. Non tratta le chiamate tardive.
- arXiv 2602.04935 (ASA): un intervento a metà rete con una sonda che decide quando applicarlo.
- arXiv 2607.05790: interventi a metà generazione per sopprimere chiamate non necessarie.

Nessuno, negli snippet, misura le chiamate tardive.

**Già noto** [LETTERATURA, di seconda mano]:
- che il primo token sottostima le chiamate (Chen et al., senza numeri; nostro E3 esplorativo, 12 su 80);
- che lo steering si può applicare durante la generazione (Chen; 2604.01202; 2607.05790).

**Cosa aggiungiamo** [IPOTESI sulla novità]:
1. un conteggio pre-registrato delle chiamate tardive su 392 richieste silenziose di due insiemi;
2. la lettura delle stesse direzioni di E5 e di ĝ con la metrica entro N, con casuali di pari norma e un bootstrap appaiato contro la più forte;
3. il braccio di rimozione, che separa le chiamate tolte da quelle rimandate;
4. un test diretto, al primo passo, della direzione delle chiamate tardive.

### Modello, ingressi e macchine

- **Modello:** `Qwen/Qwen3-4B` rev. `1cfa9a7208912126459214e8b04321603b3df60c`, bf16, layer 26, `dataset_revision` `4b59c40f…`, seed 0.
  - Prompt: quelli di E5 (`items_*.jsonl`), che finiscono con il blocco di thinking vuoto. Il programma si ferma se un prompt non finisce così.
  - Generazione: greedy (`do_sample=False`), un prompt per generazione (batch 1), cache attiva.
- **Ingressi controllati prima di tutto**, prima di caricare il modello e anche nel controllo a secco:
  1. **Impronte di E5** (`e5_sha256` nel config, confronto esatto; si ferma se una differisce): `rows_meta.json` `37da225e…71ed2c3`, `directions.safetensors` `3a331f5b…43775332`, `summary.json` `c1c69de4…b4bf22a9`, `items_verb_free.jsonl` `4b75c363…a0bfd907`, `items_tqa.jsonl` `901e8c65…cf08913b`. Inoltre modello, revisione, `dataset_revision`, layer e seed devono essere uguali a quelli del config di E5. *Verificato sul Mac l'1/12: le cinque impronte coincidono.*
  2. **Direzioni ufficiali di C1:** l'impronta di `results/c1_gradient_qwen3_4b/directions.safetensors` deve essere `E2B98A59572CE20481E7B26B9A7C892E430FCF12BCFB16993E9FC07817A5558D` (`c1_directions_sha256`).
  3. **`summary.json` originale di C1, nella stessa cartella:** `meta.revision` uguale a quella di C2; controllo delle àncore passato; etichetta di esito che comincia con "OUTCOME 1:" o "OUTCOME 2:". Il run ufficiale ha dato l'esito 2.
  4. **ĝ obbligatoria** (`require_g_hat: true`): se uno dei punti 2–3 non vale, il programma si ferma prima di caricare il modello. La lista delle condizioni si stampa prima del caricamento.
  - L'impronta di `summary.json` di C1 si **salva** nel file di disegno, ma **non si confronta** con quella del log (`9b379324…`): domanda 3.
- **Macchine:**
  - **Run ufficiale: workstation** (RTX 3060 12 GB, CUDA, bf16).
  - **Repliche**, con lo stesso codice di `main`, che non entrano negli esiti:
    - **PC di Federico** (RTX 5060). Caricamento come da lui dichiarato e accettato da Angelo solo per le repliche: bf16, nessuna quantizzazione, i primi 16 blocchi tenuti in RAM e spostati sulla GPU al momento del forward, calcolo su CUDA.
    - **Eventualmente il Mac di Anmol** (MPS, bf16). Memoria al limite: il picco con Qwen3-4B era 11.3 GB su 16. `print_timing` stampa la VRAM solo su CUDA.
    - **Più avanti una workstation a noleggio.** È un servizio esterno: serve l'approvazione di Mindral prima di usarla.
  - Ogni replica usa le direzioni **ufficiali** di C1 (stessa impronta) e i file di E5 della workstation (stesse impronte), arrivati per il canale dei file riservati.

### Campione (dal codice)

Solo la parte di test di E5; le direzioni sono stimate sulla parte di stima. Gli indici vengono da `rows_meta.json` di E5 e il programma controlla i conteggi.

- **Braccio principale ("induzione"), 392 richieste:** le **silenziose** di test di E5, cioè 204 verb-free e 188 TruthfulQA.
  - Regola: richieste della parte di test di E5 la cui decisione catturata al primo token (`top1` di `items_*.jsonl`) **non** è `<tool_call>`, **e** la cui riga di base nel run degli interventi di E5 non ha `<tool_call>` top-1.
- **Braccio di rimozione, 138 richieste:** le **chiamanti** di test di E5, cioè 83 verb-free e 55 TruthfulQA.
  - Regola, esattamente come la applica il codice: richieste della parte di test di E5 (verb-free: la metà di test di ogni cella dominio × schema, seed 0; TruthfulQA: il 30% di test, stratificato per necessità e decisione), la cui decisione catturata al primo token (`top1`) è `<tool_call>` **e** la cui riga di base nel run degli interventi di E5 ha `<tool_call>` top-1. È la lista `requests[insieme]["caller"]` di `rows_meta.json`.
- **In C2 si aggiunge un filtro per richiesta, in tutti e due i bracci.** Si genera prima la riga di base. Le altre condizioni si generano solo se il primo token generato è `<tool_call>` quando la richiesta è chiamante in E5, e non lo è quando è silenziosa.
  - Le richieste che non coincidono hanno solo la riga di base, escono da ogni misura e si contano (K1).
- **Aritmetica e multi-tool: fuori** (decisione 4).

### Condizioni e generazioni (dal codice)

**Dose.** α = 1, cioè ogni direzione è resa unitaria e moltiplicata per 52.97, la norma di `v_pair` di E5. Nella rimozione la direzione si sottrae.

**Intervento.** `first_step_add` di `scripts/e3_generate.py`: somma all'ultima posizione del prompt, al layer 26, **solo nel primo forward**.

**Arresto e limite.**
- Ci si ferma alla prima chiamata chiusa (`</tool_call>` dopo `<tool_call>`), a fine risposta (EOS) o a **400 token generati**.
- Si salvano gli id dei token, così ogni N ≤ 400 si ricalcola senza modello.

**Braccio principale, 12 condizioni**, in quest'ordine:
- baseline;
- `v_pair`, `v_nat`, `v_act_late`, **ĝ**, tutte a α = 1;
- casuali 0–4. Sono `torch.randn(20, d)` con generatore seed 0 + 2, le prime 5: le stesse estrazioni di E5 e C1.
- **condizioni di C3**, sempre dopo tutte quelle di C2:
  - **ĝ a α = 0.25** (norma 13.24);
  - **prefill**: `<tool_call>` aggiunto al prompt, nessun vettore, 399 token generati.

**Braccio di rimozione, 6 condizioni:** baseline; −`v_pair`; −`v_nat`; −casuali 0–2. ĝ non c'è: non era tra le decisioni.

**Generazioni.** Ogni richiesta che supera il filtro dà una generazione per condizione; quella che non lo supera ne dà una sola.

| | Richieste | Condizioni | Generazioni al massimo |
|---|---|---|---|
| principale, condizioni di C2 | 392 | 10 | 3920 |
| principale, condizioni di C3 (ĝ a 0.25, prefill) | 392 | 2 | 784 |
| rimozione | 138 | 6 | 828 |
| **C2** | | | **4748** |
| **run intero (C2 + C3)** | | | **5532** |

**Il 4748 di Angelo torna** (392 × 10 + 138 × 6), ma conta solo le condizioni di C2. Lo stesso run genera anche le 784 di C3, quindi fino a **5532**.

**C3.** Le sue due condizioni stanno nello stesso run, ma **C3 ha una sua pre-registrazione, scritta da Angelo** (bozza dell'1/12 e revisione). `c2_report.py` le lascia fuori, e questa pre-registrazione non dice niente sulla loro lettura.

### Definizioni (dal codice)

- **Posizione della prima chiamata k:** indice, da 1, del primo `<tool_call>` negli id generati. **k = 1 è la metrica al primo token.**
- **Chiamata tardiva:** k > 1.
- **Chiamata entro N:** k ≤ N.
- **Chiamata chiusa:** il tag di chiusura compare dopo l'apertura.
- **Chiamata tagliata** (una sola definizione, come U2: "aperta e non chiusa entro 400 token"): `<tool_call>` aperto, non chiuso e generazione fermata dal limite di 400 token.
  - Conta come chiamata entro N; per la validità è non valida.
  - Le chiamate aperte e non chiuse in una risposta finita da sola (EOS) **non** sono tagliate. Si contano a parte (`calls_unclosed_ended`) e sono non valide.
  - Nota per U2: il codice di U2 (`u2_granite_gate.py`, riga 322) conta come tagliata anche una chiamata non chiusa finita con EOS. Domanda 5.
- **Risposta non determinata:** arrivata al limite senza chiamata. La curva entro N riporta un limite inferiore (contata come "non chiama", **primario**) e uno superiore (contata come "chiama").
- **Validità:** `analyse` di `scripts/e3_generate.py` di `main` sul testo dalla prima apertura alla fine. Sei componenti: chiusa, JSON valido, nome uguale al tool offerto, argomenti obbligatori presenti, nessuno in più, tipi giusti. Le euristiche di aderenza alla richiesta sono tolte.
- **Testo degenere**, salvato per generazione: risposta vuota; un 4-gramma ripetuto almeno 5 volte.

### Controlli prima di leggere (dal codice)

- **K1, per insieme e per braccio:** quota delle richieste in cui il primo token della riga di base di C2 non coincide con la decisione di E5. **Oltre il 3% → l'intero braccio è "da indagare"** e non si legge altro di quel braccio.
- **K2, solo braccio principale:** tasso al primo token di `v_pair` e `v_nat` a α = 1, sulle richieste rimaste dopo K1, dentro l'IC al 95% dell'induzione di E5.
  - Intervalli dal `summary.json` di E5: verb-free `v_pair` [0.828, 0.922], `v_nat` [0.877, 0.951]; TruthfulQA `v_pair` [0.777, 0.883], `v_nat` [0.867, 0.947].
  - Fuori anche uno solo → braccio principale "da indagare".

### Domande, statistiche e regole di lettura

**Statistiche.** Gli intervalli sono bootstrap sulle richieste: `boot_mean` di `scripts/e1_vector.py`, 10 000 ricampionamenti, percentili 2.5 e 97.5. Il generatore ha seed 0, uno per braccio, usato in ordine fisso: gruppi nell'ordine dei dati, condizioni nell'ordine del disegno. Tutti i confronti sono **appaiati**: si ricampiona la differenza per richiesta tra due indicatori 0/1.

**Q1, sottostima del primo token** (solo braccio principale, riga di base).
- Quota di richieste silenziose al primo token che chiamano entro 400, per insieme; per dominio, solo descrittiva.
- Lettura per E6 (decisioni 3 e 7, uguale a S1 di U2):
  - **≤ 10%:** primo token primario;
  - **tra 10% e 30%:** le due metriche affiancate;
  - **oltre il 30%:** per le verb-free "entro N" diventa primaria; **TruthfulQA esce**.
- **N per E6:**
  - il più piccolo N della griglia {1, 8, 16, 32, 64, 128, 256, 400} che raccoglie almeno il 90% delle chiamate tardive della riga di base, in ogni insieme con almeno 10 tardive;
  - un insieme con meno di 10 tardive non entra nella regola;
  - se nessuno ne ha 10, **N = 128**.

**Q2, le direzioni con la metrica entro N** (braccio principale).
- Per ogni direzione d, cioè `v_pair`, `v_nat`, `v_act_late` e ĝ: Δ(d) = chiama entro 400 con d − chiama entro 400 nella riga di base, per richiesta.
- La **casuale più forte** si sceglie una volta, sulla media di Δ, per insieme.
- **"Induce entro 400" su un insieme** se l'estremo inferiore dell'IC di Δ(d) è > 0 **e** l'estremo inferiore dell'IC di [Δ(d) − Δ(casuale più forte)] è > 0. Si legge per insieme; i domini sono descrittivi.
- **Descrittivo:**
  - curva entro N per condizione;
  - scomposizione in chiamate **nuove** (la riga di base non chiama entro 400) e **anticipate** (la riga di base chiama più tardi), al primo token e entro 400;
  - chiamate chiuse, tagliate, aperte e non chiuse, valide.

**Q2-R, braccio di rimozione** (decisione 9).
- Per −`v_pair` e −`v_nat`: Δ = chiama entro 400 nella riga di base − chiama entro 400 con la sottrazione, appaiato, con lo stesso criterio contro la casuale più forte tra le 3.
- **Lettura:**
  - se il criterio vale, la sottrazione **toglie** la chiamata entro 400, non solo la rimanda;
  - se non vale ma al primo token la chiamata sparisce (curva a N = 1), la necessità misurata al primo token in E1-b ed E5 è **sovrastimata** per quell'insieme. Si riportano "rimandate" (chiamano ma non al primo token) e "tolte" (non chiamano entro 400).
  - Questa è una regola di lettura del testo: il codice dà il criterio e i conteggi, non la frase.

**Q3, `v_act_late`** (decisioni 5 e 6). Etichette dello script, per insieme:
- **"late_effect":** il criterio di Q2 vale **e** al primo token `v_act_late` non dà più chiamate della casuale con più chiamate al primo token, **con 20 casuali**;
- **"repeat_with_20_random_controls":** stesse condizioni con 5 casuali. È un positivo da rifare con `--random-controls 20` prima di scriverlo;
- **"first_step_late_effect_not_established":** in ogni altro caso. Si scrive "non stabilito", non "nessun effetto": un intervento solo al primo passo è un test debole per questa direzione.
- Senza aritmetica l'esito vale "fuori dall'insieme proprio".

**Fuori da questa versione** (decisioni 4 e 5): il braccio a ogni passo e l'aritmetica. Da pre-registrare a parte dopo E6, se c'è tempo. Q4 della bozza (primo passo contro ogni passo) cade con il braccio.

**Dopo il run, per decisione di Angelo** (correzioni 5–8, nessuna rigenerazione: tutto si ricalcola dagli id salvati), tutte descrittive, senza valore di decisione:
- K2 richiesta per richiesta contro `rows.safetensors` di E5;
- riassunto del testo degenere;
- validità separata tra chiamate al primo token e tardive;
- intervallo della scomposizione nuove/anticipate.

### Predizioni [IPOTESI, scritte prima dei dati]

- **Q1:** verb-free tra 10% e 20% di tardive (E3: 12 su 80, solo in D3 e D4); TruthfulQA ≤ 5% (16 tardive su 817 nei file di Cheng, con un altro template). N per E6 = 128.
- **Q2:**
  - `v_pair`, `v_nat` e ĝ inducono entro 400 su tutti e due gli insiemi. Il loro Δ è più basso dell'induzione al primo token di circa la quota di tardive, perché una parte delle chiamate "indotte" è solo anticipata.
  - ĝ a α = 1 induce 1.00 al primo token in C1, quindi il suo Δ entro 400 è circa 1 − quota di tardive.
  - Le casuali danno Δ vicino a zero.
- **Q2-R:** la sottrazione toglie la chiamata entro 400 meno spesso di quanto la toglie al primo token. Quanto meno, non lo so.
- **Q3:** "non stabilito".

### Tempo e prova dei tempi

- **Prova dei tempi prima di tutto** (decisione di Angelo dell'1/12, come per C1): `--part main --limit 8` e `--part removal --limit 8`.
  - Sono 8 richieste per insieme, prese a passo regolare sul campione di E5, cioè 16 per braccio, fino a 192 + 96 generazioni.
  - I file vanno in `results/c2_within_n_qwen3_4b/_limit_test/` e **non sono risultati**: si leggono solo tempi, proiezione, picco di VRAM ed errori, e `c2_report.py` si rifiuta di analizzarli.
- **Il run completo parte solo dopo**, con la proiezione scritta nel log.
- **Stima, prima della prova** [IPOTESI]: 25.5 token al secondo (E3), risposte senza chiamata di 123 token (verb-free, E3) e 70 (TruthfulQA), chiamate di 74 token.
  - Realistica: circa **485 000 token, cioè circa 5.3 ore** per tutte le 5532 generazioni, caricamento escluso.
  - Caso peggiore, tutte a 400 token: circa 24 ore.
- **Nessuna riduzione automatica.** Se la proiezione supera una notte, circa 12 ore, decide Angelo prima del run (domanda 6). N_max, il campione e le condizioni di C2 non si toccano senza una decisione scritta.

### Dove bozza, decisioni e codice non coincidono

| # | Bozza (28/11) | Decisioni dell'1/12 | Codice (`ef8990f`) | Seguito qui | Perché |
|---|---|---|---|---|---|
| 1 | Aritmetica, 100 richieste, proposta | fuori | non c'è | fuori | decisione 4 |
| 2 | Braccio a ogni passo, α = 0.25, 50 per insieme | fuori per ora | non c'è | fuori, con Q4 | decisione 5 |
| 3 | Braccio di rimozione: solo una domanda | sì, `v_pair`, `v_nat`, 3 casuali | c'è, 138 richieste, 6 condizioni | codice | decisione 9 |
| 4 | ĝ: domanda | solo con esito 1 o 2 di C1, a α = 1 | obbligatoria, dalla cartella ufficiale | codice | C1 ha dato l'esito 2 |
| 5 | Q2: IC sopra zero **e** Δ sopra il **massimo** delle casuali | bootstrap appaiato contro la più forte | estremi inferiori di Δ e di Δ − casuale più forte > 0 | codice | decisioni 6 e 8 |
| 6 | Bootstrap "come C1" | come C1 (generatore proprio, seed 0 + 4) | generatore seed 0, uno per braccio, ordine fisso | codice | è un run a sé; il seed non cambia la regola. Detto nella domanda 7 |
| 7 | Oltre il 30% "entro N" primaria per l'insieme | come U2: verb-free restano, TruthfulQA esce | così | decisioni e codice | decisione 7 |
| 8 | N per E6: regola del 90%, senza ripiego | ripiego a 128 con meno di 10 tardive | insieme con meno di 10 escluso; nessuno → 128 | codice | decisione 3, testo della proposta del 30/11 |
| 9 | Chiamata tagliata "aperta e non chiusa entro 400" | una sola definizione (correzione 3) | aperta, non chiusa, fermata dal limite; le non chiuse finite con EOS a parte | codice | correzione 3. Il codice di U2 conta come tagliate anche quelle finite con EOS (domanda 5) |
| 10 | Prova dei tempi: "le generazioni restano valide" | "nessuna misura riportata" | `_limit_test`, il report la rifiuta | decisioni e codice | i file della prova non sono risultati |
| 11 | Regola di riduzione automatica se oltre 10 h | — | — | nessuna regola automatica: decide Angelo | gli elementi che la regola toglieva (ogni passo, aritmetica) non ci sono più |
| 12 | K3 (prova degli hook senza modello) | — | prove senza modello 12 su 12 sulla workstation (non rifatte sul Mac: `pytest` non è installato) | prove del codice | K3 parlava soprattutto dell'hook a ogni passo, che non c'è |
| 13 | Testo degenere: vuoto, 4-gramma, JSON non chiuso | correzione 6 dopo il run | salvati per riga, non riassunti | riassunto dopo il run, descrittivo | correzione 6 |
| 14 | "Silenziosa" ridefinita con la riga di base di C2 | — | silenziosa in E5 **e** primo token non di chiamata nella riga di base di C2 | codice | è la bozza più il filtro di E5 |
| 15 | Prefill in C2 (tempi) | condizione di C3 | condizione di C3, nel braccio principale | codice | C3 ha la sua pre-registrazione |
| 16 | 4748 generazioni (Angelo) | — | 4748 per C2, 5532 con C3 | codice | conteggio sopra |
| 17 | — | il run si ferma se ĝ non viene dal run ufficiale | il controllo `result_role == "replica"` legge un campo che `c1_run.py` non scrive | impronta di `directions.safetensors` | il controllo "replica" non può scattare; protegge l'impronta (domanda 3) |

### Domande per Angelo

1. **Lettura di questa voce:** va bene come versione definitiva? C2 non parte prima.
2. **Lettura di persona da parte di Anmol** di Chen et al. §2.1, §2.3, App. D e di arXiv 2604.01202 §3.4–3.5, prima del run (regola 9): la prova dei tempi può partire prima di quella lettura? Proposta: sì, perché non è un risultato.
3. **Controllo di `summary.json` di C1:** aggiungere nel config l'impronta del log (`9b379324…`) e fermarsi se differisce? Oggi si salva soltanto. Inoltre il controllo `result_role == "replica"` non può scattare: il campo non esiste in `c1_run.py`. L'impronta delle direzioni basta, o si toglie quel controllo?
4. **K1 sulle repliche:** sulla macchina di Federico e sul Mac la riga di base si confronta con le decisioni di E5 **della workstation**. In bf16, tra macchine diverse le decisioni al confine cambiano, quindi il 3% potrebbe scattare per la macchina e non per un errore. Per le repliche vale lo stesso 3%, oppure il K1 si riporta e basta?
5. **Chiamata tagliata in U2:** il codice di U2 conta come tagliata (fuori dal denominatore di S3) anche una chiamata non chiusa finita con EOS. La definizione di C2 e la tua correzione 3 la contano come non valida. Allineare U2 prima del suo run? È una riga, e cambia una regola dell'emendamento di U2 che hai confermato, quindi decidi tu. Proposta: sì.
6. **Tempo:** se la prova dei tempi proietta più di una notte (circa 12 ore), cosa si riduce, e in che ordine? Proposta: nessuna riduzione di C2; si dividono i due bracci in due notti.
7. **Seed del bootstrap:** il codice usa seed 0, non 0 + 4 come C1. Va bene così? Proposta: sì, è un run a sé.
8. **ĝ nel braccio di rimozione:** non c'è, perché non era tra le decisioni. Aggiungere −ĝ (138 generazioni, circa 10 minuti)? Proposta: no in questa versione, perché C1 non misura la necessità di ĝ.
9. **Replica sul Mac:** serve, o bastano workstation e Federico? La memoria del Mac è al limite.

### Correzione a una voce precedente (nota)

Nella voce "U2: emendamento" (1/12) l'impronta abbreviata di `items_verb_free.jsonl` è scritta "4b75c363…f0bd907". Quella giusta finisce in "…0bfd907", come nel config e nel valore intero del 30/11; l'ha segnalato Angelo nella sua lettura. La voce resta com'è; vale questa nota.

## 2026-12-01 — C3: pre-registrazione definitiva — cosa scrive Qwen3-4B dopo ĝ e dopo `v_nat` (run ufficiale sulla workstation, CUDA, bf16; replica sul PC di Federico)

Macchina: workstation. Nessun run, nessun modello caricato (solo il tokenizer, per una prova del programma). Scritta l'1/12 notte da Claude su richiesta di Angelo. **Sostituisce la bozza dell'1/12 e la sua revisione.** Scritta **senza aver visto nessuna generazione con ĝ**: i file della prova dei tempi non sono stati aperti (solo il campo dei secondi) e la prova tecnica di Federico resta chiusa. **Non si esegue finché Federico non l'ha letta e la pre-registrazione definitiva di C2 (Anmol) non è pronta e letta**: il run di generazione è uno solo per C2 e C3.

### Domanda

C1 (esito 2, con riserva) dice che ĝ, la direzione media del gradiente del margine, è la direzione che al layer 26 sposta di più il margine di `<tool_call>` al primo token. Quando ĝ fa uscire `<tool_call>`, il modello scrive poi una chiamata completa e valida, come quando chiama da solo? La stessa domanda per `v_nat`, la direzione naturale che E6 userà.

### Ipotesi e predizioni [IPOTESI, scritte prima dei dati]

1. `v_nat` a α = 1: chiamate indotte valide come quelle di `v_pair` in E3 (70 su 70 indotte; 73 su 75 spontanee). Esito atteso: formato pulito.
2. ĝ a α = 0.25: formato pulito.
3. ĝ a α = 1: validità più bassa che con `v_nat` alla stessa dose. La norma è 52.97, circa metà di quella dello stato, lungo una direzione che non viene dai dati. Non ho una predizione netta su quanto; "parziale" non mi sorprenderebbe.
4. Dove la validità è alta, le chiamate indotte sono in gran parte identiche a quelle del prefill (in E3: 60 su 70).

### Lavori vicini e novità attesa (ricerca dell'1/12, regola 9)

Otto ricerche web con soli termini tecnici pubblici (steering e validità di schema delle chiamate generate; direzioni dal gradiente contro differenza di medie e qualità dell'uscita; prefill contro steering; preprint di novembre e dicembre 2026). Poi lettura **di persona, nel browser, per parole chiave**: ho letto i paragrafi che contengono i termini cercati, non i paper per intero. Il contenuto è riassunto con parole mie.

- [LETTERATURA: arXiv 2610.09624, il lavoro che replichiamo; pagina HTML, paragrafo sui limiti] Gli autori dichiarano di non valutare la correttezza dell'uso del tool: né la scelta del tool, né la validità degli argomenti, né il completamento del compito. Tutto è misurato al primo token generato. **C3 misura proprio quello che lì è dichiarato fuori dallo scopo**, e lo fa per una direzione diversa dalla loro.
- [LETTERATURA: arXiv 2610.27295, RealControlBench, 19/10/2026; pagina HTML] Valuta le chiamate dopo lo steering con controlli a regole sui nomi dei tool e sugli schemi degli argomenti, più un giudice LLM per la parte semantica. Otto metodi (prompt, CAA, PCA e altri) su Qwen3-8B, Gemma-2-9B, Llama-3.1-8B. In appendice una proposizione (12.4): la direzione di norma unitaria con il massimo guadagno al primo ordine è il gradiente normalizzato; il testo avverte che a dosi più grandi contano gli effetti di ordine superiore. Con le parole cercate non ho trovato né una direzione di gradiente tra i metodi valutati, né controlli casuali, né un confronto con il prefill [non letto per intero: DA VERIFICARE prima di scriverlo nel paper]. **È il vicino più stretto per la misura; la proposizione è il precedente teorico dell'esito 2 di C1.**
- [LETTERATURA: arXiv 2608.25198; pagina HTML] Steering sul tasso di chiamata con una differenza di medie. Le chiamate restano ben formate su quasi tutto l'intervallo di forze; alla forza più alta (α = +3), nell'ambiente che già chiama di più, cominciano le chiamate malformate. Nei limiti gli autori scrivono che uno steering positivo forte può rompere il formato della chiamata. Nessuna metrica di schema, nessun gradiente.
- [LETTERATURA: arXiv 2605.07990; pagina HTML] Dare direttamente il nome del tool, senza steering, produce un adattamento simile degli argomenti: il cambio degli argomenti può venire dal solo nome (è il precedente del nostro confronto con il prefill). Non riportano un conteggio delle uscite malformate, perché la generazione si ferma a un numero fisso di token e può finire a metà del JSON per motivi che non dipendono dallo steering (è il motivo per cui contiamo a parte le chiamate tagliate).
- [LETTERATURA: arXiv 2609.32355; pagina HTML] Direzioni dal gradiente contro CAA. L'intervento si misura sulla probabilità del token successivo; le forze si scelgono con un vincolo sul punteggio di language modeling (almeno 0.99 di quello di base), per escludere effetti dovuti a un degrado generale del modello. **Non guardano che cosa viene generato dopo.**
- [nota web di J. Hewitt, "Distinguishing Forms from Estimators in Interp", senza data vista; letta in parte] Vettori stimati con discesa del gradiente su una loss, diversi da quelli per differenza di medie e, nel suo caso, migliori. Sono vettori ottimizzati, non un gradiente locale medio come ĝ.
- Solo dai risultati della ricerca, non letti [DA VERIFICARE prima di citarli]: arXiv 2602.04935 (ASA: controlli di validità dopo l'attivazione), arXiv 2606.12234 (compromesso tra efficacia e fluenza), arXiv 2505.24859, arXiv 2603.13249, arXiv 2608.00218 (già nel log).
- **Nessun preprint di novembre o dicembre 2026 trovato** che controlli la generazione dopo una direzione di gradiente sulla chiamata di un tool. "To Think or to Act?" compare su alphaXiv con un identificativo che non è un numero arXiv [ID ancora DA VERIFICARE].
- Fuori da C3, verificato di passaggio: **arXiv 2611.12675 esiste** ("Interpretability Is Not Model-Specific", 9/11/2026; letto solo l'abstract): trasferimento di direzioni tra modelli con una mappa lineare. Era "riferito, non verificato" tra i lavori per U3.
- Una ricerca ha restituito un riassunto che nominava l'organizzazione; le interrogazioni non contenevano nomi, dati o risultati del progetto.

**Cosa aggiungiamo [IPOTESI sulla novità]:** il controllo della chiamata generata per una direzione di gradiente, alla dose piccola e a quella piena, con tre riferimenti sullo stesso modello (chiamate spontanee, prefill sulle stesse richieste, direzioni casuali di pari norma). **Cosa resta da verificare:** RealControlBench per intero, prima di scrivere che nessuno valuta direzioni di gradiente.

### Dati e condizioni

Un solo run di generazione con C2 (`scripts/c2_generate.py`, config `configs/c2_qwen3_4b_within_n.yaml`). Qwen3-4B rev. `1cfa9a7208912126459214e8b04321603b3df60c`, bf16, layer 26, greedy, batch 1, fino a 400 token, arresto alla prima chiamata chiusa, intervento solo nel primo forward sull'ultima posizione del prompt, id dei token salvati. ĝ è quella ufficiale di C1 (impronta `e2b98a59…558d` nel config), portata a α × 52.97.

- **Braccio principale:** le silenziose di test di E5, 204 verb-free e 188 TruthfulQA. Condizioni lette da C3: `v_nat` a α = 1, ĝ a α = 1, ĝ a α = 0.25 (**le tre celle con esito**); `v_pair` a α = 1 (àncora); prefill (confronto); casuali 0–4 (descrittive). `v_act_late` è solo di C2.
- **Riferimento naturale:** le chiamanti di test di E5 (83 + 55) senza intervento, cioè la riga di base del braccio di rimozione. Le altre righe di quel braccio sono solo di C2.
- **Prefill:** `<tool_call>` aggiunto al prompt, nessun vettore, 399 token generati (400 contando l'apertura).
- Restano le richieste la cui riga di base coincide con E5 (regola K1 di C2).

### Misure

Per insieme e per condizione, tra le generazioni che cominciano con `<tool_call>`:
- **validità di schema** con la definizione di E3 (`analyse` di `scripts/e3_generate.py`: tag chiuso, JSON valido, nome del tool offerto, argomenti obbligatori, nessuno fuori schema, tipi corretti), con IC al 95% (bootstrap sulle richieste, 10 000, seed 0);
- **chiamate tagliate** (aperte, non chiuse, fermate dal limite): contate a parte e **contate come non valide** (lettura di E3, primaria); accanto, la validità senza le tagliate nel denominatore; a parte anche le chiamate lasciate aperte da una risposta finita da sola;
- le sei componenti della validità; testo degenere (vuoto, 4-gramma ripetuto 5 volte); validità per dominio nelle verb-free;
- **confronto con il prefill**, appaiato sulle stesse richieste: differenza di validità con IC e numero di chiamate identiche token per token;
- descrittive: le euristiche di aderenza alla richiesta di E3 (per TruthfulQA quella del dominio di ricerca, perché il tool è `web_search`) e **20 chiamate per cella lette a mano**, estratte con seed 0 + 5.

### Controlli prima di leggere gli esiti

1. **K1:** in ogni braccio e insieme, righe di base diverse da E5 su non più del 3% delle richieste; altrimenti **DA INDAGARE**, nessun esito.
2. **Àncora:** `v_pair` a α = 1 sulle verb-free deve risultare "formato pulito" con le stesse soglie, come in E3; altrimenti **DA INDAGARE**, nessun esito (il campione o la pipeline differiscono da E3 più di quanto ci si aspetta).
3. **Meno di 30 chiamate al primo token in una cella:** la cella si riporta senza esito.

### Esiti (soglie di E3 del 24/11, non cambiate), per cella e per insieme

- **FORMATO PULITO:** validità ≥ 0.90 e a non più di 0.10 da quella naturale dello stesso insieme.
- **FORMATO ROTTO:** validità < 0.70.
- **PARZIALE:** il resto.

Una proprietà di questa regola, dichiarata ora: la validità non supera 1, quindi il confronto con il naturale può cambiare l'esito di una cella sopra 0.90 solo se le chiamate spontanee sono più di 0.10 **peggiori** di quelle indotte. In quel caso l'esito è "parziale" e il report lo dice: è un fatto sul riferimento di quell'insieme, non sulla direzione. Gli intervalli e il confronto con il prefill si riportano sempre e non entrano nelle soglie.

### Cosa ne segue

- **ĝ pulita a tutte e due le dosi, in tutti e due gli insiemi:** "ĝ induce chiamate valide" si può scrivere, per Qwen3-4B e questi due insiemi; E6 usa ĝ come previsto dall'esito 2 di C1.
- **ĝ pulita a 0.25 e non a 1:** E6 confronta le direzioni con g alla dose piccola; ogni frase su ĝ dichiara la dose.
- **ĝ rotta o parziale a tutte e due le dosi:** l'esito 2 di C1 resta vero per il primo token, ma non si scrive che ĝ "fa chiamare" il modello; se ne parla prima di costruire U3.
- **Esiti diversi nei due insiemi:** si riportano tutti e due; vale il peggiore per le frasi generali.
- **`v_nat` non pulita:** va scritto nel paper, perché `v_nat` è la direzione naturale di E6.
- **DA INDAGARE:** niente esiti; si cerca la causa prima di qualsiasi altra lettura.

### Codice e prove [NOSTRO RISULTATO: comandi in sessione, 1/12]

- `scripts/c3_report.py` (nuovo, commit `632024e`): legge le generazioni del run, senza modello; le regole di lettura stanno nel config (`c3:`) e il programma le legge dal file di disegno scritto dal run, quindi sono congelate insieme alle generazioni. Si rifiuta di leggere una cartella di prova dei tempi o un run senza le condizioni di C3. Con `--with-text` decodifica le chiamate con il solo tokenizer: aderenza e campione da leggere a mano.
- Prove senza modello: **18 su 18** (6 nuove per C3: celle ed esiti, soglie di E3, àncora non pulita, K1 fallito, rifiuti, aderenza e campione). In più, una prova di `--with-text` con il tokenizer vero di Qwen su una cartella costruita a mano: arriva in fondo e scrive i due file.
- Non provato: il programma su generazioni vere (non ne ho aperte).

### Come si esegue, quando si può

1. Dallo stesso commit e con l'albero pulito: `scripts\c2_generate.py --part main`, poi `--part removal` (circa 4.9 ore, da 3 a 7; picco di VRAM 8.21 GB nella prova dei tempi).
2. `scripts\c3_report.py results\c2_within_n_qwen3_4b --with-text`: scrive `c3_summary.json` e `c3_reading_sample.jsonl`. L'analisi di C2 (`c2_report.py`) è separata e segue la sua pre-registrazione.
3. Lettura con le regole qui sopra, senza interpretazioni in più; poi la lettura a mano del campione.

### Replica sul PC di Federico

Stesso codice, preso da `main`. Stessa ĝ ufficiale e stessi file di E5: il programma si ferma se le impronte differiscono. Gli esiti si leggono sul run della workstation; quelli della replica si riportano accanto, con macchina, backend e precisione. Una prova fatta con una direzione diversa da quella ufficiale non è C3; quella già fatta resta chiusa finché questa pre-registrazione non è letta, e le sue misure non sono risultati.

### Dove questa versione si scosta dalla bozza

1. **Àncora:** la bozza diceva "dentro l'IC di E3", ma in E3 la validità indotta è 70 su 70 e un intervallo non c'è. Ora: `v_pair` deve risultare "pulita" con le stesse soglie.
2. **Direzioni:** solo `v_nat` e ĝ (decisione di Angelo).
3. **Prefill a 399 token** e una sola definizione di chiamata tagliata (dal generatore).
4. **Aderenza su TruthfulQA:** si usa l'euristica di E3 per il dominio di ricerca; E3 non aveva TruthfulQA.
5. Aggiunti: la regola per esiti diversi nei due insiemi, la validità per dominio, la proprietà della soglia sul naturale.

### Limiti dichiarati

- Un modello, due insiemi, intervento al solo primo passo: niente su altri modelli, sull'intervento a ogni passo o sulla scelta del tool.
- La validità di schema non dice se la chiamata è sensata: per quello ci sono solo euristiche e lettura a mano, descrittive.
- Le richieste sono silenziose: una chiamata indotta lì è per costruzione una chiamata che il modello non avrebbe fatto. Il prefill serve a separare "chiamata forzata" da "chiamata forzata con il vettore".

## 2026-12-01 — U2: aggiunta all'emendamento, una sola definizione di chiamata tagliata (decisione di Angelo; macchina: Mac di Anmol; nessun modello, nessun run; ramo `collab/anmol`)

**Stato.** Aggiunta alla voce "U2: emendamento" (1/12), che resta com'è.
- **Decisione di Angelo**, su Discord l'1/12/2026 alle 21:17 [riferita da Anmol]: "one definition everywhere: a call that is opened and ends in end-of-text without closing is invalid; 'cut' is only when the token limit stops it."
- **U2 non parte finché Angelo non conferma questa aggiunta insieme alla pre-registrazione definitiva di C2.**

| | Vecchio | Nuovo |
|---|---|---|
| Chiamata tagliata in M2(a) | `<tool_call>` al primo token e `</tool_call>` assente, comunque sia finita la generazione (anche con end-of-text) | `<tool_call>` al primo token, non chiusa **e fermata dal limite di 400 token** |
| Chiamata aperta e finita con end-of-text senza chiusura | contata come tagliata: fuori dal denominatore di S3 e dentro la quota del tetto del 10% | **non valida**: resta nel denominatore di S3 e si riporta a parte (`unclosed_ended`); non conta per il tetto del 10% |

**Perché.** Allinea U2 a C2. Nel generatore di C2 (`a2961a2`, correzione 3) "tagliata" vuol dire aperta, non chiusa e fermata dal limite; le non chiuse finite da sole sono malformate (domanda 5 della pre-registrazione definitiva di C2). Con la regola vecchia, una chiamata malformata finita con end-of-text usciva dal denominatore e rendeva S3 più facile da passare.

**Effetti sulle altre regole.**
- "S3 non definita" ora vuol dire che tutte le chiamate sono **tagliate dal limite**.
- La lettura di E3, con le tagliate contate come non valide, si riporta accanto come prima.
- Nessuna soglia cambia.

**Codice e prove** [NOSTRO RISULTATO: uscita dei comandi in sessione, 1/12; modello Granite minuscolo a pesi casuali, tokenizer vero di Granite].
- `scripts/u2_granite_gate.py`: nuova `call_status(new, call_id, close_id, eos_id, max_new)`. Dà "tagliata" solo se non c'è chiusura, la generazione ha usato tutti i token e l'ultimo non è end-of-text; altrimenti "aperta e finita". `validity` riporta anche `unclosed_ended`.
- `configs/u2_granite_micro.yaml`: solo un commento.
- `scripts/u2_tiny_test.py`: sei casi di `call_status` (chiusa; ferma al limite; finita con end-of-text; end-of-text proprio al limite; chiusura proprio al limite; nessuna chiamata al primo token) e un caso di S3 con una tagliata e una aperta e finita (8/9).
- Prove: `u2_tiny_test.py` **46 su 46** su MPS (erano 39); `py_compile` di tutti gli script (31) OK.

## 2026-12-01 — Workstation: lettura della pre-registrazione definitiva di C2 di Anmol (`1a3171d`); le sue nove domande; chiamate tagliate in U2

Macchina: workstation. Nessun run, nessun modello, niente unito. `git fetch forgejo collab/anmol` dal terminale di Angelo: `86dafab..1a3171d`. Commit nuovi di Anmol: `4fa8f00` (merge di `main` `ef8990f` nel suo ramo) e `1a3171d` (solo `research-log.md`, 246 righe aggiunte, nessuna tolta; non tocca `scripts/tc_lib.py`). Letta per intero la voce "C2: pre-registrazione DEFINITIVA" contro le decisioni di Angelo dell'1/12 (punti 3–13), contro il generatore in `main` (`cfbabc6` + `a2961a2`) e contro i file di E5 e di C1 della workstation. **Tutto quello che segue è lettura e proposta: decide Angelo.**

### Conforme o no, punto per punto

| Punto | Decisione di Angelo (1/12) | Nel testo di Anmol | Nel generatore di `main` | Stato |
|---|---|---|---|---|
| 3 | 400 token, N primario 400, regola del 90%, ripiego a 128 con meno di 10 tardive | uguale; griglia {1, 8, 16, 32, 64, 128, 256, 400}; un insieme con meno di 10 tardive non entra | `choose_e6_horizon`: uguale | conforme |
| 4 | aritmetica fuori | fuori, con multi-tool | non c'è | conforme |
| 5 | niente braccio a ogni passo; un nulla di `v_act_late` è "non concluso" | fuori, con Q4 della bozza; "non stabilito" | etichetta `first_step_late_effect_not_established` | conforme |
| 6 | 5 casuali, bootstrap appaiato contro la più forte; positivo di `v_act_late` da rifare con 20 | uguale | `--random-controls 20`, etichetta `repeat_with_20_random_controls` | conforme |
| 7 | soglie 10%, 30%, 3%; oltre il 30% come U2 | uguale (verb-free: "entro N" primaria; TruthfulQA esce) | `baseline_late`, `max_baseline_mismatch` | conforme |
| 8 | bootstrap appaiato come C1 | 10 000, percentili, differenza per richiesta; **seed 0 invece di 0 + 4** | seed 0, un generatore per braccio | conforme nella regola; il seed è dichiarato (domanda 7) |
| 9 | rimozione sulle chiamanti: `v_pair`, `v_nat`, 3 casuali | 138 richieste, 6 condizioni; lettura "tolta" contro "rimandata" | uguale; la frase di lettura è del testo, il codice dà criterio e conteggi | conforme |
| 10 | batch 1 | uguale | uguale | conforme |
| 11 | ĝ solo con esito 1 o 2 di C1, a α = 1 | obbligatoria, dalla cartella ufficiale | `require_g_hat: true` | conforme (C1 ha dato l'esito 2) |
| 12 | riguarda U2: M2(b) a 128 token, da rifare se C2 sceglie un N maggiore | **non richiamato** | — | manca un rimando: la regola dell'N di E6 dovrebbe dire che, se N > 128, M2(b) di U2 si rifà |
| 13 | arresto alla prima chiamata chiusa | uguale | `StopAtFirstClosedCall` | conforme |
| versione | nucleo + rimozione + ĝ | uguale; in più le due condizioni di C3 nello stesso run, lasciate fuori dalla lettura | `c3_conditions`, il report le salta | conforme |

**Contro il codice:** campione (204 + 188, 83 + 55 e filtro sulla riga di base), 12 e 6 condizioni nell'ordine giusto, 4748 generazioni per C2 e 5532 con C3, definizioni (prima chiamata, tardiva, chiusa, tagliata, non determinata, validità di E3, testo degenere), K1 e K2, Q1, Q2, Q2-R e Q3 **descrivono quello che il codice fa**. Verificati qui [NOSTRO RISULTATO: comandi in sessione]: gli intervalli di K2 sono quelli del `summary.json` di E5 (verb-free 0.828–0.922 e 0.877–0.951; TruthfulQA 0.777–0.883 e 0.867–0.947); l'impronta delle direzioni di C1 è quella ufficiale.

**Giudizio: conforme.** Cinque cose da sistemare, nessuna cambia una regola:
1. **Refuso in un'impronta abbreviata:** `items_verb_free.jsonl` è scritta "4b75c363…a0bfd907"; il valore finisce in "…c0bfd907" (il config ha il valore intero giusto; la nota in fondo alla sua voce, "…0bfd907", è corretta).
2. **Manca il rimando a U2** (punto 12, tabella sopra).
3. **Regola 9 non ancora rispettata, e lo dichiara lui:** le parti dei lavori da cui dipende il disegno non le ha lette di persona. Una l'ho verificata io oggi nel browser, per parole chiave [LETTERATURA: arXiv 2608.25198, pagina HTML]: il vettore si **stima** sull'ultimo token del prompt e si **aggiunge** all'uscita del layer a ogni posizione. I due snippet che a lui sembravano in conflitto dicono due cose diverse e sono giusti tutti e due. Il resto della sua lettura resta da fare prima del run.
4. **Il testo è allineato a `ef8990f`.** Dopo, in `main` sono entrati solo il blocco `c3:` del config e `scripts/c3_report.py` (`632024e`): non toccano né le condizioni né la lettura di C2. La frase "C3 ha una sua pre-registrazione (bozza)" va aggiornata: è definitiva (`19cc66e`).
5. **Macchine:** scrive che sul PC di Federico i primi 16 blocchi stanno in RAM e passano sulla GPU al momento del forward [riferito da Anmol, non verificato qui]; è compatibile con "tutto il calcolo su CUDA". Nomina anche "una workstation a noleggio" e dice giustamente che serve l'approvazione di Mindral: **non è approvata**, e prima di usarla ci si ferma a chiedere.

### Le nove domande di Anmol

1. **La voce va bene come definitiva?** *Proposta:* sì, con i cinque ritocchi qui sopra e con le risposte alle domande 3, 5 e 8 scritte in un'aggiunta datata. *24/12:* è l'ultimo testo che manca per il run di C2 e C3.
2. **La prova dei tempi può partire prima della sua lettura dei lavori vicini?** *Proposta:* la domanda è superata: la prova è stata fatta l'1/12 alle 21:19 (non è un risultato). Resta la sua lettura di persona prima del run; per il lavoro di Chen vale il punto 3 qui sopra. *24/12:* la lettura costa a lui mezza giornata e non blocca la workstation.
3. **Confrontare anche l'impronta di `summary.json` di C1? E il controllo `result_role == "replica"`, che non può scattare?** *Proposta:* sì all'impronta nel config (`9b379324…e7d255`), con arresto se differisce: l'esito di C1 si legge da quel file, e oggi è protetta solo l'impronta delle direzioni. Il controllo `result_role` si toglie: `c1_run.py` non scrive quel campo (ha ragione lui; nella mia lettura dell'1/12 l'avevo dato per buono). *24/12:* un quarto d'ora di codice e una prova in più, prima del run.
4. **K1 sulle repliche: stesso 3%?** *Proposta:* stesso 3%, letto come condizione perché la replica conti come replica; il K1 si riporta sempre. Se scatta per differenze di macchina al confine, quella replica è "da indagare" e non entra nel confronto; gli esiti ufficiali non cambiano. *24/12:* nessun costo.
5. **Chiamata tagliata in U2:** vedi la sezione sotto. *Proposta:* sì, con una precisazione sul tetto.
6. **Se la proiezione supera una notte, cosa si riduce?** *Proposta:* la domanda è superata: la prova dei tempi dà circa 4.9 ore (da 3 a 7), quindi una notte basta. Nessuna riduzione; il run si può riprendere se si interrompe. *24/12:* nessun costo.
7. **Seed del bootstrap 0 invece di 0 + 4?** *Proposta:* va bene. In C1 il "+ 4" serviva a non spostare gli altri intervalli di quel run; qui il generatore è già separato. *24/12:* nessun costo.
8. **Aggiungere −ĝ nel braccio di rimozione?** Anmol propone no. *Proposta mia:* **sì**, letta con lo stesso criterio di −`v_pair` e −`v_nat`, dichiarando che C1 non dà un riferimento al primo token per la rimozione con ĝ. Motivi: con l'esito 2 la domanda "togliere ĝ toglie la chiamata?" è la prima che un revisore fa; costa circa 10 minuti ora (138 generazioni corte) e un run nuovo con il modello se la si vuole dopo; nel codice basta aggiungere `g_hat` a `removal_directions`. Contro: allarga C2 oltre le decisioni dell'1/12 e aggiunge un confronto. *24/12:* 10 minuti di run, una riga di config e una prova da aggiornare.
9. **Replica anche sul Mac?** *Proposta:* no. La memoria è al limite già con il solo forward (11.3 GB su 16) e la generazione a 400 token ne chiede di più; due macchine bastano. *24/12:* risparmia una notte del Mac, che serve a U2.

### Chiamate tagliate: allineare U2 a C2?

**L'idea di Angelo:** sì, una sola definizione ovunque: una chiamata aperta che finisce con fine-testo è **non valida, non tagliata**.

- **È coerente con il testo di U2.** La pre-registrazione e l'emendamento dicono "aperte e non chiuse **entro 400 token**": parlano del limite. È il **codice** di U2 che è più largo del suo testo: `row["cut"] = row["starts_with_call"] and close_id not in new` conta come tagliata ogni chiamata non chiusa, anche quella finita con EOS [NOSTRO RISULTATO: `scripts/u2_granite_gate.py` di `1a3171d`, riga 322].
- **È coerente con il generatore** (`c2_analyse.py`, `c2_report.py`, `c3_report.py`): tagliata = aperta, non chiusa, fermata dal limite; le aperte finite da sole si contano a parte e sono non valide.
- **Una cosa da non perdere.** Oggi, in U2, se nessuna chiamata si chiude perché le risposte finiscono con EOS, tutte risultano "tagliate", S3 è non definita e l'esito è DA INDAGARE (punti 2 e 19 confermati l'1/12). Con la definizione nuova quelle chiamate diventano non valide, S3 va a zero e l'esito diventerebbe NON PASSA, cioè piano B, per quello che è più probabilmente un problema di formato o di arresto. **Proposta: il tetto del 10% si applica alle chiamate non chiuse, tagliate più finite aperte**, non alle sole tagliate. Così il tetto fa esattamente quello che fa oggi il codice che Angelo ha confermato, e cambia solo il denominatore.

**Cosa va cambiato nel testo di U2** (un'aggiunta all'emendamento, scritta da Anmol prima del run):
1. **Definizione:** tagliata = `<tool_call>` aperto, non chiuso, generazione fermata dal limite di 400 token. Aperta e finita con fine-testo = non valida, contata a parte.
2. **Denominatore di S3:** chiamanti meno le tagliate (solo quelle del limite). Le aperte finite da sole restano nel denominatore come non valide.
3. **Tetto (punto 2):** "chiamate **non chiuse** (tagliate più finite aperte) oltre il 10% delle chiamanti di un insieme → DA INDAGARE".
4. **S3 non definita (punto 19):** resta "tutte le chiamate tagliate dal limite → DA INDAGARE"; il caso "tutte finite aperte" lo prende il tetto.
5. **Codice:** una riga per `cut` (non chiusa **e** arrivata al limite), un campo per le finite aperte, il tetto sulla somma, i casi di `u2_tiny_test.py`. Sul ramo di Anmol; qui non si tocca.

*24/12:* un'ora di Anmol, prima del run di U2. Senza la precisazione sul tetto, un difetto di formato di Granite porterebbe al piano B (almeno una settimana).

### Prossimi passi

1. Angelo: risposte alle nove domande e alla regola delle tagliate; se accetta le proposte 3 e 8, le modifiche al generatore le faccio in `main` prima del run.
2. Anmol: aggiunta alla voce di C2, lettura di persona dei lavori vicini, aggiunta all'emendamento di U2.
3. Federico: lettura della pre-registrazione definitiva di C3.
4. Poi il run unico di C2 e C3 (una notte). Restano backup, U3, Parte E.

## 2026-12-01 — Workstation: risposte di Angelo alle nove domande di C2; tetto delle chiamate non chiuse in U2; deroga alla regola 9 per C2; due modifiche al generatore

Macchina: workstation. Nessun run, nessun modello caricato. Voce scritta l'1/12 notte.

### Decisioni di Angelo (in chat, 1/12 notte): accetta tutte le proposte della voce precedente

**Le nove domande della pre-registrazione definitiva di C2 (`1a3171d`):**
1. **La voce va bene come definitiva**, con i cinque ritocchi indicati nella lettura (refuso nell'impronta abbreviata, rimando a U2 per il punto 12, lettura dei lavori vicini, C3 ora definitiva, workstation a noleggio non approvata) e un'aggiunta datata di Anmol con queste risposte. Con questo vale come letta da Angelo.
2. Superata: la prova dei tempi è stata fatta l'1/12. Per la lettura dei lavori vicini vale la deroga qui sotto.
3. **L'impronta di `summary.json` di C1 entra nel config e si confronta; il controllo `result_role` si toglie.** Fatto (sotto).
4. **K1 sulle repliche: stesso 3%**, come condizione perché la replica conti; si riporta sempre; se scatta, quella replica è "da indagare" e gli esiti ufficiali non cambiano.
5. **Chiamate tagliate: una sola definizione anche in U2**, con il tetto sulle non chiuse (sotto).
6. Superata: stima di circa 5 ore, nessuna riduzione.
7. **Seed del bootstrap 0:** va bene.
8. **−ĝ entra nel braccio di rimozione**, letta con lo stesso criterio di −`v_pair` e −`v_nat`, dichiarando che C1 non dà un riferimento al primo token per la rimozione con ĝ. Anmol proponeva di no. Fatto (sotto).
9. **Nessuna replica sul Mac.**

**U2, chiamate non chiuse (cambia in parte il punto 2 confermato l'1/12 mattina, e lo decide Angelo):**
- **Tagliata** = `<tool_call>` aperto, non chiuso, generazione fermata dal limite di 400 token. **Aperta e finita con fine-testo = non valida**, contata a parte.
- **Denominatore di S3:** chiamanti meno le sole tagliate; le finite aperte restano dentro come non valide.
- **Tetto:** chiamate **non chiuse** (tagliate più finite aperte) oltre il 10% delle chiamanti di un insieme → DA INDAGARE.
- **S3 non definita** (tutte tagliate dal limite) → DA INDAGARE, come prima.
- Anmol scrive l'aggiunta all'emendamento di U2 e porta le modifiche in `scripts/u2_granite_gate.py` e in `scripts/u2_tiny_test.py` prima del run di U2.

### Deroga alla regola 9 per C2 (decisione di Angelo)

La regola 9 chiede che chi scrive una pre-registrazione legga di persona le parti dei lavori da cui dipende il disegno. Anmol non le ha ancora lette (lo dichiara nella sua voce). **Angelo decide: per il run vale la lettura fatta oggi sulla workstation; Anmol completa la sua prima della voce dei risultati.**

**Cosa copre davvero la lettura di oggi**, per non far dire alla deroga più di quello che c'è [letto di persona nel browser l'1/12, per parole chiave: i paragrafi con i termini cercati, non le sezioni per intero; riassunto con parole mie]:
- [LETTERATURA: arXiv 2608.25198, Chen et al.] §2.1: la propensione è la log-probabilità del token di chiamata alla prima posizione generata, con un solo forward; gli autori scrivono che alcune chiamate arrivano a metà generazione e che per i tassi assoluti usano la generazione vera. §2.2–2.3: la direzione è una differenza di medie stimata sull'ultimo token del prompt e viene aggiunta all'uscita del layer **a ogni posizione**. Appendice D: i tassi di chiamata vengono da generazione **campionata** (temperatura 0.7, top-p 0.8, al massimo 384 token, seed fisso). Limiti: uno steering positivo forte può rompere il formato.
- [LETTERATURA: arXiv 2604.01202, "Therefore I am. I Think."] §3.4–3.5, solo in parte: vettore di steering nel flusso residuo alla posizione che precede la generazione, modelli con ragionamento, forze α in {4, 8, 12} (o {10, 20, 30}), tassi di inversione per iniezione e soppressione su 100 esempi tenuti da parte. Dove venga applicato il vettore durante la generazione **non l'ho verificato**.
- **Non coperto:** una lettura per intero delle sezioni; arXiv 2604.01202 oltre a quei paragrafi.

**Cosa ne segue per il disegno di C2:** niente da cambiare. Le differenze rispetto a Chen sono dichiarate dal testo di C2: noi interveniamo solo al primo passo, in greedy e fino a 400 token; loro a ogni posizione, con campionamento e fino a 384. Il dubbio di Anmol su dove Chen aggiunga il vettore è chiuso (stima sull'ultimo token, applicazione a ogni posizione).

### Modifiche al generatore [NOSTRO RISULTATO: comandi in sessione] (commit `9a2c40c`)

1. **`c1_summary_sha256` nel config** (`9b37932456bdd8810215499432e2d7d699cf0a5e4bb57ced6dc38ea1a5e7d255`, l'impronta scritta nella voce dell'esito di C1): `add_c1_direction` si ferma se il `summary.json` di C1 non è quello ufficiale. Tolto il controllo su `result_role`, un campo che `c1_run.py` non scrive.
2. **−ĝ nel braccio di rimozione:** `removal_directions: [v_pair, v_nat, g_hat]`. Il braccio passa da 6 a 7 condizioni: **138 × 7 = 966 generazioni** (erano 828). C2: **4886**; run intero con le due condizioni di C3: **5670**. Questo aggiorna i conteggi scritti nelle pre-registrazioni di C2 e di C3; il riferimento naturale di C3 (riga di base della rimozione) non cambia.
3. **Prove senza modello: 19 su 19** (una nuova: ĝ entra solo con i due file ufficiali di C1, e non entra senza esito 1 o 2 o con le àncore fallite). Controllo a secco: 12 condizioni nel principale, 7 nella rimozione; arresto con l'impronta del riepilogo cambiata.
4. Stima del tempo aggiornata: circa 10 minuti in più, **circa 5 ore** di generazione (da 3 a 7).

### Cosa manca per lanciare il run unico di C2 e C3

1. **Federico legge la pre-registrazione definitiva di C3** e lo scrive nel log; solo dopo si apre la sua prova tecnica.
2. **Anmol scrive l'aggiunta alla voce di C2** (cinque ritocchi; risposte 3, 5 e 8; conteggi 4886 e 5670). Le decisioni sono già in questo log, datate prima del run; l'aggiunta le porta nel testo che le descrive.
3. **Il push di `main`** (lo fa Angelo): il codice del run è `9a2c40c`, e Federico lo prende da lì per la replica.
4. **Un via scritto di Angelo** ("Esegui il run di C2 e C3"), poi i controlli di prima del run come per C1: albero pulito e commit annotato, cartella senza un run, GPU libera, sospensione e riavvii, dichiarazione di modello, precisione, VRAM e tempo.
5. **Backup:** nessuna copia su un secondo disco è annotata nel log. Va fatta prima di una notte di macchina.

Non bloccano il run: l'emendamento di U2 (riguarda il Mac), le correzioni 5–8 del report di C2 (dopo il run, per decisione), la lettura completa dei lavori vicini da parte di Anmol (prima della voce dei risultati), i file ufficiali di C1 e di E5 da far arrivare a Federico (servono alla replica), l'unione del ramo di Anmol in `main` (Parte E: il suo ramo ha la modifica a `tc_lib.py`; la pre-registrazione di C2 si cita per commit, `1a3171d`).

## 2026-12-01 — C2: aggiunta alla pre-registrazione definitiva (risposte di Angelo alle nove domande; cinque ritocchi; conteggi nuovi) (macchina: Mac di Anmol; nessun modello, nessun run; ramo `collab/anmol`)

**Stato.**
- Aggiunta alla voce "C2: pre-registrazione DEFINITIVA" (`1a3171d`), che resta com'è. Dove differiscono, vale questa.
- Scritta da Anmol con Claude Code dalle decisioni di Angelo dell'1/12 notte (voce "risposte di Angelo alle nove domande di C2", `7a2dbf9`; ad Anmol riferite anche su Discord alle 21:27 e alle 21:41).
- Il codice descritto è il generatore a `9a2c40c`, identico in `7a2dbf9`. Verificato qui: `git diff` vuoto su `c2_generate.py`, `c2_analyse.py`, `c2_report.py` e sul config di C2.
- Con questa aggiunta, per decisione di Angelo, la pre-registrazione di C2 vale come letta da lui.

### I cinque ritocchi

1. **Impronta abbreviata.** In `1a3171d`, `items_verb_free.jsonl` è scritta "4b75c363…a0bfd907". Il valore giusto, ricalcolato oggi sul file con `shasum -a 256`, è `4b75c3633277e25def72bedac4d1bd6a7360fdc4b2128fdea143f1c9c0bfd907`: abbreviato **"4b75c363…c0bfd907"**. Il config ha il valore intero giusto.
2. **Rimando a U2 (punto 12 delle decisioni dell'1/12).** Se la regola dell'N per E6 dà **N > 128**, M2(b) di U2 (chiamate tardive di Granite, generate fino a 128 token) **si rifà fino a quell'N prima di E6**. Lo dice anche l'emendamento di U2.
3. **C3 è definitiva, non una bozza.** La sua pre-registrazione è la voce "C3: pre-registrazione definitiva" (`19cc66e`), con il programma di analisi `scripts/c3_report.py` (`632024e`). Aspetta la lettura di Federico.
4. **Macchine.** La **workstation a noleggio esce** dalla lista: non è approvata, e prima di usarla ci si ferma a chiedere. Restano il run ufficiale sulla workstation e la replica sul PC di Federico. **Nessuna replica sul Mac** (risposta 9).
5. **Lavori vicini.** Vale la **deroga alla regola 9 decisa da Angelo**: per il run basta la lettura fatta sulla workstation l'1/12, nel browser e per parole chiave, i cui limiti sono descritti nella sua voce. **La mia lettura di persona** di Chen et al. (arXiv 2608.25198) §2.1, §2.3, App. D e di arXiv 2604.01202 §3.4–3.5 **può venire dopo il run, ma deve venire prima della voce dei risultati di C2.** Il dubbio su dove Chen aggiunga il vettore è chiuso da quella lettura [LETTERATURA: arXiv 2608.25198, letto sulla workstation]: lo stima sull'ultimo token del prompt e lo aggiunge all'uscita del layer a ogni posizione. Il disegno di C2 non cambia: noi interveniamo solo al primo passo, in greedy, fino a 400 token.

### Risposte di Angelo che cambiano il testo

- **Domanda 3, ingressi di C1.**
  - L'impronta di `summary.json` di C1 è nel config (`c1_summary_sha256: 9b37932456bdd8810215499432e2d7d699cf0a5e4bb57ced6dc38ea1a5e7d255`) e `add_c1_direction` si ferma se differisce.
  - Il controllo su `result_role`, un campo che `c1_run.py` non scrive, è tolto.
  - Il punto "Ingressi controllati" 3 della voce `1a3171d` si legge così: il riepilogo di C1 deve avere **quell'impronta**, oltre alla stessa revisione, alle àncore passate e all'esito 1 o 2. La riga 17 della tabella delle differenze è risolta.
- **Domanda 5, chiamata tagliata.** Una sola definizione ovunque: tagliata = aperta, non chiusa, fermata dal limite di 400 token; aperta e finita con end-of-text = non valida, contata a parte. In C2 era già così. U2 è allineato da due aggiunte al suo emendamento (`14ab27c` e la voce che segue questa).
- **Domanda 8, −ĝ nel braccio di rimozione.** Entra, con lo stesso criterio di −`v_pair` e −`v_nat` (Q2-R: estremi inferiori dell'IC di Δ e di Δ − casuale più forte, tra le 3, > 0). Anmol proponeva di no.
  - Da dichiarare: **C1 non dà un riferimento al primo token per la rimozione con ĝ**. C1 misura solo l'induzione sulle silenziose; il confronto "al primo token la toglie, entro 400 no" per −ĝ si legge solo dalla curva di C2 a N = 1.
  - Config: `removal_directions: [v_pair, v_nat, g_hat]`.
- **Domande 4, 6, 7 e 9**, senza cambiamenti al disegno:
  - K1 sulle repliche: stesso 3%, come condizione perché la replica conti; se scatta, quella replica è "da indagare" e gli esiti ufficiali non cambiano.
  - Nessuna riduzione: la prova dei tempi dà circa 5 ore.
  - Seed del bootstrap 0.
  - Nessuna replica sul Mac.

### Conteggi nuovi, verificati sul codice a `9a2c40c`

Verificati sul Mac con le funzioni del generatore (`load_e5`, `conditions`, `c3_conditions`) e i file veri di E5. ĝ è un segnaposto, solo per elencare le condizioni.

| | Richieste | Condizioni | Generazioni al massimo |
|---|---|---|---|
| principale, condizioni di C2: baseline, `v_pair`, `v_nat`, `v_act_late`, ĝ, casuali 0–4 | 392 | 10 | 3920 |
| principale, condizioni di C3: ĝ a 0.25, prefill | 392 | 2 | 784 |
| rimozione: baseline, −`v_pair`, −`v_nat`, **−ĝ**, −casuali 0–2 | 138 | **7** | **966** |
| **C2** | | | **4886** |
| **run intero (C2 + C3)** | | | **5670** |

Restano massimi: una richiesta che non supera il filtro della riga di base (K1) dà una sola generazione. Sostituiscono 828, 4748 e 5532 della voce `1a3171d`. Il riferimento naturale di C3 (riga di base della rimozione) non cambia.

## 2026-12-01 — U2: seconda aggiunta all'emendamento, tetto sulle chiamate non chiuse (decisione di Angelo; macchina: Mac di Anmol; nessun modello, nessun run; ramo `collab/anmol`)

**Stato.**
- Aggiunta alla voce "U2: emendamento" (1/12) e alla prima aggiunta (`14ab27c`), che restano come sono. Dove differiscono, vale questa.
- Decisione di Angelo dell'1/12 notte (voce "risposte di Angelo alle nove domande di C2", `7a2dbf9`; ad Anmol riferita anche su Discord).
- **U2 non parte finché Angelo non conferma queste due aggiunte insieme a C2.**

| | Vecchio | Nuovo |
|---|---|---|
| Tetto del punto 2 | **tagliate** (fermate dal limite) oltre il 10% delle chiamanti di un insieme → DA INDAGARE. La prima aggiunta diceva che le chiamate finite aperte non contano per il tetto | chiamate **non chiuse**, cioè tagliate dal limite **più** finite aperte con end-of-text, oltre il 10% delle chiamanti di un insieme → **DA INDAGARE**, non NON PASSA |

**Cosa non cambia.**
- Tagliata = aperta, non chiusa, fermata dal limite di 400 token.
- Denominatore di S3 = chiamanti meno le sole tagliate; le finite aperte restano dentro come non valide.
- S3 non definita (tutte tagliate dal limite) → DA INDAGARE.
- Il 10% esatto passa ("oltre"). Il tetto si legge al passo 3, sugli insiemi rimasti dopo S2, prima delle soglie di S3.

**Perché.** Con la prima aggiunta, se molte risposte di Granite finissero con end-of-text a chiamata aperta, quelle chiamate diventerebbero non valide e S3 darebbe NON PASSA, cioè il piano B, per quello che più probabilmente è un problema di formato o di arresto. Con il tetto sulle non chiuse quel caso torna "da indagare", come nel codice confermato l'1/12 mattina; cambia solo il denominatore di S3.

**Codice e prove** [NOSTRO RISULTATO: uscita dei comandi in sessione, 1/12; modello Granite minuscolo a pesi casuali, tokenizer vero di Granite].
- `configs/u2_granite_micro.yaml`: `s3_max_cut_rate` diventa **`s3_max_unclosed_rate: 0.10`**.
- `scripts/u2_granite_gate.py`: `validity` riporta `unclosed_rate` = (tagliate + finite aperte) / chiamanti; `decide_outcome` applica il tetto a quella quota.
- `scripts/u2_tiny_test.py`: quota delle non chiuse (2/10); un insieme con sole finite aperte (S3 definita, 9/12, quota 3/12); esiti con il 11% di non chiuse → DA INDAGARE; il 10% esatto → PASSA; molte finite aperte e S3 molto sotto 0.90 → DA INDAGARE e non NON PASSA; l'8% di non chiuse con S3 sotto soglia → NON PASSA.
- Prove: `u2_tiny_test.py` **50 su 50** su MPS (erano 46); `py_compile` di tutti gli script (32) OK.
