# Research log — Mindral "chiamate tool modelli"

Stato fasi: **Fase 0 completata il 24/11/2026** per i passi 1–9 di CLAUDE.md (setup, smoke test, primo script). Il criterio del mega-prompt §8 ("un risultato noto si riproduce") non è ancora soddisfatto: è stato fuso nel primo esperimento della Fase 1 (replica del vettore di tool-call), per decisione presa con l'utente.
Ultimo backup di `D:\mindral` su secondo disco: **mai** (progetto appena iniziato).
Versione di riferimento di `mega-prompt.md`: v2.1 (23/11/2026).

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
