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
