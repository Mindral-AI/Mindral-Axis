# Macchina: workstation del responsabile del progetto

Modello per `machine.md`. Sulla workstation, `machine.md` è una copia di questo file. Su un'altra macchina si crea un `machine.md` con la stessa struttura e i dati di quella macchina.

## Persona

- Ruolo: responsabile del progetto.
- Ore a settimana: circa 3 ore al giorno, la sera (tra le 19/20 e le 00/01), quindi ~15–20 ore a settimana [giorni effettivi da confermare].
- Esperienza: Python sì · PyTorch no · interpretabilità nessuna. Spiegare da zero tensori, device, hook e ogni concetto di interpretabilità.

## La macchina (rilevata il 23/11/2026)

- Windows 11 Enterprise LTSC 24H2, PC personale.
- NVIDIA RTX 3060 12 GB (bf16 supportato, driver con CUDA fino a 13.3). Budget reale: circa 10 GB, perché la scheda pilota anche il monitor.
- Intel i5-12400F (6 core), 32 GB di RAM.
- C: ha solo ~20 GB liberi: tutto ciò che è pesante va su D: (90 GB liberi).
- Python 3.13 di sistema: non usarlo per il progetto. L'ambiente è `D:\mindral\.venv` con Python 3.12, gestito da uv.
- WSL2: non contarci. Il report dà la virtualizzazione come disattivata, ma il dato non è affidabile.
- Disco USB: nel report non ha una lettera di volume. Non usarlo finché non lo abbiamo verificato insieme.

## Comandi su Windows

- La tua shell potrebbe essere Git Bash. I comandi PowerShell lanciali con `powershell -NoProfile -Command "..."`.
- Lancia Python sempre con l'interprete dell'ambiente: `D:\mindral\.venv\Scripts\python.exe` (in Git Bash `/d/mindral/.venv/Scripts/python.exe`). Installa i pacchetti con `uv pip install` dalla cartella del progetto.
- Le variabili impostate con `setx` valgono solo per i processi nuovi. Negli script imposta comunque `HF_HOME=D:\hf` prima di importare transformers.
- Prima di comandi che installano software, cambiano impostazioni di sistema o scaricano più di 1 GB, spiegami in una riga cosa fanno e poi procedi senza aspettare: niente richieste di semplice conferma per i passi già previsti dal piano (regola cambiata il 24/11/2026 su mia richiesta). Fermati e chiedi solo per ciò che è elencato in "Sicurezza e riservatezza Mindral", per azioni distruttive o irreversibili e quando ti allontani dal piano.

## Memoria GPU e disco (specifiche di questa workstation)

- Comodi in bf16: Gemma 3 270M, FunctionGemma, Granite 4.0 350M/1B, Qwen3.5-0.8B, Gemma 3 1B, Qwen3-1.7B, Qwen3.5-2B, Granite 4.0 Micro (3B).
- Al limite: Qwen3-4B, Gemma 3 4B, Qwen3.5-4B. Fuori: 7–9B (solo risorse esterne approvate).
- Disco D:: al massimo ~40 GB di modelli alla volta (`hf cache ls`, `hf cache rm`), sempre almeno 10 GB liberi, checkpoint in bf16 e diradati. Non aumentare il file di paging.
- Prima dei run lunghi: chiudere LM Studio.

## Fase 0 su questa workstation (completata il 24/11/2026; deviazioni nel log)

1. Chiedimi se ho il via libera Mindral e annota la risposta nel profilo. Senza via libera si fa solo il setup tecnico: pacchetti e modelli pubblici, nessun altro servizio esterno.
2. Installa uv. Crea `D:\hf`, `D:\uv-cache`, `D:\uv-python`. Imposta con `setx`: `HF_HOME`, `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` e `UV_TORCH_BACKEND=cu132`.
3. Crea l'ambiente: `uv venv --python 3.12`.
4. Installa PyTorch con `uv pip install torch --torch-backend=cu132`, poi lo stack di base.
5. Verifica la GPU: versione di torch, `torch.version.cuda` (attesa 13.2), CUDA disponibile, nome della GPU, bf16, VRAM libera.
6. Salva `uv pip freeze > requirements-lock.txt`. Inizializza git con un `.gitignore` che esclude `.venv*/`, `results/`, `data/raw/`, file di modello e attivazioni.
7. Esegui `smoke_test_hooks.py`, già nella cartella: non scarica niente e deve dare 9 controlli superati su 9 su cuda. Se fallisce, fermati e analizza prima di proseguire. Poi spostalo in `scripts/`.
8. Ricordami le cose che posso fare solo io:
   - nel pannello NVIDIA, "CUDA – Sysmem Fallback Policy" su "Prefer No Sysmem Fallback", se l'opzione c'è;
   - login a Hugging Face e licenze di Gemma e Llama, quando serviranno;
   - creare il profilo OpenReview e cercare un coautore esperto (mega-prompt.md §11).
9. Primo script: carica Qwen3-1.7B in bf16, applica il chat template con un tool di esempio e `enable_thinking=False`, stampa il prompt renderizzato, poi la probabilità del token `<tool_call>` su 5 prompt (alcuni richiedono il tool, altri no) e la VRAM usata. Poi spiegami i risultati.
