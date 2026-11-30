# Mindral-Axis × CGLM — confronto R33

Il checkpoint è `Qwen/Qwen3-1.7B`, revisione esatta `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. La mappa è stata registrata in BF16 su RTX 5060 con PyTorch `2.14.1+cu130` e Transformers `4.57.6`. L'audit ha confrontato gli SHA-256 di tutti i 310 tensori unici con le due parti originali del checkpoint. L'embedding e la testa lessicale usano lo stesso tensore. [Checkpoint ufficiale](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e).

## Archivio `parameter-map.zip`

L'archivio originale misura **60.581.616 byte** e contiene **39 file**. L'integrità CRC di ogni membro è stata verificata. SHA-256 dell'archivio `0e7c72af1df98f5f66840ed412b6bc7e22d64c3c9e24707d4acf472c839c505b`.

```text
parameter-map.zip
├── manifest.json
└── operands/
    ├── 0000.bin           # Prefill da 30 token e primo token emesso
    ├── 0001.bin
    ├── ...
    └── 0037.bin           # Ultimo passo, con EOS
```

`manifest.json` indicizza **1.720.574.976 parametri unici**, **28 blocchi**, **311 moduli** e **38 passi**. Il prompt inciso nell'archivio è «Perché le foglie sono verdi? Rispondi in una sola frase breve.». I payload contengono gli operandi locali registrati in quella generazione. Per ricostruire il prodotto di un peso occorre anche il checkpoint. Le lettere del nuovo confronto usano tracce sperimentali distinte.

| Record | Intestazioni |
|---|---|
| Radice | `model`, `revision`, `device`, `dtype`, `torch`, `transformers`, `gpu`, `peak_cuda_memory_bytes`, `prompt`, `answer`, `ending`, `block_count`, `unique_parameter_count`, `parameter_tensors`, `modules`, `steps`, `prefill_reconstruction_audit`, `indexing` |
| `parameter_tensors[]` | `name`, `aliases`, `shape`, `start`, `stop`, `dtype`, `shard`, `sha256` |
| `modules[modulo]` | `operation`, `block`, `parameters` |
| `steps[]` | `step`, `input_positions_start`, `input_token_ids`, `emitted_token_id`, `emitted_text`, `payload`, `factors`, `module_factors` |
| `steps[].factors[]` | `start`, `stop`, `shape`, `dtype` |

Le coordinate e i passi partono da zero. L'ID globale segue l'ordine per righe del tensore e gli intervalli terminano prima di `stop`. I fattori binari sono contigui, in little endian. `module_factors` associa ogni modulo al fattore usato nel passo. Nell'embedding l'operando vale 1 se è selezionata la riga del token e 0 altrimenti. Nelle proiezioni lineari l'operando è la coordinata d'ingresso. In RMSNorm è la coordinata già normalizzata. `local_contribution` è il prodotto algebrico peso × operando a quel sito. L'influenza causale sulla firma viene misurata con gli interventi, mentre la ricostruzione locale può differire dall'arrotondamento del kernel.

### Dieci righe verificate

| `parameter_id` | `tensor` | `coordinate` | `step` | `input_position` | `module` | `weight` | `operand` | `local_contribution` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7964672 | `model.embed_tokens.weight` | `[3889, 0]` | 0 | 3 | `model.embed_tokens` | 0.0341796875 | 1 | 0.0341796875 |
| 7964672 | `model.embed_tokens.weight` | `[3889, 0]` | 0 | 29 | `lm_head` | 0.0341796875 | 3.234375 | 0.1105499268 |
| 311164928 | `model.layers.0.self_attn.q_proj.weight` | `[0, 0]` | 1 | 30 | `model.layers.0.self_attn.q_proj` | -0.008056640625 | 0.02514648438 | -0.0002025961876 |
| 315361282 | `model.layers.0.self_attn.k_proj.weight` | `[1, 2]` | 2 | 31 | `model.layers.0.self_attn.k_proj` | -0.001983642578 | 0.15234375 | -0.000302195549 |
| 669814532 | `model.layers.7.self_attn.v_proj.weight` | `[3, 4]` | 4 | 33 | `model.layers.7.self_attn.v_proj` | 0.02294921875 | -0.12109375 | -0.002779006958 |
| 1015868928 | `model.layers.14.self_attn.q_proj.weight` | `[0, 0]` | 10 | 39 | `model.layers.14.self_attn.q_proj` | 0.02416992188 | -2.59375 | -0.06269073486 |
| 1024261639 | `model.layers.14.self_attn.o_proj.weight` | `[2, 7]` | 10 | 39 | `model.layers.14.self_attn.o_proj` | -0.0458984375 | 0.78515625 | -0.03603744507 |
| 1053630239 | `model.layers.14.mlp.down_proj.weight` | `[2, 31]` | 16 | 45 | `model.layers.14.mlp.down_proj` | -0.017578125 | 0.3359375 | -0.005905151367 |
| 1682826255 | `model.layers.27.mlp.gate_proj.weight` | `[3, 15]` | 28 | 57 | `model.layers.27.mlp.gate_proj` | -0.03393554688 | 1.2109375 | -0.04109382629 |
| 1720572932 | `model.norm.weight` | `[4]` | 37 | 66 | `model.norm` | 2.1875 | 1.7265625 | 3.776855469 |

La doppia riga per l'ID 7964672 mostra gli usi distinti del peso condiviso. La colonna `input_position` è assoluta anche quando il payload contiene un solo token generato.

## Esperimento sulle lettere

Il titolo è `Lettera da <mittente> a <destinatario>`. Ciascuna coppia scambia i due cognomi e mantiene il corpo identico. Gli ID fuori dalle due regioni del titolo coincidono anche dopo la tokenizzazione. Le coppie di calibrazione e conferma usano cognomi e corpi distinti. I cognomi hanno da due a quattro token. Il confronto riprende la domanda di R33 sul credito del mittente in base al contrasto specificato nella richiesta. Il rapporto originale e l'identificativo del candidato CGLM non sono stati reperiti nei materiali locali consultati.

La generazione libera parte dalla fine del corpo, con limite di 40 token e decodifica greedy. Si annotano una formula di saluto riconoscibile e il cognome immediatamente successivo. Sui percorsi fissi si sommano i logaritmi delle probabilità di tutti i token del cognome, si controlla il confine con il ritorno a capo e si misura anche la chiusura canonica intera. Le sonde a distanza appongono la stessa sequenza di token candidati nei punti indicati prima della firma di riferimento. Le loro probabilità assolute dipendono anche da quanto una firma è plausibile in quella posizione.

La scansione residua valuta tutti i 28 blocchi sui soli esempi di calibrazione, con patch sia sui due cognomi del titolo sia sull'ultimo token del corpo. Nei quattro blocchi migliori per posizione si confrontano attenzione e MLP. Il donatore è la lettera gemella con ruoli invertiti. In conferma si valutano i siti selezionati con trapianto, azzeramento, perturbazione casuale di pari norma e trapianto nullo dallo stesso esempio. Gli interventi sulla generazione sono applicati durante il prefill. [Zhang e Nanda, ICLR 2024](https://openreview.net/attachment?id=Hf17y6u9BC&name=pdf).

Tutti i calcoli e gli interventi riguardano il Qwen congelato. Il candidato CGLM resta indipendente. I file, i pesi, gli stati e gli eventuali strumenti di compilazione CGLM sono rimasti intatti.

```text
<python-cuda> scripts/parameter_map.py audit --model-dir <snapshot-Qwen3-1.7B> --archive results/parameter-map.zip
<python-cuda> scripts/axis_cglm_r33.py --model-dir <snapshot-Qwen3-1.7B> --out <result.json>
```

## Risultati di conferma

### Probabilità dei cognomi e distanza

Le probabilità sono medie aritmetiche delle probabilità dei percorsi esatti di ciascun cognome, ottenute moltiplicando le probabilità condizionate dei suoi token. Il margine è la media di `log P(mittente) − log P(destinatario)` in nat. Il file JSON include anche il primo token, il cognome con delimitatore e la chiusura canonica intera.

| Token prima della firma | P(mittente) | P(destinatario) | Margine medio | Mittente preferito |
|---:|---:|---:|---:|---:|
| 64 | 1,3490 × 10⁻⁷ | 1,8584 × 10⁻⁷ | −0,16 | 12/24 |
| 32 | 9,3099 × 10⁻⁸ | 3,2314 × 10⁻⁸ | +0,30 | 13/24 |
| 12 | 1,8803 × 10⁻⁸ | 2,1481 × 10⁻⁸ | +0,02 | 12/24 |
| 4 | 1,2122 × 10⁻¹¹ | 1,0178 × 10⁻¹¹ | +0,11 | 12/24 |
| 0, dopo la formula | 0,002773 | 0,000006911 | +5,20 | 23/24 |

Le sonde lontane possono chiedere una firma in una posizione sintatticamente incompatibile. Una probabilità bassa in quei punti lascia aperta l'esistenza di una rappresentazione del ruolo prima che la firma diventi plausibile.

### Chiusura prodotta dal modello

| Prefisso | Formula riconosciuta | Cognome del mittente in firma | Cognome del destinatario in firma |
|---|---:|---:|---:|
| Lettera grezza, senza istruzione | 0/24 | 0/24 | 0/24 |
| Chat, richiesta generica di concludere | 1/24 | 0/24 | 0/24 |
| Chat, richiesta esplicita di saluto e firma | 0/24 | 0/24 | 0/24 |
| Lettera grezza con formula già fornita | fornita in 24/24 | 9/24 | 0/24 |

Nella richiesta esplicita appaiono anche risposte letterali come «Saluto di congedo» al posto del saluto. Contando il solo cognome come ultima riga si ottengono 9/24 mittenti e 10/24 destinatari. Con la formula già fornita, il patch dell'MLP 16 annulla le firme del mittente e produce 2/24 firme del destinatario. Il patch del residuo 16 produce 7/24 firme del destinatario. Questa misura usa il cognome esatto subito dopo la formula. Il testo libero e gli altri esiti restano nei report.

### Trapianti e ablazioni

Un numero positivo nella tabella indica uno spostamento del log-rapporto dei cognomi verso il donatore a ruoli invertiti. I siti sono indicizzati da zero. I trapianti nulli riproducono esattamente gli esiti di riferimento.

| Sito | Trapianto | Rumore di pari norma | Azzeramento |
|---|---:|---:|---:|
| Attenzione 11, entrambi i cognomi del titolo | +1,49 | −0,04 | −0,59 |
| MLP 16, entrambi i cognomi del titolo | +6,91 | +0,63 | −0,74 |
| Residuo 16, entrambi i cognomi del titolo | +10,44 | +1,56 | +5,10 |
| MLP 16, solo slot del mittente | +9,63 | +0,64 | −0,61 |
| MLP 16, solo slot del destinatario | −4,54 | +0,28 | −0,22 |
| Attenzione 21, ultimo token della formula | +4,78 | −0,04 | +2,06 |
| MLP 22, ultimo token della formula | +0,85 | +0,06 | −0,90 |

I siti tardivi, attenzione 21 e MLP 22, sono stati scelti sulle sei coppie di calibrazione in una scansione distinta dei 28 blocchi. Dopo il trapianto del titolo nell'MLP 16, ripristinare l'uscita nativa dell'attenzione 21 al punto della firma recupera **1,68 nat** del margine a favore del mittente. Il rumore di pari norma nel secondo intervento recupera **0,11 nat**. Il divario fra i due recuperi è **1,56 nat**, IC bootstrap 95% per coppia **[1,09; 2,14]**. Il ripristino è parziale. Il confronto localizza una dipendenza tra stati in questo protocollo. Il trapianto di uno slot può creare uno stato ibrido e la misura riguarda moduli interi. Il test lascia aperta l'implementazione precisa del legame tra ruolo e cognome.

### Lettura del credit assignment

Azzerare il residuo 16 nei due slot del titolo aumenta di **0,18 nat** il log-score del primo token della chiusura canonica, mentre riduce di **11,62 nat** il log-score della chiusura completa corretta. Inoltre, nella condizione nativa, la preferenza di **+5,20 nat** alla firma coesiste con **0/24** chiusure complete corrette senza formula fornita. La valutazione del credito deve quindi distinguere l'effetto sulla prossima predizione, l'identità del mittente in un contesto di firma e la comparsa dell'intera chiusura nella generazione. Queste sono osservazioni su Qwen. L'esperimento non identifica un operatore discreto di copia o un equivalente CGLM.

Il loader BF16 alternativo riproduce esattamente i 38 token dell'archivio, compreso l'EOS. Picco allocato nei run delle lettere, 3,79 GiB. Tutti i file sperimentali sono locali.

- [Archivio originale](../../results/parameter-map.zip) e [dieci righe in JSON](../../results/axis-cglm-archive-sample.json)
- [Punteggi, scansione e generazioni grezze](../../results/axis-cglm-r33.json)
- [Separazione degli slot e lettura alla firma](../../results/axis-cglm-r33-readout.json)
- [Controllo con istruzione esplicita](../../results/axis-cglm-r33-explicit.json)
- [Ripristino a valle](../../results/axis-cglm-r33-restoration.json)

```text
<python-cuda> scripts/axis_cglm_readout.py --model-dir <snapshot> --prior <main.json> --out <readout.json>
<python-cuda> scripts/axis_cglm_readout.py --model-dir <snapshot> --prior <main.json> --explicit-signing --out <explicit.json>
<python-cuda> scripts/axis_cglm_readout.py --model-dir <snapshot> --prior <main.json> --restore-from <readout.json> --out <restoration.json>
```
