# Inventario della mappa dei parametri

## Struttura e intestazioni


L'archivio originale misura **60.581.616 byte** e contiene **39 file**. L'integrità CRC di ogni membro è stata verificata. SHA-256 dell'archivio `0e7c72af1df98f5f66840ed412b6bc7e22d64c3c9e24707d4acf472c839c505b`.

```text
parameter-map.zip
|-- manifest.json
+-- operands/
    |-- 0000.bin           # Prefill da 30 token e primo token emesso
    |-- 0001.bin
    |-- ...
    +-- 0037.bin           # Ultimo passo, con EOS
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


## Dieci righe verificate

**1. ID 7964672, coordinata [3889, 0]**

Tensore `model.embed_tokens.weight`, modulo `model.embed_tokens`. Passo 0, posizione assoluta 3. Peso 0.0341796875, operando 1, prodotto 0.0341796875.

**2. ID 7964672, coordinata [3889, 0]**

Tensore `model.embed_tokens.weight`, modulo `lm_head`. Passo 0, posizione assoluta 29. Peso 0.0341796875, operando 3.234375, prodotto 0.1105499268.

**3. ID 311164928, coordinata [0, 0]**

Tensore `model.layers.0.self_attn.q_proj.weight`, modulo `model.layers.0.self_attn.q_proj`. Passo 1, posizione assoluta 30. Peso -0.008056640625, operando 0.02514648438, prodotto -0.0002025961876.

**4. ID 315361282, coordinata [1, 2]**

Tensore `model.layers.0.self_attn.k_proj.weight`, modulo `model.layers.0.self_attn.k_proj`. Passo 2, posizione assoluta 31. Peso -0.001983642578, operando 0.15234375, prodotto -0.000302195549.

**5. ID 669814532, coordinata [3, 4]**

Tensore `model.layers.7.self_attn.v_proj.weight`, modulo `model.layers.7.self_attn.v_proj`. Passo 4, posizione assoluta 33. Peso 0.02294921875, operando -0.12109375, prodotto -0.002779006958.

**6. ID 1015868928, coordinata [0, 0]**

Tensore `model.layers.14.self_attn.q_proj.weight`, modulo `model.layers.14.self_attn.q_proj`. Passo 10, posizione assoluta 39. Peso 0.02416992188, operando -2.59375, prodotto -0.06269073486.

**7. ID 1024261639, coordinata [2, 7]**

Tensore `model.layers.14.self_attn.o_proj.weight`, modulo `model.layers.14.self_attn.o_proj`. Passo 10, posizione assoluta 39. Peso -0.0458984375, operando 0.78515625, prodotto -0.03603744507.

**8. ID 1053630239, coordinata [2, 31]**

Tensore `model.layers.14.mlp.down_proj.weight`, modulo `model.layers.14.mlp.down_proj`. Passo 16, posizione assoluta 45. Peso -0.017578125, operando 0.3359375, prodotto -0.005905151367.

**9. ID 1682826255, coordinata [3, 15]**

Tensore `model.layers.27.mlp.gate_proj.weight`, modulo `model.layers.27.mlp.gate_proj`. Passo 28, posizione assoluta 57. Peso -0.03393554688, operando 1.2109375, prodotto -0.04109382629.

**10. ID 1720572932, coordinata [4]**

Tensore `model.norm.weight`, modulo `model.norm`. Passo 37, posizione assoluta 66. Peso 2.1875, operando 1.7265625, prodotto 3.776855469.

Le righe 1 e 2 usano lo stesso peso nei due moduli che lo condividono. Il checkpoint e il manifest rendono ripercorribile il prodotto per qualsiasi coordinata coperta da quella generazione.

## Ricostruire una coordinata

Il manifest usa un intervallo semiaperto per ciascun tensore. Una coordinata si traduce nell’ID globale sommando l’offset in ordine per righe all’inizio di quell’intervallo. Il passo individua il relativo file binario e il fattore associato al modulo. Il file conserva intervalli e forma dei fattori, per leggere la coordinata corrispondente all’ingresso reale. Nel primo passo sono presenti operandi di tutte le posizioni del prefill. Nei passi successivi la posizione assoluta può essere maggiore del numero di righe del payload, perché il payload registra le nuove posizioni e la generazione riusa la cache.

Questo schema consente un audit in due direzioni. Dal parametro si ricava l’operando che ha incontrato a un determinato passo. Dal passo si possono individuare il modulo e il tensore che intervengono nella sua operazione. Nel modulo di embedding l’accesso è una selezione di riga. Nella testa lessicale lo stesso tensore è una proiezione. In una normalizzazione RMS il valore in ingresso è già riscalato. Una ricostruzione verificabile deve rispettare queste operazioni prima di calcolare il prodotto.

> Fonte di progetto. README del confronto R33, revisione 2d1cdb9.
