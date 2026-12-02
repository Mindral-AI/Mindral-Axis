# Schede di lettura e riproducibilità

## Come trovare i risultati nel volume

La prima parte è il libro in italiano. Le schede che seguono fissano revisioni e unità di misura. Il manoscritto in appendice è il testo scientifico in inglese su Qwen3-4B. Il volume storico delle evidenze conserva testi e registri dei tre autori al primo dicembre. Il supplemento del due dicembre raccoglie la serie esplorativa su Granite e le misure di verifica. Ogni allegato conserva la propria numerazione originale. I segnalibri PDF saltano al punto giusto nel volume riunito.

Le fonti storiche registrano lo stato osservato al momento della loro redazione. Per esempio, un inventario del primo dicembre può indicare che il riepilogo ufficiale C1 non era disponibile. Il manoscritto aggiornato registra il successivo recupero e riscontro dell’impronta. Confrontare data e versione permette di leggere entrambe le cose senza assegnare alla prima nota lo stato di oggi.

Errata per E1-a. Il manoscritto della precedente edizione descriveva 108, 47, 9 e 0 come conteggi di aperture sul lato clean. Il log originale al commit ef8990f li riporta come fallimenti di apertura per verbo. Sommano a 164 fallimenti e lasciano 336 aperture su 500, cioè 67,2%. Il manoscritto aggiornato e il capitolo E1 usano la lettura del log.

## Modelli e siti

| Modello | Uso in questo volume | Convenzione di lettura |
| Qwen3-0.6B | Piloti J-lens e domanda sul cielo | Blocchi Qwen da zero |
| Qwen3-1.7B | Mappa, C01, C02, record, verifica e lettere | Blocchi Qwen da zero |
| Qwen3-4B | E1–E5, C0, C1, C2 e C3 | Indice decoder 26 da zero |
| Granite 3.1 1B A400M | Geometria router ed esperti | Blocchi MoE da zero |
| Granite 4.0 Micro | Gate tecnico U1, U2 Mac non superato | Come da protocollo U |
| Granite 4.1-3B | Piano B U2 su CUDA | Primo token e generazione nel protocollo U |
| Granite 4.1-3B | Trasporto, allineamento e verifica | Uscite dei blocchi da uno |

Revisioni complete di riferimento: Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, Qwen3-4B 1cfa9a7208912126459214e8b04321603b3df60c e Granite 4.1-3B c0650403e44e78ec0262dab1c90914c65b196c4e. Per Qwen3-0.6B la prova storica identifica la revisione con il prefisso c1899de2. I nomi degli studi C1 e C01 identificano infatti esperimenti diversi e modelli diversi.

### Le condizioni hardware documentate

La mappa di Qwen3-1.7B e gli studi su record, firma e provenienza sono stati registrati su RTX 5060 in BF16. La replica C1 di Qwen3-4B usa BF16 e calcolo CUDA, con pesi di alcuni blocchi in RAM a riposo. Il run comune C2/C3 usa la PRO 4500 Blackwell con pesi e buffer in GPU, sempre BF16 e senza quantizzazione. I primi piloti Qwen3-0.6B sono su CPU in FP32. Anmol ha controllato il percorso M5/MPS. Il backend, il raggruppamento e la precisione sono parte dei dati operativi quando il margine è vicino a zero.

## Una cronologia dei passaggi

| Data nel log | Passaggio documentato |
| 29 novembre 2026 | Piloti J-lens su 0.6B e lettura dei pesi del Granite MoE |
| 29 novembre 2026 | Intervento manuale, scomposizione di blocco e letture del vocabolario |
| 30 novembre 2026 | Mappa Qwen3-1.7B, variabili latenti, concetti e record |
| 30 novembre 2026 | Risposta libera, lettere R33 e controllo invertendo ordine dei campi |
| 1 dicembre 2026 | C1 ufficiale, confronto 5060, protocollo comune C2/C3 |
| 2 dicembre 2026 | Replica C2/C3 completata, direzioni Granite conservate, gate U2 Mac e Piano B |

Il programma sperimentale di Angelo comprende il lavoro E1–E5 e la decisione ufficiale di C1 sulla workstation. Anmol contribuisce alle verifiche Apple Silicon, ai gate Granite e al disegno e all’implementazione delle verifiche preregistrate. Federico contribuisce alle prove sui modelli piccoli, all’analisi di parametri e lettere, alla replica C1, al controllo del parser e agli esperimenti e ai report della linea esplorativa. Il volume delle evidenze attribuisce le singole decisioni e conserva i materiali nella lingua del log.

## Impronte dei riferimenti

Un hash SHA-256 permette di controllare che il file letto abbia gli stessi byte del riferimento indicato. L’input di C2/C3 comprende due file ufficiali C1, distinti dagli omonimi prodotti dalla replica.

- C1 ufficiale, summary.json — 9b37932456bdd8810215499432e2d7d699cf0a5e4bb57ced6dc38ea1a5e7d255.
- C1 ufficiale, directions.safetensors — e2b98a59572ce20481e7b26b9a7c892e430fcf12bcfb16993e9fc07817a5558d.
- Granite, assi nativi e di trasporto — 81197ff44e1379687806d9b9bf9ea3f508f79b735cb27d679d372e3f7f68ff64.
- Granite e Qwen, assi mappati — 947684c55c14b4bd32e110d5db5426ded0e0e84fca59a7a4c206c54aabb07686.

Le prime due impronte identificano la direzione e la decisione ufficiale. Le altre identificano un archivio di direzioni native e un archivio derivato dall’allineamento. Se si rifà il calcolo, si controllano prima checkpoint, revisione del codice, template, insieme di stima e precisione, poi i valori di riferimento e la corrispondenza delle misure.

# Come leggere i risultati e i controlli

## Differenze fra gli endpoint

**Margine.** Differenza fra due punteggi. Per esempio, logit del token di apertura meno logit della migliore alternativa. Osservare una modifica del margine conserva informazione anche quando la scelta discreta rimane uguale.

**Sufficienza e necessità.** Nel manoscritto E1 sono misure continue del gap recuperato o rimosso fra le condizioni. La sufficienza causale di un trapianto in un diverso esperimento può invece essere espressa in numero di risposte spostate. Il nome della misura va letto con la sua definizione e il suo campione.

**Incidenza a orizzonte.** Quota di richieste per cui la prima apertura è apparsa entro una certa posizione. Domanda «c’è stata entro quella finestra?». C2 la legge insieme al momento dell’apertura, che può cambiare anche con quota finale simile.

**Validità strutturale.** Presenza di una chiamata chiusa che contiene oggetto, strumento, argomenti e tipi previsti. In alcune prove Granite si controllano anche i valori esatti. In C3 la lettura manuale degli argomenti aggiunge la corrispondenza al testo.

**Validità per caso ammissibile.** Combina la probabilità di aprire con quella di completare. La validità condizionata all’apertura va letta accanto a questo tasso, perché un intervento può aumentare la qualità fra pochi casi e ridurre la quota utile complessiva.

**Propensione alla verifica.** Differenza media fra la probabilità di verificare le bozze sbagliate e quelle giuste. Riportare anche la quota totale aiuta a vedere una variazione generale di soglia.

**AUROC.** Probabilità che un caso errato scelto a caso riceva un punteggio di errore più alto di un caso corretto scelto a caso, contando metà per i pareggi. Si può calcolare anche sul margine di verifica. Un valore vicino a 0,5 descrive un ordinamento debole, qualunque soglia si usi.

**Log-score della sequenza.** Somma dei logaritmi delle probabilità dei token della sequenza, ciascuno condizionato ai precedenti. È la misura del cognome completo in R33 e del relativo margine. Una preferenza condizionata alla formula fornita non dice quanto spesso la formula verrà prodotta autonomamente.

## I controlli che cambiano l’interpretazione

Un controllo casuale della stessa norma separa specificità direzionale e ampiezza della perturbazione. Il trapianto nullo controlla che la procedura di copia lasci invariato il riferimento. Un controllo in un sito indipendente, come la domanda sul sigillo, misura possibili effetti collaterali sul compito. Un intervento positivo, come togliere l’attenzione alla lettera effettiva nella prova di Granite, mostra che il meccanismo sperimentale riesce a cambiare l’accesso al contenuto. Gli esempi tenuti da parte separano la selezione del sito dalla stima di quanto funzioni. Quando una nuova manipolazione usa lo stesso insieme della conferma, il libro la registra come diagnostica.

Un effetto nullo è particolarmente informativo quando l’intervento ha ridotto la caratteristica bersaglio e quando il comportamento misurato era già possibile in condizioni di riferimento. Se la proiezione resta pressoché intatta, è il grado di manipolazione a essere incerto. Se un controllo esplicito è vicino al caso, è la competenza iniziale a limitare il test. Se l’effetto attraversa entrambi i punti ma cambia con il formato, la successiva prova deve tenere conto della forma dell’azione.

## Una scheda pratica per le prossime aggiunte

- Registrare commit del codice, checkpoint e template, con il punto esatto dell’intervento nel blocco.
- Conservare la definizione di campione, l’ammissibilità per braccio e la data di chiusura del run.
- Includere il contatore di richieste, non solo il numero totale di generazioni.
- Riportare risultati appaiati per la stessa richiesta e intervalli secondo l’unità stabilita.
- Conservare output grezzi, controlli non riusciti e deroghe, insieme alla loro ragione.
- Annotare quando cambia una misura e mantenere una tabella con la definizione precedente.
- Indicare il grado di generalizzazione valutato: nuove richieste, formati, compiti o architetture.

# Letture scientifiche collegate

Il lavoro sull’apertura degli strumenti di Gong e colleghi fornisce il confronto sulle coppie. Chen e colleghi studiano il controllo graduabile del tasso di chiamata. Wu e colleghi analizzano soprattutto l’identità dello strumento scelto e la sua leggibilità. L’analisi Mindral-Axis su C1 mette a confronto gli effetti medi di direzioni stimate in modi diversi, mediante proiezioni sul gradiente del margine. Il libro conserva questi endpoint distinti per collocare i risultati nel lavoro già pubblicato. [Gong e colleghi](https://arxiv.org/abs/2610.09624v2) · [Chen e colleghi](https://arxiv.org/abs/2608.25198) · [Wu e colleghi](https://arxiv.org/abs/2605.07990)

Il lavoro di Gurnee e colleghi sul J-space propone una lente costruita trattando localmente il trasporto attraverso i blocchi e connette verbalizzazione e uso delle rappresentazioni. I piloti di Mindral-Axis riprendono alcune idee in un compito delimitato e seguono la scelta del record fino ai meccanismi di attenzione. [Gurnee e colleghi](https://transformer-circuits.pub/2026/workspace)

Le prove di introspezione di Singh, Linzen e Ravfogel motivano controlli che mantengono identico il testo visibile e cambiano effettivamente lo stato. I lavori di Kumaran sulla fiducia dopo la risposta e sulla disponibilità a consegnarla chiariscono perché una direzione che controlla l’azione potrebbe misurare diverso contenuto rispetto alla correttezza. L’inquadramento di Butlin e colleghi aiuta a formulare proprietà funzionali osservabili. [Singh, Linzen e Ravfogel](https://arxiv.org/abs/2605.26242) · [Kumaran e colleghi](https://arxiv.org/abs/2603.17839) · [Kumaran](https://arxiv.org/abs/2606.29490) · [Butlin e colleghi](https://pubmed.ncbi.nlm.nih.gov/41219038/)
