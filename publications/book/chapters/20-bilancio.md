# Il risultato che attraversa due modelli

## Due domande su una sola decisione

La prova più solida del progetto riguarda un punto preciso della generazione. Dato il prompt, il modello deve assegnare un punteggio al token che apre una chiamata e ai token che potrebbero comparire al suo posto. Il margine è la differenza fra il punteggio dell’apertura e quello della migliore alternativa. Con decodifica greedy, salvo pareggi, superare lo zero fa emettere l’apertura. La stessa variazione del margine può quindi spostare due richieste in modo simile e cambiare il primo token di una sola, perché partivano da distanze diverse dalla soglia.

Il gradiente del margine indica in quale direzione una variazione piccola dell’attivazione aumenta il margine più in fretta. Mindral-Axis ha mediato il gradiente sui prompt di stima, ha fissato la direzione risultante e l’ha provata in richieste tenute fuori da quella stima. Il confronto a norma uguale verifica quanto è efficace una perturbazione di ampiezza fissata. Il confronto fra proiezione e residuo verifica invece quanta parte dell’effetto è contenuta nella componente condivisa da direzioni costruite con ricette diverse.

## Quello che ha retto alla ripetizione

In Qwen3-4B la proiezione sul gradiente ha predetto 35 effetti medi, sette direzioni per cinque insiemi, con correlazione 0,912. In quattro direzioni, componenti comprese fra l’1,7 e il 3,4 per cento della norma al quadrato hanno recuperato fra il 97 e il 115 per cento dell’effetto medio sul margine. Il recupero può superare il cento per cento perché l’intervento è misurato a dose finita e perché la componente isolata e il residuo possono agire in versi opposti. La coerenza minima fra le direzioni stimate sui singoli insiemi è stata 0,597. Un valore medio efficace convive quindi con differenze legate alle richieste.

Granite 4.1-3B ha fornito un secondo confronto con un proprio gradiente. A dose 2, l’intervento ha indotto l’apertura in 116 delle 130 richieste senza verbi d’azione e in 152 delle 166 coppie riservate. A parità di dose, il vantaggio rispetto alla migliore direzione nativa concorrente è stato di 4,27 e 4,74 logit nelle due coorti. La proiezione della direzione naturale sul gradiente conteneva il 6,64 per cento della norma al quadrato e ha recuperato il 91–93 per cento dell’effetto medio. La replica riguarda il modo in cui si costruisce e si verifica il segnale causale nei due modelli. Ciascun gradiente appartiene allo spazio di attivazione del proprio checkpoint.

| Verifica | Qwen3-4B, C1 | Granite 4.1-3B, E6 |
| --- | --- | --- |
| Direzione sperimentale | Gradiente medio nativo | Gradiente medio nativo |
| Matrice del predittore | 35 celle, correlazione 0,912 | 44 celle, correlazione 0,975 |
| Proiezioni analizzate | Quattro contrasti, recupero 97–115% | Una direzione naturale, recupero 91–93% |
| Riserva rilevante | Coerenza minima tra insiemi 0,597 | Correlazione 0,829 nelle sole celle casuali |

## Come cambia il risultato quando si restringe il confronto

L’audit di E6 ha ricostruito la matrice delle 63.729 perturbazioni a partire dai checkpoint delle 873 richieste. Nella matrice primaria la correlazione sale a 0,975 sulle 44 celle ammesse. Se si tolgono i contrasti nativi e restano soltanto le 40 celle casuali, diventa 0,829. Il predittore conserva informazione anche nell’intervallo più stretto, dove gli effetti sono spesso piccoli. Il dato complessivo beneficia dell’intervallo più ampio coperto dai contrasti. Le due correlazioni descrivono griglie diverse da quella di C1 e vanno lette insieme ai loro confronti sperimentali.

Un secondo controllo ha ricampionato le richieste entro coorte e ha ricalcolato, a ogni ricampionamento, quale direzione di confronto era la più forte. Anche applicando a posteriori intervalli più severi alle quattro differenze principali, il limite inferiore più basso osservato è stato di 4,03 logit. La lettura vale per le coorti e le direzioni effettivamente campionate. Sul set TruthfulQA, le poche richieste ammissibili per l’induzione restano una stima descrittiva. Il filtro dei dati è parte del risultato.

## A quale passo si ferma la conclusione

C2 segue la generazione oltre il primo token e distingue un’apertura anticipata da una chiamata aggiuntiva entro un orizzonte fissato. C3 confronta le chiamate dopo l’intervento con lo stesso token di apertura imposto tramite prefill. Tra le 391 chiamate indotte nella comparazione, 387 passano i controlli strutturali e 365 hanno gli stessi token della continuazione con prefill. Nel campione per la revisione manuale ci sono 200 record associati a 157 richieste distinte. La lettura degli argomenti, il riferimento alla richiesta e la scelta dell’azione richiedono ancora quella revisione. Il dossier conserva i risultati automatici e i relativi denominatori.

La domanda sulla consapevolezza rimane sperimentale. Dopo una risposta Granite conserva informazione sull’errore che una sonda può leggere con più accuratezza. Nel test a bozza fissa, neutralizzare la componente e poi ripristinarla non ha modificato selettivamente la richiesta di verifica rispetto ai controlli. Per progredire serve ripetere una prova di questo genere su compiti nuovi, preservando la risposta primaria e controllando direttamente se la rappresentazione contribuisce alla decisione successiva.

Il libro si chiude con questi due esiti. Per la chiamata abbiamo una perturbazione verificabile che agisce sulla decisione di apertura in due checkpoint. Per l’errore abbiamo informazione decodificabile e una prova d’uso che resta aperta. Scriverli insieme permette di vedere dove finisce ciascuna inferenza e come controllarla.

> Riferimenti nel dossier. Manoscritto scientifico, sezioni su C1, C2/C3, E6, verifica indipendente e limiti. Supplemento esplorativo, prove di monitoraggio a risposta fissa.
