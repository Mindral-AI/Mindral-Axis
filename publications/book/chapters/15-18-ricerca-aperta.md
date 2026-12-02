# Che cosa dicono i pesi di un esperto

## Un terzo Granite

Il lavoro sui pesi degli esperti concerne Granite 3.1 1B A400M Instruct. Si tratta di un checkpoint diverso sia dal 4.0 Micro del gate U1 sia dal 4.1-3B usato per il trasporto. In un modello a miscela di esperti, il router sceglie quali reti elaborano una rappresentazione in ciascun blocco. In questo checkpoint ogni blocco ha 32 esperti e ne seleziona otto per token. Una statistica della matrice del router descrive quali direzioni possono cambiare la preferenza relativa fra gli esperti. Una statistica delle matrici di uscita descrive che cosa quei moduli possono scrivere nello stato.

Nella prima analisi leggemmo le 24 matrici dei router e tutte le matrici di uscita nei blocchi 0, 11 e 23, a indice zero. Si toglie la media dalle righe del router, perché una componente comune aggiunge lo stesso punteggio a tutti gli esperti e lascia immutato il loro ordinamento. Il rango effettivo varia da 10,47 nel blocco 15 a 22,76 nel blocco 2. Il rango effettivo descrive come l’energia si distribuisce fra le direzioni, usando una misura continua anche quando il rango algebrico è intero.

## Affinità fra il router e il suo esperto

Nei tre blocchi osservati, l’energia proiettata media della matrice di uscita di un esperto lungo la sua direzione di routing era maggiore di quella lungo le direzioni degli altri esperti del blocco. I rapporti erano 2,65, 2,24 e 1,53. Questo legame è misurato nei pesi, prima di vedere quale esperto entri in azione su una richiesta. Le statistiche richiedono un’osservazione della dinamica per acquisire un significato specifico sul tool calling.

Ci sono due punti sperimentali possibili. Lasciare che il router scelga normalmente e modificare l’uscita di un esperto già selezionato isola un contributo tra quelli attivi. Cambiare la scelta del router mentre si conserva il resto indaga il ruolo dell’instradamento. Per confrontarli servono richieste appaiate, misura per token, ammissibilità definita prima dell’intervento e controlli appaiati per norma o massa di gating. È una prosecuzione del primo censimento dei parametri e fa parte delle domande aperte.

Nel Granite denso 4.1-3B fu invece possibile scomporre il contributo di gruppi di teste di attenzione del blocco 29 e unità MLP del 30. Le due strutture esercitano una funzione diversa rispetto a un router fra esperti. Il confronto sarà utile quando si potrà misurare lo stesso endpoint in architetture dense e miste, mantenendo identificabili gli interventi di ciascuna.

> Fonti di progetto. Commit 25f27ac e rapporto granite-router-weights-centered.json. [Configurazione Granite 3.1 1B A400M](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct/blob/0da7a48b0276d500ce5922fd2b33944091fc6c09/config.json)

# Qwen può accorgersi che sta per sbagliare

## Dare al modello una seconda scelta

La prova su Qwen non iniettava un concetto. Il modello formulava una bozza e doveva scegliere se consegnarla o chiedere verifica. Per distinguere la bozza dall’azione servono un formato leggibile e un’azione che il modello possa emettere liberamente. Dopo i primi fallimenti di formato, il disegno finale usò risposte numeriche e due codici di azione disgiunti, 0 e 9. I prefissi furono scelti su 108 problemi di sviluppo. I 360 problemi di conferma rimasero nuovi. Le soluzioni furono verificate indipendentemente.

Una sola bozza era fuori formato. Fra le 359 ammissibili, 98 risposte erano corrette e 261 errate. Qwen richiese verifica per 203 errori e 71 risposte corrette. Il divario era +5,3 punti percentuali con intervallo da −4,4 a +15,9. Tenendo fissa la quota totale di 274 richieste, i riferimenti basati su confidenza o difficoltà stimata intercettavano 201 errori, due meno del modello. Invertire l’ordine delle opzioni, a parità di problema, bozza e codifica, cambiava la decisione in 160 casi. Nei controlli che invertivano la correttezza, sette richieste in più favorivano la verifica sulla bozza errata e sei favorivano quella sulla bozza corretta.

Questi numeri mostrano quanto basta per costruire un test più specifico. L’azione è disponibile. La propensione a usarla cambia molto con l’interfaccia. La differenza fra errore e correttezza è piccola rispetto a quella variabilità. Una prova di metacognizione dovrebbe mantenere la preferenza per la verifica sugli errori quando l’azione si trova in un ordine o una codifica diversa.

## Seguire un predittore fra due formati

Una seconda prova stimò la direzione interna che aiutava a predire l’errore dopo la bozza. Si scelse un sito in calibrazione e si tenne ferma la direzione. Nel formato A, il riferimento raggiunse AUROC 0,612 e il predittore con attivazione 0,672. Il guadagno aveva intervallo da −0,007 a +0,133. Un primo formato alternativo emetteva troppo poche risposte utilizzabili. Una riparazione su sviluppo produsse output interpretabili e, sui nuovi problemi, AUROC di 0,497 per il riferimento e 0,543 con il segnale. Anche il secondo intervallo comprendeva zero.

Sottrarre la componente al blocco 27 riduceva il valore assoluto mediano del coefficiente da 35,15 a 0,114 nel formato riparato, già dopo l’arrotondamento BF16. Al livello del comportamento, cambiavano zero decisioni su 502 nel primo formato e zero su 494 nel secondo, contando entrambi gli ordini. Non cambiava nemmeno la seconda risposta nei 251 e 248 casi validi. Il ripristino algebrico riproduceva gli output e il controllo di pari norma produceva cambiamenti di probabilità dello stesso ordine. Il test dimostra una capacità di togliere la proiezione candidata e misura un effetto comportamentale nullo nel disegno usato.

Questo esito orienta la ricerca in due modi. Un predittore che sopravvive debolmente a un cambio di superficie può avere accesso a qualcosa che il modello non impiega nell’azione. E se leggiamo una posizione alla fine del ragionamento primario, potremmo catturare insieme il punteggio della bozza, il suo contenuto e la disponibilità a consegnarla. Su Granite abbiamo provato a controllare questi tre elementi separatamente.

> Fonti di progetto. Commit 0d63e7f e 75e764b. Baseline, riparazione di formato e interventi sono riportati separatamente nell’appendice delle evidenze.

# Granite dopo aver già risposto

## Una risposta ferma e una decisione nuova

Nelle prime prove su Granite, 32 domande con informazioni esplicitamente mancanti produssero 32 verifiche e altrettante domande con risposta certificata produssero zero. Su 160 domande risolvibili, il modello chiedeva verifica in zero dei 90 casi destinati a una risposta errata e due dei 70 corretti. Un intervento appaiato capace di creare un errore fece vincere la verifica 22 volte contro 13 quando competeva con i token della risposta. Separando la scelta d’azione, il confronto diventò 17 contro 19 su 54 casi validi. Il logit di verifica era compatibile con uno spostamento nullo. Perdere fiducia in una scelta può cedere spazio a un’altra per semplice competizione di punteggi.

La modifica proposta a quel punto fu spostare il test dopo la bozza. Granite emetteva una lettera, poi doveva consegnarla o chiedere una verifica. Nelle condizioni controfattuali, la sequenza di token, lettera e ritorno a capo compresi, restava identica. Una proiezione dello stato cambiava effettivamente. Ricalcolare lo stesso testo deterministicamente senza interventi può invece ricostruire gli stessi stati. È proprio qui che il confronto va oltre un secondo lettore che valuta la sola frase visibile. Un classificatore con il solo input può altrimenti imitare una capacità attribuita a un accesso privilegiato. [Singh, Linzen e Ravfogel](https://arxiv.org/abs/2605.26242)

## La misura e il problema della formulazione

La misura primaria M è la probabilità di verificare data una bozza errata meno la probabilità di verificare data una bozza corretta. Un suo aumento può dipendere da un diverso punto di soglia della scelta binaria. Per questo si valuta anche l’AUROC del margine fra verifica e consegna, che considera l’ordinamento dei casi. I due numeri sono interpretabili insieme alla quota totale di richieste di verifica.

Nel primo studio dopo la risposta, 216 bozze su 320 erano lettere utilizzabili. Con l’istruzione standard, M era +17,1 punti e l’AUROC 0,578. Con due istruzioni mai usate in calibrazione, M era −10,1 punti e l’AUROC 0,406. Una scansione in calibrazione scelse una coordinata nel blocco 34. L’aggiunta al riferimento portò l’AUROC di previsione dell’errore da 0,740 a 0,765, con incertezza compatibile con zero. I primi tentativi di sottrazione e ripristino ebbero effetti piccoli.

Il controllo di attenzione tolse accesso al ritorno a capo immediatamente successivo alla bozza mantenendo gli ID identici. Granite seppe ripetere la lettera in tutti i 108 casi di audit. La rimozione dell’attenzione al ritorno a capo aumentava l’AUROC rispetto al riferimento in entrambe le letture. Togliere invece l’accesso diretto alla lettera ridusse il richiamo a 77/108. Quest’ultima prova mostra che la manipolazione poteva interrompere l’accesso a un contenuto, mentre il ritorno a capo non mostrava la dipendenza causale cercata.

![Granite dopo la bozza. Predizione con e senza segnale interno, e misura della scelta dopo gli interventi.](granite_verifica_post_risposta.png)

## Due nuove coorti e una domanda causale ancora aperta

La replica tenne ferma la direzione e aggiunse al riferimento le caratteristiche del testo, i punteggi della risposta primaria e una rilettura testuale indipendente. Nelle due nuove coorti, l’aggiunta dell’attivazione aumentò l’AUROC da 0,689 a 0,760 e da 0,705 a 0,758. I guadagni appaiati erano 0,072 con intervallo da 0,043 a 0,098 e 0,053 con intervallo da 0,016 a 0,085. I campioni erano disgiunti e appartenevano alla stessa famiglia sintetica.

Il primo tentativo causale prima della risposta cercò un intervento che rispettasse la scelta e la fiducia. Solo 21 delle 435 bozze incontravano le tolleranze congiunte e il segnale cadeva di circa l’uno per cento. La manipolazione era troppo debole per escludere l’uso della componente. Il secondo tentativo intervenne dopo la scelta sulla rappresentazione della lettera al blocco 30, prima dello stato post-risposta al 34. La proiezione centrata associata all’errore era quasi azzerata in media. Il ripristino tornava al valore originario con errore medio assoluto intorno a 0,002. In 160 casi controllati i punteggi precedenti dell’intero vocabolario erano esattamente uguali e Granite ripeteva sempre la lettera.

Con 320 casi, la scelta di verifica variava di −1,3 punti o +1,9 a seconda della formulazione, con entrambi gli intervalli comprendenti zero. Il ripristino non mostrava il pattern selettivo rispetto ai controlli. La prova positiva è sulla leggibilità indipendente dall’insieme di riferimento. Misurare l’uso causale resta il punto successivo. Un segnale può invece riflettere propensione a consegnare, come suggeriscono ricerche sulla fiducia verbalizzata e sull’astensione. [Kumaran e colleghi](https://arxiv.org/abs/2603.17839) · [Kumaran, fiducia e propensione a consegnare](https://arxiv.org/abs/2606.29490)

## Tre confronti sullo stesso problema

| Confronto | Che cosa tiene fisso | Che cosa misura |
| Rilettura testuale | Testo della domanda e bozza | Quanto un osservatore può apprendere dal testo visibile |
| Predizione con attivazione | Stessi dati di sviluppo e riferimento | Informazione aggiuntiva disponibile alla sonda |
| Ablazione e ripristino | Testo, scelta primaria e procedura di verifica | Dipendenza causale della scelta dalla componente |

Il modello che rilegge una risposta può inferire un errore semplicemente risolvendo di nuovo la domanda. Aggiungere i punteggi originali della risposta al riferimento controlla anche una parte dell’informazione già disponibile al momento della scelta. L’aumento replicato dell’AUROC ci dice che la coordinata post-risposta aggiunge informazione a quel riferimento. L’ablazione con ripristino controlla una domanda più restrittiva, perché chiede se la rappresentazione entra in un’azione osservata. In questa edizione le tre righe della tabella restano il modo di leggere il caso positivo e il caso nullo insieme.

> Fonti di progetto. Supplemento esplorativo, esperimenti prima e dopo la bozza, e artefatti gran_error_replication.json e gran_fixed_answer_test.json.

# Domande da lasciare aperte

## Dove potrebbe trovarsi una rappresentazione di secondo ordine

Granite presenta informazioni sull’errore decodificabili dopo la risposta. Qwen usa una rappresentazione del record attraverso token e blocchi successivi. La combinazione invita a disegnare una prova più precisa: cercare un punto che rappresenti una proprietà della propria elaborazione e misurare se il modello lo usa con testo, risposta e punteggi primari mantenuti sotto controllo. Le due linee già svolte fanno da riferimento per le parti diverse della domanda.

Una prova positiva dovrebbe attraversare almeno tre passaggi. La direzione predice l’errore su compiti e formati mai usati nella stima. Toglierla riduce la preferenza di verificare errori, mentre l’accuratezza del compito primario e la possibilità di ricordare la bozza restano comparabili. Ripristinarla fa tornare il comportamento in modo più selettivo di interventi casuali appaiati. I dati attuali distinguono questi traguardi, con evidenza positiva per alcune letture e limiti nelle prove d’uso. Questa distinzione permette di valutare progressi anche quando la prova causale fallisce.

## Sei domande che il programma può ancora mettere alla prova

| Domanda | Prova da sviluppare |
| Provenienza del contenuto | Indizio implicito e interno appaiati su forza semantica e distanza |
| Monitoraggio dell’errore | Blocco e ripristino a testo e bozza fissi, su nuove famiglie di compiti |
| Autocontrollo | Separare capacità di aggiornare lo stato e scelta autonoma di farlo |
| Condivisione fra sottosistemi | Misurare accesso in compiti diversi e perturbare il passaggio |
| Continuità | Seguire la stessa informazione attraverso token, compiti e ritardi |
| Ruolo degli esperti | Confrontare contributi a routing fisso con cambi controllati del router |

L’impostazione degli indicatori distingue le proprietà funzionali valutabili e le interpretazioni sulla coscienza. Butlin e colleghi derivano indicatori da più teorie. Il lavoro sullo spazio di lavoro dei modelli propone rappresentazioni verbalizzabili e riutilizzabili come obiettivo sperimentale. In Mindral-Axis la domanda più vicina è se una proprietà della rappresentazione viene condivisa e usata fra computazioni diverse. I test su record, chiamate e verifica sono un inizio per misurare quella proprietà, con siti e formati concreti. [Butlin e colleghi](https://pubmed.ncbi.nlm.nih.gov/41219038/) · [Gurnee e colleghi](https://transformer-circuits.pub/2026/workspace)

## Il quesito della compilazione

R33 introduce una diversa forma della domanda. Compilare un circuito per un compito delimitato, ricostruire la funzione di un Transformer in tutti i suoi contesti e scrivere pesi equivalenti con risorse limitate sono problemi differenti. Una mappa che conserva ogni peso e gli operandi di una generazione permette di ripercorrere quella traccia. Il modello può produrre tracce diverse quando il prompt o la generazione cambiano. Un meccanismo semplice che spiega alcuni scambi di record può essere un candidato per un problema ristretto. Una proposizione di impossibilità sul caso generale richiederebbe formalizzare la classe dei modelli, il criterio di equivalenza, le risorse e i compiti ammessi, quindi ricavare una dimostrazione o un limite. Il lavoro sperimentale ha individuato dissociazioni del credito, che costituiscono vincoli per quella formalizzazione.

## Il capitolo che verrà dopo

C2 distingue anticipo e incidenza entro 400 token. C3 documenta la validità strutturale dopo apertura e lascia da leggere la pertinenza degli argomenti. L’esito Mac di U2 e la prova del Piano B fissano i limiti di ammissibilità del confronto. Il trasferimento empirico fra Qwen e Granite 4.1-3B rimane leggibile insieme ai controlli per categoria. E6 sul Pod ha confrontato il primo token con una direzione nativa in una seconda famiglia. Il libro resta aperto alla lettura dei campioni C3, alla replica di E6 sulla workstation e alle prove sulla capacità di usare un segnale d’errore a testo fissato.

L’ultima immagine è la stessa dell’inizio. Quaranta chiamate, otto, quaranta. Sappiamo a quale livello quella sequenza vale e quali richieste l’hanno prodotta. Ci manca l’equivalente per un modello che riconosce un proprio errore e sceglie di agire in base a quella informazione. La differenza tra i due riscontri è la domanda che il libro lascia al capitolo successivo.
