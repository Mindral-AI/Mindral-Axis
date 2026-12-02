# Che cosa significa osservare una decisione

## Una domanda che si possa mettere alla prova

Un modello linguistico produce il testo un token alla volta. Fra la richiesta e il prossimo token c’è una sequenza di trasformazioni numeriche. Mindral-Axis nasce dal tentativo di seguire quelle trasformazioni mentre il modello sceglie che cosa fare. Lo stesso programma ha incontrato tre forme della domanda: quale record usare, quando ricorrere a uno strumento e quando chiedere che la risposta venga verificata. La difficoltà cresce dal primo caso al terzo. Un record ha un’identità definita nella richiesta. Una chiamata ha un marcatore e una struttura osservabili. Una verifica è informativa sullo stato del modello soltanto se è legata alla qualità della sua elaborazione, anche quando il testo e le alternative restano gli stessi.

La parola «decisione» qui ha un significato operativo. Si possono confrontare due cognomi, due valori o il token di apertura di una chiamata e la migliore alternativa. Il modello assegna loro punteggi. Quando il protocollo usa una generazione greedy, il punteggio maggiore governa il prossimo token. Un cambiamento del punteggio modifica la preferenza. Un cambiamento del token segnala anche il superamento di una soglia. Una stringa intera, infine, richiede una serie di scelte condizionate da ciò che è già stato scritto. I tre livelli possono muoversi in modo diverso.

## Pesi, stati e posizioni

I pesi sono i numeri salvati nel checkpoint. Le attivazioni sono i numeri che cambiano al variare delle richieste. Ogni blocco di un Transformer lavora su una rappresentazione per posizione. L’attenzione permette a una posizione di usare informazioni delle precedenti. Un sottoblocco MLP trasforma lo stato in quella posizione. Entrambi aggiungono contributi al flusso residuo, che porta lo stato da un blocco al successivo. Lo stesso peso può quindi essere applicato a operandi diversi a ogni posizione e a ogni passo.

Un intervento può cambiare una sola coordinata, riprodurre la direzione media di una famiglia di richieste o sostituire l’intera attivazione con quella di una passata di riferimento. Se usiamo il valore della passata gemella, parliamo di trapianto di attivazione. Sottrarre una componente stimata è un’ablazione. Il ripristino introduce di nuovo una componente o un’uscita precisa in un punto successivo. Ogni intervento ha un sito, una posizione, un’ampiezza e un ramo di riferimento. Cambiare uno di questi elementi può cambiare il fenomeno che stiamo misurando.

## Una bussola per leggere le prove

La prima evidenza è la leggibilità. Un classificatore addestrato su stati interni può riconoscere una proprietà su esempi nuovi. La seconda è la sufficienza causale: aggiungere o sostituire una rappresentazione muove una decisione osservabile. La terza riguarda la dipendenza: riportare quella componente a un riferimento riduce l’effetto, e ripristinarla lo fa tornare. La domanda più forte riguarda la computazione spontanea: il modello passa per lo stesso punto senza un nostro intervento iniziale? Il test di Granite con chiamate spontanee mostra perché vale la pena porre l’ultima domanda separatamente.

Una direzione può essere distribuita su migliaia di coordinate. La sua lunghezza si distingue dall’angolo con un’altra direzione. La norma permette di appaiare un intervento con un controllo casuale della stessa dimensione. L’angolo permette di chiedere se due effetti hanno una componente in comune. Qui il confronto procede sempre entro una base di coordinate definita per il modello o attraverso una mappa stimata esplicitamente tra due basi diverse.

## Dalla coscienza a una serie di prove funzionali

La domanda originale riguardava uno spazio latente di pensiero e la possibilità di una forma di coscienza. Per fare ricerca sperimentale, il progetto ha tradotto quella domanda in proprietà separabili. Si può cercare una rappresentazione che descriva la fonte di un contenuto, una stima dell’errore o un segnale che controlli la scelta di chiedere aiuto. Una dimostrazione di monitoraggio funzionale richiederebbe che la rappresentazione sia utilizzata e che l’uso si possa separare dal compito primario. L’esperienza soggettiva richiede criteri ulteriori, al di là delle misure raccolte qui.

> Fonti di progetto. Introduzione, metodi e limiti del manoscritto in appendice. Nel volume delle evidenze, le pagine dedicate alle prove iniziali seguono le ipotesi e le loro revisioni.

# Il blocco 14 e la domanda sul cielo

## La prima perturbazione manuale

Il pilota partì da Qwen3-0.6B, su CPU in FP32, con quattro contrasti costruiti per l’uso di strumenti. Si stimarono direzioni lessicali mediante un Jacobiano locale e si confrontarono piccole ricostruzioni sparse con righe della testa lessicale e dizionari casuali. Era una versione ristretta della domanda sul J-space: con quale combinazione di direzioni collegate ai token possiamo leggere una differenza fra stati e farle conservare un effetto? La derivata locale venne verificata con differenza finita. I quattro prompt a favore della chiamata avevano margine positivo, i quattro di risposta diretta fortemente negativo. Il risultato appartiene a un campione piccolo, utile per scegliere la prova successiva.

La coppia sul meteo a Bologna diede un vettore da manipolare a mano all’ingresso del blocco 14, contato da zero. Sulla richiesta lontana dalla soglia, una dose positiva di 2 spostò il margine da −25,593 a −7,458. La chiamata rimase dietro all’alternativa. Su una richiesta vicina alla soglia una sottrazione di 0,1 fece invece passare il margine da +0,679 a −0,057. Il primo token cambiò da <tool_call> a «To». Il confronto fra i due casi chiarì subito come una perturbazione forte sul punteggio e un cambiamento visibile sul token dipendano anche dalla distanza iniziale dalla soglia.

## Dentro il blocco

Si poteva scomporre la differenza all’uscita del blocco in tre contributi: il residuo in ingresso, l’uscita dell’attenzione e quella dell’MLP. Reintrodurre la somma all’ingresso del blocco 15 riproduceva quasi esattamente lo stato e il margine della passata perturbata. Applicare separatamente i contributi dava effetti diversi. Nel riferimento di Bologna, rimettere l’uscita originaria dell’MLP riportava il margine a +0,291. Rimettere l’uscita dell’attenzione lasciava un margine di −0,393. Quando si cambia l’attenzione, l’MLP ricalcola il proprio contributo sul nuovo residuo. Anche con una scomposizione aritmetica esatta, l’effetto di un intervento dipende dalla sequenza dei calcoli.

Il percorso venne esaminato su richieste nuove vicino alla soglia, con un criterio fissato sul solo margine di base. Si confrontarono ripristino delle uscite, rumore della stessa norma e generazioni fino alla chiusura del tag o a un limite breve. Una seconda serie tenne fissi gli ID di quasi tutto il prompt e scambiò l’ordine delle istruzioni d’uso. Il lavoro precedente alla localizzazione del record fu quindi una serie di verifiche sui siti, sui testi e sui controlli, ciascuna con il proprio campione.

## Il blocco genera davvero un token

Per rispondere alla domanda «che token genera nel blocco 14?», proiettammo l’attivazione intermedia sul vocabolario usando normalizzazione e testa di uscita finali. Nel caso di Bologna la lettura del blocco metteva «###» al primo posto e il marcatore di chiamata all’incirca al rango 118.514. La rete completa sceglieva proprio il marcatore. Era possibile intervenire sul percorso già al blocco 14 pur trovando una candidatura molto bassa del token con quella lettura anticipata.

Facemmo poi generare a Qwen una risposta completa in italiano sul colore del cielo, senza strumenti. Il modello produsse 55 token testuali e terminò al passo 56. Il primo candidato della lente al blocco 14 non coincise mai con i 55 token effettivi. Una volta il token emesso rientrò fra i primi cinque. Il suo rango mediano era 12.259. In uno dei primi passi, la lente mise «light» in testa, mentre il modello emise l’inizio di «luce». L’affinità lessicale è leggibile a posteriori e resta un’osservazione singola. La spiegazione completa attribuì erroneamente il colore agli ultravioletti. I token prodotti e la correttezza scientifica della frase sono due misure distinte.

## Il controllo sulla regola fittizia

Provammo a trasferire la direzione a un gioco di carte con una semplice regola di risposta e rifiuto. Scambiare la corrispondenza fra azione e lettera separava l’azione dal simbolo di uscita. Il controllo di Bologna riprodusse lo spostamento già osservato. Nel gioco nessuna delle sedici decisioni cambiò, con entrambe le direzioni di intervento e con il controllo casuale. Il modello seguì la regola in dodici casi su sedici, inclusi gli otto casi in cui doveva rifiutare. Il perimetro di quello che avevamo trovato risultò più preciso: una leva locale per una scelta di tool in quel contesto e a quella dose.

> Fonti di progetto. Log ai commit 25f27ac, 0cba733, 4b642e1, 47de751, 326d2ed, beed5d1 ed edc2fa2. I dati dei piloti e le condizioni distinte sono conservati nel volume delle evidenze.

# Una generazione percorsa parametro per parametro

## Il checkpoint e la traccia

La prima mappa di dettaglio riguarda Qwen3-1.7B, revisione 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. Il prompt chiedeva di spiegare in una frase perché le foglie sono verdi. Il run produsse 38 passi, incluso il token di chiusura, dopo un prefill di 30 token. Il risultato della traccia fu confrontato con la generazione greedy ordinaria, token per token. La cattura avvenne sulla RTX 5060 in BF16, con picco allocato di circa 3,785 GiB. La revisione installata e le versioni delle librerie rimangono nel manifest.

L’archivio registra 1.720.574.976 parametri unici e 28 blocchi. I 310 tensori unici corrispondono a 311 moduli tracciati perché la testa lessicale e l’embedding condividono il peso. I checksum dei tensori caricati coincidono con quelli del checkpoint. Il file compresso conta 39 membri: un manifest e 38 payload binari, uno per ciascun passo osservato. Il manifest associa ogni tensore al suo intervallo di indici e allo shard. Il record di ciascun passo indica da dove partono le posizioni d’ingresso, quali ID sono arrivati e quale token è stato emesso.

## Una riga della mappa

Prendiamo la coordinata [0, 0] della proiezione delle query del blocco 14. Al passo 10 l’operando registrato è −2,59375 e il peso è 0,024169921875. Il prodotto vale −0,06269073486328125. Quel numero è un addendo nella proiezione locale. Se il sito è un embedding, l’operando è uno per la riga selezionata e zero per le altre. Se il sito è una normalizzazione RMS, la coordinata usata dal peso è l’input già normalizzato. Lo stesso schema generale copre tre operazioni diverse solo perché il manifest registra come leggere i rispettivi operandi.

Il record della mappa separa ID globale, tensore, coordinata, passo, posizione, modulo, peso, operando e contributo. Dieci righe controllate e le intestazioni complete sono riprodotte nel capitolo d’appendice sul parameter map. Una coppia di righe particolarmente istruttiva usa il medesimo ID di peso 7964672. Nell’embedding, al prefill, il contributo è 0,0341796875 con operando uno. Nella testa lessicale, sempre nel prefill ma all’ultima posizione, lo stesso peso moltiplica 3,234375. La condivisione si vede nei dati come identità del parametro e diversità del suo uso.

## Perché il credito è un’altra misura

Nel controllo su un’uscita per modulo durante il prefill, 249 ricostruzioni su 311 combaciavano esattamente. Lo scarto assoluto massimo fu 0,25 su un prodotto scalare con uscita osservata 53,5. Ricomporre i prodotti a partire dai valori BF16 registrati può incontrare raggruppamenti e arrotondamenti diversi da quelli del kernel. Quell’audit misura la fedeltà della ricostruzione locale.

Da questa traccia possiamo rispondere alla domanda «quale operando ha incontrato questo peso?». Per sapere quanto quel prodotto abbia cambiato la probabilità di una firma o del token di apertura di un tool occorre seguire il resto della rete. Un gradiente misura una sensibilità attorno allo stato osservato. Un trapianto o un’ablazione misurano il cambiamento sotto un intervento specifico. Una continuazione autonoma fornisce un terzo riscontro perché lascia al modello anche le scelte intermedie che portano alla firma. Il confronto con R33 nacque per distinguere queste forme di credito.

> Fonti di progetto. Commit 1a66aeb e README R33 al commit 2d1cdb9. Nell’appendice sono conservati struttura, campi, righe esemplificative e riferimenti all’archivio originale.
