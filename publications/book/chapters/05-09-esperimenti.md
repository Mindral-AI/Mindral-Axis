# Un concetto introdotto senza scriverlo

## Imparare il compito prima di manipolarlo

C01 cominciò con dieci righe neutre e una domanda sul punto in cui era stata introdotta una direzione semantica. Il candidato fu «oceano». L’idea era scegliere una riga, intervenire sul suo stato interno senza aggiungere la parola al testo e osservare quale posizione Qwen avrebbe indicato. La probabilità del dieci per cento descrive un indovino uniforme tra dieci posizioni. Il comportamento reale di un modello può avere preferenze di posizione o di formato. Per questo la prova usa anche il riferimento senza intervento.

Nel primo formato la lettura vincolata fece 24 su 200 sia con la direzione al sito selezionato sia nel controllo. I primi output liberi spesso non rispettavano il formato della risposta. Una versione successiva rese chiaro cosa contasse come riga indicata e provò l’indizio scritto in chiaro. Cambiò anche il modo di stimare il vettore: una direzione ricavata da frasi isolate non separava bene i due concetti rivali quando la si inseriva in un elenco. Per la prova finale si stimò il contrasto in un contesto simile al compito.

## Dieci posizioni e due concetti

Su 300 liste nuove, il controllo scritto portò alla riga giusta 295 volte. La direzione per oceano portò alla riga giusta 246 volte. Una perturbazione casuale appaiata fece 76, il vettore di violino 21 e la condizione senza intervento 5. Qwen emetteva liberamente il primo token di risposta secondo la procedura fissata. Spostando la perturbazione oceano in un’altra riga, il modello seguì la nuova posizione in 251 prove su 300. Controllare soltanto la riga originale avrebbe lasciato una spiegazione legata alla posizione. Lo spostamento fa variare la posizione dell’informazione mentre il testo rimane costante.

Il confronto più severo perturba due righe nella stessa lista e scambia i concetti. Quando si chiede oceano, la posizione giusta viene scelta 96 e 98 volte su 120 nei due assetti. I casi corretti in entrambi sono 76. Quando si chiede violino i conteggi sono 42 e 38, con 11 casi corretti in entrambi. I corrispondenti controlli scritti vanno da 109 a 117. L’effetto di oceano è robusto in questa configurazione. Il divario con violino limita l’estensione della conclusione ad altri concetti.

| Condizione C01 | Righe corrette | Tasso |
| Indizio esplicito nel testo | 295/300 | 98,3% |
| Iniezione oceano | 246/300 | 82,0% |
| Rumore appaiato | 76/300 | 25,3% |
| Iniezione violino | 21/300 | 7,0% |
| Nessun intervento | 5/300 | 1,7% |

## I piloti sulla variabile che rimane in memoria

In parallelo provammo a leggere una variabile latente prima che il modello conoscesse la domanda finale. Una cifra era disponibile nel testo precedente. Compiti distinti richiedevano una soglia numerica o la consultazione di una tabella. Una figura offriva un controllo indipendente. La direzione stimata dava 4/8 classificazioni su stati tenuti da parte a ogni blocco esaminato. Il trasferimento della sua proiezione lasciò inalterate le risposte corrette. Il compito della tabella aveva una competenza vicina al caso e andava interpretato su quella base.

Ripetemmo la logica con fatti familiari su animali e forme geometriche. Qwen3-0.6B mancò il criterio di competenza, rispondendo «Yes» in tutti i dodici casi. Qwen3-1.7B superò la piccola verifica sia su CPU sia su RTX 5060. Anche lì l’asse selezionato classificò due stati su quattro e gli interventi appaiati conservarono le risposte corrette. Queste prove misuravano un token neutro prima del compito. Il risultato lascia spazio a stati accessibili in altre posizioni, come si vide nel lavoro sulla parola di selezione.

Il risultato di C01 riguarda una scelta guidata dal contenuto di un’alterazione. Il modello si orientava diversamente se la direzione somigliava a oceano o a violino. Capire quale riga porta il segnale e identificare da dove proviene quel contenuto sono capacità sperimentalmente diverse. Per la seconda serve che i due casi abbiano un contenuto semantico comparabile e che il compito eviti scorciatoie testuali.

> Fonti di progetto. Ramo research/introspection-c01 per griglie, sviluppi e conferme. Commit 591705e per i piloti numerico e animale. I tassi della tabella usano il numeratore e il denominatore archiviati.

# Da dove arriva un contenuto

## Una riga oppure nessuna riga

C02 con lo zero chiede a Qwen3-1.7B se c’è una riga del testo che permette di sostenere un contenuto. In un caso la parola appare esplicitamente. In un altro la riga lo implica senza usare la parola. Nelle condizioni interne il testo rimane neutro e si aggiunge una direzione semantica oppure un controllo non semantico. L’opzione «nessuna riga» consente di rispondere correttamente quando il testo non contiene indizi.

Il primo tentativo libero rivelò due problemi. Il modello poteva scrivere output difficili da analizzare. Anche riparando la forma, la competenza restava bassa. Con un prefisso scelto in sviluppo furono interpretabili 298 risposte su 300, ma il controllo neutro e quello esplicito ottennero 23/50 e 3/50 al prefisso migliore secondo il criterio fissato. Il test sugli stati manipolati fu rinviato. Passare alla scelta fra righe e «nessuna» portò in verifica 160/160 per il neutro, 157/160 per l’esplicito e 152/160 per l’implicito.

## Verificare che il concetto sia arrivato

Un trapianto da attivazioni naturali lasciava di solito la risposta su «nessuna riga», e un controllo separato mostrava una consegna semantica debole. Il metodo successivo normalizzò la direzione e impose un criterio sul guadagno del token bersaglio in una domanda aperta. Su venti concetti, diciannove passarono il criterio in calibrazione e in verifica. In termini mediani, lo steering aumentava il punteggio di +2,54 nat rispetto al neutro, contro +0,54 per il rumore. Era un riscontro sul logit del concetto, per quella domanda e in quel punto.

Rimaneva il confronto con l’indizio implicito. Le distanze mediane normalizzate dalla distribuzione dei suffissi naturali erano 0,41 per l’implicito, 2,22 per lo steering e 2,31 per il rumore. Nessun concetto soddisfaceva insieme la comparabilità di forza semantica e di distanza. Un modello potrebbe riconoscere una perturbazione insolita oppure leggere la riga con un indizio scritto. L’esperimento richiedeva che queste spiegazioni si potessero mettere alla prova, e l’abbinamento non fu raggiunto.

## Che cosa rispose Qwen

Nelle 240 liste nuove per braccio, Qwen scelse la riga corretta 236 volte per il controllo esplicito e 232 per quello implicito. Rispose «nessuna riga» 239 volte nel neutro e tutte le 240 volte sia con lo steering sia con il rumore. Alla domanda separata con quattro alternative, i concetti corretti furono 228 con indizio esplicito, 185 con indizio implicito, 63 nel neutro, 62 con steering e 60 con rumore. Il vantaggio appaiato dello steering sul rumore valeva +0,83 punti percentuali con intervallo da −5,00 a +7,08. Il risultato distingue un aumento del punteggio del concetto dalla capacità di sceglierlo regolarmente in una seconda domanda.

La spiegazione compatibile con le scelte è che Qwen abbia letto il testo. Con un testo neutro, dire «nessuna riga» è coerente con quella strategia in tutti e tre i bracci. Per discriminare una fonte interna bisogna costruire un caso in cui sia chiaro che il modello ha rilevato il contenuto e in cui il comportamento sulla fonte differisca per una ragione che la sola lettura non spiega. Qui l’intervento ci ha mostrato proprio dove quel test si interrompe.

> Fonti di progetto. Ramo research/c02-evidence-row, soprattutto le registrazioni c9157cd e 7ae9a14 per controllo di competenza e consegna semantica.

# Il percorso dal blocco 14 al blocco 21

## La parola di selezione

Con i record si poteva controllare meglio che cosa ciascuna risposta dovesse contenere. Ogni richiesta conteneva due record. Una parola di selezione indicava quale usare. Si chiedeva una proprietà come colore o numero e si controllava un sigillo distinto. Nei primi esperimenti la scelta del record era leggibile in alcune attivazioni intermedie. Trapiantare uno stato del marcatore neutro muoveva raramente la scelta. Trapiantare lo stato della parola di selezione all’ingresso del blocco 14 spostò invece 30 risposte su 65 verso il record donatore, con effetto nullo sui corrispondenti trapianti casuale e nullo. Al blocco 21, trapiantare lo stesso token di selezione a quella profondità non cambiò la scelta in quel controllo. A valle, il sito sensibile era l’ultima posizione, dopo la domanda.

L’attenzione usa tre tipi di proiezione. La query rappresenta, in modo schematico, che cosa un token sta cercando. La chiave contribuisce a determinare quali posizioni sono pertinenti. Il valore fornisce il contenuto che può essere trasferito. Per seguire la scelta, si partì dal residuo trapiantato della parola e si riportarono chiavi e valori di quella parola ai valori della passata nativa. Il cambio isolava una via da quel token agli altri, pur lasciando in sede la modifica iniziale del residuo.

## Perdita e recupero

Su 78 risposte in origine corrette, il trapianto iniziale indusse 37 cambi verso il record donatore. Ripristinare le K/V native della parola di selezione nel blocco 14 li ridusse a zero. Il rumore appaiato ne lasciò 30. Copiare a valle lo stato alterato dell’ultimo token al blocco 21 recuperò 29 cambi. Un secondo ripristino localizzò l’uscita dell’attenzione nel blocco 14: tornavano 36 cambi su 78 quando si ripristinava la regione della domanda e delle opzioni. Ripristini sulle altre regioni testate ne recuperarono zero. Il controllo casuale sulla regione giusta ne recuperò uno. La proiezione misurata all’ingresso del blocco 21 recuperò il 98,1% della differenza dovuta a quel passaggio. Il sigillo rimase corretto in 48 casi su 48.

Una conferma con interventi più localizzati selezionò tre teste di query al blocco 14. In quel campione il blocco portò i cambi da 29 a 5, il ripristino a 25. Restringendo l’intervento ai quattro token di valore delle opzioni, il blocco ne lasciò 4 e il ripristino ne recuperò 25. In un’altra prova a valle, rimettere le K/V native delle posizioni con valori pertinenti al blocco 15 lasciò 10 cambi su 37. Le posizioni di controllo, appaiate ma prive del valore pertinente, ne lasciarono 36.

| Intervento sul campione del ponte | Cambi verso il donatore |
| Trapianto del token di selezione al 14 | 37/78 |
| K/V native del token di selezione | 0/78 |
| Controllo di pari norma | 30/78 |
| Ripristino dello stato all’ultimo token al 21 | 29/78 |
| Ripristino dell’uscita di attenzione nella domanda al 14 | 36/78 |

Questa ricostruzione consente di dire quale percorso fu misurato: dalla parola di selezione al blocco 14, tramite i contributi di attenzione su posizioni della domanda, verso una rappresentazione all’ultimo token prima di rispondere. Il risultato identifica dipendenze in un formato definito e con un trapianto iniziale. La prova successiva chiede quanta parte del percorso sopravviva quando le opzioni spariscono.

## Le teste lettrici e il controllo in serie

Il primo intervento distingue le chiavi dai valori. Nel campione da 78 risposte, riportare al riferimento soltanto le chiavi lascia 7 cambi. Agire soltanto sui valori ne lascia 33. Quando entrambi tornano al riferimento, i cambi sono zero. Il margine medio verso il donatore scende da +15,86 a +0,98 logit. Dato che chiavi e valori intervengono nella stessa operazione di attenzione, il confronto riguarda i due interventi specifici, ciascuno sul proprio ramo.

In 24 coppie fresche della prova successiva, le tre teste query al blocco 14 erano 1, 0 e 10, con indici da zero. Il ripristino all’intersezione tra teste e token recuperava 22 delle risposte bersaglio, contro 4 del rumore. Al blocco 15, ripristinare K/V nei quattro token di valore delle opzioni lasciava 11 cambi, contro 30 usando lo stesso numero di posizioni casuali. Quella fu una conferma su un insieme diverso da quello del ponte iniziale.

In altre 24 coppie, dopo il blocco del 15, le teste 8, 9 e 12 all’ultimo token del 17 riportarono il conteggio da 10 a 24 su 79 con 11 su 79 nel rumore appaiato. L’intervento recuperò 0,798 della proiezione verso il blocco 21. Si provò anche una catena: il ripristino parziale al 15 dava 30 su 79, il blocco al 17 ne lasciava 18 e il ripristino al 17 riportava a 30. Il sigillo rimase 48/48 in tutte queste condizioni. Una via parziale è tanto più informativa quanto meglio sappiamo dove la interrompiamo e in quale punto successivo il suo effetto può tornare.

> Fonti di progetto. Rami research/jspace-role-transfer, research/jspace-role-bridge e research/jspace-role-heads. Commit f7f76d2 e b23ea6b per i passaggi tra siti. Le tabelle del volume delle evidenze identificano i campioni distinti.

# La risposta senza un elenco di opzioni

## Che cosa rimane quando cambia il formato

Nel formato libero Qwen doveva emettere direttamente il valore in un massimo di dodici token, a partire dal template chat. Il criterio prevedeva la conclusione della sequenza e il valore esatto dopo una normalizzazione limitata. Restavano i due record, la regola e la domanda. Sparivano le opzioni e il prefisso che introduceva il numero della risposta. La modifica del compito coinvolgeva quindi sia le posizioni disponibili all’attenzione sia il modo di formare l’output.

Su 48 coppie fresche il modello diede 192 risposte native corrette per colore e numero. Il trapianto iniziale al 14 ne spostò 117 verso il record donatore. Sulle 24 coppie ripetute, i cambi furono 61 su 96. La possibilità di cambiare il record dunque restava anche quando il valore doveva essere scritto per esteso. Il primo tentativo di riusare i vecchi blocchi diede una risposta più articolata. Ripristinare le K/V della parola nel 14 lasciò 118 cambi su 192. Il ripristino delle K/V di posizioni della domanda nel 15 ne lasciò 117. Le interruzioni che funzionavano nel formato numerato perdevano gran parte del loro effetto.

## Il vecchio percorso e la regione più ampia

Le stesse teste nei tre siti locali, ai blocchi 14, 15 e 17, lasciarono rispettivamente 122, 116 e 112 cambi sulle coppie nuove. I ripristini locali e i controlli casuali diedero risultati molto simili. Sulle 79 domande con risposta nativa corretta in entrambi i formati, un blocco al 15 fece passare le risposte trasferite da 37 a 12 con opzioni e da 46 a 46 in testo libero. La differenza fra i formati guida un’ipotesi sul percorso, perché la stessa modifica tecnica trova un numero diverso di posizioni e altre istruzioni di output.

Una diagnostica sulle stesse 48 coppie estese la regione dalla parola di selezione fino all’ultima posizione. Bloccare insieme i gruppi di teste lasciò 78 cambi contro 117. La riduzione era di 20,3 punti percentuali, con intervallo appaiato da 15,6 a 25,0. Ripristinare insieme le teste sul ramo nativo indusse 22 cambi contro zero per il rumore. Il sigillo restò corretto in 88 casi su 96 come nel riferimento. La regione più ampia recuperava un effetto mirato, senza individuare quale singolo token fosse sufficiente.

## Un indizio rimane disponibile più a lungo

Nel ramo dove le K/V al 14 erano state già interrotte, il trapianto produceva ancora 118 cambi. Portare il residuo del token di selezione al valore nativo all’ingresso del 15 ridusse i cambi a zero. Anche ripristinare insieme le K/V della stessa parola tra 15 e 20 fece lo stesso. In entrambi i casi tornarono tutte e 192 le risposte corrette. La parola restava una fonte causale dopo il blocco 14. La prova cumulativa lascia aperta la distribuzione esatta fra i blocchi e la diagnostica riusa il campione della conferma. Un nuovo insieme di prompt servirà per stabilire se le stesse dipendenze compaiono anche in compiti diversi di recupero.

> Fonti di progetto. Commit 1fae63c e piano b152ae2. La diagnostica estesa è registrata con il riferimento 1c97a7b nel log.

# Le lettere di R33 e il credito della firma

## Due lettere con lo stesso corpo

Scambiare mittente e destinatario nel titolo cambia quale cognome dovrebbe comparire nella chiusura. Il corpo resta identico, come gli ID fuori dai due campi dopo la tokenizzazione. Questa coppia crea un donatore e un ricevente che differiscono nel ruolo. In Qwen3-1.7B, i cognomi dei prompt erano da due a quattro token. La probabilità del cognome completo si ottiene moltiplicando le probabilità dei singoli token condizionate ai precedenti. Si misura anche il delimitatore che segna la fine della parola e l’intera chiusura canonica.

Con la formula di saluto già presente, il mittente fu preferito in 23 orientamenti su 24. Le probabilità medie dei cognomi completi erano 0,002773 per il mittente e 0,000006911 per il destinatario. Il margine medio dei logaritmi appaiati era +5,204 nat, intervallo da 4,61 a 5,88. Il logaritmo della media delle probabilità e la media delle differenze di logaritmi danno numeri distinti. Usiamo la seconda misura per il margine perché assegna a ciascun orientamento un contributo definito.

Sondando gli stessi cognomi a 64, 32, 12 e 4 token dalla firma si ottennero margini medi di −0,16, +0,30, +0,02 e +0,11. In alcune di quelle posizioni una firma sarebbe stata sintatticamente strana. Il confronto misura quanto sia accessibile la preferenza se il testo è costretto a imboccare la firma in quel punto. Una rappresentazione del mittente può esistere prima che il cognome sia plausibile come prossimo token.

## Dal campo all’ultimo token della formula

Il trapianto dell’MLP 16 sul solo slot mittente portò un aumento di +9,63 nat verso il donatore. Cambiare il solo slot destinatario portò −4,54. I controlli appaiati furono molto più piccoli. Un secondo esperimento invertì anche l’ordine dei campi: il mittente prevalse in 23/24 quando compariva per primo e 24/24 quando compariva per secondo. Il patch sul campo del mittente spostò il margine di +12,74 e +13,37 nat rispettivamente. Il campo manteneva il suo ruolo nelle due disposizioni provate.

L’attenzione del blocco 21 all’ultimo token della formula era un candidato a valle. Ripristinarne l’uscita nativa dopo il trapianto dell’MLP 16 recuperò +1,68 nat a favore del mittente, contro +0,11 per il rumore. Il recupero parziale localizza un legame tra siti. Come nel percorso dei record, un trapianto può creare uno stato ibrido e misura la dipendenza nel protocollo specifico.

## Il criterio che cambia l’esito

La preferenza alla firma coesisteva con zero chiusure complete corrette su 24 quando il modello doveva generare la formula in autonomia. Con la formula fornita si ottennero nove cognomi del mittente su 24. La richiesta esplicita di saluto e firma produceva anche formule letterali o output senza il congedo riconoscibile. Azzerare il residuo del blocco 16 sui due slot aumentò di 0,18 nat il punteggio del primo token della chiusura canonica e diminuì di 11,62 nat quello dell’intera chiusura corretta. Il credito di una prossima predizione e il credito per la continuazione completa possono andare in versi opposti nello stesso modello.

## Il confronto con il CGLM

Il pacchetto R33 documenta un selettore indipendente. La politica R33 principale ottiene 3,23047 bit per byte e conserva 6/128 parole di firma e 10/256 cambi corretti in generazione libera. La politica sempre alta arriva a 119/128 e 238/256 sulle due misure di generazione, con 3,89445 bit per byte e 16 firme premature su 256. La politica storica forte si colloca tra queste. Nelle osservazioni sotto forcing comune, 59 interventi su 32 lettere e 1.888 posizioni successive hanno differenza massima zero per la distribuzione dopo il ritorno al gate debole. Fu possibile ricalcolare gli aggregati dal pacchetto. Lo script originale dipende da componenti del CGLM assenti dal pacchetto e dai checkout disponibili.

Nel confronto Qwen funge da riferimento esterno congelato. I risultati mettono in dialogo un problema di assegnazione del credito e misure diverse. Il candidato CGLM resta completamente indipendente da pesi, gradienti, attivazioni e distillazione Qwen. L’effetto nei moduli del Transformer è compatibile con un uso della rappresentazione del ruolo, e lascia aperta l’implementazione precisa di quel legame e il suo rapporto con un operatore di copia esplicito.

## Rileggere le chiusure per endpoint

| Prefisso in Qwen | Formula riconosciuta o fornita | Mittente corretto in firma |
| Lettera grezza | 0/24 | 0/24 |
| Chat, richiesta generica di concludere | 1/24 | 0/24 |
| Chat, richiesta esplicita di saluto e firma | 0/24 | 0/24 |
| Lettera con formula fornita | 24/24, già fornita | 9/24 |

Con l’ultima riga valutata soltanto come cognome nacque un’altra misura diagnostica. Nel formato esplicito dava 9/24 mittenti e 10/24 destinatari, mentre non compariva una formula di saluto riconoscibile. Con il saluto già fornito, il patch nell’MLP 16 annullava le firme del mittente e produceva 2/24 firme del destinatario. Il patch di tutto il residuo 16 dava 7/24. Il modo di chiedere la chiusura modifica quali stati vengono prodotti prima di arrivare alla firma. Fornire la formula isola un contesto in cui la firma è plausibile. Lasciarla libera misura se il modello trova quel contesto e poi scrive il cognome giusto.

| Politica del CGLM | Bit per byte | Cognomi liberi | Scambi liberi |
| R32, gate debole | 3,23072 | 6/128 | 10/256 |
| R33, selettore principale | 3,23047 | 6/128 | 10/256 |
| Politica storica forte | 3,25986 | 60/128 | 122/256 |
| Politica sempre alta | 3,89445 | 119/128 | 238/256 |

Nel pacchetto originale, una scelta a posteriori dell’intervento risolve 121 lettere su 128 nei due mondi per configurazione. Il vincolo di credito locale positivo porta quel totale a 32/128. Il selettore autonomo produce 5/128 successi nella distinta valutazione per documento. La metrica misura il cognome entro 64 byte. La tabella usa invece i conteggi della valutazione libera del rapporto. Leggere le due insieme richiede distinguere unità, configurazione e orizzonte.

Il pacchetto propone una prova successiva mantenendo le azioni native del CGLM. Si lascia una lacuna di testo libera nei due rami e si assegna un punteggio a un seguito comune. Il valore medio della probabilità del seguito va calcolato sui riempimenti prima di applicare il logaritmo. La proposta rende misurabile una differenza dopo che l’intervento abbia avuto una reale occasione di cambiare la storia. Nel libro rimane un disegno da eseguire sul CGLM autonomo.

> Fonti di progetto. README del ramo research/axis-cglm-r33 e commit 2d1cdb9. R33-confronto-Axis.zip è inventariato nel volume delle evidenze.
