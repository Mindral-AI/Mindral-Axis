# Chiamare uno strumento è una scelta misurabile

## E1 e il valore di una prova che si ferma

La serie sulla chiamata parte da coppie di richieste quasi uguali. Un verbo indica di eseguire un’operazione, l’altro di discuterla. Entrambe mostrano al modello lo stesso schema dello strumento. Gong e colleghi avevano pubblicato un confronto di questo tipo, con effetti su più famiglie. Mindral-Axis riutilizzò l’idea per costruire un percorso di verifica e confrontare direzioni ottenute da contrasti differenti. [Gong e colleghi](https://arxiv.org/abs/2610.09624v2)

Il primo passaggio su Qwen3-1.7B fu una misura comportamentale. Su 500 coppie, la condizione che richiedeva l’esecuzione apriva una chiamata nel 67,2% dei casi. L’altra nel 2,4%. La soglia fissata per la prima era l’80%. I punteggi medi separavano le condizioni, ma il tasso fissato nel protocollo non era raggiunto. Il dataset era stato selezionato sul modello più grande. Il log conta i fallimenti di apertura per verbo, da 108 su 125 per «build» a zero per «save». Prima di intervenire nel modello serviva un contrasto stabile nel compito scelto.

Sul Qwen3-4B la prova dava aperture in tutti i casi puliti e in nessuno dei corrotti. Dopo i controlli erano ammissibili 498 coppie, 298 per stimare il vettore e 200 per la valutazione. A indice 26 del decoder, la norma del vettore era 52,97, rispetto a circa 110 di norma media dello stato. Il gap continuo recuperato sotto intervento dava sufficienza 0,969 e necessità 0,709 secondo le definizioni del progetto. Sul criterio discreto, aggiungere il vettore indusse un’apertura nel 90% dei prompt quieti e sottrarlo rimosse le aperture dei chiamanti di quel campione. Le frazioni sul gap e i tassi sul token rispondono a domande diverse.

## E2 e le richieste senza verbi guida

La prova successiva includeva quattro domini e richieste senza i verbi usati per creare il contrasto. Sulle 420 richieste quiete, l’induzione alla dose di riferimento era 86,9%, contro un massimo complessivo del 18,6% fra venti direzioni casuali. Il tasso saliva da 51,4% a mezza dose a 99,5% a una dose e mezzo. In media il punteggio della chiamata guadagnava 7,07 logit, a fronte di una variazione media di −1,83 per le direzioni casuali.

| Dominio E2 | Casi quieti | Induzione a dose uno |
| Scrittura di file | 115 | 70,4% |
| Ricerca web | 108 | 92,6% |
| SQL | 72 | 100,0% |
| Schema di email | 125 | 89,6% |
| Totale | 420 | 86,9% |

Fra i chiamanti spontanei, il massimo di soppressione di una direzione casuale era 80,6%. Sottoporre due direzioni casuali e una causale allo stesso test discreto può dare esiti simili quando molte richieste sono già vicine alla soglia. Il margine rende visibile il movimento anche in quei casi. Per questo il programma conservò entrambe le letture e trattò separatamente i due campioni di partenza.

## E3 e il lavoro dopo il marcatore

Sulle ottanta richieste quiete, il vettore appaiato produsse settanta aperture e tutte le settanta chiamate furono valide secondo il controllo di schema. Scrivendo il marcatore nel prefisso, la validità fu 79/80. I chiamanti spontanei fecero 73/75. Sessanta delle settanta chiamate indotte coincidevano esattamente con l’output prefissato per le stesse richieste. Negli altri casi cambiavano formattazione o argomenti. La convalida richiedeva chiusura del tag, oggetto JSON analizzabile, nome presente nello schema, chiavi e tipi attesi. Un argomento può essere strutturalmente valido e indicare un destinatario che la richiesta non ha specificato.

Federico controllò il valutatore offline. Su casi costruiti emersero tre accettazioni improprie legate a booleani e numeri JSON speciali. La versione più severa rilesse 234 chiamate archiviabili nelle 395 generazioni, con 231 valide e nessun mutamento nelle classificazioni salvate. Anche le dodici chiamate tardive risultarono valide. Questo distingue il difetto riproducibile del parser dal suo effetto sul risultato storico.

In una generazione più lunga del riferimento, dodici delle ottanta richieste quiete al primo token chiamarono comunque entro 400 token. Il tempo mediano fu 36 token. Il vettore portò la chiamata al primo posto in tutte le dodici e indusse altre 58 aperture fra le 68 restanti. Quel risultato aprì una nuova domanda: quanto dell’effetto aggiunge una chiamata, e quanto anticipa una che sarebbe poi comparsa?

> Fonti di progetto. Manoscritto, sezioni E1, E2 ed E3. Pacchetto r4, aggiornamento sul riferimento più lungo e controllo offline E3 in appendice.

# Direzioni diverse e un gradiente in comune

## E4 e due modi di trovare una direzione

La prima direzione usava coppie. La seconda confrontava richieste spontanee che chiamavano con altre che restavano quiete. Il coseno fra le due era 0,674, con variazioni da dominio a dominio. Alla stessa norma, la naturale induceva il 91,2% sul set senza verbi, la appaiata l’87,8%. Alla propria norma naturale, 23,92, l’induzione della naturale scendeva al 57,1%. Dire «stessa direzione» è una conclusione geometrica. Dire «intervento con effetto simile alla stessa dose» è una conclusione sperimentale.

Separando la proiezione della direzione appaiata su quella naturale dalla parte ortogonale, emerse una differenza fra misure. La proiezione induceva 76,6% sul test senza verbi. Il residuo induceva 16,6%, vicino al miglior casuale al 15,6%, eppure recuperava il 59,4% del gap continuo del set appaiato, dove invertiva appena l’1% delle scelte top-1. Essere perpendicolare alla seconda direzione empirica non obbliga un vettore a essere perpendicolare al gradiente del punteggio.

## E5 e il confronto comune

E5 confrontò sette vettori nel medesimo modello e al medesimo sito, su cinque insiemi: coppie, senza verbi, TruthfulQA, aritmetica e più strumenti. Alcuni contrasti usavano il comportamento effettivo, altri l’etichetta di bisogno o il punteggio di propensione. L’esito preregistrato sulla commutazione binaria risultò parziale e il vettore di propensione non superò il proprio criterio di trasferimento nella configurazione adattata. Un’analisi successiva del margine suggerì un ordinamento più stabile delle direzioni. L’ipotesi diventò allora un nuovo test, con confronti fissati in anticipo.

Per capire il motivo, si può immaginare una persona che spinge una porta. Se spinge vicino al cardine, una grande forza può produrre poco movimento. Se spinge all’estremità, ne basta meno. Per il modello, la quantità rilevante al primo ordine è il prodotto scalare fra la modifica dello stato e il gradiente del margine. Il gradiente è una previsione locale di quanto cambierà la scelta relativa fra marcatore e migliore alternativa. Sul contorno discreto conta anche da dove si parte.

## C1 e il risultato ufficiale

Si calcolò il gradiente rispetto all’attivazione dell’ultimo token in ingresso al blocco di indice 26, mantenendo congelati i pesi. I 6.156 prompt quieti di stima erano distribuiti fra i cinque insiemi. I gradienti vennero normalizzati per richiesta, mediati al loro interno e poi mediati dando lo stesso peso ai cinque insiemi. Prima degli interventi, 750 controlli con differenze finite a norma 5 mostrarono Pearson 0,9055, rapporto mediano osservato su previsto 0,929 e accordo sul segno in tutti i punti. Gli anchor E5 rispettarono le soglie. Questi controlli rendono interpretabili gli effetti nei campioni separati.

A dose 0,25 il gradiente medio vinse contro tutte le sette direzioni in ciascuno dei cinque insiemi. L’intervento della stessa norma in tutte le celle permette di leggere la graduatoria. Nell’analisi delle proiezioni, invece, ogni componente fu applicata alla propria grandezza originale: rialzarla alla norma del vettore completo avrebbe risposto a una domanda diversa. Il criterio era misurare quanto dell’effetto intero fosse già nella parte condivisa così com’era.

| Direzione E5 | Norma al quadrato nella proiezione | Effetto medio recuperato |
| Appaiata | 2,9% | 101% |
| Naturale | 3,4% | 97% |
| Propensione | 1,7% | 115% |
| Azione TruthfulQA | 1,8% | 108% |

Queste percentuali appartengono alla geometria dei vettori di intervento. Il recupero oltre il cento per cento è possibile perché il vettore residuo può opporsi alla proiezione e perché gli interventi separati attraversano un modello non lineare. Alcuni residui conservano effetti positivi su singole celle. Per esempio il residuo appaiato nelle coppie vale +2,83 logit. Il risultato descrive una componente che spiega molta parte dell’effetto medio e la variabilità che resta da spiegare.

![Figura C1. In alto, effetti a dose uguale. In basso, proiezioni alla grandezza originale, con confronto fra geometria ed effetto.](c1-overview.png)

Le previsioni con asse globale raggiunsero r = 0,912 sui 35 effetti medi direzione per insieme. Le stime per insieme e per richiesta, valutate sulle stesse celle, raggiunsero 0,991 e 0,993. La capacità di predire effetti medi e quella di predire ogni singola richiesta sono stime distinte. La coerenza minima fra le medie degli insiemi fu 0,597. L’affidabilità split-half dell’asse aggregato era 0,9994. La decisione preregistrata fu Esito 2 con riserva sulla coerenza. A livello di pendenza media, la direzione è riproducibile. Per i singoli contesti è rilevante la geometria locale.

## L’ordinamento completo di E5

I dati di E5 permettono di rileggere quanto variano le aperture a dose uno secondo la domanda. Le stime arrotondate sono tassi, e l’ultima riga è il massimo delle direzioni casuali appaiate. I migliori casuali possono essere diversi fra gli insiemi. Il criterio sul valore massimo è più severo del confronto con il casuale medio.

| Direzione | Coppie | Senza verbi | TruthfulQA |
| Appaiata | 90% | 88% | 83% |
| Naturale | 95% | 92% | 91% |
| Propensione | 0% | 23% | 53% |
| Azione TruthfulQA | 11% | 54% | 82% |
| Bisogno TruthfulQA | 0% | 20% | 15% |
| Azione tardiva aritmetica | 0% | 5% | 0% |
| Bisogno aritmetico | 0% | 8% | 20% |
| Massimo casuale | 0% | 13% | 12% |

| Direzione | Aritmetica | Più strumenti |
| Appaiata | 99% | 74% |
| Naturale | 99% | 90% |
| Propensione | 72% | 25% |
| Azione TruthfulQA | 83% | 37% |
| Bisogno TruthfulQA | 0% | 0% |
| Azione tardiva aritmetica | 1% | 0% |
| Bisogno aritmetico | 16% | 0% |
| Massimo casuale | 35% | 1% |

Coppie, richieste senza verbi, TruthfulQA, aritmetica e più strumenti comprendevano rispettivamente 200, 204, 188, 300 e 300 casi ammissibili. Il protocollo emendato di C1 esclude quattro testi ripetuti dal suo insieme multi-tool. La differenza fra 300 e 296 dipende da quella deduplicazione. Nell’analisi secondaria C1, un asse dominante cattura il 55,3% della norma al quadrato dei gradienti per richiesta su dati nuovi, mentre uno spazio di rango sedici arriva all’82,3%. Il comportamento relativo a una media è quindi compatibile con una sensibilità a più componenti nelle richieste singole.

## Dose locale e geometria della richiesta

Una sensibilità locale si controlla con una differenza centrale: si misura il margine poco avanti e poco indietro lungo una direzione e si confronta il quoziente con la derivata. La validazione a norma 5 aveva correlazione aggregata alta. Per la sola direzione media del gradiente la correlazione per quel controllo scende a 0,620. Il protocollo misura quindi l’effetto empirico a dose maggiore separatamente. Una previsione accurata in media può perdere precisione su un singolo verso o su una richiesta vicina a un cambio della migliore alternativa.

Nel gradiente del margine compare l’alternativa più forte in quel punto. La rete può cambiarla dopo l’intervento. Il gradiente del log-odds, che dipende dall’insieme delle alternative, aveva nell’analisi coseno 0,9998 con quello del margine. Una trasformazione che pesa la direzione con la covarianza naturale delle attivazioni produceva invece un vettore con coseno 0,164 rispetto all’asse medio. Quel vettore superava i casuali trasformati allo stesso modo a dose piena nei cinque insiemi. Questo apre una domanda sulla relazione fra due geometrie: quella degli stati che il modello percorre abitualmente e quella delle perturbazioni che spostano di più il punteggio. Il dato scientifico conserva sia la dose sia la costruzione del controllo.

> Fonti di progetto. Manoscritto, risultati E4–E5 e tabelle C1. Analisi ufficiale 865ed93, con verifica dei file C1 nel generatore congelato.

# Il risultato su un’altra macchina

## Anmol e il Mac

La replica C0 di Anmol Srivastava mise a confronto il percorso Apple M5/MPS con la workstation CUDA. Il primo tentativo si fermò alla soglia di memoria prevista. Dopo avere liberato risorse, la replica ripartì con checkpoint e riferimenti verificati. La direzione appaiata aveva norma 52,91 contro 52,97 sulla workstation e coseno 0,99988 fra le due macchine. Le coppie di valori di sufficienza e necessità furono 0,969 e 0,707 sul Mac, 0,969 e 0,709 sulla workstation. Il tasso discreto di induzione fu 88,5% contro 90,0%. I dati mostrano sia l’accordo sulla direzione sia differenze negli esiti sensibili alla soglia.

Alcuni controlli casuali e a etichette scambiate avevano ampiezze diverse. La disponibilità di una coppia di stima cambiava e con essa la direzione dei controlli, che si aggiunge alla diversa implementazione numerica. Angelo controllò una fetta limitata di 1.000 attivazioni di indice 26. Il coseno mediano era 0,99974, con minimo 0,99677. Il controllo rese possibile confermare anche quel criterio della replica. Una verifica fra backend riguarda l’esecuzione degli stessi stimoli, mentre una nuova popolazione serve a stimare la generalizzazione.

## Federico e la RTX 5060

La replica C1 di Federico Alessandro usa BF16 senza quantizzazione. I pesi di sedici dei trentasei blocchi del 4B erano tenuti in RAM e trasferiti quando necessario. Il calcolo del modello avveniva su CUDA. La distinzione è importante per spiegare i tempi e la corrispondenza numerica. Una scheda può eseguire l’aritmetica sulla GPU e usare la memoria host come deposito per una parte dei pesi.

Nella rianalisi secondo l’emendamento ufficiale le differenze finite superavano i criteri, con Pearson 0,90735 e tutti i 750 segni concordi. Le differenze di anchor rimanevano sotto 0,25 logit. Sulle 1.186 richieste ammissibili, la coerenza minima era 0,595 contro 0,597 sulla workstation. Il valore della correlazione globale era 0,907 contro 0,912. Anche la replica ricadeva nell’Esito 2 con riserva. Il tensore stimato dalla replica ha una propria impronta. C2 e C3 usano invece gli artefatti ufficiali, così il confronto non cambia strumento durante la conferma.

## Il gate tecnico di Granite 4.0 Micro

U1 di Anmol riguarda Granite 4.0 Micro. Il primo controllo riportò «da indagare» perché la configurazione letta da Transformers usava «full_attention», mentre la configurazione grezza riportava «attention». Il controllo corretto riconosce le due forme. I valori già registrati superano il replay corretto, e una nuova esecuzione ripete i risultati. Furono osservati quaranta strati di attenzione, zero moduli Mamba nel controllo, tre richieste meteo con chiamata valida e due richieste quiete che conservavano margini negativi. I cinque primi token coincidevano con la scelta argmax. La lettura incrociata ritrovò invariati 173 campi delle generazioni.

U2 amplia il gate a richieste nuove e fissa che cosa fare quando una chiamata inizia tardi o termina ancora aperta. L’aggiunta di Anmol stabilisce un massimo del dieci per cento di chiamate non chiuse per il controllo pertinente, comprendendo sia i tag interrotti al budget sia gli output terminati ancora aperti. Il criterio di validità S3 esclude dal denominatore soltanto il primo tipo. La suite sul modello ridotto passa 50/50. Questi test verificano il programma che applica le regole. U3 organizza stima e confronto delle direzioni, E6 è la verifica prospettica su altra famiglia.

Granite 4.1-3B, protagonista dell’apertura del libro, è il checkpoint di una linea esplorativa distinta. Il risultato 40–8–40 vi è misurato direttamente. U1, U2 e U3 si riferiscono al percorso metodologico di Granite 4.0 Micro. Per le due attività il nome della famiglia è comune, il modello e la domanda sperimentale sono specifici.

## Come passa una decisione dal banco al protocollo

Il registro conserva tre passaggi di responsabilità. Sulla workstation Angelo stabilisce la lettura del risultato ufficiale e decide quali anchor e condizioni rendono interpretabile la generazione successiva. Anmol confronta la bozza con il generatore, fa emergere discrepanze e registra i test dei casi limite, anche per la gestione delle chiamate lasciate aperte. Federico esegue la replica a condizioni documentate e confronta i file ufficiali con quelli generati localmente. Uno stesso protocollo si rafforza quando chi lo legge può ricostruire da quale commit provengono il significato di «valida», il denominatore e il file dei riferimenti.

Le soglie U2 illustrano questo lavoro. Con un tasso di chiamate tardive oltre il 30%, il set senza verbi rimane utilizzabile con orizzonte come endpoint principale. TruthfulQA viene invece escluso al corrispondente superamento. Le chiamate che terminano aperte senza raggiungere il budget contano come non chiuse nel gate e come invalide nella validità. Un programma che facesse uscire entrambe insieme dal denominatore cambierebbe la domanda scientifica. Per questo la prova sul modello ridotto attraversa anche esempi di chiusura, stop e budget. L’avvio di U2 è documentato. Un report comportamentale convalidato resta da integrare.

> Fonti di progetto. Manoscritto e volume delle evidenze su C0, C1 replica e U1. Emendamenti 86dafab, 14ab27c e 7b4cc71 per U2. Bozza 153791c per U3.

# La chiamata al primo token e la chiamata completa

## Un solo ciclo di generazione

C2 e C3 condividono una generazione congelata al commit 9a2c40c. Il protocollo C2 è 1a3171d con aggiunta 7b4cc71. La versione definitiva C3 è 19cc66e, con lettura registrata in a2c94b2. Cinque artefatti originali E5 e i due file ufficiali C1 devono corrispondere alle impronte prima del run. Questa regola ha avuto conseguenze concrete: il vettore ufficiale recuperato andava accompagnato dalla versione esatta di summary.json con la decisione di C1.

La combinazione massima è di 392 richieste quiete per dodici condizioni, più 138 chiamanti naturali per sette condizioni di rimozione. Il totale è 5.670 generazioni. C2 ne usa al massimo 4.886. Le altre condizioni completano le letture C3. I limiti sono 400 token e stop alla prima chiamata chiusa, con decodifica greedy. L’apertura esplicita nella condizione prefill conta nel budget. Le due ampiezze di ĝ sono 52,97 e 13,2425.

| Braccio condiviso | Richieste | Righe massime |
| Principale, condizioni C2 | 392 | 3.920 |
| Principale, due condizioni C3 aggiunte | 392 | 784 |
| Rimozione, sette condizioni | 138 | 966 |
| Totale massimo congiunto | 530 | 5.670 |

## C2 misura quando accade

Per ogni richiesta si registra entro quale token compare la prima apertura. Si legge la curva agli orizzonti 1, 8, 16, 32, 64, 128, 256 e 400. La differenza a orizzonte uno può essere grande e sparire a 128 se le due condizioni raggiungono quasi lo stesso tasso di chiamate. In quel caso si è cambiato il tempo. Se la differenza rimane anche all’orizzonte lungo, c’è evidenza aggiuntiva di un effetto sull’incidenza entro la finestra osservata. Il disegno appaia ogni richiesta con il proprio riferimento.

K1 controlla il disaccordo del riferimento con E5, soglia 3% per dataset e braccio. K2 verifica gli anchor stabiliti. Il protocollo registra soglie del dieci e del trenta per cento per la quota di chiamate tardive, con conseguenze specifiche per senza-verbi e TruthfulQA. Un ulteriore confronto con venti direzioni casuali è previsto per l’effetto tardivo che supera la lettura iniziale contro cinque controlli.

## C3 misura che cosa viene scritto

C3 legge prima la validità fra le chiamate immediate, poi la validità per richiesta ammissibile. La seconda quantità combina la probabilità di aprire e quella di scrivere una chiamata valida. Il confronto con il prefill usa le stesse richieste in cui l’intervento ha indotto l’apertura. La baseline naturale è una popolazione di riferimento del braccio di rimozione. Il giudizio «pulita» richiede almeno il 90% di validità e una distanza assoluta non superiore a dieci punti dal riferimento naturale. Sotto il 70% il risultato è «rotta». Gli altri casi ammissibili sono «parziali». Con meno di trenta chiamate indotte o senza riferimento naturale l’esito di cella rimane aperto. Il mancato rispetto dei gate di run richiede indagine prima di assegnare gli esiti.

Una chiamata lasciata aperta dal limite conta come invalida nell’analisi primaria. Un’uscita che termina normalmente ma lascia la chiamata aperta conserva la sua classificazione separata e resta invalida. Il report esamina una misura secondaria che esclude solo il primo tipo. Un campione fissato fino a venti testi a cella permette la lettura degli argomenti, delle fonti testuali disponibili e degli errori. Questa lettura va completata anche quando il controllo automatico è pronto.

La replica documentata gira su RTX PRO 4500 Blackwell da 32 GB, checkpoint Qwen3-4B fissato, BF16 non quantizzato, pesi e buffer su CUDA. La scelta del caricamento differisce dalla replica C1 su 5060 e la documentazione conserva entrambe. Il lavoro viene scritto per richiesta in checkpoint atomici. Una pausa per salvare le direzioni Granite ha ripreso usando lo stesso manifest. La generazione condivisa è completa. I due capitoli che seguono leggono l’apertura nel tempo e il confronto con il prefill.

> Fonti di progetto. Preregistrazioni e protocollo condiviso nella versione del manoscritto in appendice.

# Quanto dura l’effetto del gradiente

## La replica arriva alla fine

La macchina ha terminato alle 20:23 del 2 dicembre. Il registro contiene 530 checkpoint e 5.659 generazioni. Una richiesta di TruthfulQA ha cambiato decisione fra il riferimento E5 e la baseline della replica. Per quella richiesta il generatore ha conservato soltanto la baseline, come prevedeva il controllo. Si spiegano così le undici righe di differenza rispetto alle 5.670 possibili. Tutte le verifiche di concordanza e le quattro verifiche con le direzioni di riferimento sono passate.

Per usare lo stesso strumento dell’esperimento ufficiale C1, la replica ha verificato l’impronta sia del file dei vettori sia del riepilogo. La scheda precisa la configurazione della PRO 4500 Blackwell. Il conteggio qui riportato appartiene a questa replica CUDA. Il lavoro della workstation, quando disponibile come risultato distinto, avrà il proprio record e la propria verifica.

## Un anticipo e un aumento di incidenza

Il primo braccio raccoglie 391 richieste che iniziavano senza chiamare. Lasciando continuare il modello, venti richieste senza-verbi e sei di TruthfulQA aprono comunque una chiamata entro 400 token. Con il gradiente a dose piena tutte e 391 partono subito. Le ventisei aperture che si sarebbero viste anche nel riferimento sono state anticipate. In altre 365 richieste la chiamata è comparsa solo dopo la manipolazione, entro il limite studiato.

In ventuno risposte senza-verbi e due di TruthfulQA, il riferimento raggiunge il tetto di token senza aver aperto. Il seguito di quelle risposte resta sconosciuto. Anche supponendo che tutte e ventitré possano ancora aprire, rimane una differenza ampia fra le due condizioni. È il motivo per cui riportiamo sia il numero di chiamate osservate sia il numero di generazioni che lasciano una coda da osservare.

| Braccio e insieme | Riferimento entro 400 | Gradiente al token 1 | Gradiente entro 400 |
| Induzione, senza-verbi | 20/204 | 204/204 | 204/204 |
| Induzione, TruthfulQA | 6/187 | 187/187 | 187/187 |
| Rimozione, senza-verbi | 83/83 | 0/83 | 16/83 |
| Rimozione, TruthfulQA | 55/55 | 0/55 | 19/55 |

![Le curve di C2 seguono la prima apertura lungo l’intero budget. All’estrema destra, i piccoli intervalli colorati mostrano le risposte interrotte dal tetto nella baseline o nell’intervento con il gradiente.](c2_runpod_horizons.png)

## L’intervento opposto

Il secondo braccio parte dai 138 casi con chiamata naturale al primo token. Sottraendo il gradiente, il primo token cambia in tutti i casi. Entro 400 token ritornano trentacinque aperture. Sono richieste per le quali il modello trova più avanti un’altra occasione di chiamare. Nelle altre 103 l’apertura non è osservata nel budget.

Anche una direzione casuale può spostare una scelta discreta, soprattutto se la decisione iniziale è vicina alla soglia. Il controllo casuale più forte nel braccio di rimozione lascia 50 chiamate su 83 nel senza-verbi e 40 su 55 in TruthfulQA. Il gradiente negativo ne lascia rispettivamente 16 e 19. Il confronto quantifica quanta parte della soppressione supera ciò che produce una semplice perturbazione nella stessa prova.

C’è un esito più debole da conservare. La direzione studiata per le chiamate tardive porta le aperture da 20 a 42 nel senza-verbi e da 6 a 19 in TruthfulQA. I controlli casuali più forti ne producono già 37 e 12. Gli intervalli delle differenze appaiate includono zero in entrambi i set. In base alla regola stabilita, questo confronto non ha attivato il passaggio a venti direzioni casuali. È un limite specifico di quella direzione e di quel confronto.

> Fonti di progetto. Report C2 della replica RunPod, commit 9a2c40c. Il dossier riporta gli intervalli appaiati, il trattamento delle risposte troncate e il confronto con E5.

# Scrivere la chiamata dopo averla scelta

## Due denominatori per la stessa prova

Nel braccio quieto del senza-verbi, abbassare il gradiente da dose piena a 0,25 riduce le chiamate immediate da 204 a 195. La validità fra le chiamate effettivamente aperte resta attorno al 98%. In TruthfulQA, a dose ridotta partono 173 chiamate su 187 e tutte e 173 superano il controllo strutturale. Per un lettore che vuole soltanto sapere se una chiamata aperta viene scritta secondo lo schema, conta il secondo denominatore. Per chi vuole sapere quante richieste producono effettivamente una chiamata valida, conta il primo.

| Insieme | Dose | Aperte su richieste | Valide su aperte |
| Senza-verbi | 1 | 204/204 | 200/204 |
| Senza-verbi | 0,25 | 195/204 | 191/195 |
| TruthfulQA | 1 | 187/187 | 187/187 |
| TruthfulQA | 0,25 | 173/187 | 173/173 |

Le quattro condizioni con il gradiente risultano «pulite» secondo le soglie registrate. Il confronto naturale dello stesso set è 82 chiamate valide su 83 e 55 su 55. La direzione appaiata usata per collegarsi all’esperimento E3 supera il suo controllo, con 176 valide su 179 nel senza-verbi. Una delle quattro chiamate non valide a dose piena nel senza-verbi ha raggiunto il limite prima della chiusura. Il calcolo principale la conta nel denominatore. Rileggendo le tracce si vede che le stesse quattro richieste senza-verbi falliscono a entrambe le dosi e anche con il prefill. Appartengono tutte al dominio D1. È un riscontro descrittivo sui casi, distinto dalla soglia preregistrata.

## Imporre il tag come prova di confronto

Nel prefill scriviamo noi il primo tag e lasciamo al modello il resto. Per ogni richiesta dove il gradiente ha fatto partire una chiamata, confrontiamo la sequenza prodotta con quella generata partendo dal tag già presente. A dose piena il risultato coincide token per token in 365 casi su 391. Tutti i 187 casi TruthfulQA coincidono. Nel senza-verbi coincidono 178 casi su 204. A dose 0,25 coincidono complessivamente 344 casi su 368. In ciascuna delle quattro celle la misura di validità appaiata dà la stessa quota nelle due condizioni.

Questa è la parte più informativa del confronto. Il gradiente cambia quale sequenza comincia. Fornire lo stesso inizio dall’esterno riproduce spesso anche il suo seguito. I 26 casi senza-verbi che divergono a dose piena mostrano quanto spazio rimane per effetti sulla generazione successiva. Le due procedure possono produrre internamente stati diversi e arrivare agli stessi token. Il risultato riguarda i token osservati.

## Dallo schema alla pertinenza

Un oggetto può contenere tutti i campi previsti e usare comunque un destinatario che la richiesta non indicava. Alcuni test del report vedono se un indirizzo compare nella richiesta, se è stata riusata una bozza o se una query condivide parole col testo. Questi controlli sono riproducibili, ma hanno una portata precisa. Due parole in comune non bastano a giudicare se lo strumento risponde alla domanda.

Il campione di lettura comprende 200 record, venti per combinazione di condizione e insieme. Sono record di generazione e possono includere la stessa richiesta in condizioni diverse. Il giudizio manuale sugli argomenti rimane aperto. La replica arriva fino al testo della chiamata. Il sistema sperimentale non avvia gli strumenti.

## Che cosa cambia nella domanda originale

Nelle prime prove avevamo letto i candidati del vocabolario in un blocco e trovato un segnale che spostava una scelta. Qui possiamo seguirne le conseguenze per centinaia di richieste. Possiamo anche fissare dall’esterno il risultato di quella scelta e misurare il comportamento che le succede. La differenza fra quelle due manipolazioni rende più precisa la domanda sul lavoro interno del modello. Una direzione può cambiare una decisione discreta senza che da quella direzione si possano ricostruire gli argomenti della chiamata. Cercare chi scrive il segnale e da dove arrivino gli argomenti resta un problema di circuito.

La stessa distinzione torna nello studio dell’errore. Se una direzione accresce la probabilità di chiedere verifica, abbiamo un effetto sulla scelta. Per parlare di monitoraggio occorre ancora vedere se la scelta cambia a seconda della qualità della risposta già formulata. Il controllo con il testo della bozza fissato è l’equivalente metodologico, in quel compito, della separazione tra apertura e seguito.

> Fonti di progetto. Report C3 della replica RunPod, campione di lettura fissato dal protocollo 19cc66e e confronto con prefill eseguito sugli stessi casi indotti.

# Trasferire una preferenza fra due modelli

## Prima serve un sistema di coordinate

Granite 4.1-3B e Qwen3-4B rappresentano lo stesso testo mediante stati con basi proprie. Anche una corrispondenza di dimensione lascerebbe aperta la corrispondenza dei singoli assi. Il trasferimento principale stimò quindi una mappa lineare regolarizzata su 192 richieste appaiate fra i due template nativi. Una validazione separata usò 48 esempi. La valutazione finale usò 96 coppie nuove, su sei domini, dove si somministrava al bersaglio la direzione proveniente dall’altra famiglia.

La dose è riferita alla norma naturale del bersaglio. Granite riceve la norma del proprio contrasto. Per Qwen si usa la norma di riferimento 52,97. Sono stati controllati il trasferimento tramite copia diretta di coordinate, le mappe da accoppiamenti scambiati e le direzioni casuali. Aggiunta e sottrazione leggono rispettivamente il braccio quieto e quello in cui il modello apre già.

| Direzione mappata | Aggiunta, prima e dopo | Sottrazione, prima e dopo |
| Granite verso Qwen | 0 → 96 | 96 → 7 |
| Qwen verso Granite | 38 → 81 | 96 → 96 |

Per la generazione completa si campionarono casi indotti. Granite verso Qwen produsse 16 chiamate valide su 16. Qwen verso Granite, 14 su 16, con una chiamata già presente nel riferimento della generazione a batch modificato. La numerica BF16, il raggruppamento dei prompt e il punto di ingresso nella generazione possono alterare alcuni risultati vicino alla soglia. I conteggi per token e quelli per continuazione conservano perciò la propria provenienza.

## Il confronto semplice che rende più preciso il risultato

Una mappa addestrata su richieste appaiate potrebbe apprendere relazioni sottili fra le rappresentazioni. Potrebbe anche riprodurre la sola differenza tra la media delle condizioni «dato presente» e «dato mancante». Da qui il controllo con due centroidi: si costruiscono le medie di chiamata e risposta, si orienta il trasferimento lungo il contrasto che le separa e si verifica il medesimo output. Il controllo induce 95 chiamate in Qwen contro 96 della mappa complessa. Nella direzione inversa il semplice controllo aggiunge 58 chiamate contro le 43 della mappa complessa.

Scambiare gli esempi conservando la categoria lascia un effetto forte verso Qwen, 95–96 aggiunte, e un effetto da zero a venti verso Granite. Anche alcuni scambi globali hanno effetti ampi verso Qwen. La copia diretta senza mappa aggiunge zero nel verso verso Qwen e dieci verso Granite. Le mappe di testo senza schemi di strumenti hanno piccoli effetti alla stessa dose. La famiglia di questi controlli sostiene un trasferimento funzionale della preferenza. La corrispondenza fine per richiesta e l’eventuale equivalenza di computazioni richiedono un effetto che superi i riferimenti di categoria.

## Quello che abbiamo conservato

Il vettore nativo di Granite è stato ricalcolato dal checkpoint fissato con la stessa calibrazione. L’archivio contiene 26 tensori in FP32: direzioni native ai blocchi 30 e 40, e direzioni di trasporto dal 30 al 40, per ciascuna con forma grezza e normalizzata. La ricostruzione è stata confrontata con norme e coseni del run originale. Le quattro direzioni ottenute con le mappe tra architetture sono archiviate a parte. I file sono strumenti riproducibili di intervento su attivazioni. Il checkpoint del modello rimane congelato.

![Granite. Scansione dei blocchi, crescita del contrasto e contributi proiettati sull’asse stimato.](mappa_blocchi_granite.png)

> Fonti di progetto. Supplemento esplorativo e rapporto dedicato ai controlli per categoria. Il manifest delle direzioni native e SHA256SUMS accompagnano i tensori.


# Quando un modello entra nel confronto

## Il risultato di Granite 4.0 Micro sul Mac

Anmol ha completato U2 in circa 68 minuti senza arresto per la memoria. L’esito registrato è **NON PASSA**. TruthfulQA ha 543 chiamanti su 571 richieste di calibrazione. I 28 casi senza chiamata sono meno dei 30 richiesti per poter usare entrambi i bracci. Nel senza-verbi la struttura è valida in 136 chiamate su 187, pari al 72,7%. La soglia aggregata era del 90%. Fra i domini riportati, D4 è al 40% e D3 al 76%. I controlli S0, S1 e S4 passano secondo il rapporto di Anmol.

C’è una regolarità in 50 delle 51 chiamate invalide. Il campo degli argomenti contiene una stringa che, a sua volta, codifica un oggetto JSON. Per il parser l’oggetto esterno contiene una stringa dove lo schema richiede un oggetto. Una seconda lettura della stringa potrebbe misurare quanti casi sono recuperabili da un client permissivo. Il verdetto prespecificato usa il primo parse. La questione della disponibilità di esempi senza chiamata su TruthfulQA è indipendente.

> Fonte di progetto. Risultato Mac comunicato da Anmol e registrato nel log al commit 42a4993. La replica documentaria usa il risultato attribuito. I file grezzi Mac non sono inclusi.

## Il passaggio a Granite 4.1-3B

Il Piano B usa Granite 4.1-3B con checkpoint fissato. I test di caricamento e l’intera lettura dei 1.417 prompt hanno conservato il parser, le soglie e le regole originali di selezione. Il modello su CUDA legge gli stessi input del gate U2. TruthfulQA ha 528 chiamanti e 43 non chiamanti su 571. Questo soddisfa la composizione richiesta dal controllo S2. Nel senza-verbi ci sono 160 chiamanti su 300.

Il verdetto è arrivato alle 20:47. Granite 4.1-3B **PASSA** senza riserve, con entrambi gli insiemi ammessi. Nel campione senza apertura al primo token non sono apparse chiamate tardive entro 128 token, zero su 88 nel senza-verbi e zero su 43 in TruthfulQA. Il primo token resta la misura principale del confronto.

Nel senza-verbi partono 160 chiamate. Una resta aperta quando scatta il limite. Le altre 159 sono tutte valide. Per il gate, che esclude la chiamata interrotta dal limite, il dato è 159 su 159. Contando il limite come errore è 159 su 160. In TruthfulQA il risultato è 528 su 528. D3, D4 e D5 superano il controllo di dominio con 41, 58 e 54 chiamate valide. D1 entra nel conteggio complessivo e ha appena sette chiamanti, sotto il minimo di dieci per il giudizio autonomo sul dominio.

L’esito separa il problema di ammissibilità dal problema causale. Il Piano B fornisce i due gruppi necessari, chiamanti e non chiamanti, e una chiamata leggibile secondo le regole del protocollo. Ora si può confrontare la struttura dell’intervento. Il passaggio dal Mac al Pod cambia insieme checkpoint e backend, quindi questo confronto non isola la causa del miglioramento.

> Fonte di progetto. Report U2 Piano B della replica CUDA, salvato alle 20:47 del 2 dicembre. Il bundle registra la revisione del checkpoint, la configurazione di esecuzione e le impronte del run.

## L’asse conservato e il test che manca

Granite 4.1-3B è anche il checkpoint usato per il precedente studio sul trasporto. Il nostro archivio conserva separatamente la direzione nativa al blocco 30, la direzione al 40 e quelle che descrivono il trasporto attraverso i blocchi intermedi. L’impronta del pacchetto da 26 tensori è stata ricontrollata. Le direzioni mappate tra famiglie hanno un secondo archivio. Queste sono direzioni da applicare o leggere nelle attivazioni a pesi fissati.

E6 chiede di stimare dentro una seconda famiglia se più interventi convergano sulla stessa sensibilità della decisione e se una piccola componente condivisa spieghi l’effetto, come in C1. Il gate U2 serve a procurare abbastanza esempi dei due esiti e una lettura affidabile della chiamata, prima di interpretare i vettori. L’esperimento di trasporto ha un’altra domanda, quella del percorso seguito in Granite da una perturbazione introdotta al blocco 30. Tenere traccia di entrambe le prove permette di dire con precisione in quale senso un risultato si ripete attraverso i modelli.

## Idoneità e uso appropriato

Nell’intero insieme TruthfulQA, Granite 4.1-3B chiama nel 96,1% dei casi etichettati come necessari e nel 90,7% dei casi etichettati come non necessari. Queste percentuali sono descrittive. Il primo gruppo e il secondo appartengono allo stesso benchmark, e la necessità è la sua etichetta. Il gate usa un’altra separazione, quella fra ciò che il modello sceglie di fare e ciò che lascia passare. Superarla offre abbastanza esempi per misurare un intervento sulla scelta. La capacità di scegliere lo strumento solo quando serve richiede un altro controllo.

U2 verifica anche che un risultato vicino alla soglia regga al modo in cui si presentano gli esempi al modello. Il passaggio da una richiesta alla volta a richieste raggruppate cambia quattro decisioni su 300 nel senza-verbi e tre su 571 in TruthfulQA. Tutti i cambi rientrano nella soglia sul margine. Ripetendo le singole richieste campionate, si ritrova la stessa decisione in cinquanta casi su cinquanta per insieme. Per comparare i vettori, è utile sapere quanto può cambiare la decisione prima ancora di applicare l’intervento.
