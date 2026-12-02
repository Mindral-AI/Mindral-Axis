# Il blocco 34 e il limite delle spinte più grandi

## Dove entra la scelta

U3 parte dal candidato che ha superato il gate U2. Le 300 coppie di calibrazione originariamente selezionate con Qwen sono state riscritte con il formato nativo di Granite. Nel lato che invita a eseguire l’azione, 261 prompt mettono la chiamata al primo posto. Nel lato di controllo questo accade una volta. Richiedendo almeno un logit di margine nel verso atteso da entrambe le parti, rimangono 243 coppie. Le 200 coppie riservate alla prova successiva restano fuori.

Su 64 coppie di calibrazione, abbiamo prelevato lo stato dell’ultimo token dal lato che chiama e lo abbiamo inserito nel lato opposto. Al blocco di indice 33, questo basta a portare la chiamata al primo posto in 49 casi su 64. Al blocco di indice 34 succede in tutti e 64. È il primo punto che supera il 90% richiesto dallo scan. Contiamo da zero, quindi è l’ingresso del trentacinquesimo blocco.

## Tre modi di misurare lo stato

La direzione delle coppie mette a confronto gli stati dei due testi. La direzione naturale osserva la differenza tra chi chiama e chi risponde direttamente, all’interno dello stesso dominio. Il gradiente misura quanto cambia il margine di apertura in risposta a una variazione locale dello stato. Abbiamo stimato quest’ultimo su 143 richieste senza apertura al primo token. I due gradienti medi, senza-verbi e TruthfulQA, hanno coseno 0,783. La stima media ha coseno 0,991 fra metà del campione, come mediana su cento divisioni.

La calibrazione della direzione naturale ha un vincolo concreto. Nella divisione U2, D3 e D5 hanno almeno venti casi per azione. D4 ha solo diciassette casi senza chiamata. Per il pilot abbiamo usato 34, 17 e 21 esempi per azione nei tre domini, con uguale peso per dominio. Il requisito proposto di venti esempi in tre domini resta da risolvere per U3 ufficiale.

## Quanto possiamo fidarci della derivata

Proviamo piccole spinte in versi opposti, una dopo l’altra, e chiediamo al gradiente di prevedere la variazione del margine. Su 50 richieste di calibrazione, in BF16 la correlazione raggiunge 0,993 a norma 1 e 0,954 a norma 2. A norma 5 scende a 0,836 e il controllo principale richiedeva 0,90. L’accordo sul segno resta completo a quella norma. Il modello si sposta nel verso atteso, mentre la misura di quanto si sposta perde precisione.

| Precisione | Norma 1 | Norma 2 | Norma 5 |
| BF16 | 0,993 | 0,954 | 0,836 |
| FP32 | 0,994 | 0,954 | 0,835 |

Abbiamo ripetuto il controllo in FP32. I gradienti per richiesta nelle due precisioni hanno coseno mediano 0,9993. A norma 5 la correlazione rimane 0,835. Il calo si concentra nelle spinte lungo i gradienti. Nella stessa prova la direzione delle coppie conserva una correlazione di 0,988 in BF16. Passare a una precisione più alta lascia quasi intatto il quadro. Nei dati, la derivata del margine funziona meglio come previsione per spinte piccole.

Il confronto E6 si farà su richieste riservate. Prima bisogna fissare la dose adatta al confronto e la regola per il dominio con pochi non chiamanti. Correlazioni alte in calibrazione permettono di formulare quella prova con maggiore precisione. Saranno le richieste nuove a mostrare se i contrasti e il gradiente di Granite si comportano come quelli di Qwen.

> Fonti di progetto. Pilot U3 sul Pod, checkpoint c0650403, con scansione sulle coppie di stima, validazione BF16 e replica diagnostica FP32.

# Lo stesso esperimento su Granite

## Le richieste rimaste da parte

Nelle prove su Qwen avevamo stimato il gradiente su un gruppo di richieste e verificato altrove se il suo effetto si ripeteva. In E6 il procedimento riparte dentro Granite 4.1-3B. Abbiamo usato il suo formato di conversazione, il suo token di chiamata e lo stato in ingresso al blocco 34. Le tre direzioni vengono dalle attivazioni di Granite: una costruita da coppie, una da chiamanti e non chiamanti naturali, una dal gradiente del margine.

Prima di misurare gli interventi, sulle 200 coppie riservate 175 testi sul lato di esecuzione hanno aperto una chiamata e nessun testo sul lato di controllo l’ha fatto. Con il requisito sul margine, 166 coppie sono entrate nel confronto. Per ciascuna ci sono una presentazione quieta e una chiamante. Il resto del test viene dalle richieste senza-verbi e TruthfulQA conservate da U2. Le verifiche della baseline hanno lasciato fuori cinque decisioni discordanti, per un totale di 873 presentazioni ammissibili. I test sono rimasti separati dalle richieste usate per costruire i vettori.

La norma primaria è 2. La calibrazione U3 la indicava come compatibile con una previsione locale del gradiente. Abbiamo fissato anche due misure di sensibilità, alla norma 1 e a un quarto della norma della direzione appaiata. La scelta di 17 casi per azione in D4 è dichiarata prima del test. Ciascuna richiesta riceve, nel verso assegnato dalla sua baseline, le tre direzioni native e venti controlli casuali di pari norma. Una spinta positiva tende ad avviare la chiamata. La spinta negativa viene applicata ai casi che chiamano già.

## Il gradiente supera le altre direzioni

Alla norma 2, nel senza-verbi il gradiente apre 116 chiamate su 130. Il controllo casuale con il maggior guadagno medio ne apre otto. Sulle coppie il gradiente apre 152 chiamate su 166 e il controllo casuale più forte non ne apre alcuna. In entrambi gli insiemi, il margine medio supera sia la migliore direzione casuale sia la migliore delle due direzioni native di contrasto. Il confronto include l’incertezza della scelta del migliore controllo. Nei ricampionamenti si sceglie di nuovo il massimo fra le direzioni casuali.

| Insieme | Chiamate indotte | Aperture soppresse |
| Senza-verbi | 116/130 | 126/167 |
| TruthfulQA | 17/17 | 114/227 |
| Coppie | 152/166 | 166/166 |

Nel braccio quieto di TruthfulQA ci sono solo 17 casi stabili. La quota di 17 su 17 vale per quel gruppo. Il criterio principale usa il senza-verbi e le coppie, dove gli esempi superano il minimo di trenta. Alla dose di un quarto della norma appaiata tutte le 313 richieste quiete aprono una chiamata al primo token e 559 delle 560 aperture naturali vengono soppresse. Questa è la prova di sensibilità a dose più grande. La norma 2 resta la misura principale.

![E6. Variazione media del margine a norma 2. Ogni pannello confronta il gradiente, le due direzioni native e la migliore direzione casuale osservata.](e6_granite41_effects.png)

## Il contributo della componente allineata

Il gradiente medio predice l’andamento del margine fra 44 combinazioni di insieme e direzione, con correlazione 0,975. Il gradiente di ciascun insieme arriva a 0,994 e quello calcolato richiesta per richiesta a 0,998. Il risultato sostiene una regolarità comune e mostra quanto può ancora contare il contesto. Nel senza-verbi il modello di primo ordine prevede 11,13 logit di guadagno per il gradiente. L’effetto osservato è di 6,74. La correlazione fra le condizioni misura un aspetto della previsione. La differenza fra questi valori ne misura un altro.

Possiamo ripetere su Granite il controllo fatto in Qwen. Prendiamo la direzione naturale e separiamo la parte allineata al gradiente. Questa componente rappresenta il 6,64% della norma al quadrato del vettore. Con la sua ampiezza originale recupera il 91% dello spostamento medio nel senza-verbi e il 93% sulle coppie. Per il vettore costruito dalle coppie la componente è ancora più piccola, lo 0,76% della norma al quadrato. In quel caso la quota recuperata passa dal 102% nel senza-verbi al 68% sulle coppie. La geometria è la stessa per i due insiemi. Il peso di quella componente sul comportamento dipende dal gruppo di richieste.

## In che senso il risultato si ripete

In Qwen e in Granite stimiamo i gradienti ciascuno nel proprio spazio. In entrambi, una piccola componente di alcune direzioni ricavate altrimenti spiega una parte rilevante dello spostamento del margine. E in Granite la direzione del gradiente riesce anche a cambiare la scelta effettiva nella maggioranza delle richieste dei due insiemi principali. È una generalizzazione del modo in cui l’intervento agisce sul primo token, misurata con vettori costruiti separatamente.

La decisione di chiamare e la costruzione degli argomenti rimangono due misure. C3 osservava entrambe le cose in Qwen. E6 misura il primo token in Granite. La comparazione fra famiglie resta precisa proprio quando diciamo quale passaggio abbiamo confrontato.

> Fonti di progetto. Run E6 sul Pod del 2 dicembre 2026, protocollo congelato prima degli interventi. Le 63.729 misure, i riepiloghi e le impronte del run sono conservati. La correzione di segno nell’analisi delle previsioni di rimozione non cambia gli effetti osservati o il risultato principale.
