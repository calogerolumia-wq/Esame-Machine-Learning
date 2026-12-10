# Classificazione di handwriting con SVM e LSTM

Progetto di Machine Learning di Calogero Lumia. Ogni CSV è un task distinto:
SVM e LSTM producono una predizione per task e il voto di maggioranza produce
una classificazione per soggetto. La LSTM usa tutti i campioni validi della sequenza.

## Dataset

Il dataset contiene 29 soggetti, 594 CSV e 505 task utilizzabili (89 CSV vuoti),
per 2.022.916 campioni. Le classi utilizzate sono 0 (Non autismo) e 1 (Autismo).
La codifica assegna 1 alle indicazioni di autismo e 0 alle indicazioni di assenza; per convenzione del progetto, i campi diagnostici vuoti o mancanti ricevono 0.
ID, diagnosi e provenienza delle label non sono feature di ingresso.

Per eseguire il training la cartella `data/` deve trovarsi accanto a `main.py`.
La cartella `data/` è destinata a essere inclusa nel repository insieme al codice,
così da poter eseguire il progetto dopo aver installato le dipendenze.

Il caricamento richiede questa organizzazione, ripetuta per ciascun soggetto:

```text
data/
└── cartella_soggetto/
    ├── Anagrafica.txt
    └── Csv/
        ├── task_1.csv
        └── task_2.csv
```

Ogni anagrafica deve contenere un ID non vuoto e univoco. I conteggi sopra
si riferiscono al dataset usato durante lo sviluppo.

## Preparazione dei dati

Il lettore seleziona i cinque campi iniziali dei CSV, evitando il disallineamento
causato dalle virgole decimali nei campi display successivi. I timestamp servono
all'ordinamento; l'asse temporale usa 5 ms tra campioni, come indicato nella consegna.
Valori numerici mancanti vengono interpolati soltanto all'interno del task.
Task con meno di tre campioni validi o un intero canale mancante vengono esclusi.
`Phase` distingue contatto e stroke. Nel dataset verificato non sono necessarie
interpolazioni o eliminazioni di timestamp; i controlli restano disponibili.

## Modelli

La SVM usa 22 feature su tutti i campioni puliti:

| Quantità | Feature | Numero |
|---|---|---:|
| X, Y, pressione | Media, deviazione standard, minimo, massimo | 12 |
| Tempo | Durata nominale | 1 |
| Velocità | Media e massimo del modulo | 2 |
| Accelerazione | Media e massimo del modulo | 2 |
| Stroke | Numero | 1 |
| Durate degli stroke | Media, deviazione standard, massimo | 3 |
| Contatto | Frazione di campioni a contatto | 1 |

Velocità e accelerazione usano soltanto campioni consecutivi dello stesso stroke.
Statistiche di coordinate e pressione includono anche Hover. Lo scaler è stimato
sul training. La SVM RBF confronta C in {0.1, 1, 10} e gamma in {scale, 0.01, 0.1}
usando F1 dei task di validation. A parità vince la prima combinazione.

La LSTM riceve sequenze complete con cinque canali: tempo relativo, X, Y, pressione,
contatto. Le lunghezze originali variano da 127 a 57.366 campioni. Il modello ha
un solo strato unidirezionale con 32 unità, uno strato lineare e una sigmoide.
La soglia per la classe 1 è 0,5. Non si trasferisce lo stato tra task.

Le statistiche dei canali sono stimate sui campioni reali di training prima del
padding; i task più lunghi contribuiscono di più allo scaler. Batch fino a 4 task
di lunghezza simile riducono gli zeri aggiunti a destra. Per ciascun task si usa
l'uscita all'ultimo campione reale, non quella dopo il padding. L'ordine dei batch
di training cambia a ogni epoca; in predizione si ripristina l'ordine dei task.

Il training usa BCELoss, Adam (learning rate 0,001), clipping della norma a 1 e
40 epoche. Si ripristinano i pesi dell'epoca con F1 di validation massimo;
a parità si preferisce la loss minore. Non viene eseguito early stopping.

## Protocollo sperimentale

Split stratificato per soggetto, con 20% validation e 20% test. Nessun soggetto
compare in più partizioni dello stesso esperimento. Con seed 42 si hanno
17/6/6 soggetti e 291/107/107 task. I due modelli condividono lo stesso split.
Il test non sceglie parametri o epoca; non si riaddestra su training e validation uniti.

Il voting conta le classi predette, assegnando 0 nei pareggi. Le metriche sono
accuracy, precision, recall e F1, con classe positiva 1 e denominatori nulli
gestiti con zero. Le matrici hanno righe reali e colonne predette nell'ordine [0,1].

`main.py` esegue un singolo hold-out con seed 42. `repeated_evaluation.py`
ripete l'intero confronto sui seed prestabiliti 42, 43 e 44, ristimando scaler
e modelli da zero e scegliendo i parametri sulla rispettiva validation.
Riporta tutti i risultati, media e deviazione standard campionaria tra split.
Gli split condividono soggetti: non sono indipendenti e non costituiscono k-fold.
La deviazione standard non è un intervallo di confidenza.
I task della stessa persona sono correlati e il numero ridotto di soggetti di test
limita le conclusioni.

## Esecuzione

Da PowerShell nella cartella del progetto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Per ripetere i tre esperimenti:

```powershell
.\.venv\Scripts\python.exe repeated_evaluation.py
```

Per i test automatici:

```powershell
.\.venv\Scripts\python.exe -m unittest test_project.py -v
```

I parametri sono in `config.py`. Il dispositivo predefinito è CPU con due thread.
Le librerie e le versioni effettive vengono registrate nel riepilogo di ogni esecuzione.

## Risultati e file

L'esecuzione di `main.py` crea i risultati in `results/full_sequences/seed_42/`.
La cartella `results/` è esclusa da Git e viene generata localmente dal programma.
Una nuova esecuzione dello stesso seed sovrascrive i relativi risultati.
Lo script `repeated_evaluation.py` crea anche le cartelle `seed_43/` e `seed_44/`,
oltre a `repeated_summary.csv` (media e deviazione standard) direttamente in
`results/full_sequences/`. Le singole esecuzioni aggregate sono conservate
in `results/full_sequences/dettagli/repeated_metrics.csv`.

In ogni cartella `seed_*` sono visibili quattro file principali:

| File | Contenuto |
|---|---|
| summary.txt | Riepilogo, configurazione, ambiente, selezione e metriche |
| metrics.csv | Metriche dei due modelli per task e soggetto |
| confusion_matrices.png | Quattro matrici di confusione |
| training_curves.png | Curve di training/validation con epoca selezionata |

La sottocartella `dettagli/` contiene le tabelle utili per ricostruire il confronto:

| File in dettagli/ | Contenuto |
|---|---|
| task_predictions.csv | Decisioni per task e provenienza della label |
| subject_predictions.csv | Voti, pareggi, decisioni e provenienza della label |
| subject_split.csv | Split per soggetto, ID originale, task e origine della label |
| lstm_history.csv | Loss, F1 di validation e durata delle epoche |

I conteggi dei dati usati e dei CSV esclusi sono nel riepilogo; non si generano
inventari aggiuntivi `subject_labels.csv` o `data_audit.csv`.

Le metriche effettive vanno lette nei file generati da un'esecuzione completata.
Questo README non riporta risultati di versioni precedenti del modello.
I modelli e gli scaler non vengono salvati su disco.

## Codice e preparazione dell'esame

| File | Responsabilità |
|---|---|
| data_loader.py | Lettura e provenienza delle etichette |
| preprocessing.py | Pulizia, sequenze complete, scaler e split |
| feature_engineering.py | 22 feature aggregate |
| models.py | SVM, padding, LSTM e selezione |
| evaluation.py | Voting, metriche e salvataggio |
| plots.py | Matrici e curve per epoca |
| main.py | Un esperimento completo |
| repeated_evaluation.py | Tre esperimenti e riepilogo delle metriche |
| test_project.py | Test di dati, split, scaler, padding, gradienti e ordine |

Il pacchetto di consegna preparato in precedenza comprende anche guida, domande
d'esame, presentazione e risultati.
Questi materiali non sono presenti nella cartella di lavoro attuale: vanno aggiunti
se si vuole pubblicare su GitHub l'intero contenuto della consegna.
