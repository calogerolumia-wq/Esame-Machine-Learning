# Classificazione di handwriting con SVM e LSTM

Progetto di Machine Learning di Calogero Lumia. Ogni CSV è un task distinto:
SVM e LSTM producono una predizione per task e il voto di maggioranza produce
una classificazione per soggetto. La LSTM usa tutti i campioni validi della sequenza.

## Dataset

Il dataset contiene 29 soggetti, 594 CSV e 505 task utilizzabili (89 CSV vuoti),
per 2.022.916 campioni. Le classi utilizzate sono 0 (Non autismo) e 1 (Autismo).
La regola di codifica delle anagrafiche è descritta nella guida del progetto.
ID, diagnosi e provenienza delle label non sono feature di ingresso.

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

`repeated_evaluation.py` ripete l'esperimento sui seed prestabiliti 42, 43 e 44,
riaddestrando entrambi i modelli e rifacendo la selezione su ogni validation.
Riporta tutti i risultati, media e deviazione standard campionaria tra split.
Non è k-fold, le ripetizioni condividono soggetti e non sono indipendenti.
La deviazione standard non è un intervallo di confidenza; non si sceglie il seed migliore.
I task della stessa persona sono correlati; sei soggetti di test limitano le conclusioni.

## Esecuzione

Da PowerShell nella cartella del progetto:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Per i tre hold-out e per i test:

```powershell
.\.venv\Scripts\python.exe repeated_evaluation.py
.\.venv\Scripts\python.exe -m unittest test_project.py -v
```

I parametri sono in `config.py`. Il dispositivo predefinito è CPU con due thread.
Le librerie e le versioni effettive vengono registrate nel riepilogo di ogni esecuzione.

## Risultati e file

I risultati correnti si trovano in `results/full_sequences/seed_42/`, e nelle cartelle
`seed_43/` e `seed_44/` quando si eseguono le ripetizioni. I file direttamente nella
vecchia cartella `results/` appartengono al protocollo precedente a 256 punti.
Una nuova esecuzione dello stesso seed sovrascrive i relativi risultati.

| File per seed | Contenuto |
|---|---|
| summary.txt | Assunzioni, configurazione, ambiente, selezione e metriche |
| metrics.csv | Metriche dei due modelli per task e soggetto |
| task_predictions.csv | Decisioni per task e provenienza della label |
| subject_predictions.csv | Voti, pareggi, decisioni e provenienza della label |
| subject_split.csv | Split per soggetto, ID originale, task e origine della label |
| subject_labels.csv | Inventario delle etichette e relativa origine |
| data_audit.csv | Controlli e stato di ogni CSV |
| lstm_history.csv | Loss, F1 di validation e durata delle epoche |
| confusion_matrices.png | Quattro matrici di confusione |
| training_curves.png | Curve di training/validation con epoca selezionata |

`results/full_sequences/repeated_metrics.csv` conserva le singole esecuzioni;
`repeated_summary.csv` contiene media e deviazione standard. Consultare questi file
e `summary.txt` per i valori correnti, senza affidarsi a percentuali di vecchie esecuzioni.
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
| repeated_evaluation.py | Tre esperimenti e aggregazione |
| test_project.py | Test di dati, split, scaler, padding, gradienti e ordine |

`GUIDA_PROGETTO.md` descrive formule e collegamenti alle lezioni;
`DOMANDE_ESAME.pdf` contiene le domande per l'orale. Il padding è trattato in
`11_PyTorch.pdf`, pp. 45–47; gli hold-out ripetuti in `19_Valutazione.pdf`, pp. 39–48.
SVM, LSTM, Adam, BCELoss e gradient clipping sono presenti nel materiale del corso.

## Presentazione e discussione

La cartella `presentazione/` contiene [10 slide in PDF](presentazione/PRESENTAZIONE.pdf)
e una [traccia orale](presentazione/TRACCIA_ORALE.pdf) per un'esposizione di 10–12 minuti,
con tempi indicativi, un esempio reale di voting e risposte alle domande sui risultati.
I sorgenti LaTeX sono modificabili. `presentazione/LEGGIMI.txt` descrive come
rigenerare i PDF e le tabelle a partire dai risultati correnti.
