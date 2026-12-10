# ✍️ Handwriting Classification — SVM e LSTM

Classificazione di serie temporali di scrittura mediante due approcci: una **Support Vector Machine (SVM)** su feature estratte dai task e una rete **Long Short-Term Memory (LSTM)** sulle sequenze temporali.

Entrambi i modelli producono una predizione per registrazione. Le predizioni vengono poi aggregate con un **voto di maggioranza** per ottenere la classificazione del soggetto.

| | |
|---|---|
| **Progetto** | Classificazione di serie temporali di handwriting: confronto tra SVM e LSTM |
| **Autore** | Calogero Lumia |
| **Corso** | Machine Learning |
| **Tecnologie** | Python, scikit-learn, PyTorch |

---

## 📌 Indice

- [Introduzione](#introduzione)
- [Dataset e preprocessing](#dataset-e-preprocessing)
- [Requisiti](#requisiti)
- [Struttura del codice](#struttura-del-codice)
- [Utilizzo](#utilizzo)
- [Confronto tra i modelli](#confronto-tra-i-modelli)
- [Valutazione e risultati](#valutazione-e-risultati)
- [File generati](#file-generati)

---

<a id="introduzione"></a>
## 🧠 Introduzione

L'obiettivo è confrontare due rappresentazioni degli stessi dati di handwriting nella classificazione binaria **Autismo / Non autismo**, secondo la codifica delle etichette descritta nella sezione seguente.

La SVM utilizza caratteristiche numeriche che riassumono posizione, pressione e movimento della penna. La LSTM elabora invece la successione temporale dei campioni e apprende una rappresentazione della registrazione durante l'addestramento.

L'unità di classificazione iniziale è il **task**, corrispondente a un intero file CSV. Le righe del CSV sono campioni della stessa sequenza, non esempi indipendenti. Ogni task eredita l'etichetta del soggetto; i task non vengono suddivisi in finestre né concatenati tra loro.

---

<a id="dataset-e-preprocessing"></a>
## 📂 Dataset e preprocessing

### Organizzazione dei dati

La cartella `data/` contiene, per ciascun soggetto, un file `Anagrafica*.txt` e una sottocartella `Csv/` con le registrazioni. Il caricamento è gestito da [data_loader.py](data_loader.py).

Il dataset incluso comprende **29 soggetti** e **594 file CSV**: **505 task utilizzabili** e **89 CSV vuoti**, esclusi dall'elaborazione. Nell'esecuzione salvata non risultano ulteriori task scartati come non validi.

| Classe | Codifica utilizzata | Soggetti |
|---|---|---:|
| **0 — Non autismo** | Indicazione esplicita di assenza oppure campo diagnostico mancante o vuoto | 15 |
| **1 — Autismo** | Indicazione esplicita di autismo | 14 |

> **Assunzione sulle etichette:** dei 15 soggetti della classe 0, uno riporta `nessuno` e 14 hanno il campo diagnostico vuoto. L'assegnazione dei campi vuoti alla classe 0 è una convenzione del progetto, non una conferma dell'assenza di autismo.

L'ID serve ad associare i task alla persona e il campo diagnostico determina l'etichetta. **Nessuno dei due viene utilizzato come feature di ingresso.**

### Preparazione delle registrazioni

Il lettore utilizza le prime cinque colonne dei CSV: `Timestamp`, `PointX`, `PointY`, `Phase` e `Pressure`. In [preprocessing.py](preprocessing.py) i campioni vengono ordinati cronologicamente; i timestamp non interpretabili sono eliminati e i valori numerici mancanti vengono ricostruiti mediante interpolazione all'interno dello stesso task. Le pressioni negative sono trattate come valori mancanti. Un task con meno di tre campioni validi o un intero canale numerico mancante viene escluso.

Il tempo relativo è ricostruito con un **intervallo nominale di 0,005 secondi** tra campioni, configurabile tramite `sample_interval`. I timestamp originali servono all'ordinamento, non al calcolo degli intervalli temporali: durata, velocità e accelerazione dipendono quindi da questa assunzione.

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
| **Accuracy** | Frazione delle classificazioni corrette sul totale |
| **Precision** | Tra gli esempi predetti come classe 1, frazione con etichetta 1 |
| **Recall** | Tra gli esempi con etichetta 1, frazione riconosciuta come classe 1 |
| **F1** | Media armonica di precision e recall |

Le matrici di confusione riportano le classi di riferimento sulle righe e quelle predette sulle colonne, nell'ordine `[0, 1]`. I conteggi TN, FP, FN e TP sono conservati anche in `metrics.csv`. Le metriche con denominatore nullo vengono riportate come zero.

### Risultati dell'esecuzione inclusa

I valori seguenti provengono da [results/metrics.csv](results/metrics.csv) e si riferiscono all'esecuzione del **15 settembre 2026, ore 09:03:35 UTC**, descritta in [results/summary.txt](results/summary.txt).

La SVM selezionata utilizza **`C=10.0` e `gamma="scale"`**, con F1 di validation pari a **0,7723**. Per la LSTM è stata selezionata l'**epoca 40**, con F1 di validation **0,6286** e loss di validation **0,7133**.

| Modello | Livello | Corretti / totale | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| SVM | Task | 78 / 107 | 72,90% | 81,58% | 58,49% | 68,13% |
| LSTM | Task | 74 / 107 | 69,16% | 66,67% | 75,47% | 70,80% |
| SVM | Soggetti | 4 / 6 | 66,67% | 100,00% | 33,33% | 50,00% |
| LSTM | Soggetti | 6 / 6 | 100,00% | 100,00% | 100,00% | 100,00% |

In questa esecuzione la SVM ottiene accuracy e precision maggiori sui task, mentre la LSTM raggiunge recall e F1 maggiori. Dopo il voting, la LSTM classifica correttamente tutti e sei i soggetti del test, mentre la SVM ne classifica correttamente quattro. L'aggregazione spiega perché una maggiore accuracy sui task non comporti necessariamente una maggiore accuracy sui soggetti.

![Matrici di confusione di SVM e LSTM sui task e sui soggetti del test](results/confusion_matrices.png)

> La tabella nel README è un riferimento statico all'esecuzione indicata. Una nuova esecuzione aggiorna i file in `results/`, incluso il grafico, ma non questa tabella. Per i nuovi valori consultare `summary.txt` e `metrics.csv`. Versioni delle librerie o piattaforme diverse possono produrre differenze numeriche anche con lo stesso seme.

### Limiti del confronto

Il test contiene soltanto **sei soggetti**: una diversa classificazione modifica l'accuracy per soggetto di circa **16,7 punti percentuali**. Inoltre, i task della stessa persona non sono osservazioni indipendenti e chi ha più registrazioni pesa maggiormente nelle metriche per task. Il risultato del 100% della LSTM riguarda quindi questo specifico hold-out, non dimostra una superiorità generale del modello.

Restano rilevanti l'assegnazione dei 14 campi diagnostici vuoti alla classe 0, l'uso del tempo nominale e la possibile perdita di dettagli nel ricampionamento a 256 istanti. I risultati descrivono un esperimento sul dataset disponibile e **non costituiscono una validazione diagnostica**.

---

<a id="file-generati"></a>
## 💾 File generati

Al termine dell'esecuzione vengono creati o aggiornati **sette file** direttamente nella cartella `results/`:

| File | Contenuto |
|---|---|
| [summary.txt](results/summary.txt) | Riepilogo del dataset, suddivisione, modelli selezionati, metriche, parametri e ambiente |
| [metrics.csv](results/metrics.csv) | Confronto dei due modelli per task e per soggetto, con metriche e conteggi delle matrici |
| [task_predictions.csv](results/task_predictions.csv) | Etichetta e predizioni SVM/LSTM per ogni task del test |
| [subject_predictions.csv](results/subject_predictions.csv) | Voti, eventuali pareggi e classificazioni finali dei soggetti del test |
| [subject_split.csv](results/subject_split.csv) | Assegnazione dei soggetti a training, validation e test, con ID e numero di task |
| [lstm_history.csv](results/lstm_history.csv) | Loss di training, loss di validation e F1 di validation per ogni epoca |
| [confusion_matrices.png](results/confusion_matrices.png) | Le quattro matrici di confusione in un'unica immagine |

**Ogni esecuzione completata sovrascrive gli stessi sette file.** Per conservare un esperimento precedente, copiare o rinominare `results/` prima del nuovo avvio. Il programma non crea sottocartelle `run_*` e non salva su disco i modelli addestrati o gli scaler, che rimangono in memoria durante il confronto.
