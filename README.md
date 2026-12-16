# 🖊️ Handwriting Classification con SVM e LSTM

Questo progetto confronta due approcci per classificare i tracciati di scrittura e disegno raccolti con una tavoletta grafica in base alle indicazioni di autismo riportate nelle anagrafiche.

1. Una pipeline **SVM** che riassume ogni esercizio (task) in 22 caratteristiche numeriche.
2. Una pipeline **LSTM** che analizza il movimento della penna campione per campione.

Il progetto è sviluppato in Python con **scikit-learn** e **PyTorch**.

| | |
| --- | --- |
| **Progetto** | Classificazione di serie temporali di handwriting con SVM e LSTM |
| **Autore** | Calogero Lumia |
| **Corso** | [Machine Learning](https://unikore.it) – Università Kore di Enna |

---

## 📌 Indice

- [Introduzione](#introduzione)
- [Requisiti](#requisiti)
- [Struttura del codice](#struttura-del-codice)
- [Utilizzo](#utilizzo)
- [Confronto tra i modelli](#confronto-tra-i-modelli)
- [Risultati](#risultati)
- [Contatti](#contatti)

---

<a id="introduzione"></a>

## 🧠 Introduzione

Il dataset comprende **29 soggetti** e **505 task utilizzabili**. Ogni file CSV registra un esercizio e ogni esercizio eredita l’etichetta del soggetto dal campo `Malattie diagnosticate`.

- **Classe 1** — L’anagrafica riporta un’indicazione di autismo.
- **Classe 0** — L’anagrafica indica l’assenza di autismo oppure il campo è vuoto o mancante. In quest’ultimo caso l’etichetta è un’ipotesi del progetto. Per interrompere l’esecuzione in presenza di dati mancanti, imposta `missing_diagnosis_policy = "error"` in `config.py`.

### 1. Pipeline SVM

- Per ogni task si calcolano **22 feature** che descrivono posizione, pressione, velocità, accelerazione e tratti della penna.
- Una **Support Vector Machine** con kernel RBF classifica il vettore ottenuto. Il punteggio F1 sui task di validazione guida la scelta di `C` e `gamma`.

### 2. Pipeline LSTM

- Ogni campione contiene cinque valori, ossia tempo relativo, coordinate X e Y, pressione e stato di contatto della penna.
- Una **Long Short-Term Memory** a uno strato con 32 unità elabora l’intera sequenza. Il classificatore usa lo stato della rete all’ultimo campione reale.

Entrambi i modelli usano la stessa suddivisione stratificata per soggetto. Tutti i task di una persona rimangono nello stesso insieme. Con il seed 42, il training comprende 17 soggetti, la validazione 6 e il test 6.

---

<a id="requisiti"></a>

## 📦 Requisiti

Il progetto richiede **Python 3.10+**. Le principali librerie utilizzate includono:

- `scikit-learn` — SVM, scaler, metriche
- `torch` — rete LSTM
- `pandas`, `numpy` — caricamento e preparazione dei dati
- `matplotlib` — matrici di confusione e curve di training

### Ambiente virtuale (facoltativo)

È consigliato creare e attivare un ambiente virtuale prima di installare le dipendenze.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Installazione delle dipendenze

Esegui questo comando dalla cartella principale del progetto.

```powershell
pip install -r requirements.txt
```

---

<a id="struttura-del-codice"></a>

## 📁 Struttura del codice

```text
progetto machine learning/
│
├── data/                        # Dataset (una sottocartella per soggetto)
├── results/                     # Output delle esecuzioni (generato, escluso da Git)
│
├── data_loader.py               # Lettura CSV e provenienza delle etichette
├── preprocessing.py             # Pulizia, sequenze, scaler e split
├── feature_engineering.py       # 22 feature aggregate per la SVM
├── models.py                    # SVM, padding, LSTM e selezione del modello
├── evaluation.py                # Voting, metriche e salvataggio risultati
├── plots.py                     # Matrici di confusione e curve di training
│
├── main.py                      # Esperimento singolo (seed 42)
├── repeated_evaluation.py       # Tre esperimenti (seed 42/43/44) e riepilogo
├── test_project.py              # Test automatici
│
├── config.py                    # Parametri del progetto
├── requirements.txt             # Librerie da installare
└── README.md
```

---

<a id="utilizzo"></a>

## ⚙️ Utilizzo

Esegui i comandi PowerShell dalla cartella principale del progetto. Prima di avviare gli esperimenti, verifica che ogni cartella soggetto in `data/` contenga un file `Anagrafica*.txt` e una sottocartella `Csv/` con un file CSV per task.

### 1. Esperimento singolo

Per eseguire l'esperimento singolo (SVM + LSTM, seed 42):

```powershell
python main.py
```

### 2. Valutazione ripetuta

Per ripetere il confronto su tre seed (42, 43, 44) con media e deviazione standard:

```powershell
python repeated_evaluation.py
```

Lo script salva la media e la deviazione standard in `results/full_sequences/repeated_summary.csv`. Le tre suddivisioni possono condividere soggetti.

### 3. Test automatici

```powershell
python -m unittest test_project.py -v
```

### 4. Configurazione e risultati

I parametri sono in `config.py`. Ogni esperimento crea i risultati in
`results/full_sequences/seed_<n>/` (riepilogo, metriche per task e soggetto,
matrici di confusione, curve di training).

---

<a id="confronto-tra-i-modelli"></a>

## 🔄 Confronto tra i modelli

### 📘 Approccio 1 — SVM su feature aggregate

La **SVM** classifica ogni esercizio a partire da un riepilogo numerico del movimento della penna.

- **Caratteristiche**
  - Ogni tracciato è rappresentato da **22 feature** relative a posizione, pressione, velocità, accelerazione e tratti della penna, indipendentemente dalla durata dell’esercizio.
  - Il **kernel RBF** permette di combinare queste caratteristiche per separare le due classi anche quando la relazione tra le feature e la classe è non lineare.
  - Le statistiche aggregate conservano solo parte dell’informazione sull’ordine dei movimenti.

- **Obiettivo**
  - Valutare quanto le caratteristiche scelte per descrivere il gesto grafico permettano di distinguere le due classi del dataset.

---

### 🤖 Approccio 2 — LSTM su sequenze complete

La **LSTM** analizza come si evolve il movimento della penna dall’inizio alla fine di ogni esercizio.

- **Caratteristiche**
  - La rete legge in ordine temporale **cinque valori** per campione, ossia tempo relativo, coordinate X e Y, pressione e stato di contatto della penna.
  - Lo strato ricorrente con **32 unità** aggiorna il proprio stato a ogni campione. Il classificatore usa lo stato all’ultimo campione reale per assegnare una classe al task.
  - La rete elabora le sequenze complete, che nel dataset variano da 127 a 57.366 campioni. I tracciati più lunghi richiedono più tempo di elaborazione.

- **Obiettivo**
  - Verificare se l’ordine dei movimenti e le variazioni della pressione durante un tratto aiutino a distinguere le due classi meglio delle statistiche aggregate usate dalla SVM.

---

### 📊 Riepilogo

| Caratteristica | SVM | LSTM |
| --- | --- | --- |
| Input per task | 22 feature aggregate | 5 canali per campione |
| Rappresentazione del movimento | Statistiche del tracciato | Sequenza completa senza ricampionamento |
| Classificatore | SVM con kernel RBF | Rete ricorrente con uscita binaria |
| Selezione sulla validazione | Combinazione di `C` e `gamma` | Epoca con F1 più alto, poi loss più bassa a parità di F1 |
| Modello selezionato con seed 42 | `C = 10`, `gamma = "scale"` | Epoca 11 |

---

<a id="risultati"></a>

## 📈 Risultati sul test (seed 42)

Ogni modello classifica prima i singoli task. Per ottenere una previsione per soggetto si usa il **voto di maggioranza** sui suoi task. In caso di parità, la configurazione predefinita assegna la classe 0. La classe positiva per le metriche è la 1.

| Modello | Livello | N | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| SVM  | Task    | 107 | 0,729 | 0,816 | 0,585 | 0,681 |
| SVM  | Soggetto | 6  | 0,667 | 1,000 | 0,333 | 0,500 |
| LSTM | Task    | 107 | 0,542 | 0,537 | 0,547 | 0,542 |
| LSTM | Soggetto | 6  | 0,833 | 1,000 | 0,667 | 0,800 |

Sui **107 task**, la SVM ottiene un F1 di **0,681** e la LSTM di **0,542**. Dopo il voto, la LSTM classifica correttamente **5 soggetti su 6** e la SVM **4 su 6**. La differenza riguarda una sola persona, quindi il risultato per soggetto va interpretato con cautela.

I valori completi sono in `results/full_sequences/seed_42/metrics.csv` e il riepilogo dell’esperimento è in `summary.txt` nella stessa cartella.

---

<a id="contatti"></a>

### 📩 Contatti

Progetto sviluppato a scopo didattico per il corso di Machine Learning.

**Calogero Lumia** · [calogero.lumia@unikorestudent.it](mailto:calogero.lumia@unikorestudent.it)
