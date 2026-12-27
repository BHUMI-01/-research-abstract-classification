# Research Abstract Classification

An end-to-end Natural Language Processing (NLP) and machine-learning project that classifies research-paper abstracts into three broad academic domains: **Science**, **Business**, and **Social Science**.

The project compares six traditional classifiers using TF-IDF features, then tunes Support Vector Machine (SVM) and Logistic Regression with stratified cross-validation. A reusable prediction script and the trained model artifacts are included.

## Project highlights

- **2,559 labelled abstracts**, balanced across three classes (853 per class).
- Text preprocessing with NLTK: lowercasing, punctuation/digit removal, stopword filtering, and lemmatization.
- TF-IDF representation with up to 10,000 features and unigram/bigram terms.
- Six baseline classifiers: Logistic Regression, Decision Tree, Multinomial Naive Bayes, k-Nearest Neighbors, linear SVM, and Random Forest.
- Hyperparameter tuning for SVM and Logistic Regression using 5-fold `StratifiedKFold` and macro F1.
- Saved models and a command-line script for classifying new abstracts or CSV files.

## Results

### Baseline models

| Model | Test accuracy | Macro F1 |
|---|---:|---:|
| SVM | **95.70%** | **0.9570** |
| Logistic Regression | 95.12% | 0.9510 |
| Random Forest | 94.73% | 0.9472 |
| Decision Tree | 93.75% | 0.9375 |
| Multinomial Naive Bayes | 93.55% | 0.9356 |
| k-Nearest Neighbors | 87.70% | 0.8766 |

### Tuned models

| Model | Best C | 5-fold CV macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| SVM | 1 | 0.9639 | 95.70% | 0.9570 |
| **Logistic Regression** | **10** | **0.9664** | **96.09%** | **0.9607** |

**Best evaluated model:** tuned Logistic Regression, with 96.09% held-out test accuracy and 0.9607 macro F1. These values are the recorded results from the project notebook; they are not a guarantee of performance on external data.

![Baseline model comparison](results/model_comparison.png)

![Dataset class distribution](results/class_distribution.png)

## Methodology

```text
Scopus-exported records
        │
        ▼
Data quality checks and cleaning
(missing/placeholder abstracts, copyright tails,
duplicate abstracts, short abstracts, shared journals)
        │
        ▼
Balanced labelled dataset (2,559 records)
        │
        ▼
NLTK text preprocessing
        │
        ▼
Stratified 80:20 train/test split
        │
        ▼
TF-IDF features (1–2 grams, max_features=10,000, min_df=2)
        │
        ├── Six baseline classifiers
        │
        └── 5-fold CV tuning: linear SVM and Logistic Regression
                         │
                         ▼
              Evaluation and saved models
                         │
                         ▼
               Prediction on new abstracts
```

### Data preparation

The notebook documents the Scopus search strategy and cleaning pipeline. The final dataset contains 2,559 rows with 853 examples in each target class. Cleaning includes removal of missing or placeholder abstracts, removal of copyright text from abstracts, duplicate removal, exclusion of abstracts shorter than 50 words, optional removal of journals represented in multiple labels, and class balancing with `random_state=42`.

### Model evaluation

The data is split with an 80:20 stratified split (`random_state=42`). For baseline models, TF-IDF is fit on the training portion and applied to the test portion. For hyperparameter tuning, TF-IDF is inside each scikit-learn pipeline, so it is refit within each cross-validation training fold. Macro-averaged precision, recall, and F1 are used alongside accuracy.

## Repository structure

```text
research-abstract-classification/
├── data/
│   └── research_abstracts.csv
├── docs/
│   └── dataset_description.md
├── results/
│   ├── class_distribution.png
│   └── model_comparison.png
├── saved/
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── naive_bayes.pkl
│   ├── knn.pkl
│   ├── svm.pkl
│   ├── random_forest.pkl
│   ├── tuned_svm.pkl
│   └── tuned_logistic_regression.pkl
├── Project_I_Classification.ipynb
├── predict.py
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/BHUMI-01/research-abstract-classification.git
cd research-abstract-classification
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The saved scikit-learn estimators were serialized with **scikit-learn 1.9.0**. Use the pinned version in `requirements.txt` when loading the supplied `.pkl` files. Loading pickle/joblib files from an untrusted source can execute arbitrary code; only load artifacts you trust.

### 4. Run the notebook

```bash
jupyter notebook Project_I_Classification.ipynb
```

The notebook loads the included cleaned dataset from `data/research_abstracts.csv`. Run the cells from top to bottom. NLTK resources (`stopwords` and `wordnet`) are downloaded by the notebook when needed.

## Make predictions

### Predict one abstract

```bash
python predict.py --text "This paper investigates the effects of monetary policy on firm investment decisions."
```

### Predict abstracts in a CSV file

The input CSV must contain a column with abstract text.

```bash
python predict.py --input-csv new_abstracts.csv --column abstract --output-csv predictions.csv
```

The output retains the input columns and adds `predicted_label` and `prediction_status`.

## Dataset and usage note

The dataset in `data/research_abstracts.csv` was assembled from Scopus-exported bibliographic records and abstracts for this academic project. Before redistributing this repository, the repository owner should ensure that their Scopus subscription terms, institutional requirements, and any applicable publisher/copyright terms permit public redistribution of the records and abstracts. The presence of a dataset in this repository does not grant third parties additional rights to reuse copyrighted source material. If redistribution is not permitted, remove the CSV and replace it with a documented data-acquisition procedure or an appropriately licensed sample.

## Limitations

- Labels are based on search queries and subject-area criteria, so some records may be imperfectly labelled.
- The classes cover only three broad domains; this is not a general-purpose academic taxonomy.
- Search criteria and publication-year ranges differ between classes.
- Excluding journals that occur in multiple labels may reduce source-based leakage but can also remove valid records and introduce selection bias.
- The reported scores come from one held-out split of this dataset. Independent external validation is still needed.
- The current model always chooses one of the three classes; it does not provide an out-of-scope category.

## Future work

- Evaluate on an independently collected dataset from different sources or publication years.
- Add confidence calibration and an abstention option for uncertain/out-of-domain abstracts.
- Compare TF-IDF baselines with embedding-based representations.
- Add automated tests and a lightweight web demo.

## Acknowledgements

Developed as part of an M.Tech-level machine-learning classification assignment at IIT Roorkee.
