# lung-subtype-explorer

FastAPI service and small web UI for exploring TCGA lung cancer RNA-seq data. You can look up a gene's expression in lung adenocarcinoma (LUAD) and lung squamous cell carcinoma (LUSC), browse differentially expressed genes, and predict the subtype from an expression vector.

The data comes from UCSC Xena and is loaded into PostgreSQL. Differential expression runs in R with limma, and XGBoost and logistic regression classifiers are trained on the top genes. The top genes page ranks genes by SHAP value.

## Architecture

```mermaid
flowchart TD
    Browser -->|HTTP| FastAPI
    FastAPI -->|SQLAlchemy| PostgreSQL
    FastAPI -->|reads at startup| ModelArtifacts["models/v*/"]
    FastAPI -->|annotation cache miss| MyGeneInfo["MyGene.info API"]

    subgraph Pipeline
        Download["download_data.py"] --> ETL["etl.py"]
        ETL --> PostgreSQL
        ETL --> ProcessedFiles["data/processed/"]
        ProcessedFiles --> RScript["differential_expression.R"]
        RScript --> DEResults["r_analysis/output/"]
        DEResults --> LoadDE["load_de_results.py"] --> PostgreSQL
        ProcessedFiles --> Train["train.py"]
        Train --> ModelArtifacts
        Train --> PostgreSQL
        PostgreSQL --> Annotate["annotate.py"] --> PostgreSQL
    end
```

ETL, differential expression and training run as separate scripts before the server starts.

## Classifier details

`pipeline/train.py` trains two classifiers on the top 500 limma DE genes (ranked by `adj.P.Val` ascending):

| Component | Choice |
|-----------|--------|
| Scaling | `StandardScaler` (fitted on train split only) |
| Logistic regression | `max_iter=1000` |
| XGBoost | `n_estimators=200`, `max_depth=4`, `lr=0.1`, `subsample=0.8`, `colsample_bytree=0.8` |
| Evaluation | Stratified 5-fold CV on train + held-out 20% test split |
| Metrics reported | Accuracy, ROC AUC, F1, precision, recall |
| Interpretability | TreeSHAP (`shap.TreeExplainer`) on the test set |

The XGBoost model is what the `/predict` endpoint serves. Logistic regression is trained for comparison and its artifact (`lr.joblib`) is saved alongside.

Metrics are written to `models/v<timestamp>/metrics.json` when you run `make train`. The `data/` and `models/` directories are gitignored; the numbers below are from one training run on the full TCGA LUAD/LUSC cohort.

5-fold cross-validation on the training set (n=903, seed 42):

| Model | CV ROC AUC | CV Accuracy | CV F1 |
|-------|-----------|-------------|-------|
| XGBoost | 0.9846 +/- 0.0057 | 0.9424 +/- 0.0102 | 0.9402 +/- 0.0108 |
| Logistic regression | 0.9779 +/- 0.0104 | 0.9369 +/- 0.0184 | 0.9352 +/- 0.0194 |

Held-out test set (n=226):

| Model | ROC AUC | Accuracy | F1 | Precision | Recall |
|-------|---------|----------|----|-----------|--------|
| XGBoost | 0.9810 | 0.9381 | 0.9358 | 0.9533 | 0.9189 |
| Logistic regression | 0.9804 | 0.9336 | 0.9315 | 0.9444 | 0.9189 |

XGBoost confusion matrix (test set, LUAD=0 / LUSC=1):

|  | Predicted LUAD | Predicted LUSC |
|--|---------------|---------------|
| **True LUAD** | 110 | 5 |
| **True LUSC** | 9 | 102 |

LUAD and LUSC differ strongly in squamous markers such as KRT5 and TP63, so this is an easy classification task and scores this high are expected. Logistic regression does almost as well as XGBoost.

## Data

RNA-seq data comes from the GDC TCGA LUAD and LUSC cohorts, downloaded via UCSC Xena (https://xenabrowser.net/). Xena serves GDC-normalized counts in log2(normalized_count + 1) format. Clinical metadata is also from Xena.

The expression matrices are open access and do not need a dbGaP application. No data is committed to this repo.

## Reproducing from scratch

You need Docker, Docker Compose, Python 3.11+, and R with limma installed (or the r-analysis Docker image handles this).

### 1. Start the database

```bash
make up
make migrate
```

This starts PostgreSQL and the API container, then applies Alembic migrations.

### 2. Download and load expression data

```bash
make download-data
make etl
```

`download_data.py` fetches the Xena matrices and clinical TSVs into `data/raw/`. `etl.py` parses barcodes, normalizes sample types, filters low-variance genes, and writes the result to `data/processed/` as Parquet files. It also bulk-inserts samples, genes, and expression values into PostgreSQL.

### 3. Differential expression

```bash
make de
```

This runs the R script via Docker (limma on the log2-transformed expression matrix) and then calls `load_de_results.py` to insert the results into the `de_results` table.

### 4. Train the classifiers

```bash
make train
```

Trains StandardScaler + XGBoost and logistic regression pipelines on the top DE genes, runs 5-fold cross-validation, computes SHAP values, and writes all artifacts to `models/v<timestamp>/`. The top genes by mean |SHAP| are also inserted into the `top_genes` table.

### 5. Pre-populate gene annotations

```bash
make annotate
```

Calls MyGene.info for the top DE and SHAP genes and caches results in `gene_annotations`. The UI then reads them from the database.

### 6. Check it works

```bash
curl http://localhost:8000/health
# {"status":"ok","database":"ok"}
```

Then open http://localhost:8000 in a browser.

To run the whole pipeline at once (after `make up && make migrate`):

```bash
make pipeline
```

## Dev commands

| Command | Description |
|---|---|
| `make up` | Build and start all Docker services |
| `make down` | Stop and remove containers |
| `make test` | Run the pytest test suite |
| `make coverage` | Run tests with coverage report (outputs HTML to htmlcov/) |
| `make lint` | ruff lint and format check |
| `make migrate` | Apply Alembic migrations inside the running API container |
| `make pipeline` | Run the full pipeline end to end (download, ETL, DE, train, annotate) |

## Running tests without Docker

Tests use SQLite in memory and a fake model, so you do not need a running database or the actual TCGA data.

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Database and service health check |
| GET | `/genes/{symbol}` | Gene annotation from MyGene.info (cached) |
| GET | `/genes/{symbol}/expression` | Per-cohort expression distribution (box-plot data) |
| GET | `/genes/top` | SHAP-ranked top genes with DE stats and annotations |
| POST | `/predict` | Predict LUAD/LUSC from a JSON `{gene: log2_value}` feature vector |
| POST | `/predict/upload` | Predict from a two-column CSV (`gene_symbol,value`) |

## Differential expression

The Xena matrix is already log2(normalized_count + 1), so limma runs on it directly and voom is not used. The comparison is LUSC vs LUAD: positive logFC means higher expression in LUSC. `topTable()` is sorted by raw p-value, which gives the same ranking as the adjusted p-value.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | see `app/core/config.py` | SQLAlchemy connection string |
| `DEBUG` | `false` | FastAPI debug mode |
| `LOG_LEVEL` | `INFO` | Logging level |
| `POSTGRES_USER` | `lung_user` | PostgreSQL user (compose only) |
| `POSTGRES_PASSWORD` | `lung_password` | PostgreSQL password (compose only) |
| `POSTGRES_DB` | `lung_transcriptomics` | PostgreSQL database name (compose only) |
