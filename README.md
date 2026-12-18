# ML Prediction Studio

A local, browser-based ML workspace built with Flask + scikit-learn: upload a CSV, inspect and preprocess it, train
Linear Regression, Logistic Regression or a NumPy neural network, evaluate on held-out data, save models, predict, and
review history. No external services or databases.

## Setup (ChromeOS Crostini / Debian 12)
```bash
cd ~/ml-prediction-studio
source venv/bin/activate          # use your existing virtual environment
pip install -r requirements.txt
python app.py                     # open http://127.0.0.1:5000
python -m unittest tests.smoke_test -v   # automated API checks
```

## Structure
| Path | Responsibility |
|---|---|
| `app.py`, `config.py` | entry point, paths and limits |
| `studio/__init__.py` | app factory, JSON error handlers |
| `studio/datasets.py` | CSV validation, storage, profiling (never modifies uploads) |
| `studio/preprocessing.py` | imputation, scaling, one-hot encoding (fitted on train split only) |
| `studio/training.py`, `studio/nn.py` | validation, split, fit, run registry; NumPy network |
| `studio/evaluation.py` | train/test metrics, ROC, residuals, importance |
| `studio/persistence.py`, `studio/history.py`, `studio/inference.py` | saved models, history JSON, predictions |
| `studio/routes/` | JSON API blueprints |
| `templates/index.html`, `static/` | UI (vanilla JS, canvas charts) |

Runtime data (`datasets/`, `saved_models/`, `data/`) is git-ignored. Saved models are `joblib` files; only load models
created by your own copy of this app, since joblib uses pickle.

## Manual testing checklist
- [ ] **Startup:** app starts; dashboard shows no metrics or charts.
- [ ] **Upload:** a valid CSV appears in the list; a `.txt`, empty or one-column file is rejected with a message.
- [ ] **Inspect:** rows, columns, missing, duplicates, dtypes, statistics, preview and "Values" all display.
- [ ] **Preprocessing:** try each imputation/scaling option and duplicate removal; the Evaluation page lists the steps.
- [ ] **Training:** each model trains; a text target for regression, `test size 0.9`, or no features shows an error.
- [ ] **Evaluation:** test metrics are shown first, training metrics are labelled reference-only; correct charts per model.
- [ ] **Save/Load:** save, restart the server, open the model from Saved Models, metrics still show.
- [ ] **Predict:** single prediction (blank fields allowed), non-numeric input blocked, CSV batch, threshold on binary models.
- [ ] **History:** predictions listed; Clear works. **Delete:** dataset and model deletion work.

## Notes
Training runs synchronously (button spinner, no live per-epoch progress). Settings is a labelled placeholder.
