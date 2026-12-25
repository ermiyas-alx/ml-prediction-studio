# ML Prediction Studio

A local, browser-based machine learning workspace. Upload a CSV, inspect and preprocess it, train a model, evaluate it on held-out data, save it, and make predictions, all through a graphical interface and without writing Python for each step.

Built as a Software Engineering and Machine Learning portfolio project. It runs entirely on your machine: no cloud services, paid APIs or database.

## Features

- **Dataset management:** CSV upload with validation, preview, row/column counts, data types, missing-value and duplicate counts, descriptive statistics and unique-value inspection.
- **Preprocessing:** mean, median or most-frequent imputation, standardisation or min-max scaling, one-hot encoding of categorical columns, optional duplicate removal, and a configurable train/test split. All transformations are fitted on the training split only, which prevents data leakage.
- **Models:**
  - Linear Regression
  - Logistic Regression (binary and multiclass, adjustable threshold)
  - Neural Network (feedforward, written in NumPy, with configurable layers, activation, learning rate and epochs)
- **Evaluation:** test-set and training-set metrics are clearly separated.
  - Regression: MAE, MSE, RMSE, R², actual vs predicted, residual plot.
  - Classification: accuracy, precision, recall, F1, AUC, confusion matrix, classification report, ROC curves.
  - Also: coefficients, feature importance and neural network loss curves.
- **Predictions:** single predictions from a form, batch predictions from CSV, class probabilities, and a local prediction history.
- **Model persistence:** save, open and delete models. Each saved model keeps its preprocessing pipeline and metadata (dataset, features, target, type, date).
- **Interface:** sidebar dashboard, responsive layout, light and dark mode, loading states, validation and error messages.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, Flask |
| ML and data | scikit-learn, NumPy, pandas, joblib |
| Frontend | HTML, CSS, vanilla JavaScript (Fetch API), HTML Canvas charts |
| Storage | Local files (CSV, joblib, JSON) |

## Getting started

Requires Python 3.11 or newer.

```bash
git clone https://github.com/ermiyas-alx/ml-prediction-studio.git
cd ml-prediction-studio
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Quick tour

1. **Datasets:** upload a CSV and inspect it.
2. **Training:** choose a dataset, model, target and features, then configure preprocessing and hyperparameters and train.
3. **Evaluation:** review test metrics and charts, then save the model.
4. **Predictions:** pick a saved model and predict from a form or a CSV file.
5. **History:** review past predictions.

## Project structure

```
ml-prediction-studio/
├── app.py                  # entry point
├── config.py               # paths and limits
├── requirements.txt
├── studio/
│   ├── __init__.py         # app factory, error handlers
│   ├── datasets.py         # CSV validation, storage, profiling
│   ├── preprocessing.py    # imputation, scaling, encoding
│   ├── training.py         # validation, split, fit
│   ├── evaluation.py       # metrics and chart data
│   ├── nn.py               # NumPy neural network
│   ├── persistence.py      # saved models and metadata
│   ├── inference.py        # predictions
│   ├── history.py          # prediction history
│   ├── utils.py
│   └── routes/             # JSON API endpoints
├── templates/index.html
├── static/                 # app.js, style.css
└── tests/smoke_test.py
```

Files in `studio/routes/` define the web endpoints and call the logic modules in `studio/`.

## API overview

| Method and path | Purpose |
|---|---|
| `GET/POST /api/datasets` | list and upload datasets |
| `GET/DELETE /api/datasets/<id>` | inspect or delete a dataset |
| `POST /api/train` | train a model |
| `GET/POST /api/models` | list and save models |
| `GET/DELETE /api/models/<id>` | open or delete a saved model |
| `POST /api/predict/<id>` | predict from JSON rows |
| `POST /api/predict/<id>/csv` | batch prediction from CSV |
| `GET/DELETE /api/history` | prediction history |

## Testing

```bash
python -m unittest tests.smoke_test -v
```

The tests cover upload and inspection, training for each task, saving, prediction (single and batch), history, deletion and error handling.

## Security and design notes

- Uploads are limited to 10 MB and `.csv` files, and are parsed before being stored.
- Datasets and models are addressed by server-generated IDs, never by user-supplied paths, which prevents path traversal.
- The backend validates all requests; frontend validation is only a convenience.
- Saved models are `joblib` (pickle) files. Only load models created by your own copy of this app.

## Limitations

- Training runs synchronously, so the interface shows a spinner rather than live per-epoch progress.
- Unsaved training runs are held in memory and lost when the server restarts.
- Designed for small to medium CSV files on a single local user. It is not a multi-user or production deployment.
- Settings is a placeholder for a future feature.

## Possible future work

Hyperparameter search, additional models, live training progress, dataset export and editing tools.

## License

Add a license of your choice (for example MIT) as a `LICENSE` file.
