"""Validates a training request, fits a Pipeline, evaluates on held-out data, keeps the run in memory.
Part 3 adds persistence so a run can be saved to disk."""
import math
import uuid
from datetime import datetime

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import datasets
from .nn import NeuralNet
from .evaluation import evaluate_classification, evaluate_regression
from .preprocessing import build_preprocessor
from .utils import ApiError, validate_id

RUNS = {}  # run_id -> {"pipeline", "config", "results", "created_at"}
MODEL_TYPES = {"linear_regression", "logistic_regression", "neural_network"}


def _num(cfg, key, default, lo, hi, cast=float):
    try:
        v = cast(cfg.get(key, default))
    except (TypeError, ValueError):
        raise ApiError(f"'{key}' must be a number.")
    if not lo <= v <= hi:
        raise ApiError(f"'{key}' must be between {lo} and {hi}.")
    return v


def _make_nn(task, p):
    h = p.get("hidden", [16])
    if not isinstance(h, list) or not 1 <= len(h) <= 4 or not all(
            isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 128 for v in h):
        raise ApiError("hidden must be 1-4 layers of 1-128 neurons each.")
    act = p.get("activation", "relu")
    if act not in ("relu", "tanh", "sigmoid"):
        raise ApiError("activation must be relu, tanh or sigmoid.")
    return NeuralNet(task=task, hidden=tuple(h), activation=act, lr=_num(p, "lr", 0.01, 1e-5, 1.0),
                     epochs=_num(p, "epochs", 200, 1, 1000, int),
                     batch_size=_num(p, "batch_size", 32, 1, 512, int))


def train(cfg):
    if not isinstance(cfg, dict):
        raise ApiError("Request body must be a JSON object.")
    mtype = cfg.get("model_type")
    if mtype not in MODEL_TYPES:
        raise ApiError(f"model_type must be one of {sorted(MODEL_TYPES)}.")
    ds_id = validate_id(cfg.get("dataset_id"))
    df = datasets.load_df(ds_id)

    features, target = cfg.get("features"), cfg.get("target")
    if not isinstance(features, list) or not features or not all(isinstance(f, str) for f in features):
        raise ApiError("Select at least one feature.")
    if len(set(features)) != len(features):
        raise ApiError("Features contain duplicates.")
    missing = [c for c in features + [target] if c not in df.columns]
    if missing:
        raise ApiError(f"Unknown column(s): {missing}.")
    if target in features:
        raise ApiError("The target cannot also be a feature.")

    test_size = _num(cfg, "test_size", 0.2, 0.1, 0.5)
    seed = _num(cfg, "random_state", 42, 0, 2**31 - 1, int)
    params = cfg.get("params") or {}
    opts = cfg.get("preprocessing") or {}

    data = df[features + [target]].copy()
    n0 = len(data)
    data = data.dropna(subset=[target])
    dropped_target = n0 - len(data)
    dropped_dupes = 0
    if opts.get("drop_duplicates"):
        before = len(data)
        data = data.drop_duplicates()
        dropped_dupes = before - len(data)
    if len(data) < 10:
        raise ApiError("Need at least 10 usable rows after cleaning.")

    if not isinstance(params, dict) or not isinstance(opts, dict):
        raise ApiError("params and preprocessing must be objects.")
    X, y = data[features], data[target]
    numeric_y = pd.api.types.is_numeric_dtype(y)
    if mtype == "linear_regression":
        task = "regression"
    elif mtype == "logistic_regression":
        task = "classification"
    else:
        task = params.get("task") or ("regression" if numeric_y and y.nunique() > 20 else "classification")
        if task not in ("classification", "regression"):
            raise ApiError("task must be 'classification' or 'regression'.")
    if task == "regression":
        if not numeric_y:
            raise ApiError("A regression task needs a numeric target.")
        stratify = None
    else:
        n_cls = y.nunique()
        if not 2 <= n_cls <= 20:
            raise ApiError(f"Classification needs 2-20 target classes (found {n_cls}).")
        stratify = y if y.value_counts().min() >= 2 else None
    if mtype == "linear_regression":
        model = LinearRegression()
    elif mtype == "logistic_regression":
        model = LogisticRegression(C=_num(params, "C", 1.0, 1e-4, 1e4),
                                   max_iter=_num(params, "max_iter", 1000, 50, 10000, int))
    else:
        model = _make_nn(task, params)

    try:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)
        if task == "classification" and ytr.nunique() < 2:
            raise ApiError("Training split contains only one class.")
        pre, summary = build_preprocessor(X, features, opts)
        pipe = Pipeline([("prep", pre), ("model", model)]).fit(Xtr, ytr)  # fit on TRAIN only
        if task == "regression":
            results = evaluate_regression(pipe, Xtr, ytr, Xte, yte)
        else:
            thr = _num(params, "threshold", 0.5, 0.01, 0.99)
            results = evaluate_classification(pipe, Xtr, ytr, Xte, yte, thr)
        lc = getattr(pipe.named_steps["model"], "loss_curve_", None)
        if lc is not None:
            if not all(math.isfinite(v) for v in lc):
                raise ApiError("Training diverged (loss became infinite). Lower the learning rate.", 422)
            results["loss_curve"] = [round(v, 6) for v in lc]
    except ApiError:
        raise
    except ValueError as exc:
        raise ApiError(f"Training failed: {exc}", 422)

    results.update({
        "split": {"train_rows": len(Xtr), "test_rows": len(Xte), "test_size": test_size, "random_state": seed},
        "cleaning": {"rows_dropped_missing_target": dropped_target, "duplicates_dropped": dropped_dupes},
        "preprocessing": summary,
    })
    run_id = uuid.uuid4().hex[:12]
    config = {"model_type": mtype, "dataset_id": ds_id, "features": features, "target": target,
              "test_size": test_size, "random_state": seed, "params": params, "preprocessing": opts}
    RUNS[run_id] = {"pipeline": pipe, "config": config, "results": results,
                    "created_at": datetime.now().isoformat(timespec="seconds")}
    return {"run_id": run_id, "config": config, "results": results}


def get_run(run_id):
    run = RUNS.get(validate_id(run_id))
    if run is None:
        raise ApiError("Run not found (restart clears unsaved runs).", 404)
    return run
