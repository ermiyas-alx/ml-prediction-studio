"""Prediction using a saved Pipeline. Preprocessing learned on the training split is reused as-is."""
import json

import numpy as np
import pandas as pd

from . import history, persistence
from .utils import ApiError

MAX_ROWS = 1000


def run(model_id, df, threshold=None, fill_missing=False):
    meta = persistence.get_meta(model_id)
    pipe = persistence.load_pipeline(model_id)
    feats = meta["features"]
    df = df.reset_index(drop=True)
    if fill_missing:
        for f in feats:
            if f not in df.columns:
                df[f] = np.nan
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise ApiError(f"Input is missing required column(s): {missing}.")
    if not 1 <= len(df) <= MAX_ROWS:
        raise ApiError(f"Provide between 1 and {MAX_ROWS} rows.")

    X = df[feats].copy().replace("", np.nan)
    for s in meta["feature_schema"]:
        name = s["name"]
        if s["kind"] == "numeric":
            conv = pd.to_numeric(X[name], errors="coerce")
            bad = X[name].notna() & conv.isna()
            if bad.any():
                raise ApiError(f"'{name}' must be numeric (row {int(bad.idxmax()) + 1}).")
            X[name] = conv
        else:
            X[name] = X[name].map(lambda v: v if pd.isna(v) else str(v)).astype(object)

    try:
        if meta["task"] == "regression":
            preds = [{"prediction": float(p)} for p in pipe.predict(X)]
        else:
            thr = 0.5 if meta["results"].get("threshold") is None else meta["results"]["threshold"]
            if threshold not in (None, ""):
                try:
                    thr = float(threshold)
                except (TypeError, ValueError):
                    raise ApiError("threshold must be a number.")
                if not 0.01 <= thr <= 0.99:
                    raise ApiError("threshold must be between 0.01 and 0.99.")
            classes = list(pipe.named_steps["model"].classes_)
            proba = pipe.predict_proba(X)
            if len(classes) == 2:
                labels = np.where(proba[:, 1] >= thr, 1, 0)
            else:
                labels = proba.argmax(axis=1)
            preds = [{"prediction": str(classes[l]),
                      "probabilities": {str(c): float(p) for c, p in zip(classes, row)}}
                     for l, row in zip(labels, proba)]
    except ApiError:
        raise
    except Exception as exc:
        raise ApiError(f"Prediction failed: {exc}", 422)

    inputs = json.loads(X.head(100).to_json(orient="records"))
    if len(preds) == 1:
        p = preds[0]["prediction"]
        summary = f"{p:,.2f}" if meta["task"] == "regression" else str(p)
        history.add(model_id, meta["name"], inputs[0], summary)
    else:
        history.add(model_id, meta["name"], {"batch_rows": len(preds)}, f"Batch of {len(preds)} rows")
    return {"task": meta["task"], "target": meta["target"], "predictions": preds, "inputs": inputs}
