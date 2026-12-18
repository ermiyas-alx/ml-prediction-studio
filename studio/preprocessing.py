"""Builds a scikit-learn preprocessor. It is fitted inside a Pipeline on training data only,
so test data and future predictions never influence the learned statistics (no leakage)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from .utils import ApiError

IMPUTE = {"mean", "median", "most_frequent"}
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "none": None}


def build_preprocessor(df, features, opts):
    impute = opts.get("numeric_impute", "mean")
    scaling = opts.get("scaling", "standard")
    if impute not in IMPUTE:
        raise ApiError(f"numeric_impute must be one of {sorted(IMPUTE)}.")
    if scaling not in SCALERS:
        raise ApiError(f"scaling must be one of {sorted(SCALERS)}.")

    num = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in features if c not in num]

    num_steps = [("impute", SimpleImputer(strategy=impute))]
    if SCALERS[scaling]:
        num_steps.append(("scale", SCALERS[scaling]()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    transformers = []
    if num:
        transformers.append(("num", Pipeline(num_steps), num))
    if cat:
        transformers.append(("cat", Pipeline(cat_steps), cat))

    summary = {
        "numeric_columns": num,
        "categorical_columns": cat,
        "numeric_steps": [f"{impute} imputation"] + ([f"{scaling} scaling"] if SCALERS[scaling] else []),
        "categorical_steps": ["most-frequent imputation", "one-hot encoding"],
        "fitted_on": "training split only",
    }
    return ColumnTransformer(transformers), summary
