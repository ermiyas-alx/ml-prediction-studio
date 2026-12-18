"""Metrics and chart data. Every metric block is labelled 'train' or 'test'."""
import numpy as np
from sklearn import metrics as m
from sklearn.preprocessing import label_binarize

MAX_POINTS = 500


def _f(x):
    x = float(x)
    return None if np.isnan(x) or np.isinf(x) else round(x, 6)


def _importance(pipe):
    names = [str(n) for n in pipe.named_steps["prep"].get_feature_names_out()]
    model = pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        return names, None, []
    coef = np.atleast_2d(model.coef_)
    imp = np.abs(coef).mean(axis=0)
    items = [{"feature": n, "importance": _f(v)} for n, v in zip(names, imp)]
    return names, coef, sorted(items, key=lambda d: -d["importance"])


def evaluate_regression(pipe, Xtr, ytr, Xte, yte):
    def block(X, y):
        p = pipe.predict(X)
        mse = m.mean_squared_error(y, p)
        return {"mae": _f(m.mean_absolute_error(y, p)), "mse": _f(mse),
                "rmse": _f(np.sqrt(mse)), "r2": _f(m.r2_score(y, p))}, p
    test, pte = block(Xte, yte)
    train, _ = block(Xtr, ytr)
    names, coef, imp = _importance(pipe)
    yt = np.asarray(yte, dtype=float)
    idx = np.arange(len(yt))[:MAX_POINTS]
    return {
        "task": "regression",
        "metrics": {"test": test, "train": train},
        "actual_vs_predicted": {"actual": [_f(v) for v in yt[idx]], "predicted": [_f(v) for v in pte[idx]]},
        "residuals": [_f(v) for v in (yt - pte)[idx]],
        "coefficients": [] if coef is None else [{"feature": n, "value": _f(v)} for n, v in zip(names, coef[0])],
        "intercept": None if coef is None else _f(pipe.named_steps["model"].intercept_),
        "feature_importance": imp[:20],
    }


def evaluate_classification(pipe, Xtr, ytr, Xte, yte, threshold=0.5):
    classes = list(pipe.named_steps["model"].classes_)
    binary = len(classes) == 2

    def predict(X):
        proba = pipe.predict_proba(X)
        if binary:
            return np.where(proba[:, 1] >= threshold, classes[1], classes[0]), proba
        return np.asarray(classes)[proba.argmax(axis=1)], proba

    def block(X, y):
        pred, proba = predict(X)
        avg = "binary" if binary else "macro"
        kw = {"average": avg, "zero_division": 0}
        if binary:
            kw["pos_label"] = classes[1]
        return {"accuracy": _f(m.accuracy_score(y, pred)),
                "precision": _f(m.precision_score(y, pred, **kw)),
                "recall": _f(m.recall_score(y, pred, **kw)),
                "f1": _f(m.f1_score(y, pred, **kw))}, pred, proba

    test, pred, proba = block(Xte, yte)
    train, _, _ = block(Xtr, ytr)

    auc, roc = None, []
    present = set(np.asarray(yte).tolist())
    if len(present) >= 2:
        try:
            if binary:
                fpr, tpr, _ = m.roc_curve(yte, proba[:, 1], pos_label=classes[1])
                auc = _f(m.roc_auc_score(yte, proba[:, 1]))
                roc.append({"label": str(classes[1]), "fpr": [_f(v) for v in fpr], "tpr": [_f(v) for v in tpr]})
            else:
                if present >= set(classes):
                    auc = _f(m.roc_auc_score(yte, proba, multi_class="ovr", labels=classes))
                Y = label_binarize(yte, classes=classes)
                for i, c in enumerate(classes):
                    if Y[:, i].sum() > 0:
                        fpr, tpr, _ = m.roc_curve(Y[:, i], proba[:, i])
                        roc.append({"label": str(c), "fpr": [_f(v) for v in fpr], "tpr": [_f(v) for v in tpr]})
        except ValueError:
            pass
    test["auc"] = auc

    names = [str(c) for c in classes]
    report = m.classification_report(yte, pred, labels=classes, target_names=names,
                                     zero_division=0, output_dict=True)
    _, _, imp = _importance(pipe)
    return {
        "task": "classification",
        "classes": names,
        "binary": binary,
        "threshold": threshold if binary else None,
        "averaging": "binary (positive class: %s)" % classes[1] if binary else "macro (one-vs-rest AUC)",
        "metrics": {"test": test, "train": train},
        "confusion_matrix": m.confusion_matrix(yte, pred, labels=classes).tolist(),
        "classification_report": {k: ({kk: _f(vv) for kk, vv in v.items()} if isinstance(v, dict) else _f(v))
                                  for k, v in report.items()},
        "roc": roc,
        "feature_importance": imp[:20],
    }
