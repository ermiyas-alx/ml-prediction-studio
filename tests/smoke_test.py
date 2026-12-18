"""End-to-end API checks. Run from the project root:  python -m unittest tests.smoke_test -v"""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from studio import create_app


class Smoke(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        cfg = type("C", (Config,), {"DATASET_DIR": t / "d", "MODEL_DIR": t / "m", "DATA_DIR": t / "h"})
        self.c = create_app(cfg).test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def upload(self, df):
        r = self.c.post("/api/datasets", data={"file": (io.BytesIO(df.to_csv(index=False).encode()), "d.csv")})
        self.assertEqual(r.status_code, 201)
        return r.get_json()["dataset"]["id"]

    def houses(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"size": rng.uniform(40, 200, 120), "bed": rng.integers(1, 5, 120), "city": rng.choice(["A", "B"], 120)})
        df["price"] = df["size"] * 2000 + df["bed"] * 5000 + rng.normal(0, 4000, 120)
        df.loc[2, "size"] = np.nan
        return df

    def test_regression_flow(self):
        ds = self.upload(self.houses())
        prof = self.c.get(f"/api/datasets/{ds}").get_json()
        self.assertEqual(prof["rows"], 120)
        self.assertEqual(prof["total_missing"], 1)
        r = self.c.post("/api/train", json={"dataset_id": ds, "model_type": "linear_regression",
                                            "features": ["size", "bed", "city"], "target": "price"})
        self.assertEqual(r.status_code, 201)
        run = r.get_json()
        self.assertGreater(run["results"]["metrics"]["test"]["r2"], 0.9)
        m = self.c.post("/api/models", json={"run_id": run["run_id"], "name": "House"})
        self.assertEqual(m.status_code, 201)
        mid = m.get_json()["model"]["id"]
        p = self.c.post(f"/api/predict/{mid}", json={"rows": [{"size": 100, "bed": 2, "city": "A"}]})
        self.assertEqual(p.status_code, 200)
        self.assertAlmostEqual(p.get_json()["predictions"][0]["prediction"], 210000, delta=15000)
        self.assertEqual(self.c.post(f"/api/predict/{mid}", json={"rows": [{"size": "abc"}]}).status_code, 400)
        self.assertEqual(len(self.c.get("/api/history").get_json()["history"]), 1)
        csv = io.BytesIO(self.houses().drop(columns="price").to_csv(index=False).encode())
        b = self.c.post(f"/api/predict/{mid}/csv", data={"file": (csv, "x.csv")})
        self.assertEqual(len(b.get_json()["predictions"]), 120)
        self.assertEqual(self.c.delete(f"/api/models/{mid}").status_code, 200)
        self.assertEqual(self.c.get(f"/api/models/{mid}").status_code, 404)

    def test_neural_network_classification(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
        df["y"] = np.where(df.a + df.b > 0, "pos", "neg")
        ds = self.upload(df)
        r = self.c.post("/api/train", json={"dataset_id": ds, "model_type": "neural_network", "features": ["a", "b"],
                                            "target": "y", "params": {"hidden": [8], "epochs": 80, "lr": 0.05}})
        self.assertEqual(r.status_code, 201)
        res = r.get_json()["results"]
        self.assertGreater(res["metrics"]["test"]["accuracy"], 0.85)
        self.assertEqual(len(res["loss_curve"]), 80)

    def test_errors(self):
        ds = self.upload(self.houses())
        bad = lambda **kw: self.c.post("/api/train", json={"dataset_id": ds, "model_type": "linear_regression",
                                                            "features": ["size"], "target": "price", **kw})
        self.assertEqual(bad(target="city").status_code, 400)
        self.assertEqual(bad(features=[]).status_code, 400)
        self.assertEqual(bad(test_size=0.9).status_code, 400)
        self.assertEqual(self.c.post("/api/train", json={"dataset_id": "../x"}).status_code, 400)
        self.assertEqual(self.c.post("/api/datasets", data={"file": (io.BytesIO(b"x"), "a.txt")}).status_code, 400)
        self.assertEqual(self.c.post("/api/datasets").status_code, 400)
        self.assertEqual(self.c.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
