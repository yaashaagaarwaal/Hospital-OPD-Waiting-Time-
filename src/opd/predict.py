"""Predict wait_min for every holdout row with the champion (models/model.joblib).

Run from the repository root:  python -m opd.predict
"""
import os

import joblib
import pandas as pd

from opd.checks import load_params
from opd.clean import clean_features, clean_train
from opd.train import FEATURES


def main():
    p = load_params()
    # The lab_tests_pending fill value must come from cleaned train, as in training.
    _, median = clean_train(pd.read_csv(p["data"]["raw_train"]), p)
    holdout = pd.read_csv(p["data"]["holdout"])
    features, _ = clean_features(holdout, p, median)

    model = joblib.load(p["model"]["output"])
    out = pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": model.predict(features[FEATURES]).round(2),
    })
    assert len(out) == len(holdout) and out["prediction"].notna().all()

    path = p["predict"]["output"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    print(f"wrote {len(out)} predictions to {path}")
    print(out["prediction"].describe().round(2))


if __name__ == "__main__":
    main()
