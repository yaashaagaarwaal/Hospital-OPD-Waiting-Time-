"""Stage 4: drift on later.csv, v1 MAE per wing, retrain v2, apply the promotion rule.

Run from the repository root:  python -m opd.retrain
"""
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from opd.checks import load_params
from opd.clean import clean_features, clean_train
from opd.monitor import mae_by_group, psi_table, should_promote, split_by_date
from opd.train import FEATURES, NUMERIC, build_pipeline, data_sha256


def champion_config(client, name):
    """Hyperparameters of the run behind registered version 1 (our v1)."""
    v1 = client.get_model_version(name, "1")
    params = client.get_run(v1.run_id).data.params
    depth = params["max_depth"]
    return v1.run_id, {
        "n_estimators": int(params["n_estimators"]),
        "max_depth": None if depth in ("None", "null") else int(depth),
    }


def rebuild_v1(clean, p, cfg):
    """Refit v1 exactly as opd.train did: same 80/20 split, same seed."""
    mp = p["model"]
    X_train, _, y_train, _ = train_test_split(
        clean[FEATURES], clean[p["target"]],
        test_size=mp["val_size"], random_state=mp["random_state"],
    )
    return build_pipeline(cfg["n_estimators"], cfg["max_depth"], mp["random_state"]).fit(
        X_train, y_train
    )


def main():
    p = load_params()
    mon, mf, target = p["monitoring"], p["mlflow"], p["target"]
    name = mf["registered_model_name"]

    mlflow.set_tracking_uri(mf["tracking_uri"])
    mlflow.set_experiment(mf["experiment_name"])
    client = MlflowClient()

    train, median = clean_train(pd.read_csv(p["data"]["raw_train"]), p)
    later, _ = clean_features(pd.read_csv(p["data"]["raw_later"]), p, median)

    # 1. PSI, cleaned train vs later, every numeric column.
    psi = psi_table(train, later, NUMERIC, mon["psi_bins"])
    most_drifted = max(psi, key=psi.get)

    # 2. v1 MAE on all of later.csv, per wing.
    v1_run_id, cfg = champion_config(client, name)
    v1 = rebuild_v1(train, p, cfg)
    by_group = mae_by_group(v1, later, FEATURES, target, mon["group_col"])
    worst = max(by_group, key=by_group.get)

    # 3. v2 = same settings, trained on cleaned train + first 70% of later (by date).
    later_fit, later_check = split_by_date(later, mon["check_fraction"])
    v2_data = pd.concat([train, later_fit], ignore_index=True)
    v2 = clone(v1).fit(v2_data[FEATURES], v2_data[target])
    mae_v1 = float(mean_absolute_error(later_check[target], v1.predict(later_check[FEATURES])))
    mae_v2 = float(mean_absolute_error(later_check[target], v2.predict(later_check[FEATURES])))

    # 4. Client's promotion rule.
    promote = should_promote(mae_v1, mae_v2, mon["min_improvement"])
    decision = "promote" if promote else "keep"

    with mlflow.start_run(run_name="v2-retrain") as run:
        mlflow.log_param("data_sha256", data_sha256(p["data"]["raw_train"]))
        mlflow.log_param("later_sha256", data_sha256(p["data"]["raw_later"]))
        mlflow.log_params(cfg)
        mlflow.log_params({
            "v1_run_id": v1_run_id,
            "rows_train_clean": len(train),
            "rows_later_fit": len(later_fit),
            "rows_later_check": len(later_check),
            "check_from_date": later_check["date"].min(),
        })
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        for col, value in psi.items():
            mlflow.log_metric(f"psi_{col}", value)
        for group, value in by_group.items():
            mlflow.log_metric(f"mae_v1_later_{group.replace(' ', '_')}", value)
        mlflow.set_tag("decision", decision)
        info = mlflow.sklearn.log_model(
            v2, name="model", registered_model_name=name,
            serialization_format="cloudpickle",
        )
        v2_run_id = run.info.run_id

    v2_version = int(info.registered_model_version)
    client.set_model_version_tag(name, str(v2_version), "decision", decision)
    if promote:
        client.set_registered_model_alias(name, "champion", v2_version)
        joblib.dump(v2, p["model"]["output"])
    champion = int(client.get_model_version_by_alias(name, "champion").version)

    report = {
        "psi": psi,
        "most_drifted_feature": most_drifted,
        "mae_by_group": by_group,
        "worst_served_group": worst,
        "check_rows": len(later_check),
        "check_from_date": later_check["date"].min(),
        "mae_v1_on_check": mae_v1,
        "mae_v2_on_check": mae_v2,
        "improvement": 1 - mae_v2 / mae_v1,
        "decision": decision,
        "v1_run_id": v1_run_id,
        "v2_run_id": v2_run_id,
        "v2_version": v2_version,
        "champion_version": champion,
    }
    os.makedirs(os.path.dirname(mon["report"]), exist_ok=True)
    with open(mon["report"], "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
