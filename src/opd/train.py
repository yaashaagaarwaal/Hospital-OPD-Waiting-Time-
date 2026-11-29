import hashlib

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from opd.checks import load_params
from opd.clean import clean_train

NUMERIC = ["patients_ahead", "doctors_on_duty", "arrival_hour",
           "avg_consult_min", "lab_tests_pending", "distance_km"]
CATEGORICAL = ["department", "wing"]
FEATURES = NUMERIC + CATEGORICAL


def build_pipeline(n_estimators, max_depth, random_state):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    return Pipeline([("pre", pre), ("model", model)])


def data_sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    p = load_params()
    mp = p["model"]
    mf = p["mlflow"]

    raw = pd.read_csv(p["data"]["raw_train"])
    clean, _ = clean_train(raw, p)
    X, y = clean[FEATURES], clean[p["target"]]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=mp["val_size"], random_state=mp["random_state"]
    )

    sha = data_sha256(p["data"]["raw_train"])
    mlflow.set_tracking_uri(mf["tracking_uri"])
    mlflow.set_experiment(mf["experiment_name"])

    best = None
    for cfg in mp["configs"]:
        with mlflow.start_run() as run:
            pipe = build_pipeline(cfg["n_estimators"], cfg["max_depth"], mp["random_state"])
            pipe.fit(X_train, y_train)
            mae_val = mean_absolute_error(y_val, pipe.predict(X_val))

            mlflow.log_param("data_sha256", sha)
            mlflow.log_params(cfg)
            mlflow.log_metric("mae_val", mae_val)

            print(f"run {run.info.run_id} cfg={cfg} mae_val={mae_val:.2f}")
            if best is None or mae_val < best["mae_val"]:
                best = {"run_id": run.info.run_id, "mae_val": mae_val,
                        "pipe": pipe, "cfg": cfg}

    name = mf["registered_model_name"]
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.sklearn.log_model(
            best["pipe"], artifact_path="model",
            registered_model_name=name,
            serialization_format="cloudpickle",
        )

    client = MlflowClient()
    version = max(
        int(v.version) for v in client.search_model_versions(f"name='{name}'")
        if v.run_id == best["run_id"]
    )
    client.set_registered_model_alias(name, "champion", version)

    joblib.dump(best["pipe"], "models/model.joblib")

    print(f"\nbest run: {best['run_id']} cfg={best['cfg']} mae_val={best['mae_val']:.2f}")
    print(f"registered '{name}' v{version}, alias champion -> v{version}")


if __name__ == "__main__":
    main()
