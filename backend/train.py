"""
H2O AutoML training script for energy consumption regression.
Trains on data/processed/train.csv, logs the best model to MLflow,
and registers it with the alias "champion".
"""
import argparse
import json
import os
import tempfile

import h2o
import mlflow
import mlflow.h2o
import pandas as pd
import yaml
from h2o.automl import H2OAutoML
from h2o.automl import get_leaderboard
from mlflow.tracking import MlflowClient


def load_params():
    """Load params.yaml: PARAMS_PATH, then ./params.yaml (Docker), then ../params.yaml (dvc repro)."""
    candidates = [os.getenv("PARAMS_PATH"), "params.yaml", os.path.join("..", "params.yaml")]
    for path in candidates:
        if path and os.path.exists(path):
            print(f"Loading parameters from {path}")
            with open(path) as fp:
                return yaml.safe_load(fp) or {}
    print("params.yaml not found, using defaults")
    return {}


def main():
    # Priority: CLI argument > environment variable > params.yaml > default
    params = load_params()
    automl = params.get("automl", {})

    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, default=params.get("target", "energie_totale_consommee"))
    parser.add_argument("--models", type=int,
                        default=int(os.getenv("AUTOML_MAX_MODELS", automl.get("max_models", 10))))
    parser.add_argument("--runtime", type=int,
                        default=int(os.getenv("AUTOML_MAX_RUNTIME_SECS", automl.get("max_runtime_secs", 300))))
    parser.add_argument("--sample_frac", type=float,
                        default=float(os.getenv("AUTOML_SAMPLE_FRAC", automl.get("sample_frac", 0.5))))
    args = parser.parse_args()

    model_name = os.getenv("MODEL_NAME", params.get("model_name", "energy-consumption-automl"))
    model_alias = os.getenv("MODEL_ALIAS", params.get("model_alias", "champion"))
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")

    print(f"MLflow tracking URI: {tracking_uri}")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("energy-consumption-automl")

    # Start H2O
    h2o.init(max_mem_size="3G", nthreads=-1)
    client = MlflowClient()

    # Load data
    train_path = "data/processed/train.csv"
    print(f"Loading training data from {train_path}")
    pdf = pd.read_csv(train_path)

    # Optional down-sampling for faster lab runs
    if 0 < args.sample_frac < 1.0:
        pdf = pdf.sample(frac=args.sample_frac, random_state=42).reset_index(drop=True)
        print(f"Sampled {len(pdf)} rows ({args.sample_frac*100:.0f}% of data)")

    # Convert to H2OFrame
    main_frame = h2o.H2OFrame(pdf)

    # Persist column types so the backend can align inference data
    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/train_col_types.json", "w") as fp:
        json.dump(main_frame.types, fp)
    print("Column types saved to data/processed/train_col_types.json")

    target = args.target
    predictors = [n for n in main_frame.col_names if n != target]
    print(f"Target column: {target}")
    print(f"Number of predictor columns: {len(predictors)}")

    # Regression: leave target as numeric (do NOT call asfactor)
    print(f"Target type: {main_frame[target].types}")

    with mlflow.start_run() as run:
        print(f"MLflow run ID: {run.info.run_id}")

        aml = H2OAutoML(
            max_models=args.models,
            max_runtime_secs=args.runtime,
            seed=42,
            sort_metric="RMSE",          # primary metric for regression
            verbosity="info",
            exclude_algos=["GLM"],       # optional speed-up
        )

        aml.train(x=predictors, y=target, training_frame=main_frame)

        leader = aml.leader
        print(f"AutoML complete. Best model: {leader.model_id}")
        print(f"Best model RMSE : {leader.rmse():.4f}")
        print(f"Best model MAE  : {leader.mae():.4f}")
        print(f"Best model R2   : {leader.r2():.4f}")

        # Log params
        mlflow.log_param("max_models", args.models)
        mlflow.log_param("max_runtime_secs", args.runtime)
        mlflow.log_param("sample_frac", args.sample_frac)
        mlflow.log_param("target_column", target)
        mlflow.log_param("n_predictors", len(predictors))
        mlflow.log_param("best_model_id", leader.model_id)
        mlflow.log_param("problem_type", "regression")

        # Log metrics
        mlflow.log_metric("rmse", leader.rmse())
        mlflow.log_metric("mae", leader.mae())
        mlflow.log_metric("r2", leader.r2())
        if hasattr(leader, "mean_residual_deviance"):
            mlflow.log_metric("mean_residual_deviance", leader.mean_residual_deviance())

        # Metrics file tracked by DVC (dvc.yaml -> metrics.json)
        with open("metrics.json", "w") as fp:
            json.dump({"rmse": leader.rmse(), "mae": leader.mae(), "r2": leader.r2()}, fp, indent=2)

        # Log model
        mlflow.h2o.log_model(leader, artifact_path="model")
        model_uri = mlflow.get_artifact_uri("model")
        print(f"Best model saved at: {model_uri}")

        # Leaderboard with R2 column added
        lb = get_leaderboard(aml, extra_columns="ALL").as_data_frame()
        
        # Add R2 column to leaderboard by extracting from each model
        r2_scores = []
        for model_id in lb['model_id']:
            try:
                model = h2o.get_model(model_id)
                r2 = model.r2()
                r2_scores.append(r2 if r2 is not None else float('nan'))
            except Exception as e:
                print(f"Warning: Could not get R2 for model {model_id}: {e}")
                r2_scores.append(float('nan'))
        
        lb['r2'] = r2_scores
        
        # Reorder columns to put r2 near other metrics
        cols = lb.columns.tolist()
        if 'r2' in cols:
            # Insert r2 after mae if it exists, otherwise after mse
            if 'mae' in cols:
                idx = cols.index('mae') + 1
            elif 'mse' in cols:
                idx = cols.index('mse') + 1
            else:
                idx = len(cols) - 1
            cols.insert(idx, cols.pop(cols.index('r2')))
            lb = lb[cols]
        
        with tempfile.TemporaryDirectory() as tmp:
            lb_path = os.path.join(tmp, "leaderboard.csv")
            lb.to_csv(lb_path, index=False)
            mlflow.log_artifact(lb_path, artifact_path="model")
        print("Leaderboard with R2 logged as MLflow artifact.")

    # Register + set alias
    registered = mlflow.register_model(
        model_uri=f"runs:/{run.info.run_id}/model",
        name=model_name,
    )
    client.set_registered_model_alias(
        name=model_name,
        alias=model_alias,
        version=registered.version,
    )
    print(f'Registered: "{model_name}" version {registered.version} with alias @{model_alias}')
    print("Training complete. Trainer container will now exit.")


if __name__ == "__main__":
    main()