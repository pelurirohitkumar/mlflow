# Wine Quality MLflow Experiment with 2 Models

import warnings
import sys
import logging
from urllib.parse import urlparse

import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor

import mlflow
import mlflow.sklearn


logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


# -------------------------------
# 🔹 Metrics function
# -------------------------------
def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # -------------------------------
    # 🔹 Set DagsHub MLflow tracking
    # -------------------------------
    mlflow.set_tracking_uri("https://dagshub.com/pelurirohitkumar/mlflow.mlflow")

    # -------------------------------
    # 🔹 Load dataset
    # -------------------------------
    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"

    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception("Error loading dataset: %s", e)

    # -------------------------------
    # 🔹 Train-test split
    # -------------------------------
    train, test = train_test_split(data)

    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    # Params
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5


    # =====================================================
    # 🔹 MODEL 1: ElasticNet
    # =====================================================
    with mlflow.start_run(run_name="ElasticNet"):
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)

        preds = lr.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, preds)

        print("\nElasticNet Results:")
        print(f"RMSE: {rmse}, MAE: {mae}, R2: {r2}")

        mlflow.log_param("model", "ElasticNet")
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(lr, "model")


    # =====================================================
    # 🔹 MODEL 2: Random Forest
    # =====================================================
    with mlflow.start_run(run_name="RandomForest"):
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(train_x, train_y.values.ravel())

        preds = rf.predict(test_x)
        rmse, mae, r2 = eval_metrics(test_y, preds)

        print("\nRandom Forest Results:")
        print(f"RMSE: {rmse}, MAE: {mae}, R2: {r2}")

        mlflow.log_param("model", "RandomForest")
        mlflow.log_param("n_estimators", 100)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(rf, "model")