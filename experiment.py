import dagshub
dagshub.init(repo_owner='pelurirohitkumar', repo_name='mlflow', mlflow=True)

import mlflow
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
import numpy as np

# Data
X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])

# -------------------------------
# 🔹 Model 1: Linear Regression
# -------------------------------
with mlflow.start_run(run_name="LinearRegression"):
    model = LinearRegression()
    model.fit(X, y)
    preds = model.predict(X)

    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("mean_prediction", preds.mean())


# -------------------------------
# 🔹 Model 2: Decision Tree
# -------------------------------
with mlflow.start_run(run_name="DecisionTree"):
    model = DecisionTreeRegressor()
    model.fit(X, y)
    preds = model.predict(X)

    mlflow.log_param("model_type", "DecisionTree")
    mlflow.log_metric("mean_prediction", preds.mean())