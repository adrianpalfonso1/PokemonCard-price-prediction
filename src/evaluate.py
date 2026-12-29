import numpy as np

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

def evaluate_model(y, y_pred):

    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y, y_pred)

    return {
        "MAE" : mae,
        "MSE" : mse,
        "RMSE" : rmse,
        "R^2" : r2,
    }

def calculate_learning_curve(model_type, X_train, y_train, X_val, y_val):
    train_sizes = np.linspace(0.1 , 1.0 , 10)

    train_errors = []
    val_errors = []
    samples = []

    for size in train_sizes:
        n = max(1, int(len(X_train) * size))

        X_subset = X_train.iloc[:n]
        y_subset = y_train.iloc[:n]

        model = model_type(X_subset, y_subset)

        train_pred = model.predict(X_subset)
        val_pred = model.predict(X_val)

        train_errors.append(evaluate_model(y_subset, train_pred)["MAE"])

        val_errors.append(evaluate_model(y_val, val_pred)["MAE"])

        samples.append(n)

    return samples, train_errors, val_errors

