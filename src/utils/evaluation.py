import numpy as np

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def evaluate(y_true, predictions):

    mse = mean_squared_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    r2 = r2_score(
        y_true,
        predictions
    )

    direction = (
        (predictions > 0)
        ==
        (y_true.values > 0)
    ).mean()

    return {

        "RMSE": rmse,

        "MAE": mae,

        "MSE": mse,

        "R2": r2,

        "Directional_Accuracy": direction

    }