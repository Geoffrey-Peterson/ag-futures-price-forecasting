from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


def regression_metrics(y_true, predictions):
    """
    Compute common regression metrics.
    """

    mse = mean_squared_error(
        y_true,
        predictions
    )

    rmse = mse ** 0.5

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    r2 = r2_score(
        y_true,
        predictions
    )

    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    }