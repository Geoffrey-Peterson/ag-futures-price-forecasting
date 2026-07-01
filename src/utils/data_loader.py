import pandas as pd

from src.utils.config import TARGET, TRAIN_RATIO


def load_dataset(commodity):
    """
    Load a commodity modeling dataset and perform a chronological
    train/test split.

    Returns
    -------
    X_train
    X_test
    y_train
    y_test
    dates
    split
    feature_names
    """

    df = pd.read_csv(
        f"data/model/{commodity}_model.csv"
    )

    dates = None

    if "Date" in df.columns:
        dates = df["Date"]

        X = df.drop(
            columns=["Date", TARGET]
        )

    else:
        X = df.drop(
            columns=[TARGET]
        )

    y = df[TARGET]

    split = int(
        len(df) * TRAIN_RATIO
    )

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        dates,
        split,
        X.columns
    )
