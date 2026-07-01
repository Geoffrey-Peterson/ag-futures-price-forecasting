import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

from scipy.stats import probplot

os.makedirs("outputs/figures", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

for commodity in commodities:

    print(f"Residual diagnostics for {commodity}...")

    df = pd.read_csv(
        f"data/raw/{commodity}_macro.csv"
    )

    X = df[
        [
            "lag1",
            "lag2",
            "vol20",
            "treasury10y_return_lag1",
            "dollar_index_return_lag1",
            "crude_oil_return_lag1",
            "gold_return_lag1"
        ]
    ]

    y = df["log_return"]

    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = LinearRegression()

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    residuals = y_test - predictions

    # ----------------------------
    # Histogram
    # ----------------------------

    plt.figure(figsize=(6,4))

    plt.hist(
        residuals,
        bins=30
    )

    plt.title(
        f"{commodity.capitalize()} Residual Histogram"
    )

    plt.xlabel("Residual")

    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{commodity}_residual_histogram.png",
        dpi=300
    )

    plt.close()

    # ----------------------------
    # Residual vs Prediction
    # ----------------------------

    plt.figure(figsize=(6,4))

    plt.scatter(
        predictions,
        residuals,
        alpha=0.6
    )

    plt.axhline(
        0,
        linestyle="--"
    )

    plt.title(
        f"{commodity.capitalize()} Residuals vs Predictions"
    )

    plt.xlabel("Prediction")

    plt.ylabel("Residual")

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{commodity}_residual_scatter.png",
        dpi=300
    )

    plt.close()

    # ----------------------------
    # QQ Plot
    # ----------------------------

    plt.figure(figsize=(6,4))

    probplot(
        residuals,
        dist="norm",
        plot=plt
    )

    plt.title(
        f"{commodity.capitalize()} QQ Plot"
    )

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{commodity}_qqplot.png",
        dpi=300
    )

    plt.close()

print("\nResidual diagnostics complete.")