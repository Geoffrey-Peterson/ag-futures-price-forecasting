import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

os.makedirs("outputs/figures", exist_ok=True)

for commodity in commodities:

    print(f"Creating residual plot for {commodity}...")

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
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    residuals = y_test - predictions

    plt.figure(figsize=(8,6))

    plt.scatter(
        predictions,
        residuals,
        alpha=0.6
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.title(f"{commodity.title()} Residual Plot")

    plt.xlabel("Predicted Return")

    plt.ylabel("Residual")

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{commodity}_residuals.png",
        dpi=300
    )

    plt.close()

print("\nResidual plots created successfully.")