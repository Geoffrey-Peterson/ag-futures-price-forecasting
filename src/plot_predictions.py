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

    print(f"Creating figure for {commodity}...")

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

    plt.figure(figsize=(12, 5))

    plt.plot(
        y_test.values,
        label="Actual"
    )

    plt.plot(
        predictions,
        label="Predicted"
    )

    plt.title(f"{commodity.title()} Futures Returns")

    plt.xlabel("Observation")

    plt.ylabel("Log Return")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{commodity}_predictions.png",
        dpi=300
    )

    plt.close()

print("\nPrediction figures created successfully.")
