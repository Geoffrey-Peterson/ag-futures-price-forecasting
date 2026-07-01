import pandas as pd

from arch import arch_model

# Load corn returns
df = pd.read_csv(
    "data/raw/corn_features.csv"
)

returns = (
    df["log_return"] * 100
)

# Fit GARCH(1,1)
model = arch_model(
    returns,
    vol="Garch",
    p=1,
    q=1
)

results = model.fit(
    disp="off"
)

print(results.summary())