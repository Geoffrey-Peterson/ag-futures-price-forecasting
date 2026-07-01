import os
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.utils.config import (
    COMMODITIES,
    TARGET,
    TABLE_DIR
)

from src.utils.data_loader import load_dataset
from src.utils.evaluation import evaluate
from src.utils.io import (
    save_predictions,
    save_model
)

# ======================================================
# Configuration
# ======================================================

os.makedirs(TABLE_DIR, exist_ok=True)

results = []

# ======================================================
# Train Models
# ======================================================

for commodity in COMMODITIES:

    print("\n" + "=" * 60)
    print(f"Training Random Forest: {commodity}")
    print("=" * 60)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        dates,
        split,
        feature_names

    ) = load_dataset(commodity)

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = RandomForestRegressor(

        n_estimators=500,

        max_depth=None,

        min_samples_leaf=5,

        random_state=42,

        n_jobs=-1

    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    metrics = evaluate(
        y_test,
        predictions
    )

    # --------------------------------------------------
    # Save Predictions
    # --------------------------------------------------

    save_predictions(

        commodity,

        "rf",

        y_test,

        predictions,

        dates,

        split

    )

    # --------------------------------------------------
    # Save Feature Importance
    # --------------------------------------------------

    importance = pd.DataFrame({

        "Feature": feature_names,

        "Importance": model.feature_importances_

    })

    importance = importance.sort_values(

        "Importance",

        ascending=False

    )

    importance.to_csv(

        f"{TABLE_DIR}/{commodity}_rf_importance.csv",

        index=False

    )

    # --------------------------------------------------
    # Save Model
    # --------------------------------------------------

    save_model(

        model,

        commodity,

        "rf"

    )

    # --------------------------------------------------
    # Store Results
    # --------------------------------------------------

    results.append({

        "Commodity": commodity,

        "Model": "Random Forest",

        **metrics

    })

    print(f"RMSE       : {metrics['RMSE']:.6f}")
    print(f"MAE        : {metrics['MAE']:.6f}")
    print(f"R²         : {metrics['R2']:.4f}")
    print(
        f"Direction  : "
        f"{metrics['Directional_Accuracy']:.3f}"
    )

# ======================================================
# Save Summary
# ======================================================

results = pd.DataFrame(results)

results.to_csv(

    f"{TABLE_DIR}/random_forest_results.csv",

    index=False

)

print("\n" + "=" * 60)
print(results.round(6))
print("=" * 60)