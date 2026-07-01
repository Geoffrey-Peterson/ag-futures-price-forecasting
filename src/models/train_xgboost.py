import pandas as pd

from xgboost import XGBRegressor

from src.utils.config import (
    COMMODITIES,
    TABLE_DIR,
    RANDOM_STATE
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

results = []

# ======================================================
# Train Models
# ======================================================

for commodity in COMMODITIES:

    print("\n" + "=" * 60)
    print(f"Training XGBoost: {commodity}")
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
    # Baseline XGBoost
    # --------------------------------------------------

    model = XGBRegressor(

        objective="reg:squarederror",

        n_estimators=500,

        learning_rate=0.05,

        max_depth=4,

        subsample=0.80,

        colsample_bytree=0.80,

        random_state=RANDOM_STATE,

        n_jobs=-1

    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    metrics = evaluate(
        y_test,
        predictions
    )

    # --------------------------------------------------
    # Save Predictions
    # --------------------------------------------------

    save_predictions(

        commodity,

        "xgboost",

        y_test,

        predictions,

        dates,

        split

    )

    # --------------------------------------------------
    # Feature Importance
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

        f"{TABLE_DIR}/{commodity}_xgboost_importance.csv",

        index=False

    )

    # --------------------------------------------------
    # Save Model
    # --------------------------------------------------

    save_model(

        model,

        commodity,

        "xgboost"

    )

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    results.append({

        "Commodity": commodity,

        "Model": "XGBoost",

        **metrics

    })

    print(f"RMSE       : {metrics['RMSE']:.6f}")
    print(f"MAE        : {metrics['MAE']:.6f}")
    print(f"R²         : {metrics['R2']:.4f}")
    print(f"Direction  : {metrics['Directional_Accuracy']:.3f}")

# ======================================================
# Save Summary
# ======================================================

results = pd.DataFrame(results)

results.to_csv(

    f"{TABLE_DIR}/xgboost_results.csv",

    index=False

)

print("\n" + "=" * 60)
print(results.round(6))
print("=" * 60)
