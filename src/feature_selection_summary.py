import os
import pandas as pd

# ======================================================
# Configuration
# ======================================================

os.makedirs("outputs/tables", exist_ok=True)

commodities = [
    "corn",
    "soybeans",
    "wheat"
]

# ======================================================
# Build Summary
# ======================================================

for commodity in commodities:

    print("\n" + "=" * 60)
    print(f"Building Feature Summary: {commodity}")
    print("=" * 60)

    # --------------------------------------------------
    # Load Results
    # --------------------------------------------------

    vif = pd.read_csv(
        f"outputs/tables/{commodity}_vif.csv"
    )

    lasso = pd.read_csv(
        f"outputs/tables/{commodity}_lasso.csv"
    )

    rfe = pd.read_csv(
        f"outputs/tables/{commodity}_rfe.csv"
    )

    rf = pd.read_csv(
        f"outputs/tables/{commodity}_rf_importance.csv"
    )

    # --------------------------------------------------
    # VIF
    # --------------------------------------------------

    summary = vif.rename(
        columns={
            "VIF": "VIF"
        }
    )

    # --------------------------------------------------
    # LASSO
    # --------------------------------------------------

    lasso = lasso.rename(
        columns={
            "Coefficient": "LASSO_Coefficient",
            "Selected": "LASSO_Selected"
        }
    )

    summary = summary.merge(
        lasso,
        on="Feature",
        how="left"
    )

    # --------------------------------------------------
    # RFE
    # --------------------------------------------------

    rfe = rfe.rename(
        columns={
            "Selected": "RFE_Selected",
            "Ranking": "RFE_Rank"
        }
    )

    summary = summary.merge(
        rfe,
        on="Feature",
        how="left"
    )

    # --------------------------------------------------
    # Random Forest
    # --------------------------------------------------

    rf["RF_Rank"] = (
        rf["Importance"]
        .rank(
            ascending=False,
            method="dense"
        )
        .astype(int)
    )

    rf = rf.rename(
        columns={
            "Importance": "RF_Importance"
        }
    )

    summary = summary.merge(
        rf,
        on="Feature",
        how="left"
    )

    # --------------------------------------------------
    # Recommendation Score
    # --------------------------------------------------

    summary["Score"] = 0

    summary.loc[
        summary["LASSO_Selected"] == True,
        "Score"
    ] += 1

    summary.loc[
        summary["RFE_Selected"] == True,
        "Score"
    ] += 1

    summary.loc[
        summary["RF_Rank"] <= 5,
        "Score"
    ] += 1

    # Penalize excessive multicollinearity

    summary.loc[
        summary["VIF"] >= 10,
        "Score"
    ] -= 1

    # Recommendation

    summary["Recommendation"] = "Review"

    summary.loc[
        summary["Score"] >= 2,
        "Recommendation"
    ] = "Keep"

    summary.loc[
        summary["Score"] <= 0,
        "Recommendation"
    ] = "Drop"

    # --------------------------------------------------
    # Sort
    # --------------------------------------------------

    summary = summary.sort_values(
        [
            "Score",
            "RF_Importance"
        ],
        ascending=False
    )

    output = (
        f"outputs/tables/{commodity}_feature_summary.csv"
    )

    summary.to_csv(
        output,
        index=False
    )

    print(summary)

    print(f"\nSaved {output}")

print("\n" + "=" * 60)
print("Feature Selection Summary Complete")
print("=" * 60)