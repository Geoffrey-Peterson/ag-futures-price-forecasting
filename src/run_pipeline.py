import subprocess

scripts = [
    "src/data_pull.py",
    "src/macro_data_pull.py",
    "src/feature_engineering.py",
    "src/merge_macro.py",
    "src/models.py",
    "src/train_arima.py",
    "src/train_random_forest.py",
    "src/evaluate_models.py",
    "src/time_series_cv.py",
    "src/plot_cross_validation.py",
    "src/compare_models.py",
    "src/plot_predictions.py",
    "src/plot_model_comparison.py"
]

for script in scripts:

    print("=" * 60)
    print(f"Running {script}")
    print("=" * 60)

    import subprocess
import sys

subprocess.run(
    [sys.executable, script],
    check=True
)

print("\nPipeline completed successfully!")