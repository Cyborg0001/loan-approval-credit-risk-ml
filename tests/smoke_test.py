"""Verification tests for the trained loan approval pipelines and saved artifacts."""

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REQUIREMENTS_PATH = ROOT_DIR / "requirements.txt"
APP_PATH = ROOT_DIR / "app.py"

EXPECTED_METRICS_COLS = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]


def main() -> int:
    print("=" * 72)
    print("LOAN APPROVAL PIPELINE VERIFICATION TESTS")
    print("=" * 72)

    # 1. Verify metadata.json and requirements.txt version alignment
    metadata_path = ARTIFACTS_DIR / "metadata.json"
    assert metadata_path.exists(), f"Missing {metadata_path}"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    serialized_sklearn = metadata["versions"]["scikit_learn"]
    runtime_sklearn = sklearn.__version__
    assert serialized_sklearn == runtime_sklearn, (
        f"Runtime scikit-learn ({runtime_sklearn}) != serialized ({serialized_sklearn})"
    )

    assert REQUIREMENTS_PATH.exists(), f"Missing {REQUIREMENTS_PATH}"
    req_text = REQUIREMENTS_PATH.read_text(encoding="utf-8")
    m = re.search(r"scikit-learn==([0-9]+\.[0-9]+\.[0-9]+)", req_text)
    assert m is not None, "requirements.txt does not pin scikit-learn==<version>"
    req_sklearn = m.group(1)
    assert req_sklearn == serialized_sklearn, (
        f"requirements.txt scikit-learn=={req_sklearn} != serialized {serialized_sklearn}"
    )
    print(f"[PASS] Dependency version check: runtime={runtime_sklearn}, serialized={serialized_sklearn}, requirements={req_sklearn}")

    # 2. Verify app.py uses relative paths only (no /content/ or /home/ paths)
    assert APP_PATH.exists(), f"Missing {APP_PATH}"
    app_text = APP_PATH.read_text(encoding="utf-8")
    assert "/content/" not in app_text, "app.py contains hardcoded Colab /content/ path!"
    assert "/home/" not in app_text, "app.py contains hardcoded local /home/ path!"
    print("[PASS] Relative path check: app.py has zero /content/ or /home/ paths")

    # 3. Verify model_comparison_metrics.csv integrity
    metrics_path = ARTIFACTS_DIR / "model_comparison_metrics.csv"
    assert metrics_path.exists(), f"Missing {metrics_path}"
    metrics_df = pd.read_csv(metrics_path)
    assert list(metrics_df.columns) == EXPECTED_METRICS_COLS, f"Unexpected columns: {list(metrics_df.columns)}"
    assert len(metrics_df) == 7, f"Expected 7 model rows, found {len(metrics_df)}"
    assert not metrics_df.isnull().any().any(), "NaN values found in model_comparison_metrics.csv"
    for col in EXPECTED_METRICS_COLS[1:]:
        assert ((metrics_df[col] >= 0.0) & (metrics_df[col] <= 1.0)).all(), f"Metric {col} out of [0, 1]"
    print("[PASS] model_comparison_metrics.csv integrity: 7 models, 5 valid metrics, 0 NaNs")

    # 4. Verify test_data.joblib and eda_summary.joblib
    test_data = joblib.load(ARTIFACTS_DIR / "test_data.joblib")
    assert "X_test" in test_data and "y_test" in test_data
    assert test_data["X_test"].shape == (24, 5), f"Unexpected X_test shape: {test_data['X_test'].shape}"
    assert len(test_data["y_test"]) == 24, f"Unexpected y_test len: {len(test_data['y_test'])}"

    eda_summary = joblib.load(ARTIFACTS_DIR / "eda_summary.joblib")
    assert eda_summary["shape"] == (120, 6), f"Unexpected dataset shape: {eda_summary['shape']}"
    print("[PASS] test_data.joblib (24x5) and eda_summary.joblib (120x6) verified")

    # 4b. Verify dedicated data/ folder and parity with artifacts/loan_approval_dataset.csv
    data_csv_path = DATA_DIR / "loan_approval_dataset.csv"
    data_readme_path = DATA_DIR / "README.md"
    artifacts_csv_path = ARTIFACTS_DIR / "loan_approval_dataset.csv"
    assert data_csv_path.exists(), f"Missing {data_csv_path}"
    assert data_readme_path.exists(), f"Missing {data_readme_path}"
    data_df = pd.read_csv(data_csv_path)
    assert data_df.shape == (120, 6), f"Unexpected data CSV shape: {data_df.shape}"
    assert int(data_df.isnull().sum().sum()) == 0, "Missing values found in data/loan_approval_dataset.csv"
    assert data_csv_path.read_bytes() == artifacts_csv_path.read_bytes(), (
        "data/loan_approval_dataset.csv differs from artifacts/loan_approval_dataset.csv"
    )
    print("[PASS] data/ folder verified: loan_approval_dataset.csv (120x6, 0 NaNs, matches artifacts/) + README.md")

    # 5. Load all 7 pipelines and test inference on Low-Risk and High-Risk applicants
    low_risk = pd.DataFrame(
        [
            {
                "age": 42,
                "income": 105000,
                "credit_score": 810,
                "employment_type": "Government",
                "existing_loan": "No",
            }
        ]
    )
    high_risk = pd.DataFrame(
        [
            {
                "age": 22,
                "income": 24000,
                "credit_score": 360,
                "employment_type": "Unemployed",
                "existing_loan": "Yes",
            }
        ]
    )

    model_files = metadata["model_files"]
    assert len(model_files) == 7, f"Expected 7 pipelines in metadata.json, found {len(model_files)}"

    print("\nSample Inference Results Across All 7 Pipelines:")
    print(f"{'Model':<30} | {'Low-Risk Pred (P=1)':<22} | {'High-Risk Pred (P=1)':<22}")
    print("-" * 80)

    for model_name, filename in model_files.items():
        pipe_path = ARTIFACTS_DIR / filename
        assert pipe_path.exists(), f"Missing pipeline artifact: {pipe_path}"
        pipe = joblib.load(pipe_path)

        pred_low = int(pipe.predict(low_risk)[0])
        prob_low = pipe.predict_proba(low_risk)
        pred_high = int(pipe.predict(high_risk)[0])
        prob_high = pipe.predict_proba(high_risk)

        assert pred_low in (0, 1) and pred_high in (0, 1)
        assert prob_low.shape == (1, 2) and prob_high.shape == (1, 2)
        assert np.all(np.isfinite(prob_low)) and np.all(np.isfinite(prob_high))
        assert np.isclose(prob_low.sum(), 1.0, atol=1e-6)
        assert np.isclose(prob_high.sum(), 1.0, atol=1e-6)
        assert 0.0 <= prob_low[0, 1] <= 1.0 and 0.0 <= prob_high[0, 1] <= 1.0

        p_low = float(prob_low[0, 1])
        p_high = float(prob_high[0, 1])
        assert p_low > p_high, (
            f"{model_name} produced low-risk P(1)={p_low:.4f} <= high-risk P(1)={p_high:.4f}"
        )

        print(f"{model_name:<30} | {pred_low} ({p_low * 100:6.2f}%)           | {pred_high} ({p_high * 100:6.2f}%)")

    print("-" * 80)
    print("[PASS] All 7 pipelines loaded cleanly and passed Low-Risk vs High-Risk inference checks!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
