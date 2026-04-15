# 019 — ML Inference Pipeline Testing

> **Prerequisites:** [001 — Foundations](001_foundations.md)
> **Key Tools:** `great_expectations`, `evidently`, `whylogs`, `pandas`, `scikit-learn`

---

## Table of contents

- [Overview](#overview)
- [Core Concepts](#core-concepts)
  - [The ML Inference Pipeline](#the-ml-inference-pipeline)
  - [The Drift Problem](#the-drift-problem)
- [Techniques and Patterns](#techniques-and-patterns)
  - [Stage-by-Stage Testing](#stage-by-stage-testing)
  - [Model Output Validation](#model-output-validation)
  - [Great Expectations for Data Quality Gates](#great-expectations-for-data-quality-gates)
  - [Model Calibration Testing](#model-calibration-testing)
  - [Distribution Drift Detection with Evidently](#distribution-drift-detection-with-evidently)
  - [Shadow Scoring](#shadow-scoring)
- [Common Pitfalls](#common-pitfalls)
  - [Pitfall 1: Not Testing Data Quality Upstream](#pitfall-1-not-testing-data-quality-upstream)
  - [Pitfall 2: Ignoring Schema Drift](#pitfall-2-ignoring-schema-drift)
  - [Pitfall 3: Testing Only at the Model Level](#pitfall-3-testing-only-at-the-model-level)
  - [Pitfall 4: Not Monitoring Prediction Distribution](#pitfall-4-not-monitoring-prediction-distribution)
- [References](#references)

---

## Overview

Classical ML inference pipelines — gradient boosting classifiers, embedding models for ranking, neural networks for classification, recommendation systems — require a testing approach distinct from LLM chat systems. The output is structured (a prediction, a score, a ranked list), and the failure modes are often invisible: the model silently degrades when production inputs drift from the training distribution, or when the feature schema changes without the model being retrained.

This file covers stage-by-stage pipeline testing, schema drift detection, model calibration testing, Great Expectations for data quality gates, distribution monitoring, and shadow scoring.

---

## Core Concepts

### The ML Inference Pipeline

```
Raw Input
    │
    ▼ Preprocessing
    │   Normalization, tokenization, encoding
    │   Missing value handling
    │
    ▼ Feature Extraction
    │   Feature engineering, embedding generation
    │   Feature store lookup
    │
    ▼ Model Inference
    │   Prediction generation
    │   Probability scoring
    │
    ▼ Post-processing
    │   Threshold application, ranking
    │   Business rule application
    │
    ▼ Output
```

Each stage has its own failure modes and test types. The critical difference from LLM testing: all of this is deterministic and structured — use standard assertions, not probabilistic evaluators.

### The Drift Problem

ML models are trained on a snapshot of historical data. Production data evolves. When the statistical properties of production inputs diverge from the training distribution, model performance degrades — without any error, any exception, any visible signal. The model keeps producing predictions; they just get less accurate.

Three types of drift:
- **Feature drift**: Individual feature value distributions shift (e.g., a "days_since_last_login" feature shifts because the product changed)
- **Label drift**: The distribution of the target variable changes
- **Concept drift**: The relationship between features and labels changes (the model's learned rules no longer apply)

---

## Techniques and Patterns

### Stage-by-Stage Testing

```python
# tests/ml_pipeline/test_preprocessing.py
import pytest
import numpy as np
import pandas as pd
from src.ml.preprocessing import preprocess_features

# Test data covering edge cases
PREPROCESSING_CASES = [
    # Normal case
    {"input": {"age": 35, "days_active": 180, "plan_tier": "HMO"}, "expected_age_normalized": pytest.approx(0.35, abs=0.1)},
    # Missing optional field
    {"input": {"age": 35, "days_active": None, "plan_tier": "PPO"}, "expected_handles_null": True},
    # Boundary values
    {"input": {"age": 0, "days_active": 0, "plan_tier": "HDHP"}, "expected_non_nan": True},
    {"input": {"age": 120, "days_active": 3650, "plan_tier": "HMO"}, "expected_non_nan": True},
]

@pytest.mark.parametrize("case", PREPROCESSING_CASES)
def test_preprocessing_produces_valid_features(case):
    features = preprocess_features(case["input"])
    assert isinstance(features, np.ndarray), "Preprocessing must return a numpy array"
    assert not np.isnan(features).any(), f"NaN values in features: {features}"
    assert not np.isinf(features).any(), f"Inf values in features: {features}"

def test_preprocessing_schema_matches_expected_dimensions():
    """Feature vector must have exactly N dimensions (must match model's training schema)."""
    from src.ml.config import EXPECTED_FEATURE_COUNT
    sample_input = {"age": 35, "days_active": 180, "plan_tier": "HMO"}
    features = preprocess_features(sample_input)
    assert len(features) == EXPECTED_FEATURE_COUNT, (
        f"Feature count mismatch. Expected {EXPECTED_FEATURE_COUNT}, got {len(features)}. "
        "This indicates a schema drift — model may need retraining."
    )

def test_preprocessing_handles_unknown_categorical_value():
    """Unknown categorical values must be handled gracefully (not raise exceptions)."""
    input_with_unknown = {"age": 35, "days_active": 180, "plan_tier": "UNKNOWN_TIER"}
    features = preprocess_features(input_with_unknown)
    assert features is not None, "Preprocessing crashed on unknown categorical value"
    assert not np.isnan(features).any(), "Unknown categorical produced NaN"
```

### Model Output Validation

```python
# tests/ml_pipeline/test_model_output.py
import pytest
import numpy as np
from src.ml.model import InferenceModel

@pytest.fixture(scope="session")
def model():
    return InferenceModel.load("models/provider_matcher_v2.pkl")

def test_model_predictions_are_valid_probabilities(model, sample_inputs):
    """For classification models: probabilities must be in [0,1] and sum to 1."""
    predictions = model.predict_proba(sample_inputs)
    assert predictions.shape[1] == model.n_classes, "Wrong number of probability columns"
    assert np.all(predictions >= 0), "Negative probabilities"
    assert np.all(predictions <= 1), "Probabilities > 1"
    np.testing.assert_allclose(
        predictions.sum(axis=1),
        np.ones(len(predictions)),
        atol=1e-5,
        err_msg="Probabilities do not sum to 1",
    )

def test_model_output_within_expected_range(model, sample_inputs):
    """Model predictions should stay within ranges seen during validation."""
    from src.ml.config import EXPECTED_PREDICTION_RANGE
    predictions = model.predict(sample_inputs)
    assert predictions.min() >= EXPECTED_PREDICTION_RANGE["min"], (
        f"Predictions below expected range: {predictions.min()}"
    )
    assert predictions.max() <= EXPECTED_PREDICTION_RANGE["max"], (
        f"Predictions above expected range: {predictions.max()}"
    )

def test_model_version_matches_expected(model):
    """Correct model version must be loaded."""
    from src.ml.config import CURRENT_MODEL_VERSION
    assert model.version == CURRENT_MODEL_VERSION, (
        f"Loaded model version {model.version}, expected {CURRENT_MODEL_VERSION}. "
        "Check model loading configuration."
    )
```

### Great Expectations for Data Quality Gates

> **Note:** The code below targets GX Core v1.x (current as of 2025–2026). GX Core 0.18 and earlier reached end-of-life in October 2025 and use a different API. If you are on GX 0.18, see the [GX V0→V1 Migration Guide](https://docs.greatexpectations.io/docs/reference/learn/migration_guide).

```python
# src/data_validation/pipeline_checkpoint.py
import pandas as pd
import great_expectations as gx
from great_expectations import expectations as gxe

def build_expectation_suite(suite_name: str) -> gx.ExpectationSuite:
    """Define data quality expectations for the ML pipeline input (GX v1 API)."""
    suite = gx.ExpectationSuite(name=suite_name)

    suite.add_expectation(gxe.ExpectTableRowCountToBeBetween(min_value=1000, max_value=10_000_000))

    # Required columns exist
    suite.add_expectation(gxe.ExpectColumnToExist(column="member_id"))
    suite.add_expectation(gxe.ExpectColumnToExist(column="plan_tier"))
    suite.add_expectation(gxe.ExpectColumnToExist(column="age"))

    # No nulls in required columns
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="member_id"))
    suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column="plan_tier"))

    # Value ranges
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeBetween(column="age", min_value=0, max_value=120)
    )

    # Known categorical values
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeInSet(column="plan_tier", value_set=["HMO", "PPO", "HDHP"])
    )

    # No duplicate member IDs in a batch
    suite.add_expectation(gxe.ExpectColumnValuesToBeUnique(column="member_id"))

    return suite

def run_data_quality_checkpoint(
    data_path: str,
    suite_name: str = "ml_pipeline_input_v1",
) -> dict:
    """
    Validate a CSV file against the pipeline input expectation suite.
    Returns a summary dict suitable for CI gating.
    """
    df = pd.read_csv(data_path)
    suite = build_expectation_suite(suite_name)

    # GX v1: ephemeral context — no YAML config required for CI use
    context = gx.get_context()
    data_source = context.data_sources.add_pandas(name="pipeline_input")
    data_asset = data_source.add_dataframe_asset(name="input_batch")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("full_batch")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})

    validation_result = batch.validate(suite)

    failed = [
        {
            "expectation": str(r.expectation_config.type),
            "kwargs": r.expectation_config.kwargs,
            "result": r.result,
        }
        for r in validation_result.results
        if not r.success
    ]

    return {
        "success": validation_result.success,
        "evaluated_expectations": len(validation_result.results),
        "failed_expectations": failed,
        "failure_count": len(failed),
    }
```

### Model Calibration Testing

```python
# tests/ml_pipeline/test_calibration.py
import numpy as np
import pytest
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

def test_model_calibration(model, validation_data):
    """
    Model confidence should correlate with actual accuracy.
    A model that says '90% confident' should be correct ~90% of the time.
    """
    X_val, y_val = validation_data
    probs = model.predict_proba(X_val)[:, 1]  # Positive class probability

    # Compute calibration curve
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_val, probs, n_bins=10
    )

    # Max allowed calibration error per bin
    calibration_error = np.abs(fraction_of_positives - mean_predicted_value)
    assert calibration_error.mean() < 0.10, (
        f"Model is poorly calibrated. Mean calibration error: {calibration_error.mean():.3f}\n"
        "A well-calibrated model has MCE < 0.10."
    )

    # Brier score: measures probabilistic accuracy
    brier = brier_score_loss(y_val, probs)
    assert brier < 0.20, f"Brier score {brier:.3f} too high (max 0.20)"
```

### Distribution Drift Detection with Evidently

> **API version note:** Evidently 0.7+ (April 2025) changed the default API. The code below uses `from evidently import Report, Dataset, DataDefinition` instead of the old `ColumnMapping`. In the new API, DataFrames must be wrapped in `Dataset.from_pandas()` with a `DataDefinition` before being passed to `report.run()`. Pin to `evidently==0.6.7` if you need the previous import style.

```python
# src/ml/drift_monitor.py
import pandas as pd
from evidently import Report, Dataset, DataDefinition
from evidently.presets import DataDriftPreset, DataQualityPreset

def detect_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str],
    categorical_columns: list[str],
) -> dict:
    """
    Compare current production feature distributions against training reference.
    PSI > 0.25 or Wasserstein distance above threshold = drift.
    """
    data_definition = DataDefinition(
        numerical_columns=[c for c in feature_columns if c not in categorical_columns],
        categorical_columns=[c for c in feature_columns if c in categorical_columns],
    )

    # In Evidently 0.7+, DataDefinition is attached to Dataset objects, not passed to run()
    current_ds = Dataset.from_pandas(current_df[feature_columns], data_definition=data_definition)
    reference_ds = Dataset.from_pandas(reference_df[feature_columns], data_definition=data_definition)

    report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    my_eval = report.run(current_ds, reference_ds)

    result_dict = my_eval.dict()
    drifted = []
    for metric in result_dict.get("metrics", []):
        r = metric.get("result", {})
        if r.get("drift_detected"):
            drifted.append({
                "feature": r.get("column_name"),
                "drift_score": round(r.get("drift_score", 0), 4),
            })

    return {
        "total_features_checked": len(feature_columns),
        "drifted_features": len(drifted),
        "drift_details": drifted,
        "pipeline_blocked": len(drifted) > 0,
    }
```

### Shadow Scoring

```python
# src/ml/shadow_scorer.py
"""
Shadow scoring: run candidate model alongside production model on real traffic.
Compare outputs without serving candidate's results to users.
"""
import asyncio
from dataclasses import dataclass

@dataclass
class ShadowComparisonResult:
    input_id: str
    production_prediction: float
    candidate_prediction: float
    agreement: bool  # Same decision at threshold?
    delta: float

def shadow_score(
    production_model,
    candidate_model,
    inputs: list[dict],
    decision_threshold: float = 0.5,
) -> dict:
    """
    Run both models and compare predictions.
    Does NOT serve candidate predictions to users.
    """
    results = []
    for inp in inputs:
        prod_pred = production_model.predict_proba([inp])[0][1]
        cand_pred = candidate_model.predict_proba([inp])[0][1]

        prod_decision = prod_pred >= decision_threshold
        cand_decision = cand_pred >= decision_threshold

        results.append(ShadowComparisonResult(
            input_id=inp.get("id", "unknown"),
            production_prediction=prod_pred,
            candidate_prediction=cand_pred,
            agreement=prod_decision == cand_decision,
            delta=cand_pred - prod_pred,
        ))

    agreement_rate = sum(1 for r in results if r.agreement) / len(results)
    mean_delta = sum(r.delta for r in results) / len(results)

    return {
        "total_scored": len(results),
        "agreement_rate": round(agreement_rate, 3),
        "mean_prediction_delta": round(mean_delta, 4),
        "high_disagreements": [
            r for r in results if abs(r.delta) > 0.20
        ],
        "safe_to_promote": agreement_rate > 0.95 and abs(mean_delta) < 0.05,
    }
```

---

## Common Pitfalls

### Pitfall 1: Not Testing Data Quality Upstream
If corrupted or schema-mismatched data reaches the model, you get bad predictions without any error. Data quality gates (Great Expectations, custom validators) must run before any model inference.

### Pitfall 2: Ignoring Schema Drift
When a data source adds, removes, or renames a column, the feature extraction stage silently produces wrong features. Monitor schema changes in all upstream data sources and trigger re-validation when schemas change.

### Pitfall 3: Testing Only at the Model Level
A model that passes all model-level tests but fails because preprocessing introduces NaN values, or because the feature store returns stale data, is still broken. Test each stage independently.

### Pitfall 4: Not Monitoring Prediction Distribution
Even without schema drift, the distribution of model outputs can shift. If a classifier was producing 30% positive predictions and now produces 60%, something changed. Monitor the prediction distribution alongside input distributions.

---

## References

- Great Expectations documentation (v1.x, current) — https://docs.greatexpectations.io/
- GX V0→V1 Migration Guide — https://docs.greatexpectations.io/docs/reference/learn/migration_guide
- Evidently AI documentation — https://docs.evidentlyai.com/
- scikit-learn calibration documentation — https://scikit-learn.org/stable/modules/calibration.html
- "Machine Learning Systems Design" (Stanford course notes) — https://stanford-cs329s.github.io/
- "Effective Machine Learning Teams" — Chapter on ML testing
