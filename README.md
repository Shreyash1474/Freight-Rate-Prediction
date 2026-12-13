# Freight Rate Prediction

A machine learning solution for the Spotter freight rate
prediction assessment, combining structured regression with
gradient-boosted residual learning.

## Overview

The objective is to predict freight shipment prices using
historical shipment characteristics and market information,
while maintaining generalization across future time periods
and previously unseen locations.

The selected model combines Geographic Ridge regression
with a CatBoost residual learner. When market information
is unavailable, inference falls back to the Geographic
Ridge component without fabricating market observations.

## Key Results

| Evaluation | MAE ($) | RMSE ($) | MAPE (%) | R² |
|---|---:|---:|---:|---:|
| Equipment baseline | 214.458 | 658.528 | 10.558 | 0.812 |
| Original Ridge baseline | 174.933 | 646.683 | 8.834 | 0.819 |
| Geographic Ridge | 143.726 | 638.773 | 6.193 | 0.823 |
| Market-aware Ridge | 131.855 | 632.616 | 6.984 | 0.826 |
| Selected hybrid - development | 109.917 | 630.612 | 4.777 | 0.828 |
| Selected hybrid - unseen cities | 86.495 | 447.932 | 4.303 | 0.900 |
| Selected hybrid - final holdout | 138.688 | 643.944 | 5.827 | 0.822 |
| Geographic fallback - final holdout | 108.940 | 631.041 | 5.338 | 0.829 |

Development metrics are arithmetic averages across two
chronological validation folds unless otherwise specified.

The selected hybrid reduces development MAE by 37.17%
relative to the original Ridge baseline.

On the reserved holdout, 97.28% of predictions were within
10% of the actual freight price.

The geographic fallback outperformed the market-aware
hybrid on the reserved holdout. This deterioration is
reported explicitly rather than excluded from the results.

Final assessment accuracy is calculated by Spotter using
hidden target values.

## Dataset

| Dataset | Records | Purpose |
|---|---:|---|
| train_test.csv | 48,000 | Model development and training |
| validation.csv | 12,000 | Final unlabeled predictions |
| validation_predictions_template.csv | 12,000 | Submission schema and IDs |
| december_chart_inputs.csv | 31 | Fixed-route December predictions |

The labeled dataset covers January through October 2025.
The final validation dataset covers November and December
2025.

Raw assessment datasets are intentionally excluded from
version control. Place the supplied CSV files in the
`data/` directory before executing the pipeline.

## Data Quality and Exploratory Analysis

The exploratory analysis identified:

- Strong correlation between distance and freight price.
- Declining median rate per mile as distance increases.
- Consistent equipment-specific pricing differences.
- Modest additional predictive information from weight.
- Negative and missing shipment weights.
- Missing market index values and temporal distribution shift.
- Sparse freight lanes and previously unseen cities.
- Substantial temporal instability in quote_signal.
- A heavy-tailed target distribution.

Negative weight magnitudes were consistent with possible
sign corruption and were repaired using absolute values.
Missing weights were handled using training-derived
median imputation.

Extreme target values were retained. The unstable quote
signal and shipment identifiers were excluded from the
selected model.

## Validation Strategy

Chronological evaluation was preferred over random
splitting to better represent future freight prediction.

| Split | Training period | Evaluation period |
|---|---|---|
| Fold 1 | January-April | May-June |
| Fold 2 | January-June | July-August |
| Final holdout | January-August | September-October |

The development partition contains 38,477 shipments.
The final internal holdout contains 9,523 shipments.

An additional unseen-city stress test excludes eight
historical cities from training and evaluates future
shipments involving those cities.

Preprocessing statistics are fitted exclusively on the
corresponding training partition.

MAE was selected as the primary internal model selection
metric, with RMSE, MAPE, R² and prediction bias used as
supplementary measures.

## Model Architecture

The final model consists of two fitted components:

1. Geographic Ridge regression estimates the fundamental
   freight price using shipment characteristics and
   engineered features.

2. CatBoost learns nonlinear corrections to Ridge
   residuals normalized by shipment distance.

When market information is available:

    predicted_rate = ridge_prediction
                     + distance * predicted_residual_per_mile

When market information is unavailable:

    predicted_rate = ridge_prediction

Predictions are constrained to be finite and strictly
positive.

### Selected Configuration

| Parameter | Value |
|---|---|
| Ridge alpha | 1.0 |
| CatBoost iterations | 300 |
| Tree depth | 4 |
| Learning rate | 0.05 |
| Loss function | RMSE |
| Random seed | 42 |
| CatBoost CPU threads | 3 |

The final configuration was selected using development
validation before evaluating the reserved holdout.

After evaluation, the same configuration was retrained
on all 48,000 labeled shipments.

## Feature Engineering

The selected model uses:

- Shipment distance and weight.
- Equipment category.
- Logarithmic and square-root distance transformations.
- Equipment-distance interactions.
- Weight-distance interaction.
- Missing-weight indicator.
- Cyclical weekday features and weekend indicator.
- Origin and destination geographic coordinates.
- Market index in the residual learner when available.

Missing geographic coordinates for known cities are
reconstructed using a lookup learned from training data.

## Repository Structure

```text
freight-rate-prediction/
├── notebooks/
│   └── 01_exploratory_analysis.ipynb
├── src/
│   ├── data.py
│   ├── evaluate.py
│   ├── baselines.py
│   ├── features.py
│   ├── feature_experiments.py
│   ├── extended_features.py
│   ├── extended_experiments.py
│   ├── advanced_models.py
│   ├── refinement.py
│   ├── final_model.py
│   ├── train.py
│   └── predict.py
├── tests/
├── reports/
├── requirements.txt
├── requirements-lock.txt
├── score.py
└── README.md
```

The reports directory contains aggregate experimental
results. Raw datasets, trained binary models and generated
submission files are excluded from version control.

## Installation

The project was developed and verified using Python 3.12.3
on Ubuntu running under WSL2.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

A dependency lock file is also provided for reproducing
the original development environment.

Place the four supplied assessment CSV files under:

```text
data/
```

## Reproduce Model Experiments

Run the following commands from the repository root.

```bash
export OPENBLAS_NUM_THREADS=3
export OMP_NUM_THREADS=3

python -m src.baselines
python -m src.feature_experiments
python -m src.extended_experiments
python -m src.advanced_models
python -m src.refinement
```

These scripts generate the aggregate experimental results
stored in `reports/`.

The development process produced 105 evaluation records,
including chronological folds, unseen-city evaluations and
missing-signal evaluations.

## Final Holdout Evaluation

```bash
python -m src.final_model
```

This evaluates the frozen model on September-October
shipments and generates:

```text
reports/holdout_results.csv
```

It also evaluates the missing-market fallback and prints
segment-level error statistics.

## Train the Final Model

```bash
python -m src.train
```

The final model is trained on all labeled shipments and
saved to:

```text
artifacts/freight_model.joblib
```

Only load serialized model artifacts from trusted sources.

## Generate Predictions

```bash
python -m src.predict
```

The inference pipeline generates:

```text
validation_predictions.csv
```

It also fills the predicted_rate column in:

```text
data/december_chart_inputs.csv
```

The December input file is updated in place, preserving
the original shipment characteristics.

## Official Assessment Scorer

```bash
python score.py \
    --predictions validation_predictions.csv \
    --december-predictions data/december_chart_inputs.csv
```

The supplied scorer validates the prediction files and
generates:

```text
scorer_results/candidate_december.png
```

Verified outputs:

- 12,000 final shipment predictions.
- 31 fixed-route December predictions.
- No missing, non-finite or non-positive predictions.
- Successful execution of the original scorer.

The scorer verifies submission compatibility. It does
not reveal the hidden final evaluation metrics.

## December Forecast

The fixed shipment travels from Lexington to Fort Wayne,
covers 360 miles, uses Dry Van equipment and weighs
32,000 lb.

Market information is unavailable for these inputs.
The model therefore uses its Geographic Ridge fallback.

Predicted December rates range from approximately
$771.61 to $831.23, with a mean of $800.94.

The repeating weekly pattern arises from the learned
weekday features. The forecast does not explicitly account
for holiday disruptions or unknown future market shocks.

The official scorer-generated chart is included in the
separate technical assessment report.

## Testing and Reproducibility

Run the automated test suite:

```bash
python -m pytest tests/ -v
```

Run code-quality and dependency checks:

```bash
ruff check src/ tests/
ruff format --check src/ tests/
python -m pip check
python -m compileall -q src/ tests/
```

Verification results in the development environment:

- 90 automated tests passed.
- All source and test files passed Ruff checks.
- No broken dependencies were detected.
- Model serialization preserved predictions.
- Independent retraining in an isolated directory
  reproduced all 12,031 predictions exactly.
- Maximum observed prediction difference: 0.0.
- The official scorer accepted both generated datasets.

Three non-fatal warnings were observed during testing.

## Limitations

- Market index provenance and real-world availability
  have not been independently established.
- Market-aware residual corrections deteriorated on the
  reserved temporal holdout relative to the geographic
  fallback.
- Residual learning uses in-sample Ridge residuals
  rather than out-of-fold stacking.
- Extreme shipment pricing errors remain challenging.
- Annual seasonality cannot be reliably established
  from less than one year of labeled observations.
- The December forecast cannot incorporate unavailable
  future market information.
- Reproducibility was verified in the existing dependency
  environment, not across independent operating systems.

Potential improvements include market-regime adaptation,
more historical training periods, out-of-fold residual
learning and stronger evaluation of extreme observations.

## Technology Stack

Python, NumPy, Pandas, Scikit-learn, CatBoost, Matplotlib,
Seaborn, JupyterLab, Joblib, Pytest, Ruff and Git.

## Author

Shreyash Dubey

Developed for the Spotter Machine Learning Engineer
assessment.
