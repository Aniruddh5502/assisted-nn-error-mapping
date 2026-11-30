# Ensemble Test

## Purpose
This project investigates whether **ensemble variance** (the spread across 10 independently trained neural networks) correlates with **absolute prediction error** on parametric Finite Element Analysis (FEA) surrogate models. The goal is to determine if ensemble spread serves as a reliable indicator of prediction uncertainty in engineering manifolds.

## Project Structure
```
ensemble_test/
├── core/
│   ├── model.py           # VanillaNN and Ensemble model definitions
│   └── trainer.py         # EnsembleTrainer with early stopping
├── utils/
│   ├── data_processing.py # Data loading, cleaning, scaling, splitting
│   └── paths.py           # Path definitions (TEST_ROOT, PROJECT_ROOT, etc.)
├── checkpoints/            # Trained model weights (.pt) and training history
├── results/                # Summary reports, statistical CSVs, and visualizations
├── data/                   # Split datasets (train, val, test)
├── src/
│   └── main.py            # Training, evaluation, and report generation
└── README.md
```

## Data Pipeline
1. **Load & Clean**: Reads raw CSV from `data/raw/inputs.csv`, drops rows with any NaN values.
2. **Scale**: Min-max scaling of all input and target columns to [0, 1]. Scaling bounds saved to `data/scaling_bounds.json`.
3. **Split**: 70/15/15 train/val/test split (random seed 42).
4. **Save**: Train/val/test CSVs saved to `data/`.

## Model Architecture
- **VanillaNN**: Single network with 4 inputs → 32 → 32 → 6 outputs. ReLU activations in hidden layers, no activation on output.
- **Ensemble**: Collection of 10 independent VanillaNN models.
- **Forward pass**: Returns stacked predictions of shape `[ensemble_size, batch_size, output_dim]`.
- **Uncertainty**: `predict_with_uncertainty()` returns mean prediction, variance (uncertainty), and all individual member predictions.

## Training
- **Optimizer**: Adam (lr=0.001)
- **Loss**: MSELoss
- **Early stopping**: Patience=50 on validation loss
- **Best model**: Saved to `checkpoints/best_ensemble.pt`; training history to `checkpoints/training_history.json`

## Evaluation
The evaluation function computes three types of analytics:
1. **Correlation Data**: Pearson and Spearman correlation coefficients between ensemble variance and absolute prediction error per target variable.
2. **MAE/RMSE**: Mean Absolute Error and Root Mean Square Error (normalized and physical units via inverse scaling).
3. **Calibration Data**: Binned scatter plot of predicted standard deviation vs. actual RMSE, with linear regression (slope, intercept, R², mean calibration error).

## Usage
```bash
# Train the ensemble and generate reports
cd ensemble_test/src
python main.py
```

Or from the project root:
```bash
python -m ensemble_test.src.main
```

## Results
- `results/Ensemble-Variance-Error-Estimate.md` — Full report containing correlation data, MAE/RMSE tables, calibration bin data, and summary metrics.
- Correlation coefficients (Pearson & Spearman) per target: `max_stress_von_mises`, `max_deformation`, `mode_1_freq`, `mode_2_freq`, `mode_3_freq`, `mode_4_freq`.
- Calibration plots showing the relationship between predicted ensemble spread and actual prediction error.

## Requirements
- Python 3.14.7
- PyTorch
- NumPy, Pandas, SciPy, Rich

## Notes
- Ensemble models are trained independently with different random seeds.
- Predictions are normalized to [0, 1] during training; physical units are restored via inverse scaling for reporting.
