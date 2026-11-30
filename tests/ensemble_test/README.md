# Ensemble Test Guide

## Purpose
This project investigates whether **ensemble variance** (the spread across 10 independently trained neural networks) correlates with **absolute prediction error** on parametric Finite Element Analysis (FEA) surrogate models. The goal is to determine if ensemble spread serves as a reliable indicator of prediction uncertainty in engineering manifolds.

## Project Structure
```
├── core/                   # Model architecture and trainer logic
├── utils/                  # Data processing and scaling utilities
├── checkpoints/            # Trained model weights (.pt) and training history
├── results/                # Summary reports, statistical CSVs, and visualizations
├── data/                   # Split datasets (train, val, test)
├── src/                    # contains the main.py that trains, and evaluates and generates all the reports
└── README.md               # Documentation
```

## Usage

To execute the full pipeline (training, evaluation, and report generation), run:
```bash
cd tests
python -m ensemble_test.src.main
```
