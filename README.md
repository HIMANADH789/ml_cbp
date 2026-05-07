# ECG Anomaly Forecasting & Unsupervised Detection on MIT-BIH Signals

A production-grade, modular Python pipeline for ECG time-series **forecasting** and **unsupervised anomaly detection** on the MIT-BIH Arrhythmia Database.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (downloads data automatically)
python run_pipeline.py

# Quick test with fewer records and epochs
python run_pipeline.py --max-records 3 --epochs 10

# Use a specific model
python run_pipeline.py --model lstm --exp-name lstm_run
python run_pipeline.py --model autoencoder --exp-name ae_run
```

## Available Models

| Name | Type | Description |
|------|------|-------------|
| `linear` | Forecasting | Linear regression baseline |
| `mlp` | Forecasting | Multi-layer perceptron |
| `lstm` | Forecasting | Encoder-decoder LSTM |
| `cnn1d` | Forecasting | 1D CNN with residual blocks |
| `autoencoder` | Anomaly | Convolutional autoencoder |

## Project Structure

```
├── configs/default.yaml        # All hyperparameters
├── src/
│   ├── data/                   # Loading, preprocessing, windowing
│   ├── models/                 # All architectures + model registry
│   ├── training/               # Trainer, losses, callbacks, scheduler
│   ├── evaluation/             # Metrics, anomaly detection, validation
│   ├── visualization/          # Publication plots, reports, dashboards
│   └── utils/                  # Seeding, logging, I/O
├── train.py                    # Train a single model
├── evaluate.py                 # Evaluate a checkpoint
├── run_pipeline.py             # Full end-to-end pipeline
├── reports/                    # Generated figures + summary
└── runs/                       # Experiment checkpoints + logs
```

## Plugging Custom Models

Register any new model in the factory:

```python
from src.models.model_factory import ModelFactory

@ModelFactory.register("wavelet_kernel")
class WaveletKernelModel(nn.Module):
    def __init__(self, window_size, forecast_horizon, input_dim, **kw):
        super().__init__()
        # your architecture

    def forward(self, x):
        # x: (B, W, C) -> (B, H, C)
        ...
```

Then run: `python run_pipeline.py --model wavelet_kernel`

## Outputs

- `runs/<exp>/checkpoints/` — model weights
- `runs/<exp>/metrics.json` — training history
- `runs/<exp>/eval_metrics.json` — test metrics
- `reports/figures/` — all 14 publication plots
- `reports/summary.md` — experiment report
- `reports/dashboard.html` — visual dashboard
