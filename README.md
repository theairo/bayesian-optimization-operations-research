# Conditional CNN-VAE with Bayesian Hyperparameter Optimisation

Trains a Conditional Convolutional VAE on MNIST and finds good hyperparameters via Gaussian Process + Expected Improvement Bayesian optimisation.

## Structure

| File | Contents |
|---|---|
| `dataset.py` | Global constants, MNIST loading |
| `model.py` | `ConditionalCNNVAE` architecture, `elbo_loss` |
| `training.py` | Search space, BO loop (GP + EI), `train_and_evaluate`, `train_final_model` |
| `inference.py` | `generate_digit`, `generate_number`, all plotting functions |
| `main.py` | Entry point — ties everything together |

## Setup

```bash
pip install -r requirements.txt
python main.py
```

## Outputs

All results are saved to `./results/`:

- `convergence_plot.png` — best loss per trial
- `distribution_plot.png` — histogram of all trial losses
- `inference_comparison.png` — default vs best-BO digit grids
- `digit_generation_showcase.png` — 8 variants of each digit (best model)
- `number_generation_comparison.png` — multi-digit number generation
- `summary.json` — best config and metrics
- `all_trials.csv` — loss for every BO trial
