"""
main.py — Entry point. Runs BO hyperparameter search, trains final models,
          generates samples, and saves all plots and summaries.
"""

import json

import pandas as pd
import torch
from torchvision.utils import save_image

from dataset import OUTPUT_DIR, NUM_CLASSES, load_mnist
from training import DEFAULT_CONFIG, run_bayesian_optimization, train_final_model
from inference import (
    plot_convergence,
    plot_distribution,
    plot_inference_comparison,
    plot_digit_showcase,
    plot_number_comparison,
)


def main():
    # ── 1. Data ───────────────────────────────────────────────────────────────
    train_data, train_labels, val_data, val_labels = load_mnist()

    # ── 2. Bayesian Optimisation ──────────────────────────────────────────────
    bo_best_config, bo_best_loss, bo_best_so_far, y_observed, bo_time = (
        run_bayesian_optimization(train_data, train_labels, val_data, val_labels)
    )

    # ── 3. Train final models ─────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Training final models")
    print("=" * 50)

    print("  Default config:", DEFAULT_CONFIG)
    default_model = train_final_model(DEFAULT_CONFIG, train_data, train_labels, epochs=10)

    print(f"  Best BO config (loss={bo_best_loss:.4f}):", bo_best_config)
    best_model = train_final_model(bo_best_config, train_data, train_labels, epochs=20)

    # ── 4. Generate sample grids ──────────────────────────────────────────────
    # 4 variants per digit, digits 0-9
    device = next(best_model.parameters()).device
    labels_grid     = torch.arange(NUM_CLASSES).repeat_interleave(4).to(device)
    default_samples = default_model.generate(labels_grid).cpu()
    best_samples    = best_model.generate(labels_grid).cpu()

    save_image(default_samples, f"{OUTPUT_DIR}/samples_default_config.png", nrow=4, normalize=True)
    save_image(best_samples,    f"{OUTPUT_DIR}/samples_best_config.png",    nrow=4, normalize=True)

    # ── 5. Plots ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("Saving plots")
    print("=" * 50)

    plot_convergence(bo_best_so_far)
    plot_distribution(y_observed, bo_best_loss)
    plot_inference_comparison(default_samples, best_samples, bo_best_loss)
    plot_digit_showcase(best_model)
    plot_number_comparison(default_model, best_model)

    # ── 6. Summary ────────────────────────────────────────────────────────────
    summary = {
        "architecture": "Conditional CNN-VAE",
        "optimizer":    "GP + EI (Matern 5/2)",
        "default_config": DEFAULT_CONFIG,
        "bayesian_optimization": {
            "n_trials":     len(y_observed),
            "best_loss":    round(bo_best_loss, 4),
            "time_minutes": round(bo_time / 60, 2),
            "best_config":  bo_best_config,
        },
    }
    with open(f"{OUTPUT_DIR}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    rows = [{"trial": i + 1, "loss": v} for i, v in enumerate(y_observed)]
    pd.DataFrame(rows).to_csv(f"{OUTPUT_DIR}/all_trials.csv", index=False)

    # ── 7. Final report ───────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"  Bayesian Optim. | best loss: {bo_best_loss:.4f} | time: {bo_time/60:.1f} min")
    print(f"\nAll outputs saved to ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
