"""
inference.py — Digit / number generation and result visualisation.
"""

import math

import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torchvision.utils import save_image, make_grid

from dataset import DEVICE, NUM_CLASSES, OUTPUT_DIR
from model import ConditionalCNNVAE


# ── Generation ────────────────────────────────────────────────────────────────

def generate_digit(
    model: ConditionalCNNVAE,
    digit: int,
    n_samples: int = 8,
) -> torch.Tensor:
    """Generate n_samples images of a single digit."""
    labels = torch.full((n_samples,), digit, dtype=torch.long, device=DEVICE)
    return model.generate(labels).cpu()


def generate_number(
    model: ConditionalCNNVAE,
    number_str: str,
    n_variants: int = 1,
) -> torch.Tensor:
    """
    Generate a multi-digit number by concatenating individual digit images.
    Returns shape: (n_variants, 1, 28, 28 * len(number_str)).
    """
    digit_tensors = []
    for ch in number_str:
        labels  = torch.full((n_variants,), int(ch), dtype=torch.long, device=DEVICE)
        samples = model.generate(labels).cpu()
        digit_tensors.append(samples)
    return torch.cat(digit_tensors, dim=3)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_convergence(bo_best_so_far: list[float]) -> None:
    n = len(bo_best_so_far)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        range(1, n + 1), bo_best_so_far,
        color="#2ecc71", linewidth=2.5, marker="s", markersize=4,
        label="Bayesian Optimization (TPE)",
    )
    ax.set_xlabel("Кількість випробувань (trials)", fontsize=13)
    ax.set_ylabel("Найкращий ELBO loss (менше = краще)", fontsize=13)
    ax.set_title("Збіжність: GP Bayesian Optimization (Matern 5/2 + EI)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, n)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/convergence_plot.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_distribution(y_observed: list[float], bo_best_loss: float) -> None:
    finite_losses = [v for v in y_observed if math.isfinite(v)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(finite_losses, bins=15, alpha=0.6, color="#2ecc71", label="Bayesian Optimization")
    ax.axvline(bo_best_loss, color="#27ae60", linestyle="--", linewidth=2,
               label=f"BO best: {bo_best_loss:.2f}")
    ax.set_xlabel("ELBO loss", fontsize=13)
    ax.set_ylabel("Кількість випробувань", fontsize=13)
    ax.set_title("Розподіл результатів (CNN CVAE)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/distribution_plot.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_inference_comparison(
    default_samples: torch.Tensor,
    good_samples: torch.Tensor,
    bo_best_loss: float,
) -> None:
    fig = plt.figure(figsize=(14, 8))
    gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.1)

    pairs = [
        (default_samples, f"Default конфігурація\n(loss після тренування)", "#e74c3c"),
        (good_samples,    f"Найкраща BO конфігурація\n(loss={bo_best_loss:.1f})", "#2ecc71"),
    ]
    for col, (samples, title, color) in enumerate(pairs):
        ax       = fig.add_subplot(gs[col])
        grid_img = make_grid(samples, nrow=4, normalize=True, padding=2, pad_value=0.5)
        ax.imshow(grid_img.permute(1, 2, 0).numpy(), cmap="gray")
        ax.set_title(title, fontsize=14, fontweight="bold", color=color)
        ax.axis("off")
        for digit in range(NUM_CLASSES):
            ax.text(
                -0.02, (digit + 0.5) / NUM_CLASSES, str(digit),
                transform=ax.transAxes, fontsize=12, fontweight="bold",
                ha="right", va="center", color="black",
            )

    plt.suptitle("Conditional VAE: генерація цифр 0-9 за міткою", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/inference_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_digit_showcase(model: ConditionalCNNVAE, n_variants: int = 8) -> None:
    fig, axes = plt.subplots(NUM_CLASSES, 1, figsize=(10, 12))
    for digit in range(NUM_CLASSES):
        samples = generate_digit(model, digit, n_samples=n_variants)
        grid    = make_grid(samples, nrow=n_variants, normalize=True, padding=2)
        axes[digit].imshow(grid.permute(1, 2, 0).numpy(), cmap="gray")
        axes[digit].set_ylabel(str(digit), fontsize=18, fontweight="bold", rotation=0, labelpad=20)
        axes[digit].set_xticks([])
        axes[digit].set_yticks([])

    plt.suptitle(
        "Conditional CNN-VAE: 8 варіантів кожної цифри (модель після BO)",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/digit_generation_showcase.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_number_comparison(
    default_model: ConditionalCNNVAE,
    good_model: ConditionalCNNVAE,
    numbers: list[str] | None = None,
) -> None:
    if numbers is None:
        numbers = ["2006", "04", "12", "1234567890", "528"]

    fig, axes = plt.subplots(len(numbers), 2, figsize=(10, 8))

    pairs = [
        (default_model, "Default параметри", "#e74c3c"),
        (good_model,    "Найкращий BO",      "#2ecc71"),
    ]
    for row, number in enumerate(numbers):
        for col, (model, title, color) in enumerate(pairs):
            img  = generate_number(model, number, n_variants=1)
            grid = make_grid(img, nrow=1, normalize=True, padding=4)
            axes[row, col].imshow(grid.permute(1, 2, 0).numpy(), cmap="gray")
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(title, fontsize=14, fontweight="bold", color=color)
            if col == 0:
                axes[row, col].set_ylabel(f'"{number}"', fontsize=16,
                                          fontweight="bold", rotation=0, labelpad=40)

    plt.suptitle("Conditional VAE: генерація чисел", fontsize=15, fontweight="bold")
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/number_generation_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
