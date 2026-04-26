"""
training.py — Hyperparameter search space, Bayesian optimisation (GP + EI),
              and model training utilities.
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from scipy.stats import norm as sp_norm

from dataset import DEVICE, SEED, NUM_CLASSES, EPOCHS_PER_TRIAL, N_TRIALS_BO
from model import ConditionalCNNVAE, elbo_loss

# ── Search space ──────────────────────────────────────────────────────────────

BOUNDS = {
    "lr":            ("log",   1e-4, 1e-3),
    "latent_dim":    ("int",   32,   128),
    "base_channels": ("int",   32,   64),
    "batch_size":    ("int",   128,  256),
    "dropout":       ("float", 0.0,  0.2),
    "beta":          ("float", 0.8,  1.2),
}
PARAM_NAMES = list(BOUNDS.keys())
N_DIMS = len(PARAM_NAMES)

_BASE_CHANNELS_VALS = [16, 32, 48, 64]
_BATCH_SIZE_VALS    = [128, 256]

DEFAULT_CONFIG = {
    "lr":            0.001,
    "latent_dim":    16,
    "base_channels": 16,
    "batch_size":    128,
    "dropout":       0.2,
    "beta":          0.5,
}


# ── Config encoding / decoding ────────────────────────────────────────────────

def encode_config(config: dict) -> np.ndarray:
    """Map a config dict to a [0, 1]^N_DIMS vector for the GP."""
    x = np.zeros(N_DIMS)
    for i, name in enumerate(PARAM_NAMES):
        kind, lo, hi = BOUNDS[name]
        v = config[name]
        if kind == "log":
            x[i] = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            x[i] = (v - lo) / (hi - lo)
    return np.clip(x, 0, 1)


def decode_config(x: np.ndarray) -> dict:
    """Map a [0, 1]^N_DIMS vector back to a config dict."""
    config = {}
    for i, name in enumerate(PARAM_NAMES):
        kind, lo, hi = BOUNDS[name]
        v = float(np.clip(x[i], 0, 1))
        if kind == "log":
            config[name] = float(np.exp(v * (np.log(hi) - np.log(lo)) + np.log(lo)))
        elif kind == "int":
            config[name] = int(round(v * (hi - lo) + lo))
        else:
            config[name] = float(v * (hi - lo) + lo)

    # Snap to allowed discrete values
    config["base_channels"] = min(_BASE_CHANNELS_VALS, key=lambda c: abs(c - config["base_channels"]))
    config["batch_size"]    = min(_BATCH_SIZE_VALS,    key=lambda c: abs(c - config["batch_size"]))
    return config


def sample_random_config() -> dict:
    return decode_config(np.random.uniform(0, 1, size=N_DIMS))


# ── Bayesian optimisation helpers ─────────────────────────────────────────────

def expected_improvement(
    X_cand: np.ndarray,
    gp: GaussianProcessRegressor,
    y_best: float,
    xi: float = 0.01,
) -> np.ndarray:
    mu, sigma = gp.predict(X_cand, return_std=True)
    mu, sigma = mu.ravel(), sigma.ravel()
    Z  = (y_best - mu - xi) / (sigma + 1e-9)
    EI = (y_best - mu - xi) * sp_norm.cdf(Z) + sigma * sp_norm.pdf(Z)
    EI[sigma < 1e-10] = 0.0
    return EI


def next_point_gp(
    gp: GaussianProcessRegressor,
    y_best: float,
    n_candidates: int = 10_000,
) -> np.ndarray:
    X_cand = np.random.uniform(0, 1, size=(n_candidates, N_DIMS))
    ei = expected_improvement(X_cand, gp, y_best)
    return X_cand[np.argmax(ei)]


# ── Training helpers ──────────────────────────────────────────────────────────

def train_and_evaluate(
    config: dict,
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    val_data: torch.Tensor,
    val_labels: torch.Tensor,
) -> float:
    """Train a model for EPOCHS_PER_TRIAL epochs and return the generation MSE loss."""
    lr, latent_dim, base_channels, batch_size, dropout, beta = (
        config["lr"], config["latent_dim"], config["base_channels"],
        config["batch_size"], config["dropout"], config["beta"],
    )

    try:
        model = ConditionalCNNVAE(latent_dim, base_channels, dropout).to(DEVICE)
    except Exception:
        return float("inf")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train   = train_data.size(0)

    model.train()
    for _ in range(EPOCHS_PER_TRIAL):
        perm = torch.randperm(n_train, device=DEVICE)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            x, y = train_data[idx], train_labels[idx]
            optimizer.zero_grad()
            recon, mu, logvar = model(x, y)
            loss = elbo_loss(recon, x, mu, logvar, beta)
            if not torch.isfinite(loss):
                return float("inf")
            loss.backward()
            optimizer.step()

    # Evaluate generation quality: sample z ~ N(0,1) per class, compare to real images
    N_SAMPLES = 200
    model.eval()
    val_gen_loss = 0.0
    with torch.no_grad():
        for digit in range(NUM_CLASSES):
            z      = torch.randn(N_SAMPLES, latent_dim).to(DEVICE)
            labels = torch.full((N_SAMPLES,), digit, dtype=torch.long, device=DEVICE)
            generated = model.decode(z, labels)

            mask = val_labels == digit
            real = val_data[mask][:N_SAMPLES]
            if real.size(0) < N_SAMPLES:
                real = real.repeat((N_SAMPLES // real.size(0)) + 1, 1, 1, 1)[:N_SAMPLES]

            val_gen_loss += F.mse_loss(generated, real).item()

    result = val_gen_loss / NUM_CLASSES
    return result if math.isfinite(result) else float("inf")


def train_final_model(
    config: dict,
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    epochs: int = 20,
) -> ConditionalCNNVAE:
    """Full training run with more epochs for the final model."""
    model     = ConditionalCNNVAE(config["latent_dim"], config["base_channels"], config["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    n_train   = train_data.size(0)
    bs        = config["batch_size"]

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train, device=DEVICE)
        for i in range(0, n_train, bs):
            idx = perm[i : i + bs]
            x, y = train_data[idx], train_labels[idx]
            optimizer.zero_grad()
            recon, mu, logvar = model(x, y)
            loss = elbo_loss(recon, x, mu, logvar, config["beta"])
            loss.backward()
            optimizer.step()

    return model


# ── Main BO loop ──────────────────────────────────────────────────────────────

def run_bayesian_optimization(
    train_data: torch.Tensor,
    train_labels: torch.Tensor,
    val_data: torch.Tensor,
    val_labels: torch.Tensor,
    n_initial: int = 1,
):
    """
    Run GP + EI Bayesian optimisation.

    Returns:
        bo_best_config  – best hyperparameter dict found
        bo_best_loss    – corresponding generation loss
        bo_best_so_far  – list of best losses after each trial (for convergence plot)
        y_observed      – all observed losses
        bo_time         – wall-clock seconds
    """
    print("\n" + "=" * 50)
    print("Bayesian Optimisation (GP + Expected Improvement)")
    print("=" * 50)

    X_observed: list[np.ndarray] = []
    y_observed: list[float]      = []
    bo_best_so_far: list[float]  = []
    bo_best       = float("inf")
    bo_best_config: dict | None  = None

    gp = GaussianProcessRegressor(
        kernel=Matern(nu=2.5),
        normalize_y=True,
        n_restarts_optimizer=3,
        random_state=SEED,
    )

    start = time.time()

    print(f"  Phase 1: {n_initial} random initial points...")
    for i in range(n_initial):
        config = sample_random_config()
        loss   = train_and_evaluate(config, train_data, train_labels, val_data, val_labels)
        X_observed.append(encode_config(config))
        y_observed.append(loss)
        if loss < bo_best:
            bo_best        = loss
            bo_best_config = config.copy()
        bo_best_so_far.append(bo_best)
        print(f"  Init {i+1:2d}/{n_initial} | loss={loss:.4f} | best={bo_best:.4f}")

    print(f"\n  Phase 2: GP optimisation ({N_TRIALS_BO - n_initial} trials)...")
    for trial in range(n_initial, N_TRIALS_BO):
        gp.fit(np.array(X_observed), np.array(y_observed))
        x_new  = next_point_gp(gp, bo_best)
        config = decode_config(x_new)
        loss   = train_and_evaluate(config, train_data, train_labels, val_data, val_labels)
        X_observed.append(x_new)
        y_observed.append(loss)
        if loss < bo_best:
            bo_best        = loss
            bo_best_config = config.copy()
        bo_best_so_far.append(bo_best)
        print(f"  Trial {trial+1:2d}/{N_TRIALS_BO} | loss={loss:.4f} | best={bo_best:.4f}")

    bo_time = time.time() - start
    print(f"\nBO done in {bo_time/60:.1f} min. Best loss: {bo_best:.4f}")

    return bo_best_config, bo_best, bo_best_so_far, y_observed, bo_time
