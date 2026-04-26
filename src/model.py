"""
model.py — Conditional CNN-VAE architecture and ELBO loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import DEVICE, NUM_CLASSES


class ConditionalCNNVAE(nn.Module):
    """
    Conditional Convolutional VAE for MNIST.

    Encoder : image (+ one-hot label as extra channels) → mu, logvar
    Decoder : z (+ one-hot label) → reconstructed image

    Hyperparameters:
        latent_dim    – latent space size
        base_channels – base channel count for conv layers
        dropout       – spatial dropout rate
    """

    def __init__(self, latent_dim: int, base_channels: int, dropout: float):
        super().__init__()
        self.latent_dim = latent_dim
        c = base_channels

        # Encoder: 28×28 → 14×14 → 7×7
        # Input channels = 1 (image) + NUM_CLASSES (one-hot label)
        self.encoder = nn.Sequential(
            nn.Conv2d(1 + NUM_CLASSES, c, kernel_size=3, stride=2, padding=1),   # 14×14
            nn.BatchNorm2d(c),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout),

            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),             # 7×7
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout),

            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=1, padding=1),         # 7×7
            nn.BatchNorm2d(c * 4),
            nn.LeakyReLU(0.2),
        )

        self.flatten_dim = c * 4 * 7 * 7
        self.fc_mu     = nn.Linear(self.flatten_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_dim)

        # Decoder: (z + label) → 7×7 → 14×14 → 28×28
        self.fc_decode = nn.Linear(latent_dim + NUM_CLASSES, self.flatten_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=3, stride=1, padding=1),  # 7×7
            nn.BatchNorm2d(c * 2),
            nn.LeakyReLU(0.2),

            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),      # 14×14
            nn.BatchNorm2d(c),
            nn.LeakyReLU(0.2),

            nn.ConvTranspose2d(c, 1, kernel_size=4, stride=2, padding=1),          # 28×28
            nn.Sigmoid(),
        )

        self.base_channels = c

    # ── helpers ──────────────────────────────────────────────────────────────

    def label_to_onehot(self, labels: torch.Tensor) -> torch.Tensor:
        return F.one_hot(labels, num_classes=NUM_CLASSES).float()

    # ── forward components ────────────────────────────────────────────────────

    def encode(self, x: torch.Tensor, labels: torch.Tensor):
        onehot         = self.label_to_onehot(labels)
        onehot_spatial = onehot.unsqueeze(2).unsqueeze(3).expand(-1, -1, x.size(2), x.size(3))
        x_cond = torch.cat([x, onehot_spatial], dim=1)

        h = self.encoder(x_cond)
        h = h.view(h.size(0), -1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        onehot = self.label_to_onehot(labels)
        z_cond = torch.cat([z, onehot], dim=1)
        h = self.fc_decode(z_cond)
        h = h.view(-1, self.base_channels * 4, 7, 7)
        return self.decoder(h)

    def forward(self, x: torch.Tensor, labels: torch.Tensor):
        mu, logvar = self.encode(x, labels)
        z     = self.reparameterize(mu, logvar)
        recon = self.decode(z, labels)
        return recon, mu, logvar

    def generate(self, labels: torch.Tensor) -> torch.Tensor:
        """Sample z ~ N(0,1) and decode to produce images for the given labels."""
        self.eval()
        with torch.no_grad():
            z = torch.randn(labels.size(0), self.latent_dim).to(DEVICE)
            return self.decode(z, labels)


# ── Loss ─────────────────────────────────────────────────────────────────────

def elbo_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """β-VAE ELBO: BCE reconstruction + β·KL divergence, averaged over batch."""
    recon_x   = torch.clamp(recon_x, 1e-7, 1 - 1e-7)
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction="sum")
    kl_loss    = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon_loss + beta * kl_loss) / x.size(0)
