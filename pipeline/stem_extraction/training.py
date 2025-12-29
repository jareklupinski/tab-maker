"""Training utilities for bass separation models.

Includes:
- SDR loss and multi-resolution STFT loss
- Training loop with validation and checkpointing
- TTA (test-time augmentation) for inference
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import CHECKPOINTS_DIR


# --- Losses ---

def sdr_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Signal-to-Distortion Ratio loss (negative for minimization).
    
    Args:
        pred: (batch, channels, samples)
        target: (batch, channels, samples)
    
    Returns:
        Negative mean SDR across batch
    """
    noise = pred - target
    s_power = (target ** 2).sum(dim=-1).clamp(min=eps)
    n_power = (noise ** 2).sum(dim=-1).clamp(min=eps)
    sdr = 10 * torch.log10(s_power / n_power)
    return -sdr.mean()


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution STFT loss for audio quality."""
    
    def __init__(self, fft_sizes: list[int] = [512, 1024, 2048], hop_ratio: float = 0.25):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_ratio = hop_ratio
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Flatten to mono for STFT
        pred = pred.reshape(-1, pred.shape[-1])
        target = target.reshape(-1, target.shape[-1])
        
        total_loss = 0.0
        for fft_size in self.fft_sizes:
            hop = int(fft_size * self.hop_ratio)
            window = torch.hann_window(fft_size, device=pred.device)
            
            pred_spec = torch.stft(pred, fft_size, hop, window=window, return_complex=True)
            target_spec = torch.stft(target, fft_size, hop, window=window, return_complex=True)
            
            # Spectral convergence + log magnitude loss
            pred_mag = pred_spec.abs()
            target_mag = target_spec.abs()
            
            sc_loss = (target_mag - pred_mag).norm(dim=(1, 2)) / target_mag.norm(dim=(1, 2)).clamp(min=1e-8)
            mag_loss = F.l1_loss(torch.log(pred_mag + 1e-8), torch.log(target_mag + 1e-8))
            
            total_loss = total_loss + sc_loss.mean() + mag_loss
        
        return total_loss / len(self.fft_sizes)


class CombinedLoss(nn.Module):
    """Combined SDR + STFT loss."""
    
    def __init__(self, sdr_weight: float = 1.0, stft_weight: float = 0.5):
        super().__init__()
        self.sdr_weight = sdr_weight
        self.stft_weight = stft_weight
        self.stft_loss = MultiResolutionSTFTLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.sdr_weight * sdr_loss(pred, target)
        if self.stft_weight > 0:
            loss = loss + self.stft_weight * self.stft_loss(pred, target)
        return loss


# --- Training Loop ---

def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    device: str,
    grad_clip: float = 1.0,
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for batch in dataloader:
        mix = batch["mix"].to(device)
        bass = batch["bass"].to(device)
        
        optimizer.zero_grad()
        pred = model(mix)
        loss = loss_fn(pred, bass)
        loss.backward()
        
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    
    return {"loss": total_loss / max(n_batches, 1)}


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: Callable,
    device: str,
) -> dict:
    """Validate model."""
    model.eval()
    total_loss = 0.0
    total_sdr = 0.0
    n_batches = 0
    
    for batch in dataloader:
        mix = batch["mix"].to(device)
        bass = batch["bass"].to(device)
        
        pred = model(mix)
        loss = loss_fn(pred, bass)
        
        # Compute actual SDR for reporting
        sdr = -sdr_loss(pred, bass)
        
        total_loss += loss.item()
        total_sdr += sdr.item()
        n_batches += 1
    
    return {
        "loss": total_loss / max(n_batches, 1),
        "sdr": total_sdr / max(n_batches, 1),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    epochs: int = 100,
    lr: float = 1e-4,
    device: str = "cpu",
    checkpoint_dir: Path | None = None,
    log_interval: int = 1,
) -> dict:
    """Full training loop with checkpointing."""
    checkpoint_dir = checkpoint_dir or CHECKPOINTS_DIR / "custom"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = CombinedLoss()
    
    best_val_sdr = float("-inf")
    history = {"train_loss": [], "val_loss": [], "val_sdr": []}
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        train_metrics = train_epoch(model, train_loader, optimizer, loss_fn, device)
        history["train_loss"].append(train_metrics["loss"])
        
        val_metrics = {"loss": 0.0, "sdr": 0.0}
        if val_loader:
            val_metrics = validate(model, val_loader, loss_fn, device)
            history["val_loss"].append(val_metrics["loss"])
            history["val_sdr"].append(val_metrics["sdr"])
            
            if val_metrics["sdr"] > best_val_sdr:
                best_val_sdr = val_metrics["sdr"]
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "sdr": best_val_sdr,
                }, checkpoint_dir / "best.pt")
        
        scheduler.step()
        
        if epoch % log_interval == 0:
            elapsed = time.time() - t0
            print(f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) - "
                  f"train_loss: {train_metrics['loss']:.4f}, "
                  f"val_loss: {val_metrics['loss']:.4f}, "
                  f"val_sdr: {val_metrics['sdr']:.2f} dB")
        
        # Periodic checkpoint
        if epoch % 10 == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }, checkpoint_dir / f"epoch_{epoch}.pt")
    
    return history


# --- TTA ---

@torch.no_grad()
def tta_inference(
    model: nn.Module,
    mix: torch.Tensor,
    shifts: int = 2,
    flip_channels: bool = True,
) -> torch.Tensor:
    """Test-time augmentation via shifts and channel flips.
    
    Args:
        model: Separation model
        mix: (batch, channels, samples)
        shifts: Number of random shifts to average
        flip_channels: Whether to also flip L/R channels
    
    Returns:
        Averaged bass prediction
    """
    model.eval()
    preds = []
    n_samples = mix.shape[-1]
    
    # Original
    preds.append(model(mix))
    
    # Shifted versions
    for _ in range(shifts):
        shift = torch.randint(0, n_samples // 4, (1,)).item()
        shifted = torch.roll(mix, shift, dims=-1)
        pred = model(shifted)
        preds.append(torch.roll(pred, -shift, dims=-1))
    
    # Channel flip
    if flip_channels and mix.shape[1] == 2:
        flipped = mix.flip(dims=[1])
        pred = model(flipped)
        preds.append(pred.flip(dims=[1]))
    
    return torch.stack(preds).mean(dim=0)
