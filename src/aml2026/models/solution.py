"""A real, trainable solution: a 2D U-Net for mitral-valve segmentation.

This model is *video-only* at inference time (the test set provides no box): it
treats each frame as a grayscale image and learns to segment the mitral valve as
a semantic class from the annotated frames in the training videos.

Usage
-----
Train and save::

    python scripts/train.py --model aml2026.models.solution:MitralValveModel \
        --params '{"epochs": 60, "size": 256}' --output checkpoints/unet.pkl

Cross-validate::

    python scripts/validate.py --model aml2026.models.solution:MitralValveModel \
        --params '{"epochs": 30, "size": 256}' --folds 5

Generate a submission::

    python scripts/make_submission.py --load checkpoints/unet.pkl --output submissions/submission.csv

The class is also registered under the name ``unet`` (importing this module
registers it), so ``--model unet`` works too.

Requires ``torch``::

    uv pip install ".[train]"
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .base import BaseModel, register


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = 1, base: int = 32) -> None:
        super().__init__()
        self.enc1 = _DoubleConv(in_ch, base)
        self.enc2 = _DoubleConv(base, base * 2)
        self.enc3 = _DoubleConv(base * 2, base * 4)
        self.enc4 = _DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = _DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = _DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = _DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = _DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


@register("unet")
class MitralValveModel(BaseModel):
    """2D U-Net segmentation model for the mitral valve."""

    def __init__(
        self,
        size: int = 256,
        epochs: int = 50,
        batch_size: int = 8,
        lr: float = 1e-3,
        base: int = 32,
        threshold: float = 0.5,
        seed: int = 0,
        verbose: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.size = size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.base = base
        self.threshold = threshold
        self.seed = seed
        self.verbose = verbose
        self.device = _device()
        self.model = _UNet(in_ch=1, out_ch=1, base=base).to(self.device)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, train_items: list[dict[str, Any]]) -> "MitralValveModel":
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []

        for item in train_items:
            video = item["video"]
            label = item["label"]
            for frame in item["frames"]:
                xs.append(self._preprocess(video[:, :, frame]))
                ys.append(self._preprocess_mask(label[:, :, frame]))

        if not xs:
            raise ValueError("No labeled frames found in training data.")

        xs = torch.cat(xs, dim=0)
        ys = torch.cat(ys, dim=0)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        loader = DataLoader(TensorDataset(xs, ys), batch_size=self.batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.BCEWithLogitsLoss()

        self.model.train()
        for epoch in range(self.epochs):
            running = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                running += loss.item() * xb.size(0)
            if self.verbose and (epoch % 5 == 0 or epoch == self.epochs - 1):
                print(f"    epoch {epoch:3d}: loss {running / len(xs):.5f}")

        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        """Segment every frame; returns an ``(H, W, T)`` boolean mask."""
        h, w, t = video.shape
        mask = np.zeros((h, w, t), dtype=bool)

        self.model.eval()
        with torch.no_grad():
            for i in range(t):
                x = self._preprocess(video[:, :, i])  # (1, 1, size, size)
                logit = self.model(x)
                prob = torch.sigmoid(logit)
                prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)
                mask[:, :, i] = prob[0, 0].cpu().numpy() > self.threshold

        return mask

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _preprocess(self, frame: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frame.astype(np.float32) / 255.0)
        x = x[None, None, :, :]
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return x.to(self.device)

    def _preprocess_mask(self, mask: np.ndarray) -> torch.Tensor:
        y = torch.from_numpy(mask.astype(np.float32))
        y = y[None, None, :, :]
        y = F.interpolate(y, size=(self.size, self.size), mode="nearest")
        return y.to(self.device)
