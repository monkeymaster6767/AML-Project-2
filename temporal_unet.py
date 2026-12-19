"""2.5D temporal U-Net: predict the central frame mask from three frames.
Use augment=True for shared spatial and intensity augmentation.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .base import BaseModel, load_model, register


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


_AMATEUR_CACHE: dict[str, list[dict[str, Any]]] = {}


def _load_amateur_items() -> list[dict[str, Any]]:
    """Load (and cache) the amateur training videos for pretraining."""
    from ..config import TRAIN_PKL, data_dir
    from ..data import filter_by_dataset, load_train

    path = str(data_dir() / TRAIN_PKL)
    if path not in _AMATEUR_CACHE:
        _AMATEUR_CACHE[path] = filter_by_dataset(load_train(path), ["amateur"])
    return _AMATEUR_CACHE[path]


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


@register("temporal_unet")
class TemporalUNet(BaseModel):
    """2.5D U-Net segmentation model for the mitral valve."""

    def __init__(
        self,
        size: int = 256,
        epochs: int = 50,
        batch_size: int = 8,
        lr: float = 1e-4,
        base: int = 32,
        threshold: float = 0.5,
        seed: int = 0,
        verbose: bool = True,
        motion: bool = False,
        loss: str = "bce",
        alpha: float = 0.7,
        beta: float = 0.3,
        smooth: float = 1.0,
        loss_weight: float = 1.0,
        clip_grad: float = 0.0,
        pos_weight: float = 1.0,
        norm: str = "percentile",
        pretrain_amateur: bool = False,
        pretrain_epochs: int = 20,
        pretrain_lr: float = 1e-3,
        pretrained_path: str | None = None,
        crop: bool = False,
        crop_margin: float = 0.4,
        augment: bool = False,
        temporal_stride: int = 1,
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
        self.motion = motion
        self.loss = loss
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.loss_weight = loss_weight
        self.clip_grad = clip_grad
        self.pos_weight = pos_weight
        self.norm = norm
        self.pretrain_amateur = pretrain_amateur
        self.pretrain_epochs = pretrain_epochs
        self.pretrain_lr = pretrain_lr
        self.pretrained_path = pretrained_path
        self.crop = crop
        self.crop_margin = crop_margin
        self.device = _device()
        self.augment = augment
        if not isinstance(temporal_stride, int) or temporal_stride < 1:
            raise ValueError("temporal_stride must be a positive integer")
        self.temporal_stride = temporal_stride
        in_ch = 4 if motion else 3
        torch.manual_seed(seed)
        self.model = _UNet(in_ch=in_ch, out_ch=1, base=base).to(self.device)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, train_items: list[dict[str, Any]]) -> "TemporalUNet":
        if self.pretrained_path:
            if self.verbose:
                print(f"    [load] pretrained weights from {self.pretrained_path}")
            self._load_pretrained(self.pretrained_path)
        elif self.pretrain_amateur:
            if self.verbose:
                print(f"    [pretrain] amateur videos ({self.pretrain_epochs} epochs)...")
            self._train(_load_amateur_items(), self.pretrain_epochs, lr=self.pretrain_lr)
        self._train(train_items, self.epochs, lr=self.lr)
        return self

    def _load_pretrained(self, path: str) -> None:
        pretrained = load_model(path)
        self.model.load_state_dict(pretrained.model.to(self.device).state_dict())

    def _build_xy(
        self, items: list[dict[str, Any]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for item in items:
            video = item["video"]
            label = item["label"]
            h, w = video.shape[:2]
            med, clip = self._motion_context(video) if self.motion else (None, None)
            for frame in item["frames"]:
                f = self._temporal_frames(video, frame)
                lab = label[:, :, frame]
                med_crop = med
                if self.crop:
                    bounds = self._crop_bounds(lab, h, w)
                    if bounds is not None:
                        y0, y1, x0, x1 = bounds
                        f = f[y0:y1, x0:x1]
                        lab = lab[y0:y1, x0:x1]
                        if self.motion:
                            med_crop = med[y0:y1, x0:x1]
                xs.append(self._preprocess(f, med_crop, clip))
                ys.append(self._preprocess_mask(lab))
        if not xs:
            raise ValueError("No labeled frames found in training data.")
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)
    
    def _augment_batch(self, xb, yb):
        """
        Apply random spatial and intensity augmentations.

        Spatial transformations are applied identically to images
        and segmentation masks. Intensity transformations are
        applied only to images.
        """
        batch_size = xb.shape[0]
        device = xb.device
        dtype = xb.dtype

        # Random rotation: +/- 10 degrees
        angles = (
            torch.rand(batch_size, device=device) * 2 - 1
        ) * (np.pi / 18)

        # Random scaling: 0.9 to 1.1
        scales = 0.9 + 0.2 * torch.rand(
            batch_size, device=device
        )

        # Random translation: +/- 5% of image dimensions
        tx = (
            torch.rand(batch_size, device=device) * 2 - 1
        ) * 0.1

        ty = (
            torch.rand(batch_size, device=device) * 2 - 1
        ) * 0.1

        # Construct affine transformation matrices
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)

        theta = torch.zeros(
            batch_size, 2, 3,
            device=device, dtype=dtype
        )

        theta[:, 0, 0] = scales * cos_a
        theta[:, 0, 1] = -scales * sin_a
        theta[:, 1, 0] = scales * sin_a
        theta[:, 1, 1] = scales * cos_a
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty

        # Generate a shared spatial sampling grid
        grid = F.affine_grid(
            theta,
            xb.size(),
            align_corners=False
        )

        # Transform images using bilinear interpolation
        xb = F.grid_sample(
            xb,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False
        )

        # Transform masks using nearest-neighbour interpolation
        yb = F.grid_sample(
            yb,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False
        )

        # Random brightness adjustment: +/- 0.1
        brightness = (
            torch.rand(batch_size, 1, 1, 1, device=device)
            * 2 - 1
        ) * 0.1

        # Random contrast adjustment: 0.9 to 1.1
        contrast = 0.9 + 0.2 * torch.rand(
            batch_size, 1, 1, 1, device=device
        )

        # Apply intensity augmentation to three grayscale channels together
        image = xb[:, :3]
        mean = image.mean(dim=(1, 2, 3), keepdim=True)

        image = (image - mean) * contrast + mean
        image = image + brightness

        # Preserve the range of percentile-normalized images
        if self.norm != "standardize":
            image = torch.clamp(image, 0.0, 1.0)

        # Preserve any additional motion channels
        xb = torch.cat([image, xb[:, 3:]], dim=1)

        return xb, yb

    def _train(
        self,
        items: list[dict[str, Any]],
        epochs: int,
        lr: float | None = None,
    ) -> "TemporalUNet":
        xs, ys = self._build_xy(items)

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        gen = torch.Generator()
        gen.manual_seed(self.seed)

        loader = DataLoader(
            TensorDataset(xs, ys),
            batch_size=self.batch_size,
            shuffle=True,
            generator=gen,
        )

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr if lr is None else lr
        )

        self.model.train()

        for epoch in range(epochs):
            running = 0.0

            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)

                # Apply random data augmentation
                if self.augment:
                    xb, yb = self._augment_batch(xb, yb)

                optimizer.zero_grad()

                loss = self._criterion(
                    self.model(xb), yb
                )

                loss.backward()

                if self.clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.clip_grad
                    )

                optimizer.step()

                running += loss.item() * xb.size(0)

            if self.verbose and (
                epoch % 5 == 0 or epoch == epochs - 1
            ):
                print(
                    f"    epoch {epoch:3d}: "
                    f"loss {running / xs.shape[0]:.5f}"
                )

        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def predict(self, video: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
        """Segment every frame; returns an ``(H, W, T)`` boolean mask.

        With ``crop`` enabled this is a coarse-to-fine pass: a full-frame
        (coarse) prediction localizes the valve, then the model re-runs on a
        margin-padded crop (fine) for higher effective resolution. If no region
        is found, it falls back to the coarse full-frame mask.
        """
        h, w, t = video.shape
        mask = np.zeros((h, w, t), dtype=bool)
        med, clip = self._motion_context(video) if self.motion else (None, None)

        self.model.eval()
        with torch.no_grad():
            for i in range(t):
                frame = self._temporal_frames(video, i)
                coarse = self._predict_frame(frame, med, clip, h, w)

                if not self.crop:
                    mask[:, :, i] = coarse > self.threshold
                    continue

                bounds = self._crop_bounds(coarse > self.threshold, h, w)
                if bounds is None:
                    mask[:, :, i] = coarse > self.threshold
                    continue

                y0, y1, x0, x1 = bounds
                crop = frame[y0:y1, x0:x1]
                med_crop = med[y0:y1, x0:x1] if self.motion else None
                fine = self._predict_frame(crop, med_crop, clip, y1 - y0, x1 - x0)

                prob = coarse
                prob[y0:y1, x0:x1] = fine
                mask[:, :, i] = prob > self.threshold

        return mask

    def _predict_frame(
        self,
        frame: np.ndarray,
        med: np.ndarray | None,
        clip: float | None,
        h: int,
        w: int,
    ) -> np.ndarray:

        x = self._preprocess(frame, med, clip)

        prob = torch.sigmoid(self.model(x))

        if getattr(self, "tta", False):

            total = prob.clone()
            weight = torch.ones_like(prob)

            transforms = [
                (-5, 1.0),
                (5, 1.0),
                (0, 0.95),
                (0, 1.05)
            ]

            for angle, scale in transforms:

                a = np.deg2rad(angle)
                c, sn = np.cos(a), np.sin(a)

                matrix = x.new_tensor([
                    [scale*c, -scale*sn, 0],
                    [scale*sn, scale*c, 0]
                ])[None]

                inverse = x.new_tensor([
                    [c/scale, sn/scale, 0],
                    [-sn/scale, c/scale, 0]
                ])[None]

                grid = F.affine_grid(
                    matrix, x.shape,
                    align_corners=False
                )

                transformed = F.grid_sample(
                    x, grid,
                    align_corners=False
                )

                pred = torch.sigmoid(
                    self.model(transformed)
                )

                back = F.affine_grid(
                    inverse, pred.shape,
                    align_corners=False
                )

                valid = F.grid_sample(
                    torch.ones_like(prob),
                    grid,
                    align_corners=False
                )

                total += F.grid_sample(
                    pred * valid,
                    back,
                    align_corners=False
                )

                weight += F.grid_sample(
                    valid,
                    back,
                    align_corners=False
                )

            prob = total / weight

        new_h, new_w, top, _, left, _ = \
            self._pad_params(h, w)

        prob = prob[
            :, :,
            top:top + new_h,
            left:left + new_w
        ]

        prob = F.interpolate(
            prob,
            size=(h, w),
            mode="bilinear",
            align_corners=False
        )

        return prob[0, 0].cpu().numpy()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _crop_bounds(self, mask: np.ndarray, h: int, w: int) -> tuple[int, int, int, int] | None:
        """Bounding box of ``mask`` expanded by ``crop_margin``, clipped to (h, w).

        Returns ``(y0, y1, x0, x1)`` as slice bounds, or ``None`` if empty.
        """
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        my = int((y1 - y0 + 1) * self.crop_margin)
        mx = int((x1 - x0 + 1) * self.crop_margin)
        y0 = max(0, y0 - my)
        y1 = min(h - 1, y1 + my)
        x0 = max(0, x0 - mx)
        x1 = min(w - 1, x1 + mx)
        return y0, y1 + 1, x0, x1 + 1

    def _pad_params(self, h: int, w: int) -> tuple[int, int, int, int, int, int]:
        """Resize-to-fit + pad-to-square transform params for a frame of shape (h, w).

        Resizes so the long side equals ``self.size`` (preserving aspect ratio),
        then pads the short side to ``self.size`` with zeros (black = background).
        Returns ``(new_h, new_w, top, bottom, left, right)``.
        """
        scale = self.size / max(h, w)
        new_h = int(round(h * scale))
        new_w = int(round(w * scale))
        pad_h = self.size - new_h
        pad_w = self.size - new_w
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return new_h, new_w, top, bottom, left, right

    def _resize_pad(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        _, _, h, w = x.shape
        new_h, new_w, top, bottom, left, right = self._pad_params(h, w)
        if mode == "nearest":
            x = F.interpolate(x, size=(new_h, new_w), mode="nearest")
        else:
            x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
        return F.pad(x, (left, right, top, bottom), value=0.0)

    def _temporal_frames(self, video: np.ndarray, index: int) -> np.ndarray:
        """Return (H, W, 3) frames, repeating endpoints at boundaries."""
        indices = np.clip(
            [index - self.temporal_stride, index, index + self.temporal_stride],
            0, video.shape[2] - 1,
        )
        return video[:, :, indices]

    def _preprocess(self, frame: np.ndarray, med: np.ndarray | None = None,
                    clip: float | None = None) -> torch.Tensor:
        """Normalize each temporal frame and optionally append center motion."""
        channels = [self._normalize(frame[:, :, i]) for i in range(3)]
        if self.motion:
            m = np.abs(frame[:, :, 1].astype(np.float32) - med)
            channels.append(np.clip(m / clip, 0.0, 1.0))
        x = torch.from_numpy(np.stack(channels).astype(np.float32))[None]
        return self._resize_pad(x, mode="bilinear").to(self.device)

    def _normalize(self, frame: np.ndarray) -> np.ndarray:
        """Per-frame intensity normalization.

        ``percentile`` (default) clips to the 0.5–99.5 percentile range and scales
        to [0, 1]; ``standardize`` applies z-scoring; ``none`` is a fixed /255.
        """
        x = frame.astype(np.float32)
        if self.norm == "standardize":
            mean = x.mean()
            std = x.std() + 1e-6
            return (x - mean) / std
        if self.norm == "percentile":
            lo = np.percentile(x, 0.5)
            hi = np.percentile(x, 99.5)
            return np.clip((x - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        return x / 255.0

    def _motion_context(self, video: np.ndarray) -> tuple[np.ndarray, float]:
        """Per-pixel temporal median background + motion-clip value.

        ``motion = |frame - median|``; ``clip`` is the 99.5th percentile of
        motion over the whole video, used to normalize the motion channel.
        """
        v = video.astype(np.float32)
        med = np.median(v, axis=-1)
        motion = np.abs(v - med[..., None])
        clip = float(np.percentile(motion, 99.5))
        clip = max(clip, 1e-3)
        return med, clip

    def _preprocess_mask(self, mask: np.ndarray) -> torch.Tensor:
        y = torch.from_numpy(mask.astype(np.float32))
        y = y[None, None, :, :]
        y = self._resize_pad(y, mode="nearest")
        return y.to(self.device)

    def _criterion(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Loss dispatch.

        ``bce`` is the original. ``dice`` / ``tversky`` directly optimize IoU-like
        overlap; ``tversky`` with ``alpha > beta`` up-weights false negatives to
        counteract under-segmentation. ``bce_dice`` / ``bce_tversky`` combine BCE
        (stable gradients) with the overlap term. ``pos_weight`` re-weights the
        positive class in the BCE term (``bce`` / combined losses).
        """
        if self.loss == "bce":
            return self._bce(logits, target)

        prob = torch.sigmoid(logits).view(-1)
        t = target.view(-1)
        tp = (prob * t).sum()
        fp = (prob * (1 - t)).sum()
        fn = ((1 - prob) * t).sum()

        if self.loss == "dice":
            dice = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
            return 1.0 - dice
        if self.loss == "tversky":
            tv = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
            return 1.0 - tv
        if self.loss == "bce_dice":
            dice = (2 * tp + self.smooth) / (2 * tp + fp + fn + self.smooth)
            return self._bce(logits, target) + self.loss_weight * (1.0 - dice)
        if self.loss == "bce_tversky":
            tv = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
            return self._bce(logits, target) + self.loss_weight * (1.0 - tv)
        raise ValueError(f"Unknown loss '{self.loss}'")

    def _bce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pos_weight = torch.as_tensor(self.pos_weight, dtype=logits.dtype, device=logits.device)
        return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
