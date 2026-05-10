"""
inference.py — CellViT Inference Module
========================================
Standalone inference pipeline for CellViT trained on PanNuke.

Usage (command-line):
    python inference.py --checkpoint checkpoints/assignment2_improved_best_model_fold3.pth --data_dir data\pannuke --fold 1 --split test --output_dir outputs/inference --n_vis 4

Usage (Python API):
    from inference import CellViTInference
    runner = CellViTInference(checkpoint_path="checkpoints/assignment2_improved_best_model_fold3.pth")
    results = runner.run(images)          # list of (H,W,3) uint8 arrays
    runner.visualize(images, results)
"""

import os
import gc
import math
import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from scipy.ndimage import binary_fill_holes
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm

import utils.transport
import utils.session
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Constants / Class Info
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["Background", "Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
CELL_CLASSES = CLASS_NAMES[1:]  # 5 cell types (indices 1-5)
NUM_CLASSES = 6
NUM_CELL_TYPES = 5

CLASS_COLORS = {
    1: (255, 0,   0),    # Neoplastic   — red
    2: (0,   0, 255),    # Inflammatory — blue
    3: (255, 165, 0),    # Connective   — orange
    4: (128, 128, 128),  # Dead         — grey
    5: (0, 255,   0),    # Epithelial   — green
}

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────────────────────────────────────
# Macenko Stain Normalizer
# ─────────────────────────────────────────────────────────────────────────────
class MacenkoNormalizer:
    """Macenko H&E stain normalization (same as training)."""

    def __init__(self):
        self.HERef   = np.array([[0.5626, 0.2159],
                                  [0.7201, 0.8012],
                                  [0.4062, 0.5581]])
        self.maxCRef = np.array([1.9705, 1.0308])
        self.Io    = 240
        self.alpha = 1
        self.beta  = 0.15

    def transform(self, image: np.ndarray) -> np.ndarray:
        try:
            h, w, _ = image.shape
            img = image.reshape(-1, 3).astype(np.float64)
            img = np.maximum(img, 1)
            OD  = -np.log(img / self.Io)
            ODhat = OD[~np.any(OD < self.beta, axis=1)]
            if ODhat.shape[0] < 10:
                return image
            _, V = np.linalg.eigh(np.cov(ODhat.T))
            V = V[:, [2, 1]]
            That = ODhat @ V
            phi  = np.arctan2(That[:, 1], That[:, 0])
            vMin = V @ np.array([np.cos(np.percentile(phi, self.alpha)),
                                  np.sin(np.percentile(phi, self.alpha))])
            vMax = V @ np.array([np.cos(np.percentile(phi, 100 - self.alpha)),
                                  np.sin(np.percentile(phi, 100 - self.alpha))])
            HE = np.array([vMin, vMax]).T
            if HE[0, 0] < HE[0, 1]:
                HE = HE[:, [1, 0]]
            HE = HE / np.linalg.norm(HE, axis=0)
            Y  = OD.reshape(-1, 3)
            C  = np.linalg.lstsq(HE, Y.T, rcond=None)[0]
            maxC = np.array([np.percentile(C[0, :], 99),
                              np.percentile(C[1, :], 99)])
            C   = C * (self.maxCRef / maxC)[:, None]
            Inorm = self.Io * np.exp(-self.HERef @ C)
            return np.clip(Inorm, 0, 255).T.reshape(h, w, 3).astype(np.uint8)
        except Exception:
            return image


# ─────────────────────────────────────────────────────────────────────────────
# Model Architecture (identical to notebook)
# ─────────────────────────────────────────────────────────────────────────────
class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
        self.conv1 = ConvBnRelu(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBnRelu(out_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class TaskDecoder(nn.Module):
    def __init__(self, encoder_channels: List[int], decoder_channels: List[int],
                 out_channels: int, img_size: int = 256):
        super().__init__()
        self.img_size = img_size
        enc_chs = encoder_channels[::-1]
        self.bottleneck = ConvBnRelu(enc_chs[0], decoder_channels[0])
        self.blocks = nn.ModuleList()
        curr_ch = decoder_channels[0]
        for i in range(len(decoder_channels) - 1):
            skip_ch = enc_chs[i + 1] if (i + 1) < len(enc_chs) else 0
            next_ch = decoder_channels[i + 1]
            self.blocks.append(DecoderBlock(curr_ch, skip_ch, next_ch))
            curr_ch = next_ch
        self.output_head = nn.Sequential(
            nn.Conv2d(curr_ch, curr_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(curr_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(curr_ch, out_channels, 1),
        )

    def forward(self, encoder_features):
        feats = encoder_features[::-1]
        x = self.bottleneck(feats[0])
        for i, block in enumerate(self.blocks):
            skip = feats[i + 1] if (i + 1) < len(feats) else None
            x = block(x, skip)
        x = F.interpolate(x, size=(self.img_size, self.img_size),
                          mode="bilinear", align_corners=False)
        return self.output_head(x)


class ViTEncoder(nn.Module):
    def __init__(self, model_name: str = "vit_base_patch16_224",
                 pretrained: bool = False, img_size: int = 256):
        super().__init__()
        self.vit = timm.create_model(
            model_name, pretrained=pretrained,
            img_size=img_size, num_classes=0,
            global_pool="", dynamic_img_size=True,
        )
        self.embed_dim  = self.vit.embed_dim
        self.num_blocks = len(self.vit.blocks)
        self.extraction_layers = [
            self.num_blocks // 4 - 1,
            self.num_blocks // 2 - 1,
            3 * self.num_blocks // 4 - 1,
            self.num_blocks - 1,
        ]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        B, C, H, W = x.shape
        x = self.vit.patch_embed(x)
        x = self.vit._pos_embed(x)
        x = self.vit.patch_drop(x)
        x = self.vit.norm_pre(x)
        features = []
        for i, block in enumerate(self.vit.blocks):
            x = block(x)
            if i in self.extraction_layers:
                feat = x[:, 1:, :]
                grid_size = int(math.sqrt(feat.shape[1]))
                feat = feat.transpose(1, 2).reshape(B, self.embed_dim, grid_size, grid_size)
                features.append(feat)
        return features


class CellViT(nn.Module):
    def __init__(self, encoder_name: str = "vit_base_patch16_224",
                 pretrained: bool = False, num_classes: int = 6,
                 decoder_channels: List[int] = None, img_size: int = 256):
        super().__init__()
        decoder_channels = decoder_channels or [512, 256, 128, 64]
        self.encoder = ViTEncoder(encoder_name, pretrained, img_size)

        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            feats = self.encoder(dummy)
            encoder_channels = [f.shape[1] for f in feats]
        self.train()

        self.seg_decoder   = TaskDecoder(encoder_channels, decoder_channels, 2, img_size)
        self.hover_decoder = TaskDecoder(encoder_channels, decoder_channels, 2, img_size)
        self.cls_decoder   = TaskDecoder(encoder_channels, decoder_channels, num_classes, img_size)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        enc = self.encoder(x)
        return {
            "seg":   self.seg_decoder(enc),
            "hover": self.hover_decoder(enc),
            "cls":   self.cls_decoder(enc),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing (identical to notebook)
# ─────────────────────────────────────────────────────────────────────────────
def post_process_predictions(
    seg_pred: np.ndarray,
    hover_pred: np.ndarray,
    cls_pred: np.ndarray,
    seg_threshold: float = 0.5,
    small_obj_threshold: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert raw model outputs into an instance map and a class map.

    Args:
        seg_pred:   (H, W, 2) softmax probs [BG, FG]
        hover_pred: (H, W, 2) [horizontal, vertical] distance maps
        cls_pred:   (H, W, C) class probabilities
        seg_threshold:       foreground threshold (default 0.5)
        small_obj_threshold: minimum nucleus size in pixels (default 10)

    Returns:
        instance_map: (H, W) integer IDs
        class_map:    (H, W) class labels (1-5 = cell types)
    """
    fg_prob     = seg_pred[:, :, 1]
    binary_mask = (fg_prob > seg_threshold).astype(np.uint8)

    kernel      = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = binary_fill_holes(binary_mask).astype(np.uint8)

    hover_h = hover_pred[:, :, 0].astype(np.float32)
    hover_v = hover_pred[:, :, 1].astype(np.float32)

    sobelh_h = cv2.Sobel(hover_h, cv2.CV_64F, 1, 0, ksize=3)
    sobelh_v = cv2.Sobel(hover_h, cv2.CV_64F, 0, 1, ksize=3)
    sobelv_h = cv2.Sobel(hover_v, cv2.CV_64F, 1, 0, ksize=3)
    sobelv_v = cv2.Sobel(hover_v, cv2.CV_64F, 0, 1, ksize=3)

    grad_h = np.sqrt(sobelh_h ** 2 + sobelh_v ** 2)
    grad_v = np.sqrt(sobelv_h ** 2 + sobelv_v ** 2)
    grad_h = grad_h / (grad_h.max() + 1e-6)
    grad_v = grad_v / (grad_v.max() + 1e-6)

    energy       = 1.0 - (0.5 * grad_h + 0.5 * grad_v)
    energy       = energy * binary_mask
    dist         = ndimage.distance_transform_edt(binary_mask)
    combined     = dist * energy
    combined     = (combined / (combined.max() + 1e-6) * 255).astype(np.uint8)

    local_max = peak_local_max(combined, min_distance=3, threshold_abs=10, exclude_border=False)
    markers   = np.zeros_like(binary_mask, dtype=np.int32)
    if len(local_max) > 0:
        markers[local_max[:, 0], local_max[:, 1]] = np.arange(1, len(local_max) + 1)
    markers = ndimage.label(markers)[0]

    if markers.max() > 0:
        instance_map = watershed(-combined.astype(np.float64), markers=markers, mask=binary_mask)
    else:
        instance_map = ndimage.label(binary_mask)[0]

    # Remove small objects
    cleaned = np.zeros_like(instance_map)
    new_id  = 1
    for inst_id in np.unique(instance_map):
        if inst_id == 0:
            continue
        mask = instance_map == inst_id
        if mask.sum() >= small_obj_threshold:
            cleaned[mask] = new_id
            new_id += 1
    instance_map = cleaned

    # Class assignment by majority vote
    h, w       = seg_pred.shape[:2]
    class_map  = np.zeros((h, w), dtype=np.int64)
    cls_labels = np.argmax(cls_pred, axis=-1)

    for inst_id in range(1, instance_map.max() + 1):
        inst_pix = instance_map == inst_id
        if inst_pix.sum() == 0:
            continue
        pixel_classes = cls_labels[inst_pix]
        non_bg = pixel_classes[pixel_classes > 0]
        majority = np.bincount(non_bg).argmax() if len(non_bg) > 0 \
                   else np.bincount(pixel_classes).argmax()
        class_map[inst_pix] = majority

    return instance_map, class_map


# ─────────────────────────────────────────────────────────────────────────────
# Metrics (identical to notebook)
# ─────────────────────────────────────────────────────────────────────────────
def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    intersection = np.logical_and(mask1, mask2).sum()
    union        = np.logical_or(mask1, mask2).sum()
    return 0.0 if union == 0 else intersection / union


def compute_panoptic_quality(
    pred_instance: np.ndarray, pred_class: np.ndarray,
    gt_instance: np.ndarray,   gt_class: np.ndarray,
    num_classes: int = 5, iou_threshold: float = 0.5,
) -> Dict[str, float]:
    results   = {}
    pq_values = []

    for cls_id in range(1, num_classes + 1):
        pred_ids = np.unique(pred_instance[pred_class == cls_id])
        pred_ids = pred_ids[pred_ids > 0]
        gt_ids   = np.unique(gt_instance[gt_class == cls_id])
        gt_ids   = gt_ids[gt_ids > 0]

        if len(gt_ids) == 0 and len(pred_ids) == 0:
            continue

        matched_iou_sum = 0.0
        tp = 0
        matched_gt   = set()
        matched_pred = set()

        for pid in pred_ids:
            pmask    = (pred_instance == pid) & (pred_class == cls_id)
            best_iou, best_gid = 0.0, -1
            for gid in gt_ids:
                if gid in matched_gt:
                    continue
                iou_val = compute_iou(pmask, (gt_instance == gid) & (gt_class == cls_id))
                if iou_val > best_iou:
                    best_iou, best_gid = iou_val, gid
            if best_iou >= iou_threshold:
                tp += 1
                matched_iou_sum += best_iou
                matched_gt.add(best_gid)
                matched_pred.add(pid)

        fp    = len(pred_ids) - len(matched_pred)
        fn    = len(gt_ids)   - len(matched_gt)
        denom = tp + 0.5 * fp + 0.5 * fn

        pq = sq = dq = 0.0
        if denom > 0:
            pq = matched_iou_sum / denom
            dq = tp / denom
            sq = matched_iou_sum / tp if tp > 0 else 0.0

        cls_name = CELL_CLASSES[cls_id - 1]
        results[f"PQ_{cls_name}"] = pq
        results[f"DQ_{cls_name}"] = dq
        results[f"SQ_{cls_name}"] = sq
        results[f"TP_{cls_name}"] = tp
        results[f"FP_{cls_name}"] = fp
        results[f"FN_{cls_name}"] = fn
        pq_values.append(pq)

    results["mPQ"] = float(np.mean(pq_values)) if pq_values else 0.0
    return results


def compute_f1_detection(
    pred_instance: np.ndarray, gt_instance: np.ndarray,
    iou_threshold: float = 0.5,
) -> float:
    pred_ids = np.unique(pred_instance); pred_ids = pred_ids[pred_ids > 0]
    gt_ids   = np.unique(gt_instance);  gt_ids   = gt_ids[gt_ids > 0]

    if len(gt_ids) == 0 and len(pred_ids) == 0: return 1.0
    if len(gt_ids) == 0 or len(pred_ids) == 0:  return 0.0

    tp = 0
    matched_gt = set()
    for pid in pred_ids:
        pmask = pred_instance == pid
        best_iou, best_gid = 0.0, -1
        for gid in gt_ids:
            if gid in matched_gt: continue
            iou_val = compute_iou(pmask, gt_instance == gid)
            if iou_val > best_iou:
                best_iou, best_gid = iou_val, gid
        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gid)

    fp        = len(pred_ids) - tp
    fn        = len(gt_ids)   - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading for the pannuke/ folder structure
# ─────────────────────────────────────────────────────────────────────────────
def load_pannuke_split(data_dir: str, fold: int, split: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Load individual .npy files from pannuke/<fold_dir>/images/ and masks/.

    The folder layout produced by the provided pannuke.zip is:
        pannuke/fold{N}/images/{split}_image_{idx:03d}.npy   — (256,256,3) uint8
        pannuke/fold{N}/masks/ {split}_mask_{idx:03d}.npy    — (256,256,6) float/int

    Args:
        data_dir: path that contains fold1/, fold2/, fold3/ subdirectories
        fold:     1, 2, or 3
        split:    "train", "val", or "test"

    Returns:
        images: (N, 256, 256, 3) uint8
        masks:  (N, 256, 256, 6) or None if no mask files found
    """
    data_dir = Path(data_dir)
    fold_dir = data_dir / f"fold{fold}"

    img_files  = sorted((fold_dir / "images").glob(f"{split}_image_*.npy"))
    mask_files = sorted((fold_dir / "masks").glob(f"{split}_mask_*.npy"))

    if not img_files:
        raise FileNotFoundError(
            f"No images found for split='{split}' in {fold_dir / 'images'}.\n"
            f"Available files: {list((fold_dir / 'images').glob('*.npy'))}"
        )

    images = np.stack([np.load(str(f)) for f in img_files], axis=0)
    masks  = np.stack([np.load(str(f)) for f in mask_files], axis=0) if mask_files else None

    print(f"[load_pannuke_split] fold={fold}, split={split}: "
          f"{len(images)} images {images.shape[1:]}"
          + (f", {len(mask_files)} masks {masks.shape[1:]}" if masks is not None else ", no masks"))
    return images, masks


def get_inference_transform():
    """Validation-style transform (normalise + to tensor). No augmentation."""
    return A.Compose([
        A.Normalize(mean=IMG_MEAN, std=IMG_STD),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Core Inference Class
# ─────────────────────────────────────────────────────────────────────────────
class CellViTInference:
    """
    High-level inference wrapper for CellViT.

    Parameters
    ----------
    checkpoint_path : str | Path
        Path to a saved checkpoint (.pth) from the training notebook.
        The checkpoint must contain 'model_state_dict'.
    encoder_name : str
        timm model name (must match training; default 'vit_base_patch16_224').
    decoder_channels : list[int]
        Decoder widths (must match training; default [512, 256, 128, 64]).
    img_size : int
        Patch size (must match training; default 256).
    device : str | None
        'cuda', 'cpu', or None (auto-detect).
    stain_norm : bool
        Apply Macenko stain normalization before inference (default True).
    seg_threshold : float
        Foreground probability threshold (default 0.5).
    small_obj_threshold : int
        Minimum nucleus area in pixels (default 10).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        encoder_name: str = "vit_base_patch16_224",
        decoder_channels: Optional[List[int]] = None,
        img_size: int = 256,
        device: Optional[str] = None,
        stain_norm: bool = True,
        seg_threshold: float = 0.5,
        small_obj_threshold: int = 10,
    ):
        self.decoder_channels    = decoder_channels or [512, 256, 128, 64]
        self.img_size            = img_size
        self.stain_norm          = stain_norm
        self.seg_threshold       = seg_threshold
        self.small_obj_threshold = small_obj_threshold

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = CellViT(
            encoder_name    = encoder_name,
            pretrained      = False,
            num_classes     = NUM_CLASSES,
            decoder_channels= self.decoder_channels,
            img_size        = img_size,
        ).to(self.device)

        if checkpoint_path is not None:
            self._load_checkpoint(checkpoint_path)
        else:
            print("[CellViTInference] WARNING: no checkpoint loaded — using random weights.")

        self.model.eval()
        self.normalizer = MacenkoNormalizer()
        self.transform  = get_inference_transform()

    # ── checkpoint ────────────────────────────────────────────────────────────
    def _load_checkpoint(self, path: str):
        path  = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        ckpt  = torch.load(path, map_location=self.device)
        state = ckpt.get("model_state_dict", ckpt)
        self.model.load_state_dict(state)
        epoch = ckpt.get("epoch", "?")
        val_loss = ckpt.get("val_loss", "?")
        print(f"[CellViTInference] Loaded checkpoint '{path}' "
              f"(epoch={epoch}, val_loss={val_loss})")

    # ── preprocessing ─────────────────────────────────────────────────────────
    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Stain-normalise → albumentations transform → NCHW tensor."""
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if self.stain_norm:
            image = self.normalizer.transform(image)
        t = self.transform(image=image)["image"]  # (C, H, W) float32
        return t.unsqueeze(0).to(self.device)     # (1, C, H, W)

    # ── single-image inference ─────────────────────────────────────────────
    @torch.no_grad()
    def predict_single(self, image: np.ndarray) -> Dict:
        """
        Run inference on a single (H, W, 3) uint8 image.

        Returns
        -------
        dict with keys:
            'instance_map'  : (H, W) int32  — unique ID per nucleus
            'class_map'     : (H, W) int64  — class label per nucleus pixel
            'seg_prob'      : (H, W, 2)     — softmax segmentation probs
            'hover_map'     : (H, W, 2)     — predicted HoVer maps
            'cls_prob'      : (H, W, C)     — class probability maps
            'num_nuclei'    : int
        """
        tensor  = self._preprocess(image)
        outputs = self.model(tensor)

        seg_prob  = F.softmax(outputs["seg"],  dim=1).squeeze(0).permute(1, 2, 0).cpu().numpy()
        hover_map = outputs["hover"].squeeze(0).permute(1, 2, 0).cpu().numpy()
        cls_prob  = F.softmax(outputs["cls"],  dim=1).squeeze(0).permute(1, 2, 0).cpu().numpy()

        instance_map, class_map = post_process_predictions(
            seg_prob, hover_map, cls_prob,
            seg_threshold       = self.seg_threshold,
            small_obj_threshold = self.small_obj_threshold,
        )
        return {
            "instance_map": instance_map,
            "class_map":    class_map,
            "seg_prob":     seg_prob,
            "hover_map":    hover_map,
            "cls_prob":     cls_prob,
            "num_nuclei":   int(instance_map.max()),
        }

    # ── batch inference ────────────────────────────────────────────────────
    def run(self, images: List[np.ndarray], verbose: bool = True) -> List[Dict]:
        """
        Run inference on a list of images.

        Parameters
        ----------
        images : list of (H, W, 3) uint8 arrays

        Returns
        -------
        list of result dicts (same structure as predict_single)
        """
        results = []
        for i, img in enumerate(images):
            if verbose:
                print(f"  [{i+1}/{len(images)}] Predicting …", end="\r")
            results.append(self.predict_single(img))
            torch.cuda.empty_cache()
            gc.collect()
        if verbose:
            print(f"  Done — {len(images)} image(s) processed.          ")
        return results

    # ── evaluation with ground-truth masks ───────────────────────────────
    def evaluate(
        self, images: List[np.ndarray], masks: np.ndarray,
        iou_threshold: float = 0.5,
    ) -> Dict:
        """
        Run inference and compute PQ / F1 against ground-truth masks.

        Parameters
        ----------
        images : list of (H, W, 3) uint8
        masks  : (N, H, W, 6) — PanNuke 6-channel masks
        iou_threshold : float

        Returns
        -------
        dict with aggregate mPQ, F1_detection, and per-class PQ
        """
        assert len(images) == len(masks), "images and masks must have the same length"

        pq_tp   = [0.0] * NUM_CELL_TYPES
        pq_iou  = [0.0] * NUM_CELL_TYPES
        pq_fp   = [0.0] * NUM_CELL_TYPES
        pq_fn   = [0.0] * NUM_CELL_TYPES
        pq_valid= [0]   * NUM_CELL_TYPES
        f1_tp = f1_fp = f1_fn = 0.0

        for i, (img, mask_6ch) in enumerate(zip(images, masks)):
            print(f"  Evaluating [{i+1}/{len(images)}] …", end="\r")
            res = self.predict_single(img)
            pred_inst  = res["instance_map"]
            pred_class = res["class_map"]

            # Build GT from 6-channel mask
            gt_inst  = np.zeros(mask_6ch.shape[:2], dtype=np.int32)
            gt_class = np.zeros(mask_6ch.shape[:2], dtype=np.int64)
            offset   = 0
            for cls_id in range(5):
                ch  = mask_6ch[:, :, cls_id].astype(np.int32)
                for uid in np.unique(ch):
                    if uid == 0: continue
                    pix = ch == uid
                    gt_inst[pix]  = offset + uid
                    gt_class[pix] = cls_id + 1
                ids = np.unique(ch); ids = ids[ids > 0]
                if len(ids) > 0:
                    offset += int(ids.max()) + 1

            for cls_id in range(1, NUM_CELL_TYPES + 1):
                pred_ids = np.unique(pred_inst[pred_class == cls_id]); pred_ids = pred_ids[pred_ids > 0]
                gt_ids   = np.unique(gt_inst[gt_class == cls_id]);     gt_ids   = gt_ids[gt_ids > 0]
                if len(pred_ids) == 0 and len(gt_ids) == 0: continue
                pq_valid[cls_id - 1] += 1
                matched_gt = set(); matched_pred = set()
                for pid in pred_ids:
                    pmask = (pred_inst == pid) & (pred_class == cls_id)
                    best_iou, best_gid = 0.0, -1
                    for gid in gt_ids:
                        if gid in matched_gt: continue
                        v = compute_iou(pmask, (gt_inst == gid) & (gt_class == cls_id))
                        if v > best_iou: best_iou, best_gid = v, gid
                    if best_iou >= iou_threshold:
                        pq_tp [cls_id - 1] += 1
                        pq_iou[cls_id - 1] += best_iou
                        matched_gt.add(best_gid); matched_pred.add(pid)
                pq_fp[cls_id - 1] += len(pred_ids) - len(matched_pred)
                pq_fn[cls_id - 1] += len(gt_ids)   - len(matched_gt)

            # class-agnostic F1
            pred_all = np.unique(pred_inst); pred_all = pred_all[pred_all > 0]
            gt_all   = np.unique(gt_inst);   gt_all   = gt_all[gt_all > 0]
            m_gt = set(); m_pr = set()
            for pid in pred_all:
                pmask = pred_inst == pid
                best_iou, best_gid = 0.0, -1
                for gid in gt_all:
                    if gid in m_gt: continue
                    v = compute_iou(pmask, gt_inst == gid)
                    if v > best_iou: best_iou, best_gid = v, gid
                if best_iou >= iou_threshold:
                    m_gt.add(best_gid); m_pr.add(pid)
            f1_tp += len(m_pr)
            f1_fp += len(pred_all) - len(m_pr)
            f1_fn += len(gt_all)   - len(m_gt)

        print(f"  Evaluation done ({len(images)} images).          ")

        final = {}
        pq_vals = []
        for ci in range(NUM_CELL_TYPES):
            tp    = pq_tp[ci]
            denom = tp + 0.5 * pq_fp[ci] + 0.5 * pq_fn[ci]
            dq    = tp / denom if denom > 0 else 0.0
            sq    = pq_iou[ci] / tp if tp > 0 else 0.0
            pq    = dq * sq
            if pq_valid[ci] > 0:
                final[f"PQ_{CELL_CLASSES[ci]}"] = pq
                pq_vals.append(pq)

        final["mPQ"] = float(np.mean(pq_vals)) if pq_vals else 0.0
        denom_f1     = f1_tp + 0.5 * f1_fp + 0.5 * f1_fn
        final["F1_detection"] = float(f1_tp / denom_f1) if denom_f1 > 0 else 0.0
        return final

    # ── visualization ─────────────────────────────────────────────────────
    def visualize(
        self,
        images: List[np.ndarray],
        results: List[Dict],
        gt_masks: Optional[np.ndarray] = None,
        n_samples: int = 4,
        save_path: Optional[str] = None,
    ):
        """
        Visualize predictions for up to n_samples images.

        Columns: Original | GT overlay (if available) | Prediction overlay | Instance map
        """
        n = min(n_samples, len(images))
        has_gt = gt_masks is not None
        n_cols = 4 if has_gt else 3
        col_titles = (["Original", "GT Overlay", "Prediction Overlay", "Instance Map"]
                      if has_gt else
                      ["Original", "Prediction Overlay", "Instance Map"])

        fig, axes = plt.subplots(n, n_cols, figsize=(5 * n_cols, 5 * n))
        if n == 1:
            axes = axes[np.newaxis, :]

        legend_patches = [
            mpatches.Patch(color=np.array(c) / 255, label=f"{cls}")
            for cls, c in zip(CELL_CLASSES, CLASS_COLORS.values())
        ]

        for row in range(n):
            img    = images[row]
            res    = results[row]
            pred_inst  = res["instance_map"]
            pred_class = res["class_map"]

            col = 0
            axes[row, col].imshow(img); axes[row, col].set_title(col_titles[col]); axes[row, col].axis("off")
            col += 1

            if has_gt:
                mask_6ch = gt_masks[row]
                gt_overlay = self._make_overlay(img, self._class_map_from_6ch(mask_6ch))
                axes[row, col].imshow(gt_overlay); axes[row, col].set_title(col_titles[col]); axes[row, col].axis("off")
                col += 1

            pred_overlay = self._make_overlay(img, pred_class)
            axes[row, col].imshow(pred_overlay); axes[row, col].set_title(col_titles[col]); axes[row, col].axis("off")
            col += 1

            axes[row, col].imshow(pred_inst, cmap="nipy_spectral")
            axes[row, col].set_title(f"{col_titles[col]} ({res['num_nuclei']} nuclei)")
            axes[row, col].axis("off")

        fig.legend(handles=legend_patches, loc="lower center",
                   ncol=len(CELL_CLASSES), fontsize=9,
                   bbox_to_anchor=(0.5, -0.02))
        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[visualize] Saved to {save_path}")
        plt.show()
        return fig

    # ── helpers ───────────────────────────────────────────────────────────
    @staticmethod
    def _make_overlay(image: np.ndarray, class_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        overlay = image.copy().astype(np.float32)
        for cls_id, color in CLASS_COLORS.items():
            mask = (class_map == cls_id).astype(np.float32)
            for c in range(3):
                overlay[:, :, c] = overlay[:, :, c] * (1 - alpha * mask) + color[c] * alpha * mask
        return np.clip(overlay, 0, 255).astype(np.uint8)

    @staticmethod
    def _class_map_from_6ch(mask_6ch: np.ndarray) -> np.ndarray:
        cmap = np.zeros(mask_6ch.shape[:2], dtype=np.int64)
        for cls_id in range(5):
            cmap[mask_6ch[:, :, cls_id] > 0] = cls_id + 1
        return cmap

    # ── summary ───────────────────────────────────────────────────────────
    def summarise_results(self, results: List[Dict]) -> Dict:
        """Aggregate nucleus counts and class distribution across a list of results."""
        total_nuclei = sum(r["num_nuclei"] for r in results)
        class_counts = {cls: 0 for cls in CELL_CLASSES}
        for r in results:
            for cls_id, cls_name in enumerate(CELL_CLASSES, start=1):
                class_counts[cls_name] += int((r["class_map"] == cls_id).sum())
        return {"total_nuclei": total_nuclei, "class_pixel_counts": class_counts}


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="CellViT inference on PanNuke data")
    p.add_argument("--checkpoint",  type=str, default=None,
                   help="Path to .pth checkpoint (optional — uses random weights if absent)")
    p.add_argument("--data_dir",    type=str, default="pannuke",
                   help="Root directory containing fold1/, fold2/, fold3/")
    p.add_argument("--fold",        type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--split",       type=str, default="test",
                   choices=["train", "val", "test"])
    p.add_argument("--output_dir",  type=str, default="outputs/inference")
    p.add_argument("--n_vis",       type=int, default=4,
                   help="Number of samples to visualize")
    p.add_argument("--encoder",     type=str, default="vit_base_patch16_224")
    p.add_argument("--no_stain_norm", action="store_true",
                   help="Disable Macenko stain normalization")
    p.add_argument("--seg_threshold",       type=float, default=0.5)
    p.add_argument("--small_obj_threshold", type=int,   default=10)
    p.add_argument("--device",      type=str, default=None,
                   help="'cuda' | 'cpu' | None (auto)")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("CellViT Inference")
    print(f"{'='*60}")
    print(f"  data_dir : {args.data_dir}")
    print(f"  fold     : {args.fold}")
    print(f"  split    : {args.split}")
    print(f"  checkpoint: {args.checkpoint or 'None (random weights)'}")

    # Load data
    images, masks = load_pannuke_split(args.data_dir, args.fold, args.split)

    # Build runner
    runner = CellViTInference(
        checkpoint_path     = args.checkpoint,
        encoder_name        = args.encoder,
        stain_norm          = not args.no_stain_norm,
        seg_threshold       = args.seg_threshold,
        small_obj_threshold = args.small_obj_threshold,
        device              = args.device,
    )

    # Run inference
    print(f"\nRunning inference on {len(images)} image(s)…")
    image_list = [images[i] for i in range(len(images))]
    results    = runner.run(image_list)

    # Summary
    summary = runner.summarise_results(results)
    print(f"\n--- Summary ---")
    print(f"  Total nuclei detected : {summary['total_nuclei']}")
    for cls, cnt in summary["class_pixel_counts"].items():
        print(f"  {cls:<15}: {cnt} pixels")

    # Evaluation (if masks available)
    if masks is not None:
        print("\nComputing PQ / F1 metrics …")
        metrics = runner.evaluate(image_list, masks)
        print(f"\n--- Metrics (fold={args.fold}, split={args.split}) ---")
        print(f"  mPQ          : {metrics['mPQ']:.4f}")
        print(f"  F1_detection : {metrics['F1_detection']:.4f}")
        for cls in CELL_CLASSES:
            key = f"PQ_{cls}"
            if key in metrics:
                print(f"  {key:<25}: {metrics[key]:.4f}")

        # Save metrics
        metrics_path = out_dir / f"metrics_fold{args.fold}_{args.split}.json"
        with open(metrics_path, "w") as f:
            json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)
        print(f"\nMetrics saved → {metrics_path}")
    else:
        masks = None

    # Visualize
    n_vis = min(args.n_vis, len(images))
    if n_vis > 0:
        vis_path = out_dir / f"predictions_fold{args.fold}_{args.split}.png"
        runner.visualize(
            image_list[:n_vis],
            results[:n_vis],
            gt_masks = masks[:n_vis] if masks is not None else None,
            n_samples= n_vis,
            save_path= str(vis_path),
        )

    print(f"\nAll outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
