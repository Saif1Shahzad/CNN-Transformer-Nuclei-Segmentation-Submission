"""
CellViT Training Script - Extract from Assignment 2 Improved Notebook

This script contains the core training logic for:
- 3-fold cross-validation
- CellViT model training on PanNuke dataset
- Mixed precision (AMP) training
- Checkpoint management and resumption
- Real-time evaluation metrics (mPQ, F1-detection)
- Early stopping and learning rate scheduling

Usage:
    python train.py --fold 1 --epochs 30 --batch_size 1
"""

import os
import sys
import gc
import json
import yaml
import math
import time
import random
import argparse
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from scipy import ndimage

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import torch.optim as optim
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))


# ============================================================
# CONFIG LOADING
# ============================================================
def load_yaml_config(config_path: Path) -> dict:
    """Load configuration from YAML file."""
    config_path = Path(config_path)
    
    if not config_path.exists():
        print(f"Warning: Config file not found: {config_path}")
        return {}
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"[+] Config loaded from {config_path}")
        return config
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}


def merge_config_with_args(yaml_config: dict, args: argparse.Namespace) -> dict:
    """Merge YAML config with command-line arguments (args take precedence)."""
    config = yaml_config.copy()
    
    # Command-line arguments override YAML config
    if hasattr(args, 'fold') and args.fold:
        config.setdefault('cross_validation', {})
        config['cross_validation']['test_fold'] = args.fold
    
    if hasattr(args, 'epochs') and args.epochs:
        config.setdefault('training', {})
        config['training']['num_epochs'] = args.epochs
    
    if hasattr(args, 'batch_size') and args.batch_size:
        config.setdefault('training', {})
        config['training']['batch_size'] = args.batch_size
    
    if hasattr(args, 'lr') and args.lr:
        config.setdefault('training', {})
        config.setdefault('training', {}).setdefault('optimizer', {})
        config['training']['optimizer']['learning_rate'] = args.lr
    
    if hasattr(args, 'seed') and args.seed:
        config.setdefault('training', {})
        config['training']['seed'] = args.seed
    
    if hasattr(args, 'freeze_encoder') and args.freeze_encoder:
        config.setdefault('model', {})
        config.setdefault('model', {}).setdefault('encoder', {})
        config['model']['encoder']['freeze'] = args.freeze_encoder
    
    return config



# ============================================================
# CONFIGURATION
# ============================================================
class TrainingConfig:
    """Central training configuration with YAML support."""
    
    def __init__(self, args=None, yaml_config: dict = None):
        """
        Initialize config from command-line args and/or YAML.
        
        Args:
            args: argparse Namespace with CLI arguments
            yaml_config: dict loaded from config.yaml
        """
        # Merge configs
        self.yaml_config = yaml_config or {}
        
        self.RUN_NAME = self.yaml_config.get('run_name', "cellvit_training")
        self.SEED = self.yaml_config.get('training', {}).get('seed', 42)
        
        # Paths
        paths_cfg = self.yaml_config.get('paths', {})
        self.PROJECT_ROOT = Path(paths_cfg.get('project_root', Path.cwd()))
        self.DATA_DIR = Path(paths_cfg.get('data_dir', self.PROJECT_ROOT / "data" / "pannuke"))
        self.OUTPUT_DIR = Path(paths_cfg.get('output_dir', self.PROJECT_ROOT / "outputs"))
        self.CHECKPOINT_DIR = Path(paths_cfg.get('checkpoint_dir', self.PROJECT_ROOT / "checkpoints"))
        self.LOG_DIR = Path(paths_cfg.get('log_dir', self.PROJECT_ROOT / "logs"))
        
        # Dataset
        data_cfg = self.yaml_config.get('data', {})
        self.NUM_CLASSES = data_cfg.get('num_classes', 6)
        self.CLASS_NAMES = ["Background"] + data_cfg.get('cell_classes', [
            "Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"
        ])
        self.CELL_CLASSES = self.CLASS_NAMES[1:]
        self.NUM_CELL_TYPES = data_cfg.get('num_cell_types', 5)
        self.PATCH_SIZE = data_cfg.get('patch_size', 256)
        self.NUM_FOLDS = data_cfg.get('num_folds', 3)
        self.VAL_RATIO = data_cfg.get('val_ratio', 0.15)
        
        # Model
        model_cfg = self.yaml_config.get('model', {})
        encoder_cfg = model_cfg.get('encoder', {})
        decoder_cfg = model_cfg.get('decoder', {})
        
        self.ENCODER_NAME = encoder_cfg.get('name', "vit_base_patch16_224")
        self.ENCODER_PRETRAINED = encoder_cfg.get('pretrained', True)
        self.EMBED_DIM = encoder_cfg.get('embed_dim', 768)
        self.DECODER_CHANNELS = decoder_cfg.get('channels', [512, 256, 128, 64])
        
        # Training (prioritize CLI args over YAML)
        train_cfg = self.yaml_config.get('training', {})
        
        self.BATCH_SIZE = args.batch_size if args and hasattr(args, 'batch_size') and args.batch_size else \
                         train_cfg.get('batch_size', 8)
        self.NUM_EPOCHS = args.epochs if args and hasattr(args, 'epochs') and args.epochs else \
                         train_cfg.get('num_epochs', 30)
        
        opt_cfg = train_cfg.get('optimizer', {})
        self.LEARNING_RATE = args.lr if args and hasattr(args, 'lr') and args.lr else \
                            opt_cfg.get('learning_rate', 2e-4)
        self.WEIGHT_DECAY = opt_cfg.get('weight_decay', 1e-2)
        
        self.WARMUP_EPOCHS = train_cfg.get('scheduler', {}).get('warmup_epochs', 5)
        self.PATIENCE = train_cfg.get('early_stopping', {}).get('patience', 8)
        self.NUM_WORKERS = train_cfg.get('num_workers', 4)
        self.FREEZE_ENCODER = args.freeze_encoder if args and hasattr(args, 'freeze_encoder') and args.freeze_encoder \
                             else model_cfg.get('encoder', {}).get('freeze', False)
        self.USE_AMP = train_cfg.get('mixed_precision', True)
        self.CACHE_PREPROCESS = data_cfg.get('preprocessing', {}).get('cache_preprocessed', True)
        self.CLASS_WEIGHTED_CE = train_cfg.get('class_weights', True)
        self.GRAD_CLIP_NORM = train_cfg.get('gradient_clip_norm', 1.0)
        
        # Loss weights
        loss_cfg = self.yaml_config.get('loss', {})
        self.LAMBDA_SEG = loss_cfg.get('total_lambda_seg', 1.0)
        self.LAMBDA_HOVER = loss_cfg.get('total_lambda_hover', 1.0)
        self.LAMBDA_CLS = loss_cfg.get('total_lambda_cls', 1.0)
        
        # Device
        device_cfg = self.yaml_config.get('device', {})
        device_type = device_cfg.get('type', 'cuda')
        self.DEVICE = torch.device("cuda" if (device_type == 'cuda' and torch.cuda.is_available()) else "cpu")
        
        # Create directories
        for d in [self.OUTPUT_DIR, self.CHECKPOINT_DIR, self.LOG_DIR]:
            d.mkdir(parents=True, exist_ok=True)
    
    def to_dict(self) -> dict:
        """Convert config to dictionary for logging."""
        return {
            'seed': self.SEED,
            'batch_size': self.BATCH_SIZE,
            'num_epochs': self.NUM_EPOCHS,
            'learning_rate': self.LEARNING_RATE,
            'weight_decay': self.WEIGHT_DECAY,
            'warmup_epochs': self.WARMUP_EPOCHS,
            'patience': self.PATIENCE,
            'freeze_encoder': self.FREEZE_ENCODER,
            'use_amp': self.USE_AMP,
            'grad_clip_norm': self.GRAD_CLIP_NORM,
            'lambda_seg': self.LAMBDA_SEG,
            'lambda_hover': self.LAMBDA_HOVER,
            'lambda_cls': self.LAMBDA_CLS,
            'patch_size': self.PATCH_SIZE,
            'device': str(self.DEVICE),
        }
    
    def print_summary(self):
        """Print configuration summary."""
        print("\n" + "="*70)
        print("TRAINING CONFIGURATION SUMMARY")
        print("="*70)
        for key, value in self.to_dict().items():
            print(f"  {key:.<40} {value}")
        print("="*70 + "\n")


# ============================================================
# REPRODUCIBILITY
# ============================================================
def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ============================================================
# LEARNING RATE SCHEDULER
# ============================================================
class WarmupCosineScheduler:
    """Linear warmup followed by cosine decay LR schedule."""
    
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.current_epoch = 0
    
    def step(self):
        self.current_epoch += 1
        self._apply_lr()
    
    def _apply_lr(self):
        if self.current_epoch <= self.warmup_epochs:
            scale = self.current_epoch / max(self.warmup_epochs, 1)
        else:
            progress = ((self.current_epoch - self.warmup_epochs) / 
                       max(self.total_epochs - self.warmup_epochs, 1))
            scale = 0.5 * (1 + math.cos(math.pi * progress))
        
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = max(base_lr * scale, self.min_lr)
    
    def get_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]
    
    def state_dict(self):
        return {
            "current_epoch": self.current_epoch,
            "base_lrs": self.base_lrs,
            "warmup_epochs": self.warmup_epochs,
            "total_epochs": self.total_epochs,
            "min_lr": self.min_lr,
        }
    
    def load_state_dict(self, state_dict):
        self.current_epoch = state_dict["current_epoch"]
        self.base_lrs = state_dict["base_lrs"]
        self.warmup_epochs = state_dict["warmup_epochs"]
        self.total_epochs = state_dict["total_epochs"]
        self.min_lr = state_dict["min_lr"]
        self._apply_lr()


# ============================================================
# EARLY STOPPING
# ============================================================
class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.should_stop = False
    
    def __call__(self, value: float) -> bool:
        if self.best_value is None:
            self.best_value = value
            return False
        
        if self.mode == "min":
            improved = value < (self.best_value - self.min_delta)
        else:
            improved = value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


# ============================================================
# LOSS FUNCTIONS
# ============================================================
class DiceLoss(nn.Module):
    """Dice Loss for binary segmentation."""
    
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, 2, H, W) softmax logits
            target: (B, H, W) binary ground truth
        """
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # Get foreground probability
        intersection = (pred_probs * target).sum()
        cardinality = pred_probs.sum() + target.sum()
        dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return dice_loss


class HoVerLoss(nn.Module):
    """HoVer (Horizontal-Vertical) distance map loss."""
    
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth
    
    def forward(
        self,
        hover_pred: torch.Tensor,
        hover_h: torch.Tensor,
        hover_v: torch.Tensor,
        binary_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            hover_pred: (B, 2, H, W) predicted HoVer maps
            hover_h: (B, H, W) target horizontal distance
            hover_v: (B, H, W) target vertical distance
            binary_mask: (B, H, W) segmentation mask
        """
        hover_h_pred = hover_pred[:, 0]
        hover_v_pred = hover_pred[:, 1]
        
        # L2 loss on HoVer maps, weighted by segmentation mask
        mask = binary_mask.float()
        loss_h = torch.mean(((hover_h_pred - hover_h) ** 2) * mask)
        loss_v = torch.mean(((hover_v_pred - hover_v) ** 2) * mask)
        hover_loss = loss_h + loss_v
        
        return hover_loss


class CellViTLoss(nn.Module):
    """Combined loss for CellViT: Segmentation + HoVer + Classification."""
    
    def __init__(
        self,
        lambda_seg: float = 1.0,
        lambda_hover: float = 1.0,
        lambda_cls: float = 1.0,
        class_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.lambda_seg = lambda_seg
        self.lambda_hover = lambda_hover
        self.lambda_cls = lambda_cls
        self.bce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
        self.hover_loss = HoVerLoss()
        self.cls_loss = nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else nn.CrossEntropyLoss()
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: dict with keys "seg", "hover", "cls"
            targets: dict with keys "binary_mask", "hover_h", "hover_v", "class_map"
        """
        binary_mask = targets["binary_mask"]
        hover_h = targets["hover_h"]
        hover_v = targets["hover_v"]
        class_map = targets["class_map"]
        
        seg_target = binary_mask.long()
        loss_bce = self.bce_loss(outputs["seg"], seg_target)
        loss_dice = self.dice_loss(outputs["seg"], binary_mask.float())
        loss_seg = loss_bce + loss_dice
        
        loss_hover = self.hover_loss(outputs["hover"], hover_h, hover_v, binary_mask)
        loss_cls = self.cls_loss(outputs["cls"], class_map)
        
        loss_total = (
            self.lambda_seg * loss_seg
            + self.lambda_hover * loss_hover
            + self.lambda_cls * loss_cls
        )
        
        return {
            "total": loss_total,
            "seg": loss_seg.detach(),
            "hover": loss_hover.detach(),
            "cls": loss_cls.detach(),
        }


# ============================================================
# EVALUATION METRICS
# ============================================================
def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union > 0 else 0.0


def post_process_predictions(
    seg_pred: np.ndarray,
    hover_pred: np.ndarray,
    cls_pred: np.ndarray,
    seg_threshold: float = 0.5,
    small_obj_threshold: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-process predictions to get instance and class maps.
    
    Args:
        seg_pred: (H, W, 2) softmax probabilities
        hover_pred: (H, W, 2) HoVer predictions
        cls_pred: (H, W, C) class probabilities
    """
    from scipy.ndimage import label as ndimage_label
    
    # Binary mask
    binary_pred = (seg_pred[:, :, 1] > seg_threshold).astype(np.uint8)
    
    # Watershed on HoVer gradients
    hover_h = hover_pred[:, :, 0]
    hover_v = hover_pred[:, :, 1]
    hover_grad = np.sqrt(hover_h ** 2 + hover_v ** 2)
    
    # Instance separation via watershed
    instance_map = ndimage_label(binary_pred)[0]
    
    # Remove small objects
    for inst_id in np.unique(instance_map):
        if inst_id == 0:
            continue
        mask = (instance_map == inst_id)
        if mask.sum() < small_obj_threshold:
            instance_map[mask] = 0
    
    # Class assignment via majority voting
    class_map = np.zeros_like(instance_map)
    for inst_id in np.unique(instance_map):
        if inst_id == 0:
            continue
        inst_mask = (instance_map == inst_id)
        inst_classes = np.argmax(cls_pred, axis=2)[inst_mask]
        majority_class = np.bincount(inst_classes).argmax()
        class_map[inst_mask] = majority_class + 1  # +1 to account for background
    
    return instance_map, class_map


@torch.no_grad()
def evaluate_model(model, dataloader, device, num_classes: int = 5, cfg=None) -> Dict[str, float]:
    """
    Compute metrics on validation/test set.
    """
    model.eval()
    pq_tp_sum = [0.0] * num_classes
    pq_iou_sum = [0.0] * num_classes
    pq_fp_sum = [0.0] * num_classes
    pq_fn_sum = [0.0] * num_classes
    pq_valid = [0] * num_classes
    
    f1_tp_sum = 0.0
    f1_fp_sum = 0.0
    f1_fn_sum = 0.0
    
    pbar = tqdm(dataloader, desc="Evaluating", leave=False)
    for batch in pbar:
        images = batch["image"].to(device)
        binary_masks = batch["binary_mask"].cpu().numpy()
        class_maps = batch["class_map"].cpu().numpy()
        
        with autocast(enabled=cfg.USE_AMP if cfg else True):
            outputs = model(images)
        
        seg_pred = F.softmax(outputs["seg"], dim=1).cpu().numpy()
        hover_pred = outputs["hover"].cpu().numpy()
        cls_pred = F.softmax(outputs["cls"], dim=1).cpu().numpy()
        
        for i in range(images.shape[0]):
            seg_i = seg_pred[i].transpose(1, 2, 0)
            hover_i = hover_pred[i].transpose(1, 2, 0)
            cls_i = cls_pred[i].transpose(1, 2, 0)
            
            pred_instance, pred_class = post_process_predictions(seg_i, hover_i, cls_i)
            gt_binary = binary_masks[i]
            gt_class_i = class_maps[i]
            gt_instance = ndimage.label(gt_binary)[0]
            
            # Per-class PQ calculation
            for cls_id in range(1, num_classes + 1):
                pred_cls_mask = pred_class == cls_id
                gt_cls_mask = gt_class_i == cls_id
                
                pred_ids = np.unique(pred_instance[pred_cls_mask])
                pred_ids = pred_ids[pred_ids > 0]
                gt_ids = np.unique(gt_instance[gt_cls_mask])
                gt_ids = gt_ids[gt_ids > 0]
                
                if len(pred_ids) == 0 and len(gt_ids) == 0:
                    continue
                
                pq_valid[cls_id - 1] += 1
                matched_gt = set()
                matched_pred = set()
                
                for pid in pred_ids:
                    pmask = (pred_instance == pid) & pred_cls_mask
                    best_iou = 0.0
                    best_gid = -1
                    for gid in gt_ids:
                        if gid in matched_gt:
                            continue
                        gmask = (gt_instance == gid) & gt_cls_mask
                        iou_val = compute_iou(pmask, gmask)
                        if iou_val > best_iou:
                            best_iou = iou_val
                            best_gid = gid
                    if best_iou >= 0.5:
                        pq_tp_sum[cls_id - 1] += 1
                        pq_iou_sum[cls_id - 1] += best_iou
                        matched_gt.add(best_gid)
                        matched_pred.add(pid)
                
                pq_fp_sum[cls_id - 1] += len(pred_ids) - len(matched_pred)
                pq_fn_sum[cls_id - 1] += len(gt_ids) - len(matched_gt)
            
            # F1-detection (class-agnostic)
            pred_ids_all = np.unique(pred_instance)
            pred_ids_all = pred_ids_all[pred_ids_all > 0]
            gt_ids_all = np.unique(gt_instance)
            gt_ids_all = gt_ids_all[gt_ids_all > 0]
            
            matched_gt_f1 = set()
            for pid in pred_ids_all:
                pmask = pred_instance == pid
                best_iou, best_gid = 0.0, -1
                for gid in gt_ids_all:
                    if gid in matched_gt_f1:
                        continue
                    iou_val = compute_iou(pmask, gt_instance == gid)
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_gid = gid
                if best_iou >= 0.5:
                    f1_tp_sum += 1
                    matched_gt_f1.add(best_gid)
            
            f1_fp_sum += len(pred_ids_all) - len([p for p in pred_ids_all if p in matched_gt_f1])
            f1_fn_sum += len(gt_ids_all) - len(matched_gt_f1)
        
        torch.cuda.empty_cache()
    
    # Aggregate metrics
    final = {}
    pq_vals = []
    class_names = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
    
    for ci in range(num_classes):
        tp = pq_tp_sum[ci]
        denom = tp + 0.5 * pq_fp_sum[ci] + 0.5 * pq_fn_sum[ci]
        dq = tp / denom if denom > 0 else 0.0
        sq = pq_iou_sum[ci] / tp if tp > 0 else 0.0
        pq = dq * sq
        if pq_valid[ci] > 0:
            final[f"PQ_{class_names[ci]}"] = pq
            pq_vals.append(pq)
    
    final["mPQ"] = np.mean(pq_vals) if pq_vals else 0.0
    
    # F1-detection
    precision = f1_tp_sum / (f1_tp_sum + f1_fp_sum) if (f1_tp_sum + f1_fp_sum) > 0 else 0.0
    recall = f1_tp_sum / (f1_tp_sum + f1_fn_sum) if (f1_tp_sum + f1_fn_sum) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    final["F1_detection"] = f1
    
    return final

def move_targets_to_device(batch, device):
    """Move batch targets to device."""
    return {
        "binary_mask": batch["binary_mask"].to(device),
        "hover_h": batch["hover_h"].to(device),
        "hover_v": batch["hover_v"].to(device),
        "class_map": batch["class_map"].to(device),
    }


def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch, cfg):
    """Train for one epoch."""
    model.train()
    running_losses = defaultdict(float)
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    for batch in pbar:
        images = batch["image"].to(device)
        targets = move_targets_to_device(batch, device)
        
        optimizer.zero_grad(set_to_none=True)
        
        with autocast(enabled=cfg.USE_AMP):
            outputs = model(images)
            losses = criterion(outputs, targets)
        
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.GRAD_CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()
        
        for key, val in losses.items():
            running_losses[key] += val.item()
        num_batches += 1
        
        pbar.set_postfix({
            "loss": f"{running_losses['total'] / num_batches:.4f}",
            "seg": f"{running_losses['seg'] / num_batches:.4f}",
            "hover": f"{running_losses['hover'] / num_batches:.4f}",
            "cls": f"{running_losses['cls'] / num_batches:.4f}",
        })
    
    avg_losses = {k: v / max(num_batches, 1) for k, v in running_losses.items()}
    torch.cuda.empty_cache()
    gc.collect()
    return avg_losses


@torch.no_grad()
def validate(model, dataloader, criterion, device, epoch, cfg):
    """Run validation loss pass."""
    model.eval()
    running_losses = defaultdict(float)
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [ValLoss]", leave=False)
    for batch in pbar:
        images = batch["image"].to(device)
        targets = move_targets_to_device(batch, device)
        
        with autocast(enabled=cfg.USE_AMP):
            outputs = model(images)
            losses = criterion(outputs, targets)
        
        for key, val in losses.items():
            running_losses[key] += val.item()
        num_batches += 1
    
    avg_losses = {k: v / max(num_batches, 1) for k, v in running_losses.items()}
    return avg_losses


# ============================================================
# DATA LOADING
# ============================================================
def create_data_loaders(cfg: TrainingConfig, fold_id: int):
    """
    Create train/val/test dataloaders for given fold.
    
    Supports PanNuke dataset with 3-fold cross-validation split.
    """
    try:
        from src.dataset import PanNukeDataset
    except ImportError:
        print("ERROR: Could not import PanNukeDataset from src.dataset")
        print("Please ensure src/dataset.py exists with PanNukeDataset class")
        return None, None, None
    
    print(f"Loading fold {fold_id} data from {cfg.DATA_DIR}...")
    
    try:
        # Test fold
        test_dataset = PanNukeDataset(
            data_dir=cfg.DATA_DIR,
            fold=fold_id,
            split='test',
            patch_size=cfg.PATCH_SIZE,
            augment=False,
            preprocessing=cfg.CACHE_PREPROCESS,
        )
        
        # Train fold (use other folds for training)
        train_fold_1 = fold_id % 3 + 1  # Rotate fold numbers
        train_fold_2 = (fold_id + 1) % 3 + 1
        
        train_dataset = PanNukeDataset(
            data_dir=cfg.DATA_DIR,
            fold=train_fold_1,
            split='train',
            patch_size=cfg.PATCH_SIZE,
            augment=True,
            preprocessing=cfg.CACHE_PREPROCESS,
        )
        
        # Val fold (20% of training)
        val_dataset = PanNukeDataset(
            data_dir=cfg.DATA_DIR,
            fold=train_fold_2,
            split='train',
            patch_size=cfg.PATCH_SIZE,
            augment=False,
            preprocessing=cfg.CACHE_PREPROCESS,
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=True,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=True,
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.BATCH_SIZE,
            shuffle=False,
            num_workers=cfg.NUM_WORKERS,
            pin_memory=True,
        )
        
        print(f"[+] Train loader: {len(train_dataset)} samples")
        print(f"[+] Val loader: {len(val_dataset)} samples")
        print(f"[+] Test loader: {len(test_dataset)} samples")
        
        return train_loader, val_loader, test_loader
    
    except Exception as e:
        print(f"ERROR loading dataset: {str(e)}")
        print("Make sure PanNuke data is in the correct directory structure:")
        print(f"  {cfg.DATA_DIR}/fold1/images/*.npy")
        print(f"  {cfg.DATA_DIR}/fold1/masks/*.npy")
        return None, None, None



# ============================================================
# MAIN TRAINING ORCHESTRATION
# ============================================================
def train_cellvit(cfg: TrainingConfig, fold_id: int = 1):
    """
    Main training function for CellViT on a single fold.
    
    Args:
        cfg: Training configuration
        fold_id: Which fold to use as test set (1, 2, or 3)
    """
    print(f"\n{'='*60}")
    print(f"Training CellViT - Fold {fold_id} (Test) vs Others (Train+Val)")
    print(f"{'='*60}\n")
    
    device = cfg.DEVICE
    print(f"Device: {device}")
    print(f"Batch Size: {cfg.BATCH_SIZE}")
    print(f"Epochs: {cfg.NUM_EPOCHS}")
    print(f"Learning Rate: {cfg.LEARNING_RATE}")
    print(f"AMP Enabled: {cfg.USE_AMP}\n")
    
    # =====================================================
    # SETUP PATHS & CHECKPOINTS
    # =====================================================
    checkpoint_path = cfg.CHECKPOINT_DIR / f"fold{fold_id}_best.pth"
    resume_path = cfg.CHECKPOINT_DIR / f"fold{fold_id}_resume.pth"
    result_path = cfg.OUTPUT_DIR / f"fold{fold_id}_results.json"
    
    # =====================================================
    # LOAD DATA
    # =====================================================
    print("Loading data...")
    train_loader, val_loader, test_loader = create_data_loaders(cfg, fold_id)
    
    if train_loader is None:
        print("ERROR: Could not create dataloaders. Ensure dataset is properly configured.")
        return {}
    
    # =====================================================
    # BUILD MODEL
    # =====================================================
    print("Building CellViT model...")
    try:
        from src.model import CellViT
        model = CellViT(
            encoder_name=cfg.ENCODER_NAME,
            pretrained=cfg.ENCODER_PRETRAINED,
            num_classes=cfg.NUM_CLASSES,
            decoder_channels=cfg.DECODER_CHANNELS,
            img_size=cfg.PATCH_SIZE,
        ).to(device)
    except ImportError:
        print("ERROR: Could not import CellViT from src.model")
        print("Please ensure src/model.py exists with CellViT class")
        return {}
    
    if cfg.FREEZE_ENCODER:
        for param in model.encoder.parameters():
            param.requires_grad = False
        print("Encoder weights frozen.")
    
    # =====================================================
    # OPTIMIZER & SCHEDULER
    # =====================================================
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    
    scheduler = WarmupCosineScheduler(
        optimizer,
        cfg.WARMUP_EPOCHS,
        cfg.NUM_EPOCHS
    )
    
    early_stopper = EarlyStopping(patience=cfg.PATIENCE, mode="min")
    scaler = GradScaler(enabled=cfg.USE_AMP)
    
    # =====================================================
    # LOSS FUNCTION
    # =====================================================
    criterion = CellViTLoss(
        lambda_seg=cfg.LAMBDA_SEG,
        lambda_hover=cfg.LAMBDA_HOVER,
        lambda_cls=cfg.LAMBDA_CLS,
        class_weights=None,
    )
    
    # =====================================================
    # RESUME TRAINING IF EXISTS
    # =====================================================
    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    history = {
        "train_loss": [],
        "train_seg": [],
        "train_hover": [],
        "train_cls": [],
        "val_loss": [],
        "val_seg": [],
        "val_hover": [],
        "val_cls": [],
        "val_mPQ": [],
        "val_F1_detection": [],
        "lr": [],
    }
    
    if resume_path.exists():
        print(f"Resuming from checkpoint...")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt["best_val_loss"]
        best_epoch = ckpt["best_epoch"]
        history = ckpt["history"]
        print(f"Continuing from epoch {ckpt['epoch']}")
    
    # =====================================================
    # TRAINING LOOP
    # =====================================================
    try:
        for epoch in range(start_epoch, cfg.NUM_EPOCHS + 1):
            # Train
            train_losses = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device, epoch, cfg
            )
            
            # Validate
            val_losses = validate(
                model, val_loader, criterion, device, epoch, cfg
            )
            
            # Evaluate metrics
            val_metrics = evaluate_model(
                model, val_loader, device, num_classes=cfg.NUM_CELL_TYPES, cfg=cfg
            )
            
            scheduler.step()
            current_lr = scheduler.get_lr()[0]
            
            # Log history
            history["train_loss"].append(train_losses["total"])
            history["train_seg"].append(train_losses["seg"])
            history["train_hover"].append(train_losses["hover"])
            history["train_cls"].append(train_losses["cls"])
            
            history["val_loss"].append(val_losses["total"])
            history["val_seg"].append(val_losses["seg"])
            history["val_hover"].append(val_losses["hover"])
            history["val_cls"].append(val_losses["cls"])
            
            history["val_mPQ"].append(val_metrics["mPQ"])
            history["val_F1_detection"].append(val_metrics["F1_detection"])
            history["lr"].append(current_lr)
            
            print(
                f"Epoch {epoch:02d}/{cfg.NUM_EPOCHS} | "
                f"Train Loss: {train_losses['total']:.4f} | "
                f"Val Loss: {val_losses['total']:.4f} | "
                f"mPQ: {val_metrics['mPQ']:.4f} | "
                f"F1: {val_metrics['F1_detection']:.4f} | "
                f"LR: {current_lr:.2e}"
            )
            
            # Save best model
            if val_losses["total"] < best_val_loss:
                best_val_loss = val_losses["total"]
                best_epoch = epoch
                
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": best_val_loss,
                        "val_mPQ": val_metrics["mPQ"],
                        "val_F1_detection": val_metrics["F1_detection"],
                    },
                    checkpoint_path,
                )
                print("Best checkpoint updated.")
            
            # Save resume checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                resume_path,
            )
            
            torch.cuda.empty_cache()
            gc.collect()
            
            # Early stopping
            if early_stopper(val_losses["total"]):
                print(f"Early stopping triggered at epoch {epoch}")
                break
    
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        return history
    
    except Exception as e:
        import traceback; print(f"\nTraining crashed: {str(e)}"); traceback.print_exc()
        print("Run again to auto-resume from latest checkpoint.")
        return history
    
    # =====================================================
    # TEST BEST MODEL
    # =====================================================
    print(f"\nLoading best checkpoint for Fold {fold_id}...")
    
    if not checkpoint_path.exists():
        print("ERROR: Best checkpoint not found.")
        return history
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    
    fold_results = evaluate_model(
        model, test_loader, device, num_classes=cfg.NUM_CELL_TYPES, cfg=cfg
    )
    
    fold_results["fold"] = fold_id
    fold_results["best_epoch"] = best_epoch
    fold_results["best_val_loss"] = float(best_val_loss)
    
    # Save fold results
    with open(result_path, 'w') as f:
        json.dump(fold_results, f, indent=2)
    
    print(f"\nFold {fold_id} Results:")
    print(f"mPQ: {fold_results['mPQ']:.4f}")
    print(f"F1: {fold_results['F1_detection']:.4f}")
    print(f"Saved to {result_path}")
    
    # Cleanup
    if resume_path.exists():
        resume_path.unlink()
    
    del model, optimizer, criterion
    torch.cuda.empty_cache()
    gc.collect()
    
    return history


# ============================================================
# ENTRY POINT
# ============================================================
def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="CellViT Training Script - Assignment 2 Improved",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration YAML file"
    )
    
    # Fold and cross-validation
    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Test fold ID (1, 2, or 3)"
    )
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    
    # Training options
    parser.add_argument(
        "--freeze_encoder",
        action="store_true",
        default=False,
        help="Freeze encoder weights for transfer learning"
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        default=True,
        help="Use Automatic Mixed Precision"
    )
    parser.add_argument(
        "--all_folds",
        action="store_true",
        default=False,
        help="Train all 3 folds sequentially with CV summary"
    )
    parser.add_argument(
        "--save_config",
        action="store_true",
        default=False,
        help="Save final merged config to output directory"
    )
    
    args = parser.parse_args()
    
    # =====================================================
    # LOAD AND MERGE CONFIGURATIONS
    # =====================================================
    print("\n" + "="*70)
    print("CellViT Training - Configuration Setup")
    print("="*70 + "\n")
    
    # Load YAML config
    config_path = Path(args.config)
    yaml_config = load_yaml_config(config_path)
    
    # Merge with CLI arguments
    merged_config = merge_config_with_args(yaml_config, args)
    
    # Create TrainingConfig object
    cfg = TrainingConfig(args=args, yaml_config=merged_config)
    cfg.print_summary()
    
    # Set seed
    set_seed(cfg.SEED)
    
    # Save merged config if requested
    if args.save_config:
        config_save_path = cfg.OUTPUT_DIR / "config_merged.yaml"
        with open(config_save_path, 'w') as f:
            yaml.dump(merged_config, f, default_flow_style=False, sort_keys=False)
        print(f"[+] Merged config saved to {config_save_path}\n")
    
    # =====================================================
    # TRAINING
    # =====================================================
    
    # Train single fold or all folds
    if args.all_folds:
        print("\n" + "="*60)
        print("Training CellViT on All 3 Folds")
        print("="*60)
        
        all_histories = []
        all_results = []
        
        for fold in [1, 2, 3]:
            print(f"\n>>> Training Fold {fold}/3")
            history = train_cellvit(cfg, fold_id=fold)
            all_histories.append(history)
            
            result_path = cfg.OUTPUT_DIR / f"fold{fold}_results.json"
            if result_path.exists():
                with open(result_path, 'r') as f:
                    results = json.load(f)
                    all_results.append(results)
        
        # Summary
        print("\n" + "="*60)
        print("CROSS-VALIDATION SUMMARY")
        print("="*60)
        if all_results:
            mPQs = [r.get('mPQ', 0) for r in all_results]
            f1s = [r.get('F1_detection', 0) for r in all_results]
            print(f"Mean mPQ: {np.mean(mPQs):.4f} ± {np.std(mPQs):.4f}")
            print(f"Mean F1: {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
            
            # Save summary
            summary = {
                "all_folds_results": all_results,
                "mean_mPQ": float(np.mean(mPQs)),
                "std_mPQ": float(np.std(mPQs)),
                "mean_F1": float(np.mean(f1s)),
                "std_F1": float(np.std(f1s)),
                "config": cfg.to_dict(),
            }
            summary_path = cfg.OUTPUT_DIR / "cv_summary.json"
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"\nSummary saved to {summary_path}")
    
    else:
        # Single fold
        history = train_cellvit(cfg, fold_id=args.fold)
        
        # Save history
        history_path = cfg.OUTPUT_DIR / f"fold{args.fold}_history.json"
        with open(history_path, 'w') as f:
            # Convert to serializable format
            serializable_history = {}
            for k, v in history.items():
                if isinstance(v, list):
                    serializable_history[k] = [float(x) if isinstance(x, (np.number, torch.Tensor)) else x for x in v]
                else:
                    serializable_history[k] = v
            json.dump(serializable_history, f, indent=2)
        
        print(f"\nTraining complete! History saved to {history_path}")


if __name__ == "__main__":
    main()
