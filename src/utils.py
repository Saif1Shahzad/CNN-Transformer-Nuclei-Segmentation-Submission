"""
Utility Functions for Training and Evaluation

Includes:
- Logging setup
- Checkpoint save/load
- Metrics computation
- File handling
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch


# ============================================================
# LOGGING
# ============================================================
def setup_logging(
    log_dir: Path,
    run_name: str = "experiment",
    level: int = logging.INFO
) -> logging.Logger:
    """
    Setup logging to file and console.
    
    Args:
        log_dir: directory to save logs
        run_name: name of the run
        level: logging level
    
    Returns:
        logger instance
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger(run_name)
    logger.setLevel(level)
    
    # File handler
    log_file = log_dir / f"{run_name}.log"
    fh = logging.FileHandler(log_file)
    fh.setLevel(level)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================
def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    checkpoint_path: Path,
    **kwargs
) -> None:
    """
    Save training checkpoint.
    
    Args:
        model: model to save
        optimizer: optimizer state
        epoch: current epoch
        metrics: metric dictionary
        checkpoint_path: path to save checkpoint
        **kwargs: additional data to save
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }
    checkpoint.update(kwargs)
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device('cpu'),
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: path to checkpoint
        model: model to load state into
        optimizer: optimizer to load state into (optional)
        device: device to load to
        strict: enforce strict state dict matching
    
    Returns:
        checkpoint dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    return checkpoint


# ============================================================
# METRICS AND EVALUATION
# ============================================================
def compute_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    metrics: Optional[list] = None,
) -> Dict[str, float]:
    """
    Compute evaluation metrics for segmentation.
    
    Args:
        pred_mask: predicted segmentation mask (H, W)
        gt_mask: ground truth segmentation mask (H, W)
        metrics: list of metrics to compute ('dice', 'iou', 'f1')
    
    Returns:
        dictionary of computed metrics
    """
    if metrics is None:
        metrics = ['dice', 'iou']
    
    results = {}
    
    # Dice coefficient
    if 'dice' in metrics:
        intersection = (pred_mask * gt_mask).sum()
        cardinality = pred_mask.sum() + gt_mask.sum()
        dice = 2.0 * intersection / (cardinality + 1e-6)
        results['dice'] = float(dice)
    
    # IoU
    if 'iou' in metrics:
        intersection = (pred_mask * gt_mask).sum()
        union = (pred_mask + gt_mask - pred_mask * gt_mask).sum()
        iou = intersection / (union + 1e-6)
        results['iou'] = float(iou)
    
    # F1
    if 'f1' in metrics:
        tp = (pred_mask * gt_mask).sum()
        fp = (pred_mask * (1 - gt_mask)).sum()
        fn = ((1 - pred_mask) * gt_mask).sum()
        
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        results['f1'] = float(f1)
    
    return results


# ============================================================
# FILE HANDLING
# ============================================================
def save_json(data: Dict[str, Any], path: Path) -> None:
    """Save dictionary to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: Path) -> Dict[str, Any]:
    """Load dictionary from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def save_metrics(
    metrics: Dict[str, float],
    path: Path,
    epoch: Optional[int] = None,
) -> None:
    """
    Save metrics to JSON file.
    
    Args:
        metrics: dictionary of metrics
        path: file path
        epoch: epoch number (for naming)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy/torch types to Python types
    serializable = {}
    for k, v in metrics.items():
        if isinstance(v, (np.ndarray, torch.Tensor)):
            serializable[k] = v.tolist()
        elif isinstance(v, (np.number, np.floating)):
            serializable[k] = float(v)
        else:
            serializable[k] = v
    
    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)


# ============================================================
# MODEL UTILITIES
# ============================================================
def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Returns:
        dict with 'total', 'trainable', 'frozen' counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': frozen,
    }


def print_model_summary(model: torch.nn.Module) -> None:
    """Print model architecture summary."""
    params = count_parameters(model)
    
    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60)
    print(f"Total Parameters: {params['total']:,}")
    print(f"Trainable Parameters: {params['trainable']:,}")
    print(f"Frozen Parameters: {params['frozen']:,}")
    print("="*60 + "\n")


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate from optimizer."""
    return optimizer.param_groups[0]['lr']


def set_learning_rate(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Set learning rate for all param groups."""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


# ============================================================
# VISUALIZATION UTILITIES
# ============================================================
def get_class_colors() -> Dict[int, tuple]:
    """Get RGB colors for different nuclei classes."""
    return {
        0: (0, 0, 0),          # Background: Black
        1: (255, 0, 0),        # Neoplastic: Red
        2: (0, 0, 255),        # Inflammatory: Blue
        3: (255, 165, 0),      # Connective: Orange
        4: (128, 128, 128),    # Dead: Gray
        5: (0, 255, 0),        # Epithelial: Green
    }


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.3,
    color: tuple = (255, 0, 0),
) -> np.ndarray:
    """
    Overlay mask on image.
    
    Args:
        image: (H, W, 3) RGB image
        mask: (H, W) binary mask
        alpha: transparency (0-1)
        color: RGB color tuple
    
    Returns:
        overlay image
    """
    overlay = image.copy().astype(np.float32)
    mask_bool = mask.astype(bool)
    
    for c in range(3):
        overlay[mask_bool, c] = (
            overlay[mask_bool, c] * (1 - alpha) + color[c] * alpha
        )
    
    return np.clip(overlay, 0, 255).astype(np.uint8)


# ============================================================
# TENSOR UTILITIES
# ============================================================
def to_device(data, device):
    """Move data to device (handles dicts, lists, tensors)."""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(to_device(item, device) for item in data)
    else:
        return data


def detach_to_numpy(tensor):
    """Convert tensor to numpy array."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor
