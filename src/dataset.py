"""
Dataset Classes for Nuclei Segmentation

Supports:
- PanNuke dataset (5 cell types, 3-fold split)
- Data augmentation (Albumentations)
- Stain normalization (Macenko)
- HoVer map generation
"""

import os
import json
import numpy as np
import cv2
import zipfile
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from scipy import ndimage


class MacenkoNormalizer:
    """
    Macenko stain normalization for H&E histopathology images.
    
    Reference: Macenko et al. (2009) "A method for normalizing histology slides 
    for quantitative analysis"
    """
    
    def __init__(self, ref_image: Optional[np.ndarray] = None):
        """
        Args:
            ref_image: reference image for stain normalization (H, W, 3)
        """
        self.ref_conc = None
        if ref_image is not None:
            self.fit(ref_image)
    
    def fit(self, image: np.ndarray):
        """Learn stain concentrations from reference image."""
        self.ref_conc = self._get_concentrations(image)
    
    def transform(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to reference stain."""
        if self.ref_conc is None:
            return image
        
        conc = self._get_concentrations(image)
        return self._apply_normalization(image, conc, self.ref_conc)
    
    def _get_concentrations(self, image: np.ndarray) -> np.ndarray:
        """Extract stain concentrations using sparse NMF."""
        # Convert to OD space
        image_float = image.astype(np.float32) / 255.0
        od = -np.log(image_float + 1e-8)
        
        # Compute SVD
        h, w = od.shape[:2]
        od_reshaped = od.reshape(-1, 3)
        _, _, vt = np.linalg.svd(od_reshaped - od_reshaped.mean(axis=0), full_matrices=False)
        
        # Get stain matrix (first two singular vectors)
        stain_matrix = vt[:2, :].T
        
        # Compute concentrations
        concentrations = od_reshaped @ np.linalg.pinv(stain_matrix.T)
        
        return concentrations[:, :2]  # Return top 2 concentrations
    
    def _apply_normalization(
        self,
        image: np.ndarray,
        conc: np.ndarray,
        ref_conc: np.ndarray
    ) -> np.ndarray:
        """Apply normalization to image."""
        # Normalize concentrations
        conc_norm = conc.copy()
        ref_conc_norm = ref_conc.copy()
        
        # Percentile normalization
        conc_norm = np.percentile(conc, 99, axis=0)
        ref_conc_norm = np.percentile(ref_conc, 99, axis=0)
        
        # Scale concentrations
        image_float = image.astype(np.float32) / 255.0
        od = -np.log(image_float + 1e-8)
        
        # Reconstruct image
        h, w = image.shape[:2]
        od_reshaped = od.reshape(-1, 3)
        
        # Simple stain matrix (hardcoded HE stains)
        stain_ref = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
        
        # Normalize
        conc_reshaped = od_reshaped @ np.linalg.pinv(stain_ref.T)
        conc_reshaped[:, 0] = conc_reshaped[:, 0] * ref_conc_norm[0] / (conc_norm[0] + 1e-8)
        conc_reshaped[:, 1] = conc_reshaped[:, 1] * ref_conc_norm[1] / (conc_norm[1] + 1e-8)
        
        od_normalized = conc_reshaped @ stain_ref.T
        image_normalized = np.exp(-od_normalized)
        image_normalized = image_normalized.reshape(h, w, 3)
        image_normalized = np.clip(image_normalized * 255, 0, 255).astype(np.uint8)
        
        return image_normalized


class NucleiSegmentationDataset(Dataset):
    """Base class for nuclei segmentation datasets."""
    
    def __init__(
        self,
        data_dir: Path,
        split: str = 'train',
        patch_size: int = 256,
        augment: bool = True,
        preprocessing: bool = True,
        cache_preprocessed: bool = True,
    ):
        """
        Args:
            data_dir: path to dataset directory
            split: 'train', 'val', or 'test'
            patch_size: size of image patches
            augment: apply data augmentation
            preprocessing: apply stain normalization
            cache_preprocessed: cache preprocessed images in memory
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.patch_size = patch_size
        self.augment = augment and (split == 'train')
        self.preprocessing = preprocessing
        self.cache_preprocessed = cache_preprocessed
        
        self.images = []
        self.masks = []
        self.class_maps = []
        
        self.stain_normalizer = MacenkoNormalizer() if preprocessing else None
        
        # Augmentation pipeline
        if self.augment:
            self.augmentation = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=180, p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.GaussNoise(p=0.2),
                A.GaussianBlur(p=0.2),
                A.ColorJitter(p=0.2),
            ], bbox_params=A.BboxParams(format='pascal_voc', min_visibility=0.3))
        else:
            self.augmentation = None
        
        # Normalization
        self.normalize = A.Compose([
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ])
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Apply stain normalization."""
        if self.preprocessing and self.stain_normalizer is not None:
            image = self.stain_normalizer.transform(image)
        return image
    
    def _augment(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation."""
        if self.augmentation is None:
            return image, mask
        
        # Augment
        augmented = self.augmentation(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']
        
        return image, mask
    
    def generate_hover_maps(self, instance_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate HoVer (horizontal-vertical) distance maps from instance mask.
        
        Args:
            instance_mask: (H, W) with unique integer IDs for each nucleus
        
        Returns:
            hover_h: (H, W) horizontal distance map
            hover_v: (H, W) vertical distance map
        """
        H, W = instance_mask.shape
        hover_h = np.zeros((H, W), dtype=np.float32)
        hover_v = np.zeros((H, W), dtype=np.float32)
        
        for inst_id in np.unique(instance_mask):
            if inst_id == 0:  # Skip background
                continue
            
            # Get mask for this instance
            inst_mask = (instance_mask == inst_id).astype(np.uint8)
            
            # Compute distance transform
            dist_map = ndimage.distance_transform_edt(inst_mask)
            
            # Get centroid
            coords = np.argwhere(inst_mask > 0)
            cy, cx = coords.mean(axis=0)
            
            # Compute relative position maps
            yy, xx = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')
            
            hover_h_inst = xx - cx
            hover_v_inst = yy - cy
            
            # Apply to instance region
            hover_h[inst_mask > 0] = hover_h_inst[inst_mask > 0]
            hover_v[inst_mask > 0] = hover_v_inst[inst_mask > 0]
        
        return hover_h, hover_v
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            dict with keys:
                'image': (3, H, W) normalized RGB image
                'binary_mask': (H, W) binary segmentation mask
                'hover_h': (H, W) horizontal distance map
                'hover_v': (H, W) vertical distance map
                'class_map': (H, W) semantic class map
        """
        raise NotImplementedError("Subclasses must implement __getitem__")


class PanNukeDataset(NucleiSegmentationDataset):
    """
    PanNuke Dataset - Multi-tissue nuclei segmentation.
    
    5 cell types: Neoplastic, Inflammatory, Connective, Dead, Epithelial
    3-fold cross-validation split
    Data stored as numpy arrays: images (N, 256, 256, 3), masks (N, 256, 256, 6)
    """
    
    def __init__(
        self,
        data_dir: Path = Path("data/pannuke"),
        fold: int = 1,
        split: str = 'train',
        patch_size: int = 256,
        augment: bool = True,
        preprocessing: bool = True,
    ):
        """
        Args:
            data_dir: path to PanNuke directory (root containing fold1, fold2, fold3)
            fold: which fold (1, 2, or 3) - for CV
            split: 'train' (other 2 folds), 'val' (subset), 'test' (fold)
            patch_size: patch size (not used for PanNuke as it's pre-256x256)
            augment: apply augmentation
            preprocessing: apply stain normalization
        """
        super().__init__(
            data_dir=data_dir,
            split=split,
            patch_size=patch_size,
            augment=augment,
            preprocessing=preprocessing,
        )
        
        self.fold = fold
        self.data_dir = Path(data_dir)
        self.class_names = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
        self.num_classes = len(self.class_names)
        
        # Will be filled by _load_pannuke
        self.images_array = None
        self.masks_array = None
        self.types_array = None
        self.indices = []
        self.image_file_paths = []
        self.mask_file_paths = []
        
        # Load dataset
        self._load_pannuke()
    
    def _load_pannuke(self):
        """Load PanNuke numpy arrays from fold directories."""
        fold_dir = self.data_dir / f"fold{self.fold}"
        images_dir = fold_dir / "images"
        masks_dir = fold_dir / "masks"
        
        if not fold_dir.exists():
            print(f"Warning: Fold directory {fold_dir} not found. Dataset will be empty.")
            return
        
        print(f"Loading fold {self.fold} from {fold_dir}")
        
        try:
            # First, try to load individual .npy files (split format)
            img_files = sorted(images_dir.glob("*.npy"))
            mask_files = sorted(masks_dir.glob("*.npy"))
            
            if len(img_files) > 0 and len(mask_files) > 0:
                # Load individual files based on split
                self.image_file_paths = []
                self.mask_file_paths = []
                
                for img_file in img_files:
                    # Filter by split type (train_, val_, test_)
                    if self.split == 'test' and 'test_' in img_file.name:
                        self.image_file_paths.append(img_file)
                    elif self.split == 'val' and 'val_' in img_file.name:
                        self.image_file_paths.append(img_file)
                    elif self.split == 'train' and 'train_' in img_file.name:
                        self.image_file_paths.append(img_file)
                
                # Match mask files
                for img_path in self.image_file_paths:
                    # Convert image filename to mask filename
                    mask_name = img_path.name.replace('image_', 'mask_')
                    mask_path = masks_dir / mask_name
                    if mask_path.exists():
                        self.mask_file_paths.append(mask_path)
                
                if len(self.image_file_paths) > 0:
                    print(f"[+] Found {len(self.image_file_paths)} individual {self.split} samples in fold {self.fold}")
                    # Don't load arrays into memory, load on-demand in __getitem__
                    return
            
            # Fallback: Load from large numpy arrays
            images_path = images_dir / "images.npy"
            masks_path = masks_dir / "masks.npy"
            types_path = images_dir / "types.npy"
            
            if images_path.exists() and masks_path.exists():
                self.images_array = np.load(images_path)  # (N, 256, 256, 3)
                self.masks_array = np.load(masks_path)    # (N, 256, 256, 6)
                
                if types_path.exists():
                    self.types_array = np.load(types_path)  # (N,) - class types
                else:
                    self.types_array = np.zeros(len(self.images_array), dtype=np.int32)
                
                num_samples = len(self.images_array)
                
                # Split based on fold and split type
                if self.split == 'test':
                    # Use entire fold as test set
                    self.indices = list(range(num_samples))
                elif self.split == 'train':
                    # Use other 2 folds for training
                    self.indices = list(range(num_samples))  # Will get other folds in train_loader
                elif self.split == 'val':
                    # Use 20% of samples as validation
                    val_size = max(1, num_samples // 5)
                    self.indices = list(range(num_samples - val_size, num_samples))
                else:
                    self.indices = list(range(num_samples))
                
                print(f"[+] Loaded {len(self.indices)} samples from fold {self.fold} ({self.split})")
                print(f"    Images shape: {self.images_array.shape}, Masks shape: {self.masks_array.shape}")
            
            else:
                print(f"Warning: Could not find data files in {fold_dir}")
        
        except Exception as e:
            print(f"Error loading PanNuke data: {e}")
    
    def __len__(self) -> int:
        """Return number of samples."""
        if hasattr(self, 'image_file_paths') and len(self.image_file_paths) > 0:
            return len(self.image_file_paths)
        return len(self.indices) if self.images_array is not None else 0
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load and process sample from numpy arrays or individual files."""
        # Load from individual files if available
        if hasattr(self, 'image_file_paths') and len(self.image_file_paths) > 0:
            image = np.load(self.image_file_paths[idx])  # (256, 256, 3)
            mask_data = np.load(self.mask_file_paths[idx])  # (256, 256, 6)
        else:
            # Load from arrays
            if self.images_array is None:
                raise RuntimeError("Dataset not loaded properly")
            
            # Get actual index from indices list
            actual_idx = self.indices[idx]
            
            # Get image and mask from arrays
            image = self.images_array[actual_idx].copy()  # (256, 256, 3)
            mask_data = self.masks_array[actual_idx].copy()  # (256, 256, 6)
        
        # Parse mask data (6 channels: 5 classes + 1 boundary/edge)
        # Take argmax of first 5 channels to get class map
        class_map = np.argmax(mask_data[:, :, :5], axis=2)  # (256, 256)
        binary_mask = (class_map > 0).astype(np.uint8)  # Any nucleus = 1
        
        # Generate instance IDs from binary mask
        instance_mask, num_instances = ndimage.label(binary_mask)
        
        # Preprocess (stain normalization)
        image = self._preprocess_image(image)
        
        # Augment
        if self.augment:
            image, binary_mask = self._augment(image, binary_mask)
        
        # Generate HoVer maps
        hover_h, hover_v = self.generate_hover_maps(instance_mask)
        
        # Normalize and tensorize
        normalized = self.normalize(image=image)
        image_tensor = normalized['image']  # (3, 256, 256)
        
        return {
            'image': image_tensor,
            'binary_mask': torch.from_numpy(binary_mask).long(),
            'hover_h': torch.from_numpy(hover_h).float(),
            'hover_v': torch.from_numpy(hover_v).float(),
            'class_map': torch.from_numpy(class_map).long(),
        }


class MoNuSegDataset(NucleiSegmentationDataset):
    """
    MoNuSeg Dataset - Multi-organ nuclei segmentation challenge.
    
    Binary nuclei segmentation across 4 organs.
    """
    
    def __init__(
        self,
        data_dir: Path = Path("data/monuseg"),
        split: str = 'train',
        patch_size: int = 256,
        augment: bool = True,
        preprocessing: bool = True,
    ):
        """
        Args:
            data_dir: path to MoNuSeg directory
            split: 'train' or 'test'
            patch_size: patch size
            augment: apply augmentation
            preprocessing: apply stain normalization
        """
        super().__init__(
            data_dir=data_dir,
            split=split,
            patch_size=patch_size,
            augment=augment,
            preprocessing=preprocessing,
        )
        
        self.data_dir = Path(data_dir)
        self.class_names = ["Nucleus"]  # Binary classification
        self.num_classes = 1
        
        # Load dataset
        self._load_monuseg()
    
    def _load_monuseg(self):
        """Load MoNuSeg images and masks."""
        split_dir = self.data_dir / self.split
        
        if split_dir.exists():
            image_files = sorted(split_dir.glob("*.tif")) + sorted(split_dir.glob("*.png"))
            
            for img_file in image_files:
                if "mask" not in img_file.name:
                    mask_file = img_file.parent / img_file.name.replace(".tif", "_mask.tif")
                    
                    if mask_file.exists():
                        self.images.append(str(img_file))
                        self.masks.append(str(mask_file))
        
        print(f"Loaded {len(self.images)} samples from {self.split} split")
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Load and process sample."""
        # Load image and mask
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask_image = cv2.imread(self.masks[idx], cv2.IMREAD_GRAYSCALE)
        binary_mask = (mask_image > 128).astype(np.uint8)
        instance_mask = ndimage.label(binary_mask)[0]
        
        # All nuclei are class 1 in MoNuSeg
        class_map = np.ones_like(binary_mask)
        class_map[binary_mask == 0] = 0
        
        # Preprocess
        image = self._preprocess_image(image)
        
        # Augment
        if self.augment:
            image, binary_mask = self._augment(image, binary_mask)
        
        # Generate HoVer maps
        hover_h, hover_v = self.generate_hover_maps(instance_mask)
        
        # Normalize image
        normalized = self.normalize(image=image)
        image_tensor = normalized['image']
        
        return {
            'image': image_tensor,
            'binary_mask': torch.from_numpy(binary_mask).long(),
            'hover_h': torch.from_numpy(hover_h).float(),
            'hover_v': torch.from_numpy(hover_v).float(),
            'class_map': torch.from_numpy(class_map).long(),
        }
