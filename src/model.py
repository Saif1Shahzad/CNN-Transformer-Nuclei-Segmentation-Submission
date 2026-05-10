"""
CellViT Model Architecture - Vision Transformer + CNN Decoder

Hybrid architecture combining:
- ViT-base encoder (pretrained on ImageNet-21k) for feature extraction
- CNN decoder with skip connections for segmentation
- Multi-task heads for instance, hover, and class prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import timm
from einops import rearrange


class ViTEncoder(nn.Module):
    """Vision Transformer Encoder with intermediate feature extraction."""
    
    def __init__(self, model_name: str = "vit_base_patch16_224", pretrained: bool = True, img_size: int = 224):
        """
        Args:
            model_name: timm model name (e.g., 'vit_base_patch16_224')
            pretrained: load pretrained ImageNet-21k weights
            img_size: expected input size (for documentation, model is still for 224x224)
        """
        super().__init__()
        
        # Load ViT from timm
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.patch_embed = self.vit.patch_embed
        self.cls_token = self.vit.cls_token
        self.pos_embed = self.vit.pos_embed
        self.pos_drop = self.vit.pos_drop
        self.blocks = self.vit.blocks
        self.norm = self.vit.norm
        
        # Feature extraction at intermediate layers
        self.extract_layers = [2, 5, 8, 11]  # Extract from 4 depth levels
        self.embed_dim = self.vit.embed_dim
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, 3, 224, 224) input images
        
        Returns:
            dict with:
                'layer1': (B, C, H, W) from layer 2
                'layer2': (B, C, H, W) from layer 5
                'layer3': (B, C, H, W) from layer 8
                'layer4': (B, C, H, W) from layer 11 (final)
        """
        B = x.shape[0]
        
        # Patch embedding: (B, 3, 224, 224) -> (B, N+1, 768)
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        # Extract features at multiple depths
        features = {}
        
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.extract_layers:
                # Remove cls token and reshape to spatial format
                feat = x[:, 1:, :]  # (B, N, 768)
                # Reshape to (B, C, H, W) where H=W=14 for ViT-base
                B, N, C = feat.shape
                H = W = int(N ** 0.5)
                feat = feat.reshape(B, H, W, C).permute(0, 3, 1, 2)
                
                layer_idx = self.extract_layers.index(i) + 1
                features[f'layer{layer_idx}'] = feat
        
        # Final norm
        x = self.norm(x)
        
        return features


class ConvBnRelu(nn.Module):
    """Convolutional block: Conv2d -> BatchNorm -> ReLU"""
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DecoderBlock(nn.Module):
    """Decoder block: process features with skip connection."""
    
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        
        # Process features with skip connection (no spatial upsampling within block)
        # Concatenation happens in the channel dimension
        self.conv1 = ConvBnRelu(in_channels + skip_channels, out_channels)
        self.conv2 = ConvBnRelu(out_channels, out_channels)
        
        # For case without skip connection
        self.conv1_no_skip = ConvBnRelu(in_channels, out_channels)
    
    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            # Concatenate along channel dimension
            x = torch.cat([x, skip], dim=1)
            x = self.conv1(x)
        else:
            x = self.conv1_no_skip(x)
        
        x = self.conv2(x)
        return x


class TaskDecoder(nn.Module):
    """Multi-task decoder producing segmentation, hover, and class predictions."""
    
    def __init__(self, in_channels: int, num_classes: int = 5):
        super().__init__()
        
        # Segmentation head (binary: background + foreground)
        self.seg_head = nn.Sequential(
            ConvBnRelu(in_channels, in_channels),
            nn.Conv2d(in_channels, 2, kernel_size=1)  # 2 classes for segmentation
        )
        
        # HoVer head (horizontal + vertical distance maps)
        self.hover_head = nn.Sequential(
            ConvBnRelu(in_channels, in_channels),
            nn.Conv2d(in_channels, 2, kernel_size=1)  # 2 channels for h, v
        )
        
        # Class head (semantic classification: 5 cell types)
        self.cls_head = nn.Sequential(
            ConvBnRelu(in_channels, in_channels),
            nn.Conv2d(in_channels, num_classes, kernel_size=1)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            'seg': self.seg_head(x),
            'hover': self.hover_head(x),
            'cls': self.cls_head(x),
        }


class CellViT(nn.Module):
    """
    CellViT - Hybrid Vision Transformer + CNN for Nuclei Segmentation.
    
    Architecture:
    - Encoder: ViT-base (patch_size=16, pretrained on ImageNet-21k)
    - Decoder: 4-stage CNN with skip connections
    - Multi-task heads: Instance segmentation, HoVer maps, semantic classification
    """
    
    def __init__(
        self,
        encoder_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        num_classes: int = 6,
        decoder_channels: List[int] = [512, 256, 128, 64],
        img_size: int = 256,
    ):
        """
        Args:
            encoder_name: ViT model name from timm
            pretrained: load pretrained weights
            num_classes: number of semantic classes (excluding background)
            decoder_channels: channels for each decoder level [d1, d2, d3, d4]
            img_size: input image size (should be divisible by 16 for ViT patch size)
        """
        super().__init__()
        
        self.encoder_name = encoder_name
        self.img_size = img_size
        self.num_classes = num_classes - 1 if num_classes > 1 else num_classes
        self.decoder_channels = decoder_channels
        
        # Encoder - use 224x224 as standard and resize inputs/outputs as needed
        self.encoder = ViTEncoder(model_name=encoder_name, pretrained=pretrained, img_size=224)
        encoder_dim = self.encoder.embed_dim  # 768 for ViT-base
        
        # Decoder stages - for 224x224 input (14x14 features)
        self.decoder4 = DecoderBlock(encoder_dim, encoder_dim, decoder_channels[0])  # 14x14 -> 28x28
        self.decoder3 = DecoderBlock(decoder_channels[0], encoder_dim, decoder_channels[1])  # 28x28 -> 56x56
        self.decoder2 = DecoderBlock(decoder_channels[1], encoder_dim, decoder_channels[2])  # 56x56 -> 112x112
        self.decoder1 = DecoderBlock(decoder_channels[2], encoder_dim, decoder_channels[3])  # 112x112 -> 224x224
        
        # Task decoder (produces seg, hover, cls outputs)
        self.task_decoder = TaskDecoder(decoder_channels[3], num_classes=self.num_classes)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W) input image of any size
        
        Returns:
            dict with:
                'seg': (B, 2, H, W) segmentation logits [background, foreground]
                'hover': (B, 2, H, W) HoVer map [horizontal, vertical]
                'cls': (B, num_classes, H, W) semantic class logits
        """
        B, _, H, W = x.shape
        
        # Resize input to 224x224 for ViT encoder
        if H != 224 or W != 224:
            x_resized = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        else:
            x_resized = x
        
        # Encoder: extract features at multiple scales (all 14x14 for 224x224 input)
        features = self.encoder(x_resized)
        layer1 = features['layer1']  # 14x14, 768
        layer2 = features['layer2']  # 14x14, 768
        layer3 = features['layer3']  # 14x14, 768
        layer4 = features['layer4']  # 14x14, 768 (final)
        
        # Decoder with skip connections and progressive upsampling
        # Process layer4 without upsampling yet
        d4 = self.decoder4(layer4, layer3)  # 14x14, 512 (combines layer4 and layer3)
        d4 = F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=False)  # 28x28
        
        # For d3, layer2 needs to be upsampled to match d4's size
        layer2_upsampled = F.interpolate(layer2, scale_factor=2, mode='bilinear', align_corners=False)  # 28x28
        d3 = self.decoder3(d4, layer2_upsampled)  # 28x28, 256
        d3 = F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=False)  # 56x56
        
        # For d2, layer1 needs to be upsampled to match d3's size
        layer1_upsampled = F.interpolate(layer1, scale_factor=4, mode='bilinear', align_corners=False)  # 56x56
        d2 = self.decoder2(d3, layer1_upsampled)  # 56x56, 128
        d2 = F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False)  # 112x112
        
        # Final decoder (no skip connection)
        d1 = self.decoder1(d2, None)  # 112x112, 64
        d1 = F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False)  # 224x224
        
        # Task heads
        outputs = self.task_decoder(d1)
        
        # Resize output to match input size
        if H != 224 or W != 224:
            outputs['seg'] = F.interpolate(outputs['seg'], size=(H, W), mode='bilinear', align_corners=False)
            outputs['hover'] = F.interpolate(outputs['hover'], size=(H, W), mode='bilinear', align_corners=False)
            outputs['cls'] = F.interpolate(outputs['cls'], size=(H, W), mode='bilinear', align_corners=False)
        
        return outputs
    
    def freeze_encoder(self):
        """Freeze encoder weights for transfer learning."""
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_encoder(self):
        """Unfreeze encoder weights."""
        for param in self.encoder.parameters():
            param.requires_grad = True
    
    def get_encoder_params(self):
        """Get encoder parameters for separate learning rate scheduling."""
        return list(self.encoder.parameters())
    
    def get_decoder_params(self):
        """Get decoder parameters."""
        return list(self.decoder1.parameters()) + \
               list(self.decoder2.parameters()) + \
               list(self.decoder3.parameters()) + \
               list(self.decoder4.parameters()) + \
               list(self.task_decoder.parameters())
