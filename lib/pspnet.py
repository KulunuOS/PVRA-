"""Implement PSPNet-style image feature extraction blocks for PVRA.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import torch
from torch import nn
from torch.nn import functional as F
import lib.extractors as extractors


class PSPModule(nn.Module):
    def __init__(self, features, out_features=1024, sizes=(1, 2, 3, 6)):
        super(PSPModule, self).__init__()
        self.stages = []
        self.stages = nn.ModuleList(
            [self._make_stage(features, size) for size in sizes]
        )
        self.bottleneck = nn.Conv2d(
            features * (len(sizes) + 1), out_features, kernel_size=1
        )
        self.relu = nn.ReLU()

    def _make_stage(self, features, size):
        prior = nn.AdaptiveAvgPool2d(output_size=(size, size))
        conv = nn.Conv2d(features, features, kernel_size=1, bias=False)
        return nn.Sequential(prior, conv)

    def forward(self, feats):
        h, w = feats.size(2), feats.size(3)
        priors = [
            F.upsample(input=stage(feats), size=(h, w), mode='bilinear')
            for stage in self.stages
        ] + [feats]
        bottle = self.bottleneck(torch.cat(priors, 1))
        return self.relu(bottle)


class PSPUpsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(PSPUpsample, self).__init__()
        self.conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.PReLU()
        )

    def forward(self, x):
        return self.conv(x)


class Modified_PSPNet(nn.Module):
    """
    A minimal PSPNet-like model returning only a segmentation output (seg_out).
    Unnecessary classification or fully-connected layers are removed.
    """
    def __init__(
        self,
        n_classes=22,
        sizes=(1, 2, 3, 6),
        psp_size=2048,
        deep_features_size=1024,
        backend='resnet18',
        pretrained=True
    ):
        super().__init__()
        
        # Backbone feature extractor (e.g. a ResNet variant).
        # In many torchvision backbones, the last layer is an FC layer for classification,
        # which we do NOT need for pure segmentation. 
        self.feats = getattr(extractors, backend)(pretrained=pretrained)

        # PSP module (pooling at multiple scales -> combined features)
        # "psp_size" is typically the channels of the final feature map from self.feats.
        # For ResNet18, you might need to adjust to 512 or 1024, depending on your architecture.
        self.psp = PSPModule(psp_size, 1024, sizes)

        # Dropout for regularization
        self.drop_1 = nn.Dropout2d(p=0.3)

        # Upsampling blocks to return feature map to higher resolution
        self.up_1 = PSPUpsample(1024, 256)
        self.up_2 = PSPUpsample(256, 64)
        self.up_3 = PSPUpsample(64, 64)

        self.drop_2 = nn.Dropout2d(p=0.15)

        # Final 1x1 convolution for segmentation, then log-softmax across channels
        self.final = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1),
            nn.LogSoftmax()
        )

        #   If your backbone has an 'fc' layer (common in torchvision ResNets),
        #   and you do not use it for segmentation, freeze it:
        if hasattr(self.feats, 'fc'):
            for param in self.feats.fc.parameters():
                param.requires_grad = False

    def forward(self, x):
        """
        Args:
            x (Tensor): Input image tensor of shape (B, C, H, W).

        Returns:
            seg_out (Tensor): Segmentation output of shape (B, n_classes, H, W),
                              where n_classes is the number of segmentation classes.
        """
        # 1) Extract feature maps using the backbone
        feat_map,_ = self.feats(x)
        
        # 2) Pass through PSP module and dropout
        x = self.psp(feat_map)
        x = self.drop_1(x)

        # 3) Upsample steps
        x = self.up_1(x)
        x = self.drop_2(x)
        x = self.up_2(x)
        x = self.drop_2(x)
        x = self.up_3(x)

        # 4) Final 1x1 conv + log-softmax for segmentation
        rgb_out = self.final(x)

        return rgb_out


class PSPNet(nn.Module):
    def __init__(
            self, n_classes=22, sizes=(1, 2, 3, 6), psp_size=2048,
            deep_features_size=1024, backend='resnet18', pretrained=True
    ):
        super(PSPNet, self).__init__()
        self.feats = getattr(extractors, backend)(pretrained)
        self.psp = PSPModule(psp_size, 1024, sizes)
        self.drop_1 = nn.Dropout2d(p=0.3)

        self.up_1 = PSPUpsample(1024, 256)
        self.up_2 = PSPUpsample(256, 64)
        self.up_3 = PSPUpsample(64, 64)

        self.drop_2 = nn.Dropout2d(p=0.15)
        self.final = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1),
            nn.LogSoftmax()
        )

        self.final_seg = nn.Sequential(
            nn.Conv2d(64, n_classes, kernel_size=1),
            nn.LogSoftmax()
        )

        self.classifier = nn.Sequential(
            nn.Linear(deep_features_size, 256),
            nn.ReLU(),
            nn.Linear(256, n_classes)
        )

    def forward(self, x):
        f, class_f = self.feats(x)
        p = self.psp(f)
        p = self.drop_1(p)

        p = self.up_1(p)
        p = self.drop_2(p)

        p = self.up_2(p)
        p = self.drop_2(p)

        p = self.up_3(p)

        return self.final(p), self.final_seg(p).permute(0, 2, 3, 1).contiguous()
