"""Define the PVRA network for role segmentation and assembly-aware pose voting.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from lib.pointnet2 import Pointnet2MSG
from lib.densefusion import DenseFusion
from lib.resnet import ModifiedResnet
import torch.nn.init as init

class PVRA(nn.Module):
    def __init__(self, num_classes, pcld_input_channels=6, pcld_use_xyz=True,
        num_kps=8, num_points=12288):
        super(PVRA, self).__init__()

        self.num_kps = num_kps
        self.num_classes = num_classes
        self.pointnet2msg = Pointnet2MSG(input_channels=pcld_input_channels,use_xyz=pcld_use_xyz)
        self.cnn = ModifiedResnet()
        self.rgbd = DenseFusion(num_points)
    
        # 1.Segmentation layer
        self.SEG_layer = nn.Sequential(
                
                nn.Conv1d(1792, 1024, kernel_size=1,bias=False),
                nn.BatchNorm1d(1024),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),

                nn.Conv1d(1024, 512, kernel_size=1,bias=False),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),

                nn.Conv1d(512, 128, kernel_size=1,bias=False),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),

                nn.Conv1d(128, num_classes, kernel_size=1),
            )


        #2.Object KpOF layer
        self.OKpOF_layer = nn.Sequential(
                nn.Conv1d(1792, 1024, kernel_size=1,bias=False),
                nn.BatchNorm1d(1024),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),

                nn.Conv1d(1024, 512, kernel_size=1,bias=False),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),

                nn.Conv1d(512, 256, kernel_size=1, bias=False),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),

                nn.Conv1d(256, num_kps*3, kernel_size=1),
                
            )
        
        #2.Object AKpOF layer
        self.AKpOF_layer = nn.Sequential(
                nn.Conv1d(1792, 1024, kernel_size=1,bias=False),
                nn.BatchNorm1d(1024),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),

                nn.Conv1d(1024, 512, kernel_size=1,bias=False),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),

                nn.Conv1d(512, 256, kernel_size=1,bias=False),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.0),
                
                nn.Conv1d(256, num_kps*3, kernel_size=1),
            )

    def _initialize_weights(self):
        # Apply Kaiming (He) initialization to Conv1d layers and set BatchNorm weights to 1 and biases to 0.
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


    def forward(self,pcld,rgb,choose):

        _, N, _ = pcld.size()
        out_rgb = self.cnn(rgb)
        bs, di, _, _ = out_rgb.size()
    
        choose = choose.unsqueeze(1).repeat(1, di, 1)
        rgb_emb = out_rgb.view(bs, di, -1)   
        rgb_emb = torch.gather(rgb_emb, 2, choose).contiguous()

        # Forward pass through Pointnet2MSG
        pcld_emb = self.pointnet2msg(pcld)
        
        # Forward pass Densfusion ==> rgbd_features
        rgbd_feature = self.rgbd(rgb_emb, pcld_emb)

        # Forward pass SEG_layer
        pred_rgbd_seg = self.SEG_layer(rgbd_feature).transpose(1, 2).contiguous()

        # Forward pass OKpOF layer
        pred_okp_of = self.OKpOF_layer(rgbd_feature).view(bs, self.num_kps, 3, N)

        # Forward pass AKpOF layer
        pred_asmb_okp_of = self.AKpOF_layer(rgbd_feature).view(bs, self.num_kps, 3, N)
        
        return pred_rgbd_seg, pred_okp_of, pred_asmb_okp_of