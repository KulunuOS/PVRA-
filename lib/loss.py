"""Define PVRA segmentation, keypoint-offset, and assembly-offset losses.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
import numpy as np


def plot_graphs(train_losses, val_losses, train_accuracies, val_accuracies, epoch,fn):
    # Create subplots for loss and accuracy
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    
    # Plot loss
    axs[0].cla()
    axs[0].plot(train_losses, label='Train')
    axs[0].plot(val_losses, label='Validation')
    axs[0].set_xlabel('Epoch')
    axs[0].set_ylabel('Loss')
    axs[0].set_title('Loss')
    axs[0].legend()
    axs[0].set_xticks(range(0, len(train_losses) + 1, 5))
    axs[0].grid(True)
    axs[0].plot()

    # Plot accuracy
    axs[1].cla()
    axs[1].plot(train_accuracies, label='Train')
    axs[1].plot(val_accuracies, label='Validation')
    axs[1].set_xlabel('Epoch')
    axs[1].set_ylabel('Accuracy')
    axs[1].set_title('Accuracy')
    axs[1].legend()
    axs[1].set_xticks(range(0, len(train_accuracies) + 1, 5))
    axs[1].grid(True)
    axs[0].plot()

    plt.tight_layout()
    plt.pause(0.1)  # Pause to update the plot
    
    if (epoch+1) % 50 == 0:
        if not os.path.exists('training_plots'):
            os.makedirs('training_plots')
        filename = os.path.join("training_plots", fn+".png")
        fig.savefig(filename)
       

    plt.show()

def create_scheduler(optimizer, mode='step', step_size=30, gamma=0.1, patience=5, factor=0.1, threshold=0.001, min_lr=1e-6):
    """
    Create a learning rate scheduler.

    Parameters:
        optimizer (torch.optim.Optimizer): Optimizer to adjust the learning rate for.
        mode (str): Type of scheduler. Options: 'step', 'plateau'.
        step_size (int): Period of learning rate decay (for 'step' mode).
        gamma (float): Multiplicative factor of learning rate decay (for 'step' mode).
        patience (int): Number of epochs with no improvement after which learning rate will be reduced (for 'plateau' mode).
        factor (float): Factor by which the learning rate will be reduced (for 'plateau' mode).
        threshold (float): Threshold for measuring the new optimum (for 'plateau' mode).
        min_lr (float): Lower bound on the learning rate (for 'plateau' mode).

    Returns:
        lr_scheduler (torch.optim.lr_scheduler._LRScheduler): Learning rate scheduler.
    """
    if mode == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif mode == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=patience,
                                                    factor=factor, threshold=threshold,
                                                    min_lr=min_lr, verbose=True)
    else:
        raise ValueError("Unsupported scheduler mode. Please choose either 'step' or 'plateau'.")
    
    return scheduler

class FocalLoss_v1(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, target):

        mask = target != 0
        
        #print("originals shapes of target & inputs to loss", inputs.shape , "and", target.shape )
        target = target[mask]
        inputs = inputs[mask]
        #print("new shapes of target & inputs to loss", inputs.shape , "and", target.shape )


        if self.alpha is not None:
            # Apply class weights based on alpha
            alpha_tensor = torch.tensor(self.alpha, device=inputs.device)
            #alpha_factor = alpha_tensor[target].unsqueeze(1)
            alpha_factor = alpha_tensor[target.view(-1)].view_as(target)
            
        else:
            alpha_factor = 1.0

        # Compute focal weight for each prediction
        focal_weight = torch.pow(1 - F.softmax(inputs, dim=1), self.gamma)
        # Compute focal loss
        ce_loss = F.cross_entropy(inputs, target, reduction='none')
        #focal_loss = alpha_factor * focal_weight.unsqueeze(1) * ce_loss.unsqueeze(1)
        #print("alpha_factor",alpha_factor.shape)
        #print("focal_weight",focal_weight.shape)
        #print("ce_loss", ce_loss.shape)


        #focal_loss = alpha_factor * focal_weight * ce_loss
        focal_loss = focal_weight * ce_loss.unsqueeze(1)

        # Apply reduction method
        if self.reduction == 'mean':
            loss = torch.mean(focal_loss)
        elif self.reduction == 'sum':
            loss = torch.sum(focal_loss)
        else:
            loss = focal_loss

        return loss


class FocalLoss_v2(nn.Module):
    """
    Multi-class Focal Loss for segmentation (flattened N x C inputs).
    """
    def __init__(self, alpha=[0.01,5,5,5,5,5], gamma=2.0, reduction='mean'):
        """
        Args:
            alpha (list/tuple/torch.Tensor, optional): Class weight per class (C,).
            gamma (float): Focusing parameter gamma.
            reduction (str): 'none' | 'mean' | 'sum'.
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        
        if alpha is not None:
            # Convert alpha to a 1D tensor
            if isinstance(alpha, (list, tuple)):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None

    def forward(self, inputs, target):
        # inputs: (N, C) - raw logits
        # target: (N,) - class indices in [0..C-1]

        # 1. standard cross-entropy (per-sample)
        ce_loss = F.cross_entropy(inputs, target, reduction='none')  # (N,)

        # 2. compute p_t for the correct class
        probs = F.softmax(inputs, dim=1)  # (N, C)
        pt = probs.gather(1, target.unsqueeze(1)).squeeze(1)  # (N,)

        # 3. focal weighting factor (1 - p_t)^gamma
        focal_weight = (1 - pt).pow(self.gamma)  # (N,)

        # 4. alpha weighting
        if self.alpha is not None:
            alpha_factor = self.alpha[target]  # shape (N,)
        else:
            alpha_factor = 1.0

        # 5. combine
        #focal_loss = alpha_factor * focal_weight * ce_loss  # (N,)
        focal_loss = ce_loss

        # 6. reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss  # shape (N,)

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=0, reduction='mean'):
        """
        Args:
            gamma (float): Focusing parameter.
            alpha (float, int, or list): Class weight. If a single number is provided, it is used to form a tensor [alpha, 1-alpha].
            reduction (str): 'mean', 'sum', or 'none'.
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        
        if alpha is not None:
            if isinstance(alpha, (float, int)):
                self.alpha = torch.tensor([alpha, 1 - alpha])
            elif isinstance(alpha, list):
                self.alpha = torch.tensor(alpha)
            else:
                self.alpha = alpha  # assume it's already a tensor
        else:
            self.alpha = None

    def forward(self, input, target):
        # If input has more than 2 dimensions (e.g., N,C,H,W), flatten it so that it's (N*H*W, C)
        if input.dim() > 2:
            # [N, C, ...] => [N, C, -1] => [N, -1, C] => [N*..., C]
            input = input.view(input.size(0), input.size(1), -1)
            input = input.transpose(1, 2)
            input = input.contiguous().view(-1, input.size(2))
        
        # Flatten target to shape (N*..., 1)
        target = target.view(-1, 1)
        
        # Compute log-softmax along the class dimension
        logpt = F.log_softmax(input, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = logpt.exp()

        if self.alpha is not None:
            # Ensure alpha is on the same device and type as input
            self.alpha = self.alpha.to(input.device).type_as(input)
            at = self.alpha.gather(0, target.view(-1))
            logpt = logpt * at
        
        loss = -((1 - pt) ** self.gamma) * logpt
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss

class OFLoss(nn.Module):
    def __init__(self, sigma=1.0):
        super(OFLoss, self).__init__()
        self.sigma = sigma

    def forward(self, pred_ofsts, target_offsets, labels, target_obj_id, normalize=True, reduce=True):
        """
        :param pred_ofsts:      [bs, n_kpts, n_pts, c]
        :param target_ofsts:    [bs, n_pts, n_kpts, c]
        :param labels:          [bs, n_pts]
        :param weights:         [bs, n_pts]       #  w = 1 for labels == target_obj else 0
        :param normalize:       Whether to normalize the loss across keypoints.
        :param reduce:          Whether to compute the mean loss across the batch.
        """
        #w = (labels > 1e-8).float()
        # We only supervise the offsets from points of target_object
        # w = (labels == target_obj_id).float()

        # target is always 1
        # base is always 2

        mask = labels == 1
        w = mask.float()

        assert torch.all(w >= 0), "Weights (w) contain negative values!"
        assert torch.sum(w) > 0, "Weights (w) are all zero!"
 
        pred_ofsts = pred_ofsts.permute(0, 1, 3, 2).contiguous()
        bs, n_kpts, n_pts, c = pred_ofsts.size()
        
        sigma_2 = self.sigma ** 3

        # Expand weights to match shape pred_ofsts
        w = w.view(bs, 1, n_pts, 1).repeat(1, n_kpts, 1, 1).contiguous()
     
        # Align kp_targ_ofst dimensions with pred_ofsts [bs, n_kpts, n_pts, c]
        target_offsets = target_offsets.view(bs, n_pts, n_kpts, c).permute(0, 2, 1, 3).contiguous()

        # Calculate differences and weighted absolute differences
        diff = pred_ofsts - target_offsets
        abs_diff = torch.abs(diff)
        abs_diff = w * abs_diff

        # Compute the intermediate loss
        in_loss = abs_diff

        # Normalize if required
        if normalize:
            in_loss = torch.sum(in_loss.view(bs, n_kpts, -1), 2) / (torch.sum(w.view(bs, n_kpts, -1), 2) + 1e-3)

        # Reduce the loss if specified
        if reduce:
            return torch.mean(in_loss)

        return in_loss


class AOFLoss(nn.Module):
    def __init__(self, sigma=1.0):
        super(AOFLoss, self).__init__()
        self.sigma = sigma

    def forward(self, pred_ofsts, target_offsets, labels, base_obj_id, normalize=True, reduce=True):
        """
        :param pred_ofsts:      [bs, n_kpts, n_pts, c]
        :param target_ofsts:    [bs, n_pts, n_kpts, c]
        :param labels:          [bs * n_pts]
        :param weights:         [bs, n_pts]       #  w = 1 for labels == asmb_obj and labels == base_obj else 0
        :param normalize:       Whether to normalize the loss across keypoints.
        :param reduce:          Whether to compute the mean loss across the batch.
        """
        sigma_2 = self.sigma ** 3
        pred_ofsts = pred_ofsts.permute(0, 1, 3, 2).contiguous()
        bs, n_kpts, n_pts, c = pred_ofsts.size()
        

        #w = (labels > 1e-8).float()
        
        w = (labels == 2).float()
        
        #base_obj_id = base_obj_id.view(-1)  # [2]
        #base_obj_id_repeated = base_obj_id.repeat_interleave(n_pts)
        #w = (labels == base_obj_id_repeated).float()
        
        assert torch.all(w >= 0), "Weights (w) contain negative values!"
        assert torch.sum(w) > 0, "Weights (w) are all zero!"
        
        # Expand weights to match shape pred_ofsts
        w = w.view(bs, 1, n_pts, 1).repeat(1, n_kpts, 1, 1).contiguous()
    
        # Align kp_targ_ofst dimensions with pred_ofsts [bs, n_kpts, n_pts, c]
        target_offsets = target_offsets.view(bs, n_pts, n_kpts, c).permute(0, 2, 1, 3).contiguous()

        # Calculate differences and weighted absolute differences
        diff = pred_ofsts - target_offsets
        abs_diff = torch.abs(diff)
        abs_diff = w * abs_diff

        # Compute the intermediate loss
        in_loss = abs_diff

        # Normalize if required
        if normalize:
            in_loss = torch.sum(in_loss.view(bs, n_kpts, -1), 2) / (torch.sum(w.view(bs, n_kpts, -1), 2) + 1e-3)

        # Reduce the loss if specified
        if reduce:
            return torch.mean(in_loss)

        return in_loss
    

    def test_aof_loss(self):
        # Initialize random tensors for testing
        batch_size, n_kpts, n_pts, c = 2, 8, 10, 3
        pred_ofsts = torch.rand(batch_size, n_kpts, n_pts, c) # Predicted offsets
        kp_targ_ofst = torch.rand(batch_size, n_pts, n_kpts, c)  # Target offsets
        asmb_kp_targ_ofst = torch.rand(batch_size, n_pts, n_kpts, c)
        labels = torch.randint(0, 6, (batch_size, n_pts, 1)).float()  # Binary labels
        base_obj_id = torch.tensor([1])

        loss_fn = AOFLoss(sigma=1.0)
        loss = loss_fn(pred_ofsts, kp_targ_ofst,labels, base_obj_id)

        print("Loss with normalize=True and reduce=False:")
        print(loss)

    
    def test_of_loss(self):

        #TODO : tests are incomplete
        # Initialize random tensors for testing
        batch_size, n_kpts, n_pts, c = 2, 8, 10, 3
        pred_ofsts = torch.rand(batch_size, n_kpts, n_pts, c) # Predicted offsets
        kp_targ_ofst = torch.rand(batch_size, n_pts, n_kpts, c)  # Target offsets
        asmb_kp_targ_ofst = torch.rand(batch_size, n_pts, n_kpts, c)
        labels = torch.randint(0, 6, (batch_size, n_pts, 1)).float()  # Binary labels

        # Initialize the OFLoss
        loss_fn = OFLoss(sigma=1.0)

        # Test loss with normalize=True and reduce=False
        asmb_obj = 2
        base_obj = 1
        loss = loss_fn(pred_ofsts, kp_targ_ofst, asmb_kp_targ_ofst, labels, asmb_obj, base_obj, normalize=True, reduce=False)
        print("Loss with normalize=True and reduce=False:")
        print(loss)

        # Test loss with normalize=True and reduce=True
        loss_reduced = loss_fn(pred_ofsts, kp_targ_ofst,asmb_kp_targ_ofst, labels,asmb_obj, base_obj, normalize=True, reduce=True)
        print("\nLoss with normalize=True and reduce=True:")
        print(loss_reduced)

        # Test loss with normalize=False and reduce=False
        loss_no_norm = loss_fn(pred_ofsts, kp_targ_ofst,asmb_kp_targ_ofst, labels, asmb_obj, base_obj, normalize=False, reduce=False)
        print("\nLoss with normalize=False and reduce=False:")
        print(loss_no_norm)

        # Test loss with normalize=False and reduce=True
        loss_no_norm_reduced = loss_fn(pred_ofsts, kp_targ_ofst,asmb_kp_targ_ofst, labels,asmb_obj, base_obj, normalize=False, reduce=True)
        print("\nLoss with normalize=False and reduce=True:")
        print(loss_no_norm_reduced)
