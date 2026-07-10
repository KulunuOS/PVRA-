"""Provide batch-normalization momentum scheduling utilities for PVRA training.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.trainer.trainer import Trainer
from pytorch_lightning.callbacks import Callback
from pytorch_lightning import seed_everything
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch.nn import BatchNorm1d, BatchNorm2d
from torch.utils.data import Dataset
import matplotlib.pyplot as plt


"""
In short, for a per-GPU batch size of 8 with n_gpus=4, 
starting with momentum=0.9 is perfectly reasonable, 
and a simple exponential schedule like 
momentum(epoch) = 0.9 * (0.95^epoch) (or 0.99^epoch) 
is a typical way to let momentum gradually change over training.
"""


class BatchNormMomentumScheduler(Callback):
    """
    Dynamically adjusts BatchNorm momentum using either exponential decay or linear decay.
    Compatible with PyTorch Lightning.
    """

    def __init__(self, mode="exponential", args=None, config=None, bnm_clip=0.01):
        """
        Initialize the scheduler.

        Parameters:
        - mode (str): The decay mode to use, either "exponential" or "linear".
        - args: Arguments containing decay parameters:
            - For exponential: bn_momentum, bn_decay, decay_step.
            - For linear: linear_start_momentum, linear_end_momentum, linear_total_epochs.
        - config: Configuration containing mini_batch_size (for exponential decay).
        - bnm_clip (float): Minimum allowable BatchNorm momentum.
        """
        super().__init__()
        assert mode in ["exponential", "linear"], "mode must be either 'exponential' or 'linear'"
        self.mode = mode
        self.bnm_clip = bnm_clip

        # Define momentum functions
        if mode == "exponential":
            # Exponential decay function
            if args is None or config is None:
                raise ValueError("args and config are required for exponential decay mode")
            self.momentum_func = lambda it: max(
                args.bn_momentum * args.bn_decay ** (int(it * config.mini_batch_size / args.decay_step)),
                bnm_clip
            )
        else:
            # Linear decay function
            if args is None:
                raise ValueError("args is required for linear decay mode")
            start = args.linear_start_momentum
            end = args.linear_end_momentum
            total_epochs = args.linear_total_epochs
            self.momentum_func = lambda epoch, _: max(
                bnm_clip,
                start + min(epoch / total_epochs, 1.0) * (end - start)
            )

    def on_train_epoch_start(self, trainer, pl_module):
        """
        Adjust BN momentum at the start of each epoch.

        Parameters:
        - trainer: The PyTorch Lightning trainer.
        - pl_module: The model being trained.
        """
        epoch = trainer.current_epoch
        global_step = trainer.global_step

        # Compute new momentum based on the selected mode
        if self.mode == "exponential":
            new_momentum = self.momentum_func(global_step)
        else:  # Linear decay
            new_momentum = self.momentum_func(epoch, global_step)

        # Update all BatchNorm layers
        for module in pl_module.modules():
            if isinstance(module, BatchNorm1d) or isinstance(module, BatchNorm2d):
                module.momentum = new_momentum

        rank_zero_only(print)(
            f"[BatchNormMomentumScheduler] Mode: {self.mode}, Epoch {epoch}, Step {global_step}: momentum={new_momentum:.4f}"
        )


# Define a simple test model with BatchNorm layers
class TestModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = nn.CrossEntropyLoss()(y_hat, y)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)

# Function to plot momentum changes
def plot_momentum_changes(momentum_history, mode):
    plt.figure(figsize=(10, 6))
    for layer, momentum_values in momentum_history.items():
        plt.plot(momentum_values, label=f"{layer} (Mode: {mode})")
    plt.xlabel("Epoch")
    plt.ylabel("Momentum Value")
    plt.title(f"Momentum Changes for {mode.capitalize()} Decay Mode")
    plt.legend()
    plt.grid()
    plt.show()

# A dummy dataset
class DummyDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = inputs
        self.targets = targets

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


# Test the BatchNormMomentumScheduler with momentum visualization
def test_batch_norm_scheduler():
    # Seed for reproducibility
    seed_everything(42)

    # Define args for exponential decay
    args_exp = Namespace(
        bn_mode='exponential',
        bn_momentum=0.9,
        bn_decay=0.95,
        decay_step=100,
        bs=4,
        gpus=1,
        bnm_clip=0.01
    )
    config_exp = Namespace(mini_batch_size=args_exp.bs // args_exp.gpus)

    # Define args for linear decay
    args_lin = Namespace(
        bn_mode='linear',
        linear_start_momentum=0.9,
        linear_end_momentum=0.1,
        linear_total_epochs=20,
        bs=4,
        gpus=1,
        bnm_clip=0.01
    )
    config_lin = Namespace(mini_batch_size=args_lin.bs // args_lin.gpus)

    # Create test inputs
    model = TestModel()
    dummy_input = torch.randn(100, 3, 64, 64)  # 100 samples, 3 channels, 64x64 images
    dummy_target = torch.randint(0, 10, (100, 64, 64)) 

    dataset = DummyDataset(dummy_input, dummy_target)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4)  # Adjust batch size as needed


    # Initialize momentum history trackers
    momentum_history_exp = {"Layer1": [], "Layer2": []}
    momentum_history_lin = {"Layer1": [], "Layer2": []}

    # Callback wrapper to track momentum
    class MomentumTrackerCallback(BatchNormMomentumScheduler):
        def __init__(self, mode, args, config, bnm_clip, momentum_history):
            super().__init__(mode, args, config, bnm_clip)
            self.momentum_history = momentum_history

        def on_train_epoch_start(self, trainer, pl_module):
            super().on_train_epoch_start(trainer, pl_module)
            # Log momentum for each BatchNorm layer
            for name, module in pl_module.named_modules():
                if isinstance(module, nn.BatchNorm2d):
                    if "layer1" in name:
                        self.momentum_history["Layer1"].append(module.momentum)
                    elif "layer2" in name:
                        self.momentum_history["Layer2"].append(module.momentum)

    # Test exponential decay
    bn_scheduler_exp = MomentumTrackerCallback(
        mode=args_exp.bn_mode,
        args=args_exp,
        config=config_exp,
        bnm_clip=args_exp.bnm_clip,
        momentum_history=momentum_history_exp
    )
    trainer_exp = Trainer(
        max_epochs=20,
        accelerator='cpu',
        callbacks=[bn_scheduler_exp]
    )

    trainer_exp.fit(model, train_dataloaders=dataloader)
    
    # Verify momentum values for exponential decay
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.momentum <= args_exp.bn_momentum and module.momentum >= args_exp.bnm_clip

    # Plot exponential decay momentum changes
    plot_momentum_changes(momentum_history_exp, mode="exponential")

    # Test linear decay
    bn_scheduler_lin = MomentumTrackerCallback(
        mode=args_lin.bn_mode,
        args=args_lin,
        config=config_lin,
        bnm_clip=args_lin.bnm_clip,
        momentum_history=momentum_history_lin
    )
    trainer_lin = Trainer(
        max_epochs=20,
        accelerator='cpu',
        callbacks=[bn_scheduler_lin]
    )
   
    trainer_lin.fit(model, train_dataloaders=dataloader)

    # Verify momentum values for linear decay
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.momentum <= args_lin.linear_start_momentum and module.momentum >= args_lin.linear_end_momentum

    # Plot linear decay momentum changes
    plot_momentum_changes(momentum_history_lin, mode="linear")



if __name__ == "__main__":
    test_batch_norm_scheduler()