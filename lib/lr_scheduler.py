"""Provide learning-rate scheduling helpers for PVRA training.

Author: @kulunu_samaarwickrama
Copyright (c) 2026 @kulunu_samaarwickrama
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.trainer.trainer import Trainer
from pytorch_lightning.callbacks import Callback
from pytorch_lightning import seed_everything
from pytorch_lightning.utilities.rank_zero import rank_zero_only
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# Suppose you have this class in a file called lr_manager.py
# from lr_manager import LRSchedulerManager

# For demonstration here, let's inline a minimal version:
class LRSchedulerManager:
    def __init__(self, mode="step", train_step_size=10, gamma=0.25, base_lr=1e-5, max_lr=1e-3):
        self.mode = mode
        self.train_step_size = train_step_size
        self.gamma = gamma
        self.base_lr = base_lr
        self.max_lr = max_lr

    def get_scheduler_dict(self, optimizer: torch.optim.Optimizer):
        if self.mode.lower() == "none":
            return None
        elif self.mode.lower() == "step":
            return {
                "scheduler": torch.optim.lr_scheduler.StepLR(
                    optimizer, 
                    step_size=self.train_step_size, 
                    gamma=self.gamma
                ),
                "interval": "step"  # step after each batch
            }
        elif self.mode.lower() == "cyclic":
            return {
                "scheduler": torch.optim.lr_scheduler.CyclicLR(
                    optimizer, 
                    base_lr=self.base_lr, 
                    max_lr=self.max_lr, 
                    step_size_up=self.train_step_size
                ),
                "interval": "step"
            }
        else:
            return None

# A simple LightningModule that uses the LRSchedulerManager in configure_optimizers
class TestLRModel(pl.LightningModule):
    def __init__(self, 
                 lr=1e-3, 
                 scheduler_mode="step", 
                 train_step_size=10, 
                 gamma=0.1,
                 base_lr=1e-5,
                 max_lr=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.layer = nn.Linear(10, 5)  # dummy output

        # Instantiate the manager with your chosen arguments
        self.lr_manager = LRSchedulerManager(
            mode=scheduler_mode,
            train_step_size=train_step_size,
            gamma=gamma,
            base_lr=base_lr,
            max_lr=max_lr
        )

    def forward(self, x):
        return self.layer(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = F.cross_entropy(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        sched_dict = self.lr_manager.get_scheduler_dict(optimizer)
        if sched_dict is None:
            return optimizer
        return [optimizer], [sched_dict]


# A dummy dataset for demonstration
class DummyDataset(Dataset):
    def __init__(self, n_samples=100):
        super().__init__()
        self.X = torch.randn(n_samples, 10)
        # We'll create integer "classes" for cross_entropy
        self.y = torch.randint(0, 5, size=(n_samples,))

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LRLoggingCallback(Callback):
    """
    Logs learning rate after each training step (or epoch) for all param groups
    and stores them in `self.lrs_per_step`.
    """

    def __init__(self):
        super().__init__()
        self.lrs_per_step = []

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Log LR for the first param group, or all param groups if you want
        current_lr = trainer.optimizers[0].param_groups[0]["lr"]
        self.lrs_per_step.append(current_lr)

    def on_train_end(self, trainer, pl_module):
        rank_zero_only(print)("Training complete. LR log length:", len(self.lrs_per_step))


def plot_lr_values(lr_values, title="Learning Rate Over Steps"):
    plt.figure(figsize=(8, 4))
    plt.plot(lr_values, marker='o')
    plt.title(title)
    plt.xlabel("Training Step")
    plt.ylabel("Learning Rate")
    plt.grid(True)
    plt.show()


def test_lr_scheduler_manager():
    """
    Demonstrates how to:
      1. Create a dummy dataset / dataloader
      2. Instantiate a model that uses LRSchedulerManager
      3. Log LR values via a callback
      4. Plot the logged LR progression
    """
    # Ensure reproducibility
    seed_everything(42)

    # Create dummy dataset and dataloader
    dataset = DummyDataset(n_samples=200)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # We'll test two modes: 'step' and 'cyclic'
    modes_to_test = ["step", "cyclic"]

    for mode in modes_to_test:
        print(f"\n\n--- Testing scheduler mode: {mode} ---")
        # Create a logging callback
        lr_logger = LRLoggingCallback()

        # Instantiate the model with the desired mode
        model = TestLRModel(
            lr=1e-3,
            scheduler_mode=mode,
            train_step_size=20,  # step size for StepLR or step_size_up for CyclicLR
            gamma=0.5,           # how quickly to decay (for StepLR)
            base_lr=1e-5,
            max_lr=1e-3
        )

        # Trainer (use a small number of epochs to keep it quick)
        trainer = Trainer(
            max_epochs=20,
            accelerator="cpu",
            callbacks=[lr_logger],
            logger=False    # turn off the default logger for simplicity
        )

        # Fit
        trainer.fit(model, dataloader)

        # Plot
        plot_title = f"{mode.capitalize()} LR Scheduler"
        plot_lr_values(lr_logger.lrs_per_step, title=plot_title)


if __name__ == "__main__":
    test_lr_scheduler_manager()
