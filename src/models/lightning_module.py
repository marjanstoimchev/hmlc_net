"""
PyTorch Lightning module for HMLC training
"""

import torch
import pytorch_lightning as pl
import timm
from typing import Optional, Dict, Any
from torchmetrics import Accuracy, F1Score, AUROC

from .hmlc_net import HMLCNet
from ..losses import hierarchical_weighted_bce


class HMLCLightningModule(pl.LightningModule):
    """
    PyTorch Lightning wrapper for HMLC model training.

    Handles:
    - Model initialization with timm backbones
    - Hierarchical weighted BCE loss
    - Training/validation/test steps
    - Optimizer and scheduler configuration
    - Metrics logging
    """

    def __init__(
        self,
        backbone: str = "convnextv2_base.fcmae_ft_in22k_in1k",
        num_classes: int = 43,
        depths: list = None,
        pretrained: bool = True,
        w0: float = 0.75,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        optimizer: str = "adamw",
        scheduler: str = "cosine",
        warmup_epochs: int = 5,
        max_epochs: int = 100,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Create backbone
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
        )

        # Create HMLC model
        self.model = HMLCNet(
            encoder=self.backbone,
            num_classes=num_classes,
        )

        # Store depths for loss computation
        if depths is None:
            # Default: all classes at depth 0 (no hierarchical weighting)
            depths = [0] * num_classes
        self.register_buffer("depths", torch.tensor(depths, dtype=torch.long))

        # Metrics
        self.train_acc = Accuracy(task="multilabel", num_labels=num_classes)
        self.val_acc = Accuracy(task="multilabel", num_labels=num_classes)
        self.val_f1 = F1Score(task="multilabel", num_labels=num_classes, average="macro")

        # Only use AUROC if we have more than one class
        if num_classes > 1:
            self.val_auroc = AUROC(task="multilabel", num_labels=num_classes, average="macro")
        else:
            self.val_auroc = None

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, targets, meta = batch

        # Forward pass
        outputs = self(images)
        logits = outputs["logits"]

        # Compute hierarchical weighted BCE loss
        loss = hierarchical_weighted_bce(
            logits=logits,
            targets=targets,
            depths=self.depths,
            w0=self.hparams.w0,
            reduction="mean",
        )

        # Compute accuracy
        preds = (outputs["probs"] > 0.5).float()
        self.train_acc(preds, targets.long())

        # Log metrics
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        images, targets, meta = batch

        # Forward pass
        outputs = self(images)
        logits = outputs["logits"]
        probs = outputs["probs"]

        # Compute loss
        loss = hierarchical_weighted_bce(
            logits=logits,
            targets=targets,
            depths=self.depths,
            w0=self.hparams.w0,
            reduction="mean",
        )

        # Compute predictions and metrics
        preds = (probs > 0.5).float()
        self.val_acc(preds, targets.long())
        self.val_f1(preds, targets.long())
        if self.val_auroc is not None:
            self.val_auroc(probs, targets.long())

        # Log metrics
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_step=False, on_epoch=True, prog_bar=True)
        if self.val_auroc is not None:
            self.log("val/auroc", self.val_auroc, on_step=False, on_epoch=True, prog_bar=True)

        return loss

    def test_step(self, batch, batch_idx):
        images, targets, meta = batch

        # Forward pass
        outputs = self(images)
        logits = outputs["logits"]
        probs = outputs["probs"]

        # Compute loss
        loss = hierarchical_weighted_bce(
            logits=logits,
            targets=targets,
            depths=self.depths,
            w0=self.hparams.w0,
            reduction="mean",
        )

        # Compute predictions and metrics
        preds = (probs > 0.5).float()

        # Log metrics
        self.log("test/loss", loss)

        return {"loss": loss, "preds": preds, "targets": targets, "probs": probs}

    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler"""

        # Optimizer
        if self.hparams.optimizer.lower() == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
        elif self.hparams.optimizer.lower() == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
            )
        elif self.hparams.optimizer.lower() == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(),
                lr=self.hparams.lr,
                weight_decay=self.hparams.weight_decay,
                momentum=0.9,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.hparams.optimizer}")

        # Scheduler
        if self.hparams.scheduler.lower() == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=self.hparams.max_epochs - self.hparams.warmup_epochs,
                eta_min=1e-6,
            )
        elif self.hparams.scheduler.lower() == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=30,
                gamma=0.1,
            )
        elif self.hparams.scheduler.lower() == "none":
            return optimizer
        else:
            raise ValueError(f"Unknown scheduler: {self.hparams.scheduler}")

        # Warmup scheduler
        if self.hparams.warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                total_iters=self.hparams.warmup_epochs,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, scheduler],
                milestones=[self.hparams.warmup_epochs],
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
