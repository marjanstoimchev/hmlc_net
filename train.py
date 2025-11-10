"""
Main training script for HMLC with Hydra configuration management.

Usage:
    # Train with default config (BigEarthNet-43)
    python train.py

    # Train with a different dataset
    python train.py dataset=ucm

    # Train with a different backbone
    python train.py model.backbone=vit_base_patch16_224.dino

    # Use an experiment config
    python train.py experiment=example

    # Override multiple parameters
    python train.py dataset=bigearthnet19 model.lr=2e-4 trainer.max_epochs=50

    # Enable W&B logging
    python train.py wandb.enabled=true wandb.project=my_project
"""

import os
from pathlib import Path
from typing import Optional

import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger, CSVLogger

from src.models.lightning_module import HMLCLightningModule
from src.data.datamodule import HMLCDataModule
from src.utils.hierarchies import get_depths_dict, get_depths_list


def setup_callbacks(cfg: DictConfig):
    """Setup PyTorch Lightning callbacks"""
    callbacks = []

    # Model checkpoint
    if "model_checkpoint" in cfg.callbacks:
        ckpt_cfg = cfg.callbacks.model_checkpoint
        callbacks.append(
            ModelCheckpoint(
                monitor=ckpt_cfg.monitor,
                mode=ckpt_cfg.mode,
                save_top_k=ckpt_cfg.save_top_k,
                save_last=ckpt_cfg.save_last,
                filename=ckpt_cfg.filename,
                dirpath=ckpt_cfg.dirpath,
                verbose=True,
            )
        )

    # Early stopping
    if "early_stopping" in cfg.callbacks:
        es_cfg = cfg.callbacks.early_stopping
        callbacks.append(
            EarlyStopping(
                monitor=es_cfg.monitor,
                mode=es_cfg.mode,
                patience=es_cfg.patience,
                min_delta=es_cfg.min_delta,
                verbose=True,
            )
        )

    # Learning rate monitor
    if "learning_rate_monitor" in cfg.callbacks:
        lr_cfg = cfg.callbacks.learning_rate_monitor
        callbacks.append(
            LearningRateMonitor(
                logging_interval=lr_cfg.logging_interval,
            )
        )

    return callbacks


def setup_loggers(cfg: DictConfig):
    """Setup PyTorch Lightning loggers"""
    loggers = []

    # CSV logger (always enabled)
    csv_logger = CSVLogger(
        save_dir=cfg.output_dir,
        name="csv_logs",
    )
    loggers.append(csv_logger)

    # W&B logger (optional)
    if cfg.wandb.enabled:
        wandb_logger = WandbLogger(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.name,
            save_dir=cfg.output_dir,
        )
        loggers.append(wandb_logger)

    return loggers


@hydra.main(config_path="configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    """Main training function"""

    # Print config
    print("=" * 80)
    print("Configuration:")
    print("=" * 80)
    print(OmegaConf.to_yaml(cfg))
    print("=" * 80)

    # Set seed for reproducibility
    pl.seed_everything(cfg.seed, workers=True)

    # Get hierarchy depths for the dataset
    dataset_name = cfg.dataset.dataset_name
    depths_dict = get_depths_dict(dataset_name)

    # Setup data module
    datamodule = HMLCDataModule(
        repo_id=cfg.dataset.repo_id,
        image_root=cfg.dataset.image_root,
        depths_by_label=depths_dict,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        image_size=cfg.dataset.image_size,
        delimiter=cfg.dataset.delimiter,
        pin_memory=cfg.dataset.pin_memory,
        persistent_workers=cfg.dataset.persistent_workers,
    )

    # Setup data to get num_classes and label names
    datamodule.setup("fit")
    num_classes = datamodule.num_classes
    label_names = datamodule.label_names

    print(f"\nDataset: {dataset_name}")
    print(f"Number of classes: {num_classes}")
    print(f"Training samples: {len(datamodule.train_dataset)}")
    print(f"Validation samples: {len(datamodule.val_dataset)}")

    # Convert depths dict to list matching label order
    depths_list = get_depths_list(label_names, depths_dict)

    # Setup model
    model = HMLCLightningModule(
        backbone=cfg.model.backbone,
        num_classes=num_classes,
        depths=depths_list,
        pretrained=cfg.model.pretrained,
        w0=cfg.model.w0,
        lr=cfg.model.lr,
        weight_decay=cfg.model.weight_decay,
        optimizer=cfg.model.optimizer,
        scheduler=cfg.model.scheduler,
        warmup_epochs=cfg.model.warmup_epochs,
        max_epochs=cfg.model.max_epochs,
    )

    print(f"\nModel: {cfg.model.backbone}")
    print(f"Pretrained: {cfg.model.pretrained}")
    print(f"Hierarchical weight w0: {cfg.model.w0}")
    print(f"Learning rate: {cfg.model.lr}")
    print(f"Weight decay: {cfg.model.weight_decay}")

    # Setup callbacks and loggers
    callbacks = setup_callbacks(cfg)
    loggers = setup_loggers(cfg)

    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=cfg.trainer.devices,
        strategy=cfg.trainer.strategy,
        precision=cfg.trainer.precision,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        log_every_n_steps=cfg.trainer.log_every_n_steps,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=cfg.trainer.check_val_every_n_epoch,
        enable_checkpointing=cfg.trainer.enable_checkpointing,
        deterministic=cfg.trainer.deterministic,
        callbacks=callbacks,
        logger=loggers,
    )

    print("\n" + "=" * 80)
    print("Starting training...")
    print("=" * 80 + "\n")

    # Train
    trainer.fit(model, datamodule=datamodule)

    # Test with best checkpoint
    print("\n" + "=" * 80)
    print("Testing with best checkpoint...")
    print("=" * 80 + "\n")

    # Load best checkpoint
    best_model_path = trainer.checkpoint_callback.best_model_path
    if best_model_path:
        print(f"Best checkpoint: {best_model_path}")
        trainer.test(model, datamodule=datamodule, ckpt_path=best_model_path)
    else:
        print("No checkpoint found, testing with final model")
        trainer.test(model, datamodule=datamodule)

    print("\n" + "=" * 80)
    print("Training complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
