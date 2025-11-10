# Quick Start Guide

This guide will help you get started with training HMLC models in under 5 minutes.

## Step 1: Install Dependencies

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Download and Setup Dataset

**Note**: Hierarchical labels are automatically loaded from HuggingFace. You only need to download the images.

### Hierarchical Label Datasets on HuggingFace:
- BigEarthNet-43-HMLC: https://huggingface.co/datasets/marjandl/BigEarthNet-43-HMLC
- BigEarthNet-19-HMLC: https://huggingface.co/datasets/marjandl/BigEarthNet-19-HMLC
- UCM-HMLC: https://huggingface.co/datasets/marjandl/UCM-HMLC
- AID-MLC: https://huggingface.co/datasets/marjandl/AID-MLC

Choose one of the datasets and download the images:

### Option A: BigEarthNet-43

1. Download images from http://bigearth.net/
2. Update the path in `configs/dataset/bigearthnet43.yaml`:
   ```yaml
   image_root: /path/to/BigEarthNet-43/images
   ```

### Option B: UCM (Smaller, good for testing)

1. Download from http://weegee.vision.ucmerced.edu/datasets/landuse.html
2. Update the path in `configs/dataset/ucm.yaml`:
   ```yaml
   image_root: /path/to/UCM/images
   ```

## Step 3: Update Hierarchy Depths (Optional)

If you want to use hierarchical weighting, update the class hierarchies in `src/utils/hierarchies.py`:

```python
# Example for BigEarthNet-43
BIGEARTHNET_43_DEPTHS = {
    "Urban fabric": 0,           # Root level
    "Dense urban": 1,            # Level 1
    "Sparse urban": 1,           # Level 1
    # ... add all your classes
}
```

For flat classification (no hierarchy), the default depth of 0 for all classes works fine.

## Step 4: Train Your First Model

### Default training (BigEarthNet-43 with ConvNeXt-V2)

```bash
python train.py
```

### Quick test with smaller model

```bash
python train.py \
  model.backbone=resnet50.a1_in1k \
  dataset.batch_size=16 \
  trainer.max_epochs=10
```

### Train on UCM dataset

```bash
python train.py dataset=ucm
```

## Step 5: Monitor Training

### Option A: Console output
Training metrics will be displayed in the console.

### Option B: Enable W&B logging

```bash
# First install wandb
pip install wandb
wandb login

# Then train with wandb enabled
python train.py wandb.enabled=true wandb.project=my_hmlc_project
```

## Step 6: Make Predictions

After training, use your best checkpoint for inference:

```bash
python predict.py \
  --checkpoint outputs/hmlc_experiment/YYYY-MM-DD_HH-MM-SS/checkpoints/best.ckpt \
  --image path/to/test/image.jpg
```

## Common Configurations

### Small GPU (8GB)
```bash
python train.py \
  model.backbone=resnet50.a1_in1k \
  dataset.batch_size=16 \
  trainer.precision=16-mixed
```

### Large GPU (24GB+)
```bash
python train.py \
  model.backbone=convnextv2_large.fcmae_ft_in22k_in1k \
  dataset.batch_size=64 \
  trainer.precision=16-mixed
```

### Multi-GPU Training
```bash
python train.py \
  trainer.devices=-1 \
  trainer.strategy=ddp \
  dataset.batch_size=32
```

### CPU Only (Testing)
```bash
python train.py \
  trainer.accelerator=cpu \
  dataset.batch_size=8 \
  trainer.max_epochs=2
```

## Experiment with Different Settings

### Try different hierarchical weights
```bash
# No hierarchical weighting (w0=1.0)
python train.py model.w0=1.0

# Moderate weighting (w0=0.75, default)
python train.py model.w0=0.75

# Strong weighting (w0=0.5)
python train.py model.w0=0.5
```

### Try different backbones
```bash
# Vision Transformer
python train.py model.backbone=vit_base_patch16_224.dino

# ResNet
python train.py model.backbone=resnet101.a1_in1k

# EfficientNet
python train.py model.backbone=efficientnet_b3.ra2_in1k
```

### Hyperparameter sweep
```bash
python train.py -m \
  model.lr=1e-4,2e-4,5e-4 \
  model.w0=0.5,0.75,1.0
```

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python train.py dataset.batch_size=16

# Enable gradient accumulation (coming soon)
```

### Slow training
```bash
# Increase workers
python train.py dataset.num_workers=8

# Enable persistent workers
python train.py dataset.persistent_workers=true
```

### Missing images
The dataset loader will skip missing images by default. Check console output for:
```
[dataset_name:split] Skipped X rows with missing files.
```

## Next Steps

1. Read the full [README.md](README.md) for detailed documentation
2. Check out example configs in `configs/experiment/`
3. Customize your own experiment configs
4. Explore different model architectures
5. Fine-tune hyperparameters

## Getting Help

- Check [README.md](README.md) for full documentation
- Look at config files in `configs/` for all available options
- Open an issue on GitHub for bugs or questions

Happy training!
