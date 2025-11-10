# HMLC Network - Hierarchical Multi-Label Classification

A PyTorch Lightning implementation of Hierarchical Multi-Label Classification (HMLC) for remote sensing datasets with Hydra configuration management.

## Features

- **Modular Architecture**: Clean separation of model, data, and training logic
- **Hydra Configuration**: Easy experiment management and hyperparameter tuning
- **PyTorch Lightning**: Scalable training with automatic GPU handling
- **Multiple Datasets**: Support for BigEarthNet-43, BigEarthNet-19, UCM, and AID datasets
- **Flexible Backbones**: Works with any timm model (CNN or ViT)
- **Hierarchical Loss**: Implements hierarchical weighted BCE with depth-based class weighting

## Model Architecture

The model follows the paper's architecture:
```
Input Image → Encoder (CNN/ViT) → Average Pooling → FC Head → Predictions
```

- **Encoder**: Any timm backbone (e.g., ConvNeXt-V2, DINOv2, ResNet)
- **Pooling**: Adaptive average pooling to create a single feature vector
- **Head**: Single fully-connected layer over all nodes (leaf + intermediate)
- **Loss**: Hierarchically weighted BCE where w_c = w0^depth(c)

## Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd hmlc_net
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Dataset Setup

### Hierarchical Labels on HuggingFace

The hierarchical multi-label annotations are available on HuggingFace:

1. **BigEarthNet-43-HMLC**: https://huggingface.co/datasets/marjandl/BigEarthNet-43-HMLC
2. **BigEarthNet-19-HMLC**: https://huggingface.co/datasets/marjandl/BigEarthNet-19-HMLC
3. **UCM-HMLC**: https://huggingface.co/datasets/marjandl/UCM-HMLC
4. **AID-MLC**: https://huggingface.co/datasets/marjandl/AID-MLC

### Download Images

Download the images for your dataset of choice:

1. **BigEarthNet-43/19**: Download from [BigEarthNet official website](http://bigearth.net/)
2. **UCM**: Download from [UC Merced Land Use Dataset](http://weegee.vision.ucmerced.edu/datasets/landuse.html)
3. **AID**: Download from [AID Dataset](https://captain-whu.github.io/AID/)

### Configure Image Paths

Update the `image_root` path in the dataset config files:

```yaml
# configs/dataset/bigearthnet43.yaml
image_root: /path/to/your/BigEarthNet-43/images
```

Do the same for other datasets in `configs/dataset/`.

### Update Hierarchy Depths

The hierarchy depths are defined in `src/utils/hierarchies.py`. Update the depth mappings based on your actual class hierarchies:

```python
BIGEARTHNET_43_DEPTHS = {
    "Urban fabric": 0,          # depth 0 (root level)
    "Continuous urban fabric": 1,  # depth 1 (child)
    # ... add all your classes
}
```

## Usage

### Basic Training

Train with default configuration (BigEarthNet-43):

```bash
python train.py
```

### Train with Different Dataset

```bash
# UCM dataset
python train.py dataset=ucm

# AID dataset
python train.py dataset=aid

# BigEarthNet-19
python train.py dataset=bigearthnet19
```

### Change Model Backbone

```bash
# Use ViT backbone
python train.py model.backbone=vit_base_patch16_224.dino

# Use ResNet50
python train.py model.backbone=resnet50.a1_in1k

# Use ConvNeXt-V2 Large
python train.py model.backbone=convnextv2_large.fcmae_ft_in22k_in1k
```

### Adjust Hyperparameters

```bash
# Change learning rate and batch size
python train.py model.lr=2e-4 dataset.batch_size=64

# Change hierarchical weight w0
python train.py model.w0=0.5

# Change number of epochs
python train.py trainer.max_epochs=50
```

### Use Experiment Configs

```bash
# Use predefined experiment configuration
python train.py experiment=example
```

### Enable W&B Logging

```bash
# Enable Weights & Biases logging
python train.py wandb.enabled=true wandb.project=my_project wandb.name=my_run
```

### Multi-GPU Training

PyTorch Lightning automatically handles multi-GPU training:

```bash
# Train on all available GPUs
python train.py trainer.devices=-1 trainer.strategy=ddp

# Train on specific GPUs
python train.py trainer.devices=[0,1] trainer.strategy=ddp
```

## Project Structure

```
hmlc_net/
├── configs/                    # Hydra configuration files
│   ├── config.yaml            # Main config
│   ├── model/                 # Model configs
│   │   └── hmlc.yaml
│   ├── dataset/               # Dataset configs
│   │   ├── bigearthnet43.yaml
│   │   ├── bigearthnet19.yaml
│   │   ├── ucm.yaml
│   │   └── aid.yaml
│   ├── trainer/               # Trainer configs
│   │   └── default.yaml
│   └── experiment/            # Experiment configs
│       └── example.yaml
├── src/
│   ├── models/                # Model implementations
│   │   ├── hmlc_net.py       # HMLC model
│   │   └── lightning_module.py  # PyTorch Lightning wrapper
│   ├── data/                  # Data loading
│   │   ├── dataset.py        # Dataset class
│   │   └── datamodule.py     # Lightning DataModule
│   ├── losses/                # Loss functions
│   │   └── hierarchical_loss.py
│   └── utils/                 # Utilities
│       └── hierarchies.py    # Hierarchy definitions
├── train.py                   # Main training script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Configuration

### Hierarchical Weight (w0)

The `w0` parameter controls hierarchical weighting:

- **w0 = 1.0**: No hierarchical weighting (all classes equal)
- **w0 = 0.75**: Moderate weighting (paper default)
- **w0 = 0.5**: Strong weighting (emphasize root classes)

Formula: `w_c = w0^depth(c)`

### Model Checkpoints

Checkpoints are saved to `outputs/<experiment_name>/<timestamp>/checkpoints/`:

- Best models based on validation F1 score
- Last checkpoint
- Top-k models (default: 3)

### Logging

Logs are saved to `outputs/<experiment_name>/<timestamp>/`:

- CSV logs (always enabled)
- W&B logs (if enabled)
- TensorBoard logs (optional)

## Results

After training, you can find:

1. **Checkpoints**: `outputs/<experiment>/checkpoints/`
2. **Logs**: `outputs/<experiment>/csv_logs/`
3. **Metrics**: View in W&B dashboard (if enabled)

## Advanced Usage

### Hyperparameter Sweeps

Use Hydra's multirun feature for hyperparameter sweeps:

```bash
python train.py -m \
  model.lr=1e-4,2e-4,5e-4 \
  model.w0=0.5,0.75,1.0 \
  dataset.batch_size=32,64
```

### Custom Transforms

Override the default transforms by modifying `src/data/datamodule.py`:

```python
def _default_train_transform(self):
    return transforms.Compose([
        # Your custom transforms
    ])
```

### Add New Datasets

1. Add hierarchy depths to `src/utils/hierarchies.py`
2. Create a new dataset config in `configs/dataset/`
3. Run training with `python train.py dataset=your_dataset`

## Citation

If you use this code or datasets, please cite the paper:

```bibtex
@inproceedings{Stoimchev2026_HierarchicalMLC,
  author    = {Marjan Stoimchev and Jurica Levati{\'c} and Dragi Kocev and Sa{\v{s}}o D{\v{z}}eroski},
  title     = {Hierarchical Multi-label Classification of Land Use/Land Cover in Remote Sensing Images},
  booktitle = {Machine Learning and Principles and Practice of Knowledge Discovery in Databases:
               International Workshops of ECML PKDD 2024, Vilnius, Lithuania, September 9--13, 2024,
               Revised Selected Papers, Part~III, Communications in Computer and Information Science, vol.~2560},
  publisher = {Springer},
  address   = {Cham},
  year      = {2026},
  note      = {In press},
  keywords  = {myconf}
}
```

## License

MIT License

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## Troubleshooting

### CUDA Out of Memory

- Reduce `dataset.batch_size`
- Use gradient accumulation
- Use mixed precision: `trainer.precision=16-mixed`

### Missing Images

- Check that `image_root` points to the correct directory
- Ensure image paths in the HuggingFace dataset match your local structure
- Set `skip_missing=true` in dataset config to skip missing files

### Slow Data Loading

- Increase `dataset.num_workers`
- Enable `dataset.persistent_workers=true`
- Use SSD storage for images

## Contact

For questions or issues, please open a GitHub issue.
