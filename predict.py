"""
Inference script for HMLC model

Usage:
    python predict.py --checkpoint path/to/checkpoint.ckpt --image path/to/image.jpg
"""

import argparse
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

from src.models.lightning_module import HMLCLightningModule


def load_model(checkpoint_path: str, device: str = "cuda"):
    """Load model from checkpoint"""
    model = HMLCLightningModule.load_from_checkpoint(checkpoint_path)
    model = model.to(device)
    model.eval()
    return model


def load_image(image_path: str, image_size: int = 224):
    """Load and preprocess image"""
    # Standard ImageNet preprocessing
    transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor


@torch.no_grad()
def predict(model, image_tensor, threshold: float = 0.5, device: str = "cuda"):
    """Make predictions on an image"""
    image_tensor = image_tensor.to(device)

    # Forward pass
    outputs = model(image_tensor)
    probs = outputs["probs"].cpu().squeeze(0)  # Remove batch dimension

    # Get predictions above threshold
    predictions = (probs > threshold).float()

    return probs, predictions


def main():
    parser = argparse.ArgumentParser(description="HMLC Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction threshold")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--image_size", type=int, default=224, help="Input image size")
    parser.add_argument("--top_k", type=int, default=5, help="Show top-k predictions")

    args = parser.parse_args()

    # Check if files exist
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    # Set device
    device = args.device if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"

    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, device)

    print(f"Loading image from {args.image}...")
    image_tensor = load_image(args.image, args.image_size)

    print(f"Running inference...")
    probs, predictions = predict(model, image_tensor, args.threshold, device)

    # Get class names if available from the model
    # Note: You'll need to store label_names in the checkpoint or load separately
    num_classes = len(probs)
    class_names = [f"Class_{i}" for i in range(num_classes)]

    # Print results
    print("\n" + "=" * 80)
    print("PREDICTIONS")
    print("=" * 80)

    # Show predictions above threshold
    positive_indices = (predictions == 1).nonzero(as_tuple=True)[0]
    if len(positive_indices) > 0:
        print(f"\nPredicted classes (threshold={args.threshold}):")
        for idx in positive_indices:
            print(f"  {class_names[idx]}: {probs[idx]:.4f}")
    else:
        print(f"\nNo predictions above threshold {args.threshold}")

    # Show top-k predictions
    print(f"\nTop-{args.top_k} predictions:")
    top_probs, top_indices = torch.topk(probs, min(args.top_k, num_classes))
    for prob, idx in zip(top_probs, top_indices):
        marker = "✓" if predictions[idx] == 1 else " "
        print(f"  [{marker}] {class_names[idx]}: {prob:.4f}")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
