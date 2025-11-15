"""
Inference script for trained UNet model.
Load a saved model and make predictions on new kymographs.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from unet_model import UNet
from helpers import find_max_subpixel, estimate_diffusion_msd_fit, get_particle_radius, load_challenge_data


def load_trained_model(checkpoint_path, device='auto'):
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file (e.g., 'checkpoints/best_model.pth')
        device: Device to load model on ('auto', 'mps', 'cuda', or 'cpu')

    Returns:
        model: Loaded UNet model in eval mode
        checkpoint: Full checkpoint dict with training info
    """
    # Auto-detect device if requested
    if device == 'auto':
        if torch.backends.mps.is_available():
            device = 'mps'
        elif torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Detect base_features from the first conv layer weight shape
    # inc.double_conv.0.weight has shape [base_features, n_channels, 3, 3]
    first_conv_weight = checkpoint['model_state_dict']['inc.double_conv.0.weight']
    base_features = first_conv_weight.shape[0]  # First dimension is base_features

    # Create model with same config
    model = UNet(
        n_channels=checkpoint['model_config']['n_channels'],
        n_classes=checkpoint['model_config']['n_classes'],
        bilinear=checkpoint['model_config']['bilinear'],
        base_features=base_features  # Auto-detected!
    )

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"✓ Loaded model from {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Best val loss: {checkpoint['best_val_loss']:.4f}")
    print(f"  Task: {checkpoint['task']}")
    print(f"  Base features: {base_features}")

    return model, checkpoint


def predict(model, kymograph, device='auto'):
    """
    Make prediction on a single kymograph.

    Args:
        model: Trained UNet model
        kymograph: (H, W) numpy array - noisy kymograph
        device: Device to run on ('auto', 'mps', 'cuda', or 'cpu')

    Returns:
        If model has 1 output channel: (H, W) numpy array
        If model has 2 output channels: dict with 'clean' and 'mask' keys
    """
    # Auto-detect device if requested
    if device == 'auto':
        if torch.backends.mps.is_available():
            device = 'mps'
        elif torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'

    model.eval()

    # Prepare input
    if isinstance(kymograph, np.ndarray):
        # Convert to torch tensor and add batch + channel dims
        x = torch.from_numpy(kymograph).unsqueeze(0).unsqueeze(0).float()
    else:
        x = kymograph.unsqueeze(0) if kymograph.ndim == 3 else kymograph

    x = x.to(device)

    # Predict
    with torch.no_grad():
        output = model(x)

    # Convert back to numpy
    output = output.cpu().numpy()[0]  # Remove batch dim

    # Return based on number of output channels
    if output.shape[0] == 1:
        return output[0]  # (H, W)
    else:
        return {
            'clean': output[0],
            'mask': output[1]
        }


def extract_path_from_mask(mask, method='argmax'):
    """
    Extract particle path from segmentation mask.

    Args:
        mask: (H, W) segmentation mask
        method: 'argmax' or 'weighted_mean' or 'subpixel'

    Returns:
        path: (H,) array of particle positions
    """
    if method == 'argmax':
        # Simple argmax along spatial axis
        path = np.argmax(mask, axis=1)

    elif method == 'weighted_mean':
        # Weighted mean (center of mass)
        positions = np.arange(mask.shape[1])
        path = np.sum(mask * positions[None, :], axis=1) / (np.sum(mask, axis=1) + 1e-8)

    elif method == 'subpixel':
        # Use existing subpixel interpolation
        path = find_max_subpixel(mask)

    else:
        raise ValueError(f"Unknown method: {method}")

    return path


def visualize_prediction(noisy, prediction, true_path=None, dx=0.5, dt=1.0, save_path=None):
    """
    Visualize prediction results.

    Args:
        noisy: (H, W) noisy input kymograph
        prediction: Output from predict() - either (H, W) or dict with 'clean' and 'mask'
        true_path: Optional ground truth path for comparison
        dx, dt: Spatial and temporal resolution
        save_path: Optional path to save figure
    """
    # Determine layout based on prediction type
    if isinstance(prediction, dict):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes = axes.flatten()
        has_both = True
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        has_both = False

    length, width = noisy.shape
    extent = [0, length * dt, 0, width * dx]

    # Plot noisy input
    ax = axes[0]
    ax.imshow(noisy.T, cmap='gray', aspect='auto', extent=extent, origin='lower')
    ax.set_title('Noisy Input', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Position (µm)')

    if has_both:
        # Plot clean output
        ax = axes[1]
        ax.imshow(prediction['clean'].T, cmap='gray', aspect='auto', extent=extent, origin='lower')
        ax.set_title('Denoised Output', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Position (µm)')

        # Plot mask
        ax = axes[2]
        ax.imshow(prediction['mask'].T, cmap='hot', aspect='auto', extent=extent, origin='lower')
        ax.set_title('Segmentation Mask', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Position (µm)')

        # Extract and plot path
        ax = axes[3]
        predicted_path = extract_path_from_mask(prediction['mask'], method='weighted_mean')
    else:
        ax = axes[1]
        predicted_path = extract_path_from_mask(prediction, method='weighted_mean')

    # Plot paths
    ax.imshow(noisy.T, cmap='gray', aspect='auto', extent=extent, origin='lower', alpha=0.5)
    time_axis = np.arange(length) * dt
    ax.plot(time_axis, predicted_path * dx, color='blue', linewidth=2, label='Predicted Path')

    if true_path is not None:
        ax.plot(time_axis, true_path * dx, color='red', linewidth=2,
               linestyle='--', label='True Path', alpha=0.7)

    ax.set_title('Path Extraction', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Position (µm)')
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to {save_path}")

    plt.show()


def evaluate_prediction(predicted_path, true_particle_size, dx=0.5, dt=1.0):
    """
    Evaluate prediction by estimating particle size.

    Args:
        predicted_path: Predicted particle positions (in samples)
        true_particle_size: True particle size in nm
        dx, dt: Spatial and temporal resolution

    Returns:
        dict with evaluation metrics
    """
    # Estimate diffusion coefficient
    estimated_D = estimate_diffusion_msd_fit(predicted_path, dx=dx, dt=dt)

    # Estimate particle radius
    estimated_radius = get_particle_radius(estimated_D)

    # Calculate error
    error_nm = abs(estimated_radius - true_particle_size)
    error_pct = 100 * error_nm / true_particle_size

    results = {
        'estimated_diffusion': estimated_D,
        'estimated_radius_nm': estimated_radius,
        'true_radius_nm': true_particle_size,
        'error_nm': error_nm,
        'error_percent': error_pct
    }

    return results


def predict_challenge_data(model, challenge_index, device='auto', save_dir='predictions'):
    """
    Make prediction on challenge dataset.

    Args:
        model: Trained UNet model
        challenge_index: Index of challenge data (1, 2, 3, ...)
        device: Device to run on
        save_dir: Directory to save results

    Returns:
        prediction, predicted_path
    """
    # Load challenge data
    print(f"\nLoading challenge data {challenge_index}...")
    kymograph = load_challenge_data(challenge_index)

    print(f"  Shape: {kymograph.shape}")

    # Make prediction
    print("Making prediction...")
    prediction = predict(model, kymograph, device=device)

    # Extract path
    if isinstance(prediction, dict):
        predicted_path = extract_path_from_mask(prediction['mask'], method='weighted_mean')
    else:
        predicted_path = extract_path_from_mask(prediction, method='weighted_mean')

    # Estimate particle size
    estimated_D = estimate_diffusion_msd_fit(predicted_path, dx=0.5, dt=1.0)
    estimated_radius = get_particle_radius(estimated_D)

    print(f"\nResults:")
    print(f"  Estimated Diffusion: {estimated_D:.6f} µm²/ms")
    print(f"  Estimated Radius: {estimated_radius:.2f} nm")

    # Save visualization
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    save_path = save_dir / f'challenge_{challenge_index}_prediction.png'

    visualize_prediction(kymograph, prediction, dx=0.5, dt=1.0, save_path=save_path)

    return prediction, predicted_path, estimated_radius


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Make predictions with trained UNet')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (e.g., checkpoints/best_model.pth)')
    parser.add_argument('--challenge', type=int, default=None,
                       help='Challenge data index to predict on')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, mps, cuda, or cpu)')
    parser.add_argument('--save_dir', type=str, default='predictions',
                       help='Directory to save predictions')

    args = parser.parse_args()

    # Load model
    model, checkpoint = load_trained_model(args.checkpoint, device=args.device)

    # Predict on challenge data
    if args.challenge:
        predict_challenge_data(model, args.challenge, device=args.device, save_dir=args.save_dir)
    else:
        print("\nUsage examples:")
        print(f"  python predict.py --checkpoint {args.checkpoint} --challenge 1")
        print(f"  python predict.py --checkpoint {args.checkpoint} --challenge 2")
        print("\nOr use in your own script:")
        print("  from predict import load_trained_model, predict")
        print("  model, _ = load_trained_model('checkpoints/best_model.pth')")
        print("  prediction = predict(model, your_kymograph)")
