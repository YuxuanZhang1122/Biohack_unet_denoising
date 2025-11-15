"""
Visualize challenge data predictions without ground truth.
Shows original noisy kymograph, predicted mask, and masked result.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import argparse
from scipy import ndimage
from skimage import morphology

# Add parent directory to path to import modules
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from helpers import load_challenge_data
from predict import load_trained_model
from generating_training.predict_large import predict_large_kymograph


def visualize_challenge_prediction(
    checkpoint_path=None,
    challenge_index=None,
    multiple_particles=False,
    kymograph_path=None,
    training_size=(2000, 128),
    chunk_size=2000,
    overlap=200,
    threshold_percentile=5,
    save_dir='challenge_visualizations',
    device='auto'
):
    """
    Visualize predictions on challenge data (no ground truth available).

    Args:
        checkpoint_path: Path to trained model checkpoint (optional - auto-selects based on multiple_particles)
        challenge_index: Challenge data index (1-20 for single, 1-10 for multiple)
        multiple_particles: If True, load multiple particle challenge data
        kymograph_path: Alternative to challenge_index - path to .npy file
        training_size: Size model was trained on
        chunk_size: Chunk size for processing
        overlap: Overlap between chunks
        threshold_percentile: Percentile for thresholding masked image
        save_dir: Output directory
        device: Device for inference
    """
    print("=" * 70)
    print("Challenge Data Visualization")
    print("=" * 70)

    # Auto-select model based on particle type if not specified
    if checkpoint_path is None:
        if multiple_particles:
            checkpoint_path = 'best_model_multiple.pth'
            print(f"\nAuto-selected model: {checkpoint_path} (multiple particles)")
        else:
            checkpoint_path = 'best_model.pth'
            print(f"\nAuto-selected model: {checkpoint_path} (single particle)")

    # Determine whether to invert mask based on particle type
    invert_mask = not multiple_particles  # Invert for single, don't invert for multiple
    print(f"Mask inversion: {'Yes (single particle)' if invert_mask else 'No (multiple particles)'}")

    # Load model
    print("\n[1/4] Loading trained model...")
    model, checkpoint = load_trained_model(checkpoint_path, device=device)

    # Load kymograph
    print("\n[2/4] Loading challenge kymograph...")
    if challenge_index is not None:
        kymograph = load_challenge_data(challenge_index, multiple_particles=multiple_particles)
        kymo_type = "multiple" if multiple_particles else "single"
        kymo_name = f"challenge_{kymo_type}_{challenge_index}"
        print(f"  Loaded challenge {challenge_index} ({kymo_type} particle)")
    elif kymograph_path is not None:
        kymograph = np.load(kymograph_path)
        kymo_name = Path(kymograph_path).stem
        print(f"  Loaded from {kymograph_path}")
    else:
        raise ValueError("Must provide either challenge_index or kymograph_path")

    print(f"  Kymograph shape: {kymograph.shape}")

    # Predict mask
    print("\n[3/4] Predicting segmentation mask...")
    mask = predict_large_kymograph(
        model, kymograph,
        training_size=training_size,
        chunk_size=chunk_size,
        overlap=overlap,
        device=device
    )

    # Conditionally invert mask based on particle type
    print("\n[4/4] Creating masked image...")
    if invert_mask:
        print("  Inverting mask (single particle: high=particles, low=background)...")
        mask_for_masking = 1.0 - mask
    else:
        print("  Using raw mask (multiple particles: model output directly)...")
        mask_for_masking = mask

    # Create masked image with threshold
    masked_image = kymograph * mask_for_masking

    # Apply intensity threshold to completely darken background
    threshold = np.percentile(masked_image[masked_image > 0], threshold_percentile) if np.any(masked_image > 0) else 0
    masked_image_thresholded = np.where(masked_image > threshold, masked_image, 0)

    # Clean up mask to remove scattered noise - keep only continuous tracks
    print("  Cleaning mask to remove scattered noise...")

    # Create binary mask from thresholded image
    binary_mask = masked_image_thresholded > 0

    # Morphological operations to clean up
    # 1. Close small gaps in particle tracks (connect nearby points)
    binary_mask_closed = morphology.binary_closing(binary_mask, morphology.rectangle(3, 5))

    # 2. Remove small isolated regions (scattered noise)
    # Label connected components
    labeled_mask, num_features = ndimage.label(binary_mask_closed)

    # Calculate size of each component
    component_sizes = np.bincount(labeled_mask.ravel())

    # Keep only components larger than min_size (filters out scattered noise)
    min_size = 500  # Minimum number of pixels for a valid particle track
    large_components = component_sizes > min_size
    large_components[0] = 0  # Background is label 0, always remove

    # Create cleaned binary mask
    cleaned_binary_mask = large_components[labeled_mask]

    # Apply cleaned mask to original masked image
    masked_image_cleaned = np.where(cleaned_binary_mask, masked_image_thresholded, 0)

    print(f"  Removed {num_features - np.sum(large_components)} small noise regions, kept {np.sum(large_components)} particle tracks")

    # Enhance particle intensity for high contrast visualization
    if np.any(masked_image_cleaned > 0):
        # Amplify particle intensities by a gain factor
        gain_factor = 10  # Increase brightness by 10x for better visibility

        # Apply gain to particles
        masked_image_enhanced = masked_image_cleaned * gain_factor

        # Normalize to [0, 1] for display (particles should hit 1.0 = maximum brightness)
        if masked_image_enhanced.max() > 0:
            masked_image_enhanced = masked_image_enhanced / masked_image_enhanced.max()

        print(f"  Threshold: {threshold:.4f} (percentile {threshold_percentile})")
        print(f"  Particle intensity enhanced: gain={gain_factor}x, normalized to [0, 1]")
    else:
        masked_image_enhanced = masked_image_cleaned
        print(f"  Threshold: {threshold:.4f} (percentile {threshold_percentile})")

    # Create visualization
    print("\nCreating visualization...")
    T, W = kymograph.shape

    # Create figure with 1 row x 3 cols
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    extent_full = [0, T, 0, W]

    # Plot 1: Original noisy
    ax = axes[0]
    ax.imshow(kymograph.T, cmap='gray', aspect='auto', extent=extent_full, origin='lower')
    ax.set_title(f'{kymo_name} - Original Noisy ({T}×{W})', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (frames)')
    ax.set_ylabel('Position (pixels)')

    # Plot 2: Raw predicted mask (from model)
    ax = axes[1]
    im = ax.imshow(mask.T, cmap='gray', aspect='auto', extent=extent_full, origin='lower')
    ax.set_title('Predicted Mask (model output)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (frames)')
    ax.set_ylabel('Position (pixels)')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Plot 3: Masked image (with threshold and enhanced intensity)
    ax = axes[2]
    ax.imshow(masked_image_enhanced.T, cmap='gray', aspect='auto', extent=extent_full, origin='lower', vmin=0, vmax=1)
    ax.set_title(f'Masked Image (enhanced contrast)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time (frames)')
    ax.set_ylabel('Position (pixels)')

    plt.tight_layout()

    # Save visualization
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    vis_path = save_dir / f'{kymo_name}_visualization.png'
    plt.savefig(vis_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved visualization to {vis_path}")

    # Save masked image
    masked_path = save_dir / f'{kymo_name}_masked.npz'
    np.savez_compressed(
        masked_path,
        masked=masked_image_thresholded.astype(np.float32),
        masked_enhanced=masked_image_enhanced.astype(np.float32),
        masked_no_threshold=masked_image.astype(np.float32),
        noisy=kymograph,
        raw_mask=mask,
        mask_for_masking=mask_for_masking,
        inverted=(invert_mask),
        threshold=threshold,
        threshold_percentile=threshold_percentile
    )
    print(f"✓ Saved masked data to {masked_path}")

    # Save stats
    import json
    stats = {
        'challenge_name': kymo_name,
        'multiple_particles': multiple_particles,
        'mask_inverted': invert_mask,
        'kymograph_shape': list(kymograph.shape),
        'model_checkpoint': str(checkpoint_path),
        'training_size': list(training_size),
        'chunk_size': chunk_size,
        'overlap': overlap,
        'threshold': float(threshold),
        'threshold_percentile': threshold_percentile,
        'mask_coverage': float(np.mean(mask_for_masking > 0.1)),
        'original_mean': float(np.mean(kymograph)),
        'original_std': float(np.std(kymograph)),
        'masked_mean': float(np.mean(masked_image_thresholded)),
        'masked_std': float(np.std(masked_image_thresholded))
    }

    stats_path = save_dir / f'{kymo_name}_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"✓ Saved statistics to {stats_path}")

    print(f"\n{'=' * 70}")
    print("Visualization Complete!")
    print(f"{'=' * 70}")
    print(f"\nOutput directory: {save_dir}/")
    print(f"  - Visualization: {vis_path.name}")
    print(f"  - Masked data: {masked_path.name}")
    print(f"  - Statistics: {stats_path.name}")

    plt.show()

    return masked_image_enhanced, mask_for_masking


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Visualize challenge data predictions (no ground truth)'
    )
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to trained model checkpoint (auto-selects if not specified)')
    parser.add_argument('--challenge', type=int, default=None,
                       help='Challenge data index (1-20 for single, 1-10 for multiple)')
    parser.add_argument('--multiple', action='store_true',
                       help='Load multiple particle challenge data')
    parser.add_argument('--kymograph', type=str, default=None,
                       help='Path to kymograph .npy file (alternative to --challenge)')
    parser.add_argument('--training_time', type=int, default=2000,
                       help='Time dimension model was trained on')
    parser.add_argument('--training_width', type=int, default=128,
                       help='Width dimension model was trained on')
    parser.add_argument('--chunk_size', type=int, default=2000,
                       help='Chunk size for prediction')
    parser.add_argument('--overlap', type=int, default=200,
                       help='Overlap between chunks')
    parser.add_argument('--threshold_percentile', type=int, default=5,
                       help='Percentile for thresholding (default: 5)')
    parser.add_argument('--save_dir', type=str, default='challenge_visualizations',
                       help='Output directory')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device for inference (auto, mps, cuda, cpu)')

    args = parser.parse_args()

    if args.challenge is None and args.kymograph is None:
        parser.error('Either --challenge or --kymograph must be provided')

    training_size = (args.training_time, args.training_width)

    visualize_challenge_prediction(
        checkpoint_path=args.checkpoint,
        challenge_index=args.challenge,
        multiple_particles=args.multiple,
        kymograph_path=args.kymograph,
        training_size=training_size,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        threshold_percentile=args.threshold_percentile,
        save_dir=args.save_dir,
        device=args.device
    )
