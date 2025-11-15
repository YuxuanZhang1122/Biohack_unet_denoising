"""
Inference script for large kymographs (20000×512).

Handles size mismatch between training (2000×128) and test data (20000×512)
using sliding window chunking and resize operations.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.transform import resize

from unet_model import UNet
from helpers import find_max_subpixel, estimate_diffusion_msd_fit, get_particle_radius, load_challenge_data
from predict import load_trained_model, extract_path_from_mask


def chunk_kymograph(kymograph, chunk_size=2000, overlap=200):
    """
    Split kymograph into overlapping chunks along time dimension.

    Args:
        kymograph: (T, W) array where T is time dimension
        chunk_size: Size of each chunk (default: 2000 to match training)
        overlap: Overlap between chunks for smooth stitching (default: 200)

    Returns:
        chunks: List of (chunk_size, W) arrays
        positions: List of (start, end) positions for each chunk
    """
    T, W = kymograph.shape
    stride = chunk_size - overlap

    chunks = []
    positions = []

    start = 0
    while start < T:
        end = min(start + chunk_size, T)

        # Extract chunk
        chunk = kymograph[start:end]

        # Pad if necessary (last chunk might be shorter)
        if chunk.shape[0] < chunk_size:
            padding = chunk_size - chunk.shape[0]
            chunk = np.pad(chunk, ((0, padding), (0, 0)), mode='edge')

        chunks.append(chunk)
        positions.append((start, end))

        # Break if we've reached the end
        if end >= T:
            break

        start += stride

    return chunks, positions


def stitch_chunks(processed_chunks, positions, original_length, overlap=200):
    """
    Stitch processed chunks back together with smooth blending in overlap regions.

    Args:
        processed_chunks: List of processed (chunk_size, W) arrays
        positions: List of (start, end) positions from chunk_kymograph
        original_length: Original time dimension length
        overlap: Overlap size used in chunking

    Returns:
        stitched: (T, W) array
    """
    if len(processed_chunks) == 1:
        # Only one chunk, just crop to original length
        return processed_chunks[0][:original_length]

    W = processed_chunks[0].shape[1]
    stitched = np.zeros((original_length, W), dtype=np.float32)
    weight_sum = np.zeros((original_length, W), dtype=np.float32)

    for chunk, (start, end) in zip(processed_chunks, positions):
        actual_length = end - start
        chunk_data = chunk[:actual_length]

        # Create blending weights (linear ramp in overlap regions)
        weights = np.ones((actual_length, W), dtype=np.float32)

        # Ramp up at start (except for first chunk)
        if start > 0:
            ramp_length = min(overlap // 2, actual_length)
            ramp = np.linspace(0, 1, ramp_length)[:, None]
            weights[:ramp_length] = ramp

        # Ramp down at end (except for last chunk)
        if end < original_length:
            ramp_length = min(overlap // 2, actual_length)
            ramp = np.linspace(1, 0, ramp_length)[:, None]
            weights[-ramp_length:] = ramp

        # Accumulate weighted chunks
        stitched[start:end] += chunk_data * weights
        weight_sum[start:end] += weights

    # Normalize by weights
    stitched = stitched / (weight_sum + 1e-8)

    return stitched


def predict_large_kymograph(model, kymograph,
                           training_size=(2000, 128),
                           chunk_size=2000,
                           overlap=200,
                           device='auto'):
    """
    Predict on large kymograph (e.g., 20000×512) using model trained on smaller size.

    Process:
    1. Chunk time dimension (20000 → chunks of 2000)
    2. Resize width dimension (512 → 128)
    3. Process each chunk with model
    4. Resize back (128 → 512)
    5. Stitch chunks together

    Args:
        model: Trained UNet model (trained on training_size)
        kymograph: (T, W) numpy array - large kymograph (e.g., 20000×512)
        training_size: (time, width) size model was trained on (default: 2000×128)
        chunk_size: Size of chunks along time dimension (default: 2000)
        overlap: Overlap between chunks (default: 200)
        device: Device to run on ('auto', 'mps', 'cuda', or 'cpu')

    Returns:
        output: (T, W) model output (segmentation mask or denoised image) in original size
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

    original_shape = kymograph.shape
    train_time, train_width = training_size

    print(f"Processing large kymograph:")
    print(f"  Original size: {original_shape}")
    print(f"  Training size: {training_size}")
    print(f"  Chunk size: {chunk_size}, Overlap: {overlap}")

    # Step 1: Chunk along time dimension
    print(f"\nStep 1: Chunking time dimension...")
    chunks, positions = chunk_kymograph(kymograph, chunk_size=chunk_size, overlap=overlap)
    print(f"  Created {len(chunks)} chunks")

    # Step 2-4: Process each chunk
    print(f"\nStep 2-4: Processing chunks...")
    processed_chunks = []

    for i, chunk in enumerate(chunks):
        # Resize width to training size
        if chunk.shape[1] != train_width:
            chunk_resized = resize(chunk, (chunk.shape[0], train_width),
                                 order=1, preserve_range=True, anti_aliasing=True)
        else:
            chunk_resized = chunk

        # Convert to tensor and add batch + channel dims
        x = torch.from_numpy(chunk_resized).unsqueeze(0).unsqueeze(0).float()
        x = x.to(device)

        # Predict
        with torch.no_grad():
            output = model(x)

        # Convert back to numpy
        output = output.cpu().numpy()[0, 0]  # Remove batch and channel dims

        # Resize back to original width
        if original_shape[1] != train_width:
            output_resized = resize(output, (output.shape[0], original_shape[1]),
                                   order=1, preserve_range=True, anti_aliasing=True)
        else:
            output_resized = output

        processed_chunks.append(output_resized)

        if (i + 1) % 5 == 0:
            print(f"  Processed {i + 1}/{len(chunks)} chunks")

    print(f"  All {len(chunks)} chunks processed")

    # Step 5: Stitch chunks together
    print(f"\nStep 5: Stitching chunks...")
    denoised = stitch_chunks(processed_chunks, positions, original_shape[0], overlap=overlap)

    print(f"  Final output size: {denoised.shape}")
    print(f"✓ Processing complete!")

    # Return as 'output' (can be mask or denoised depending on model task)
    return denoised


def visualize_large_prediction(noisy, output, true_path=None,
                               dx=0.5, dt=1.0, save_path=None,
                               show_full=True, zoom_region=None,
                               output_label='Output'):
    """
    Visualize prediction on large kymograph.

    Args:
        noisy: (T, W) noisy input
        output: (T, W) model output (segmentation mask or denoised image)
        true_path: Optional ground truth path
        dx, dt: Spatial and temporal resolution
        save_path: Optional path to save figure
        show_full: If True, show full kymograph (can be slow for 20000×512)
        zoom_region: Optional (t_start, t_end) to show zoomed region
        output_label: Label for output (e.g., 'Segmentation Mask', 'Denoised')
    """
    T, W = noisy.shape
    extent = [0, T * dt, 0, W * dx]

    if zoom_region is None:
        # Default: show middle 2000 frames
        zoom_start = max(0, (T - 2000) // 2)
        zoom_end = min(T, zoom_start + 2000)
        zoom_region = (zoom_start, zoom_end)

    # Create figure
    if show_full:
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    axes = axes.flatten()

    if show_full:
        # Full noisy
        ax = axes[0]
        ax.imshow(noisy.T, cmap='gray', aspect='auto', extent=extent, origin='lower')
        ax.set_title(f'Full Noisy Input ({T}×{W})', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Position (µm)')

        # Full output
        ax = axes[1]
        ax.imshow(output.T, cmap='hot', aspect='auto', extent=extent, origin='lower')
        ax.set_title(f'Full {output_label} ({T}×{W})', fontsize=14, fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Position (µm)')

        zoom_ax_start = 2
    else:
        zoom_ax_start = 0

    # Zoomed noisy
    zoom_start, zoom_end = zoom_region
    zoom_noisy = noisy[zoom_start:zoom_end]
    zoom_output = output[zoom_start:zoom_end]
    zoom_extent = [zoom_start * dt, zoom_end * dt, 0, W * dx]

    ax = axes[zoom_ax_start]
    ax.imshow(zoom_noisy.T, cmap='gray', aspect='auto', extent=zoom_extent, origin='lower')
    ax.set_title(f'Zoomed Noisy (frames {zoom_start}-{zoom_end})',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Position (µm)')

    # Zoomed output
    ax = axes[zoom_ax_start + 1]
    ax.imshow(zoom_output.T, cmap='hot', aspect='auto', extent=zoom_extent, origin='lower')
    ax.set_title(f'Zoomed {output_label} (frames {zoom_start}-{zoom_end})',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Position (µm)')

    # Overlay true path if provided
    if true_path is not None:
        time_axis = np.arange(zoom_start, zoom_end) * dt
        zoom_true_path = true_path[zoom_start:zoom_end]
        ax.plot(time_axis, zoom_true_path * dx, color='red', linewidth=2,
               linestyle='--', label='True Path', alpha=0.7)
        ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Saved visualization to {save_path}")

    plt.show()


def extract_path_from_output(output, method='argmax'):
    """
    Extract particle path from model output (segmentation mask or denoised kymograph).

    Args:
        output: (T, W) model output
        method: 'argmax' or 'subpixel'

    Returns:
        path: (T,) array of particle positions
    """
    if method == 'argmax':
        path = np.argmax(output, axis=1)
    elif method == 'subpixel':
        path = find_max_subpixel(output)
    else:
        raise ValueError(f"Unknown method: {method}")

    return path


def process_challenge_large(checkpoint_path, kymograph_path,
                           training_size=(2000, 128),
                           chunk_size=2000, overlap=200,
                           device='auto', save_dir='predictions'):
    """
    Complete pipeline: load model, process large kymograph, estimate particle size.

    Args:
        checkpoint_path: Path to trained model checkpoint
        kymograph_path: Path to large kymograph .npy file (e.g., 20000×512)
        training_size: Size model was trained on
        chunk_size: Chunk size for processing
        overlap: Overlap between chunks
        device: Device to use
        save_dir: Directory to save results

    Returns:
        denoised, predicted_path, estimated_radius
    """
    # Load model
    print("=" * 70)
    print("Large Kymograph Processing Pipeline")
    print("=" * 70)

    model, checkpoint = load_trained_model(checkpoint_path, device=device)

    # Load kymograph
    print(f"\nLoading kymograph from {kymograph_path}...")
    kymograph = np.load(kymograph_path)
    print(f"  Loaded shape: {kymograph.shape}")

    # Process
    denoised = predict_large_kymograph(
        model, kymograph,
        training_size=training_size,
        chunk_size=chunk_size,
        overlap=overlap,
        device=device
    )

    # Extract path
    print(f"\nExtracting particle path...")
    predicted_path = extract_path_from_output(denoised, method='subpixel')

    # Estimate particle size
    print(f"\nEstimating particle size...")
    estimated_D = estimate_diffusion_msd_fit(predicted_path, dx=0.5, dt=1.0)
    estimated_radius = get_particle_radius(estimated_D)

    print(f"\n{'=' * 70}")
    print(f"Results:")
    print(f"{'=' * 70}")
    print(f"  Estimated Diffusion: {estimated_D:.6f} µm²/ms")
    print(f"  Estimated Radius: {estimated_radius:.2f} nm")

    # Save results
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    # Save denoised kymograph
    denoised_path = save_dir / 'denoised_kymograph.npy'
    np.save(denoised_path, denoised)
    print(f"\n✓ Saved denoised kymograph to {denoised_path}")

    # Save predicted path
    path_save = save_dir / 'predicted_path.npy'
    np.save(path_save, predicted_path)
    print(f"✓ Saved predicted path to {path_save}")

    # Save visualization
    vis_path = save_dir / 'large_prediction_visualization.png'
    visualize_large_prediction(kymograph, denoised,
                              dx=0.5, dt=1.0,
                              save_path=vis_path,
                              show_full=False)  # Only show zoom for speed

    # Save results summary
    results = {
        'estimated_diffusion': float(estimated_D),
        'estimated_radius_nm': float(estimated_radius),
        'kymograph_shape': kymograph.shape,
        'training_size': training_size,
        'chunk_size': chunk_size,
        'overlap': overlap
    }

    import json
    results_path = save_dir / 'results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved results to {results_path}")

    return denoised, predicted_path, estimated_radius


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Process large kymographs (e.g., 20000×512) with model trained on smaller size'
    )
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                       help='Path to model checkpoint (default: best_model.pth in root)')
    parser.add_argument('--kymograph', type=str, default=None,
                       help='Path to large kymograph .npy file')
    parser.add_argument('--challenge', type=int, default=None,
                       help='Challenge data index (1, 2, 3, ...) - alternative to --kymograph')
    parser.add_argument('--training_time', type=int, default=2000,
                       help='Time dimension model was trained on (default: 2000)')
    parser.add_argument('--training_width', type=int, default=128,
                       help='Width dimension model was trained on (default: 128)')
    parser.add_argument('--chunk_size', type=int, default=2000,
                       help='Chunk size for time dimension (default: 2000)')
    parser.add_argument('--overlap', type=int, default=200,
                       help='Overlap between chunks (default: 200)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, mps, cuda, or cpu)')
    parser.add_argument('--save_dir', type=str, default='predictions',
                       help='Directory to save results')

    args = parser.parse_args()

    # Check that either kymograph or challenge is provided
    if args.kymograph is None and args.challenge is None:
        parser.error('Either --kymograph or --challenge must be provided')
    if args.kymograph is not None and args.challenge is not None:
        parser.error('Cannot specify both --kymograph and --challenge')

    training_size = (args.training_time, args.training_width)

    # Load model
    print("=" * 70)
    print("Large Kymograph Processing Pipeline")
    print("=" * 70)
    model, checkpoint = load_trained_model(args.checkpoint, device=args.device)

    # Detect model task
    model_task = checkpoint.get('task', 'unknown')
    if model_task == 'segment':
        output_label = 'Segmentation Mask'
        output_suffix = 'mask'
    elif model_task == 'denoise':
        output_label = 'Denoised'
        output_suffix = 'denoised'
    elif model_task == 'both':
        output_label = 'Output'
        output_suffix = 'output'
    else:
        output_label = 'Output'
        output_suffix = 'output'

    print(f"  Model task: {model_task}")
    print(f"  Output type: {output_label}")

    # Load kymograph
    if args.challenge is not None:
        print(f"\nLoading challenge data {args.challenge}...")
        kymograph = load_challenge_data(args.challenge)
        kymograph_name = f"challenge_{args.challenge}"
    else:
        print(f"\nLoading kymograph from {args.kymograph}...")
        kymograph = np.load(args.kymograph)
        kymograph_name = Path(args.kymograph).stem

    print(f"  Loaded shape: {kymograph.shape}")

    # Process
    output = predict_large_kymograph(
        model, kymograph,
        training_size=training_size,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        device=args.device
    )

    # Extract path
    print(f"\nExtracting particle path from {output_label.lower()}...")
    predicted_path = extract_path_from_output(output, method='subpixel')

    # Estimate particle size
    print(f"\nEstimating particle size...")
    estimated_D = estimate_diffusion_msd_fit(predicted_path, dx=0.5, dt=1.0)
    estimated_radius = get_particle_radius(estimated_D)

    print(f"\n{'=' * 70}")
    print(f"Results:")
    print(f"{'=' * 70}")
    print(f"  Estimated Diffusion: {estimated_D:.6f} µm²/ms")
    print(f"  Estimated Radius: {estimated_radius:.2f} nm")

    # Save results
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    # Save model output
    output_path = save_dir / f'{kymograph_name}_{output_suffix}.npy'
    np.save(output_path, output)
    print(f"\n✓ Saved {output_label.lower()} to {output_path}")

    # Save predicted path
    path_save = save_dir / f'{kymograph_name}_path.npy'
    np.save(path_save, predicted_path)
    print(f"✓ Saved predicted path to {path_save}")

    # Save visualization
    vis_path = save_dir / f'{kymograph_name}_visualization.png'
    visualize_large_prediction(kymograph, output,
                              dx=0.5, dt=1.0,
                              save_path=vis_path,
                              show_full=False,
                              output_label=output_label)  # Only show zoom for speed

    # Save results summary
    results = {
        'estimated_diffusion': float(estimated_D),
        'estimated_radius_nm': float(estimated_radius),
        'kymograph_shape': list(kymograph.shape),
        'training_size': list(training_size),
        'chunk_size': args.chunk_size,
        'overlap': args.overlap
    }

    import json
    results_path = save_dir / f'{kymograph_name}_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"✓ Saved results to {results_path}")

    print(f"\n{'=' * 70}")
    print(f"All results saved to {save_dir}/")
    print(f"{'=' * 70}")
