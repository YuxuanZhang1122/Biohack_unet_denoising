"""
Calculate molecule sizes using dynamic programming tracking on denoised images.
Loads npz files from challenge_visualizations and tracks particles to determine sizes.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import argparse
from scipy import ndimage

# Add parent directory to path to import modules
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from improved_tracking import track_particle_dynamic_programming
from helpers import estimate_diffusion_msd_fit, get_particle_radius


def calculate_particle_width_at_position(kymograph, position, width_window=10):
    """
    Calculate particle width at a given position by finding FWHM (Full Width at Half Maximum).

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        position (float): Center position of particle
        width_window (int): Window size to search for particle extent

    Returns:
        float: Estimated particle width in pixels (FWHM)
    """
    time, spatial = kymograph.shape
    widths = []

    for t in range(time):
        pos = int(position[t])

        # Extract window around particle
        start = max(0, pos - width_window)
        end = min(spatial, pos + width_window + 1)

        if start >= end:
            continue

        profile = kymograph[t, start:end]
        max_val = profile.max()

        if max_val == 0:
            continue

        # Find half maximum
        half_max = max_val / 2.0

        # Find points above half maximum
        above_half = profile >= half_max

        if not np.any(above_half):
            continue

        # Find continuous regions above half maximum
        labeled, num_features = ndimage.label(above_half)

        if num_features == 0:
            continue

        # Find the region containing the center
        center_idx = pos - start
        if center_idx < len(labeled):
            center_label = labeled[min(center_idx, len(labeled)-1)]

            if center_label > 0:
                # Calculate width of this region
                region_mask = labeled == center_label
                width = np.sum(region_mask)
                widths.append(width)

    return np.median(widths) if len(widths) > 0 else np.nan


def calculate_particle_intensity(kymograph, positions, window_size=5):
    """
    Calculate mean particle intensity along the tracked path.

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        positions (ndarray): Tracked particle positions
        window_size (int): Window size around position

    Returns:
        ndarray: Mean intensity at each time point
    """
    time = len(positions)
    intensities = np.zeros(time)

    for t in range(time):
        pos = int(positions[t])
        start = max(0, pos - window_size)
        end = min(kymograph.shape[1], pos + window_size + 1)

        intensities[t] = np.mean(kymograph[t, start:end])

    return intensities


def analyze_molecule_size(npz_path,
                          spatial_sigma=1.5,
                          jump_penalty=0.05,
                          max_jump=20,
                          dt=1.0,
                          dx=0.5,
                          max_lag=10,
                          save_results=True,
                          show_plot=False):
    """
    Analyze molecule size from denoised kymograph using dynamic programming tracking.

    Parameters:
        npz_path (str): Path to npz file containing denoised data
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        jump_penalty (float): Penalty for large jumps in tracking
        max_jump (int): Maximum pixels particle can move between frames
        dt (float): Time step in milliseconds
        dx (float): Spatial sampling in micrometers per pixel
        max_lag (int): Maximum lag for MSD fitting
        save_results (bool): Save analysis results
        show_plot (bool): Display visualization

    Returns:
        dict: Analysis results including positions, sizes, and statistics
    """
    print(f"\n{'='*70}")
    print(f"Analyzing: {Path(npz_path).name}")
    print(f"{'='*70}")

    # Load npz file
    print("\n[1/5] Loading denoised data...")
    data = np.load(npz_path)

    # Available fields in npz
    print(f"  Available fields: {list(data.keys())}")

    # Use best available masked version for tracking
    if 'masked_enhanced' in data:
        kymograph = data['masked_enhanced']
        print("  Using 'masked_enhanced' for tracking")
    elif 'masked' in data:
        kymograph = data['masked']
        print("  Using 'masked' for tracking")
    else:
        raise ValueError("No masked image found in npz file")

    noisy = data['noisy']

    print(f"  Kymograph shape: {kymograph.shape}")
    print(f"  Intensity range: [{kymograph.min():.4f}, {kymograph.max():.4f}]")

    # Track particle using dynamic programming
    print("\n[2/5] Tracking particle with dynamic programming...")
    positions = track_particle_dynamic_programming(
        kymograph,
        spatial_sigma=spatial_sigma,
        jump_penalty=jump_penalty,
        max_jump=max_jump,
        temporal_smoothing=True
    )

    print(f"  Tracked {len(positions)} time points")
    print(f"  Position range: [{positions.min():.2f}, {positions.max():.2f}] pixels")

    # Calculate particle width (size)
    print("\n[3/5] Calculating particle size...")
    particle_width = calculate_particle_width_at_position(kymograph, positions)
    print(f"  Median particle width (FWHM): {particle_width:.2f} pixels")

    # Calculate particle intensity along track
    print("\n[4/5] Calculating particle intensity...")
    intensities = calculate_particle_intensity(kymograph, positions, window_size=5)
    mean_intensity = np.mean(intensities)
    print(f"  Mean particle intensity: {mean_intensity:.4f}")

    # Calculate additional statistics
    displacement = np.diff(positions)
    msd = np.mean(displacement**2)  # Mean squared displacement (single step)
    total_displacement = positions[-1] - positions[0]

    print("\n[5/5] Calculating diffusion coefficient and particle size...")

    # Convert positions from pixels to micrometers
    positions_um = positions * dx

    # Calculate diffusion coefficient from MSD fit
    try:
        diffusion_coeff = estimate_diffusion_msd_fit(positions_um, dt=dt, dx=dx, max_lag=max_lag)
        print(f"  Diffusion coefficient: {diffusion_coeff:.4f} μm²/ms")

        # Calculate particle radius from diffusion coefficient using Stokes-Einstein
        particle_radius_nm = get_particle_radius(diffusion_coeff)
        particle_diameter_nm = 2 * particle_radius_nm

        print(f"  Particle radius: {particle_radius_nm:.2f} nm")
        print(f"  Particle diameter: {particle_diameter_nm:.2f} nm")
    except Exception as e:
        print(f"  Warning: Could not calculate diffusion coefficient: {e}")
        diffusion_coeff = np.nan
        particle_radius_nm = np.nan
        particle_diameter_nm = np.nan

    print(f"  Total displacement: {total_displacement:.2f} pixels ({total_displacement * dx:.2f} μm)")
    print(f"  Mean squared displacement (1-step): {msd:.4f} pixels² ({msd * dx**2:.4f} μm²)")
    print(f"  RMS displacement (1-step): {np.sqrt(msd):.2f} pixels ({np.sqrt(msd) * dx:.2f} μm)")

    # Prepare results dictionary
    results = {
        'file': str(npz_path),
        'kymograph_shape': kymograph.shape,
        'positions': positions,
        'positions_um': positions_um,
        'particle_width_pixels': float(particle_width),
        'diffusion_coefficient_um2_ms': float(diffusion_coeff),
        'particle_radius_nm': float(particle_radius_nm),
        'particle_diameter_nm': float(particle_diameter_nm),
        'mean_intensity': float(mean_intensity),
        'intensities': intensities,
        'total_displacement_pixels': float(total_displacement),
        'total_displacement_um': float(total_displacement * dx),
        'msd_one_step_pixels2': float(msd),
        'msd_one_step_um2': float(msd * dx**2),
        'rms_displacement_pixels': float(np.sqrt(msd)),
        'rms_displacement_um': float(np.sqrt(msd) * dx),
        'tracking_params': {
            'spatial_sigma': spatial_sigma,
            'jump_penalty': jump_penalty,
            'max_jump': max_jump,
            'dt_ms': dt,
            'dx_um': dx,
            'max_lag': max_lag
        }
    }

    # Create visualization
    if save_results or show_plot:
        print("\nCreating visualization...")
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        time_frames = np.arange(len(positions))

        # Plot 1: Tracked path on kymograph
        ax = axes[0, 0]
        ax.imshow(kymograph.T, cmap='gray', aspect='auto',
                 extent=[0, kymograph.shape[0], 0, kymograph.shape[1]], origin='lower')
        ax.plot(time_frames, positions, 'r-', linewidth=2, alpha=0.7, label='Tracked path')
        ax.set_title('Dynamic Programming Tracking', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (frames)')
        ax.set_ylabel('Position (pixels)')
        ax.legend()

        # Plot 2: Position over time
        ax = axes[0, 1]
        ax.plot(time_frames, positions, 'b-', linewidth=1.5)
        ax.set_title('Particle Position vs Time', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (frames)')
        ax.set_ylabel('Position (pixels)')
        ax.grid(True, alpha=0.3)

        # Plot 3: Intensity along track
        ax = axes[1, 0]
        ax.plot(time_frames, intensities, 'g-', linewidth=1.5)
        ax.axhline(mean_intensity, color='r', linestyle='--', linewidth=2,
                  label=f'Mean: {mean_intensity:.4f}')
        ax.set_title('Particle Intensity Along Track', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (frames)')
        ax.set_ylabel('Intensity')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Plot 4: Displacement histogram
        ax = axes[1, 1]
        ax.hist(displacement, bins=50, color='purple', alpha=0.7, edgecolor='black')
        ax.axvline(0, color='r', linestyle='--', linewidth=2, label='Zero displacement')
        ax.set_title(f'Step Displacement Distribution\n(RMS={np.sqrt(msd):.2f} pixels)',
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Displacement (pixels)')
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        if save_results:
            output_dir = Path(npz_path).parent
            output_name = Path(npz_path).stem.replace('_masked', '_tracking')

            # Save figure
            fig_path = output_dir / f'{output_name}.png'
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            print(f"  Saved visualization: {fig_path}")

            # Save results as npz
            results_path = output_dir / f'{output_name}_results.npz'
            np.savez_compressed(
                results_path,
                positions=positions,
                positions_um=positions_um,
                intensities=intensities,
                particle_width=particle_width,
                diffusion_coefficient=diffusion_coeff,
                particle_radius_nm=particle_radius_nm,
                particle_diameter_nm=particle_diameter_nm,
                mean_intensity=mean_intensity,
                total_displacement=total_displacement,
                msd_one_step=msd,
                displacement_steps=displacement
            )
            print(f"  Saved results: {results_path}")

            # Save summary as JSON
            import json
            summary = {
                'file': results['file'],
                'kymograph_shape': list(results['kymograph_shape']),
                'particle_width_pixels': results['particle_width_pixels'],
                'diffusion_coefficient_um2_ms': results['diffusion_coefficient_um2_ms'],
                'particle_radius_nm': results['particle_radius_nm'],
                'particle_diameter_nm': results['particle_diameter_nm'],
                'mean_intensity': results['mean_intensity'],
                'total_displacement_pixels': results['total_displacement_pixels'],
                'total_displacement_um': results['total_displacement_um'],
                'msd_one_step_pixels2': results['msd_one_step_pixels2'],
                'msd_one_step_um2': results['msd_one_step_um2'],
                'rms_displacement_pixels': results['rms_displacement_pixels'],
                'rms_displacement_um': results['rms_displacement_um'],
                'tracking_params': results['tracking_params']
            }

            summary_path = output_dir / f'{output_name}_summary.json'
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"  Saved summary: {summary_path}")

        if show_plot:
            plt.show()
        else:
            plt.close()

    print(f"\n{'='*70}")
    print("Analysis Complete!")
    print(f"{'='*70}\n")

    return results


def batch_analyze_molecules(npz_directory='challenge_visualizations',
                           pattern='*_masked.npz',
                           **kwargs):
    """
    Analyze all npz files in a directory.

    Parameters:
        npz_directory (str): Directory containing npz files
        pattern (str): Glob pattern for npz files
        **kwargs: Additional arguments passed to analyze_molecule_size

    Returns:
        list: List of analysis results for each file
    """
    npz_dir = Path(npz_directory)
    npz_files = sorted(npz_dir.glob(pattern))

    if not npz_files:
        print(f"No files found matching {pattern} in {npz_directory}")
        return []

    print(f"\nFound {len(npz_files)} files to analyze")
    print("="*70)

    all_results = []

    for i, npz_file in enumerate(npz_files, 1):
        print(f"\n[File {i}/{len(npz_files)}]")

        try:
            results = analyze_molecule_size(npz_file, **kwargs)
            all_results.append(results)
        except Exception as e:
            print(f"  ERROR: Failed to analyze {npz_file.name}")
            print(f"  {str(e)}")
            continue

    # Create summary table
    if all_results:
        print("\n" + "="*90)
        print("SUMMARY TABLE")
        print("="*90)
        print(f"{'File':<30} {'Diameter (nm)':<15} {'Diffusion':<15} {'Width (px)':<12} {'RMS Disp (μm)':<15}")
        print("-"*90)

        for result in all_results:
            filename = Path(result['file']).stem.replace('_masked', '')
            diameter = result['particle_diameter_nm']
            diffusion = result['diffusion_coefficient_um2_ms']
            width = result['particle_width_pixels']
            rms_disp = result['rms_displacement_um']

            print(f"{filename:<30} {diameter:<15.2f} {diffusion:<15.4f} {width:<12.2f} {rms_disp:<15.4f}")

        print("="*90)

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Calculate molecule sizes using dynamic programming tracking'
    )
    parser.add_argument('--npz', type=str, default=None,
                       help='Path to single npz file (if not specified, processes all files in directory)')
    parser.add_argument('--dir', type=str, default='challenge_visualizations',
                       help='Directory containing npz files')
    parser.add_argument('--pattern', type=str, default='*_masked.npz',
                       help='Glob pattern for npz files')
    parser.add_argument('--spatial_sigma', type=float, default=1.5,
                       help='Gaussian filter sigma for spatial smoothing')
    parser.add_argument('--jump_penalty', type=float, default=0.05,
                       help='Penalty for large jumps in tracking')
    parser.add_argument('--max_jump', type=int, default=20,
                       help='Maximum pixels particle can move between frames')
    parser.add_argument('--dt', type=float, default=1.0,
                       help='Time step in milliseconds (default: 1.0 ms)')
    parser.add_argument('--dx', type=float, default=0.5,
                       help='Spatial sampling in micrometers per pixel (default: 0.5 μm/px)')
    parser.add_argument('--max_lag', type=int, default=10,
                       help='Maximum lag for MSD fitting (default: 10)')
    parser.add_argument('--show', action='store_true',
                       help='Show plots interactively')
    parser.add_argument('--no_save', action='store_true',
                       help='Do not save results')

    args = parser.parse_args()

    tracking_params = {
        'spatial_sigma': args.spatial_sigma,
        'jump_penalty': args.jump_penalty,
        'max_jump': args.max_jump,
        'dt': args.dt,
        'dx': args.dx,
        'max_lag': args.max_lag,
        'save_results': not args.no_save,
        'show_plot': args.show
    }

    if args.npz:
        # Analyze single file
        analyze_molecule_size(args.npz, **tracking_params)
    else:
        # Batch analyze all files
        batch_analyze_molecules(
            npz_directory=args.dir,
            pattern=args.pattern,
            **tracking_params
        )
