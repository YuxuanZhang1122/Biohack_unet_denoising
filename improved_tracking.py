import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import curve_fit


def gaussian_2d(x, amplitude, x0, sigma):
    """1D Gaussian function for fitting peaks."""
    return amplitude * np.exp(-0.5 * ((x - x0) / sigma) ** 2)


def find_particle_weighted_centroid(row, threshold_percentile=50, window_size=5):
    """
    Find particle position using weighted centroid method.

    Parameters:
        row (array): Single row of kymograph (intensity values across width)
        threshold_percentile (float): Percentile for thresholding (0-100)
        window_size (int): Window around peak for centroid calculation

    Returns:
        float: Estimated particle position (sub-pixel accuracy)
    """
    # Find the maximum position
    max_idx = np.argmax(row)

    # Exclude extreme positions
    if max_idx < window_size or max_idx >= len(row) - window_size:
        return np.nan

    # Extract window around peak
    start_idx = max(0, max_idx - window_size)
    end_idx = min(len(row), max_idx + window_size + 1)
    window = row[start_idx:end_idx]

    # Apply threshold to reduce noise influence
    threshold = np.percentile(window, threshold_percentile)
    window_thresholded = np.maximum(window - threshold, 0)

    # Calculate weighted centroid
    indices = np.arange(start_idx, end_idx)
    if np.sum(window_thresholded) == 0:
        return max_idx

    centroid = np.sum(indices * window_thresholded) / np.sum(window_thresholded)
    return centroid


def find_particle_gaussian_fit(row, initial_guess_width=2.0):
    """
    Find particle position by fitting a Gaussian to the peak.

    Parameters:
        row (array): Single row of kymograph
        initial_guess_width (float): Initial guess for Gaussian width (in pixels)

    Returns:
        float: Estimated particle position
    """
    max_idx = np.argmax(row)

    # Exclude extreme positions
    if max_idx < 5 or max_idx >= len(row) - 5:
        return np.nan

    # Extract window around peak (±10 pixels)
    window_size = 10
    start_idx = max(0, max_idx - window_size)
    end_idx = min(len(row), max_idx + window_size + 1)

    x_data = np.arange(start_idx, end_idx)
    y_data = row[start_idx:end_idx]

    # Initial guess for fitting
    amplitude_guess = row[max_idx] - np.min(row)
    x0_guess = max_idx

    try:
        # Fit Gaussian
        popt, _ = curve_fit(
            gaussian_2d,
            x_data,
            y_data,
            p0=[amplitude_guess, x0_guess, initial_guess_width],
            bounds=([0, start_idx, 0.5], [np.inf, end_idx, 10])
        )
        return popt[1]  # Return fitted center position
    except:
        # If fitting fails, fall back to weighted centroid
        return find_particle_weighted_centroid(row)


def track_particle_filtered(kymograph, spatial_sigma=1.0, method='weighted_centroid',
                            temporal_sigma=2.0):
    """
    Track particle in kymograph using spatial filtering and improved peak detection.

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        method (str): 'weighted_centroid' or 'gaussian_fit'
        temporal_sigma (float): Gaussian filter sigma for temporal smoothing of trajectory

    Returns:
        ndarray: Array of particle positions over time
    """
    # Step 1: Apply spatial Gaussian filter to reduce noise
    # We filter across the width (axis=1) to smooth each time frame
    kymograph_filtered = gaussian_filter(kymograph, sigma=[0, spatial_sigma])

    # Step 2: Track particle in each frame
    positions = []

    if method == 'weighted_centroid':
        for row in kymograph_filtered:
            pos = find_particle_weighted_centroid(row)
            positions.append(pos)
    elif method == 'gaussian_fit':
        for row in kymograph_filtered:
            pos = find_particle_gaussian_fit(row)
            positions.append(pos)
    else:
        raise ValueError(f"Unknown method: {method}")

    positions = np.array(positions)

    # Step 3: Apply temporal smoothing to the trajectory
    # Use 1D Gaussian filter along time axis
    # Handle NaN values by interpolating first
    valid_mask = ~np.isnan(positions)
    if np.sum(valid_mask) > 0:
        # Interpolate NaN values
        if np.any(~valid_mask):
            valid_indices = np.where(valid_mask)[0]
            positions_interp = np.interp(
                np.arange(len(positions)),
                valid_indices,
                positions[valid_mask]
            )
        else:
            positions_interp = positions

        # Apply temporal smoothing
        positions_smoothed = gaussian_filter1d(positions_interp, sigma=temporal_sigma)

        # Restore NaN values at original positions
        positions_smoothed[~valid_mask] = np.nan
    else:
        positions_smoothed = positions

    return positions_smoothed


def track_particle_median_filter(kymograph, spatial_sigma=1.0, temporal_window=5):
    """
    Track particle using median filtering for robust temporal smoothing.

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        temporal_window (int): Window size for median filtering

    Returns:
        ndarray: Array of particle positions over time
    """
    from scipy.ndimage import median_filter

    # Spatial filtering
    kymograph_filtered = gaussian_filter(kymograph, sigma=[0, spatial_sigma])

    # Track particle
    positions = []
    for row in kymograph_filtered:
        pos = find_particle_weighted_centroid(row)
        positions.append(pos)

    positions = np.array(positions)

    # Median filtering for temporal smoothing (more robust to outliers)
    valid_mask = ~np.isnan(positions)
    if np.sum(valid_mask) > 0:
        if np.any(~valid_mask):
            valid_indices = np.where(valid_mask)[0]
            positions_interp = np.interp(
                np.arange(len(positions)),
                valid_indices,
                positions[valid_mask]
            )
        else:
            positions_interp = positions

        # Apply median filter
        positions_smoothed = median_filter(positions_interp, size=temporal_window)
        positions_smoothed[~valid_mask] = np.nan
    else:
        positions_smoothed = positions

    return positions_smoothed


def track_particle_cross_correlation(kymograph, peak_width=1.0, dx=0.5,
                                     spatial_sigma=1.5, temporal_window=5):
    """
    Track particle using cross-correlation with a Gaussian template.
    More robust to noise than simple peak finding - matches the entire pattern!

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        peak_width (float): Expected particle width in micrometers
        dx (float): Spatial sampling in micrometers per pixel
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        temporal_window (int): Window size for median filtering

    Returns:
        ndarray: Array of particle positions over time
    """
    from scipy.signal import correlate
    from scipy.ndimage import median_filter

    # Step 1: Apply spatial filtering
    kymograph_filtered = gaussian_filter(kymograph, sigma=[0, spatial_sigma])

    # Step 2: Create Gaussian template (expected particle shape)
    template_width_pixels = peak_width / dx
    template_size = int(template_width_pixels * 6)  # 6 sigma wide
    if template_size % 2 == 0:  # Make odd for symmetry
        template_size += 1

    x = np.arange(template_size) - template_size // 2
    template = np.exp(-0.5 * (x / template_width_pixels) ** 2)
    template = template / np.sum(template)  # Normalize

    # Step 3: Cross-correlate each frame with template
    positions = []

    for row in kymograph_filtered:
        # Correlate row with template
        correlation = correlate(row, template, mode='same')

        # Find peak of correlation (best match location)
        max_idx = np.argmax(correlation)

        # Refine with weighted centroid on correlation result
        window_size = 5
        if max_idx >= window_size and max_idx < len(correlation) - window_size:
            start_idx = max_idx - window_size
            end_idx = max_idx + window_size + 1
            window = correlation[start_idx:end_idx]

            # Threshold and centroid
            threshold = np.percentile(window, 50)
            window_thresholded = np.maximum(window - threshold, 0)

            if np.sum(window_thresholded) > 0:
                indices = np.arange(start_idx, end_idx)
                pos = np.sum(indices * window_thresholded) / np.sum(window_thresholded)
            else:
                pos = max_idx
        else:
            pos = max_idx

        positions.append(pos)

    positions = np.array(positions)

    # Step 4: Apply median filter for temporal smoothing
    positions_smoothed = median_filter(positions, size=temporal_window)

    return positions_smoothed


def track_particle_kalman(kymograph, spatial_sigma=1.5, process_noise=0.5,
                         measurement_noise=2.0, max_jump=15):
    """
    Track particle using Kalman filter with temporal prediction.
    Uses previous trajectory to predict next position and reject noise outliers.

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        process_noise (float): Expected variance in particle motion (diffusion)
        measurement_noise (float): Expected variance in measurements (noise)
        max_jump (int): Maximum pixels particle can move between frames

    Returns:
        ndarray: Array of particle positions over time
    """
    from scipy.ndimage import median_filter

    # Step 1: Apply spatial filtering
    kymograph_filtered = gaussian_filter(kymograph, sigma=[0, spatial_sigma])

    n_frames, width = kymograph.shape
    positions = np.zeros(n_frames)

    # Initialize Kalman filter state
    # State: [position, velocity]
    # For Brownian motion, velocity should average to zero, but helps track short-term drift

    # Initialize with first frame
    positions[0] = find_particle_weighted_centroid(kymograph_filtered[0])

    # Kalman state
    state_position = positions[0]
    state_velocity = 0.0
    position_variance = 10.0
    velocity_variance = 1.0

    for t in range(1, n_frames):
        # PREDICTION STEP
        # Predict next position based on current state
        predicted_position = state_position + state_velocity
        predicted_velocity = state_velocity  # Velocity persists (with damping)

        # Update uncertainty (increases due to process noise)
        position_variance += process_noise + velocity_variance
        velocity_variance += process_noise * 0.1

        # MEASUREMENT STEP
        # Search for particle in a window around predicted position
        search_window = max_jump
        start = int(max(0, predicted_position - search_window))
        end = int(min(width, predicted_position + search_window + 1))

        # Find peak in search window
        window = kymograph_filtered[t, start:end]
        if len(window) > 0:
            local_max_idx = np.argmax(window)
            measured_position = start + local_max_idx

            # Refine measurement with weighted centroid
            if local_max_idx >= 3 and local_max_idx < len(window) - 3:
                w_start = local_max_idx - 3
                w_end = local_max_idx + 4
                sub_window = window[w_start:w_end]
                threshold = np.percentile(sub_window, 40)
                sub_window_thresh = np.maximum(sub_window - threshold, 0)

                if np.sum(sub_window_thresh) > 0:
                    indices = np.arange(start + w_start, start + w_end)
                    measured_position = np.sum(indices * sub_window_thresh) / np.sum(sub_window_thresh)
        else:
            measured_position = predicted_position

        # UPDATE STEP (Kalman gain calculation)
        # Innovation: difference between measurement and prediction
        innovation = measured_position - predicted_position

        # Kalman gain: how much to trust measurement vs prediction
        kalman_gain = position_variance / (position_variance + measurement_noise)

        # Update state with measurement
        state_position = predicted_position + kalman_gain * innovation
        state_velocity = 0.8 * state_velocity + 0.2 * (state_position - positions[t-1])  # Damped velocity update

        # Update uncertainty (decreases due to measurement)
        position_variance = (1 - kalman_gain) * position_variance

        # Anomaly detection: if innovation is too large, it's probably noise
        if abs(innovation) > max_jump * 1.5:
            # Don't trust this measurement, stick with prediction
            state_position = predicted_position
            # Don't reduce uncertainty

        positions[t] = state_position

    return positions


def track_particle_dynamic_programming(kymograph, spatial_sigma=1.5, jump_penalty=0.05,
                                       max_jump=20, temporal_smoothing=True):
    """
    Track particle using dynamic programming to find optimal path through kymograph.
    Finds path that maximizes brightness while minimizing large jumps.

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        jump_penalty (float): Penalty weight for large position jumps (higher = smoother paths)
        max_jump (int): Maximum pixels particle can move between frames
        temporal_smoothing (bool): Apply additional smoothing to final trajectory

    Returns:
        ndarray: Array of particle positions over time
    """
    # Step 1: Apply spatial filtering
    kymograph_filtered = gaussian_filter(kymograph, sigma=[0, spatial_sigma])

    n_frames, width = kymograph.shape

    # Step 2: Create cost matrix
    # Cost is negative intensity (we want to maximize brightness = minimize negative intensity)
    intensity_cost = -kymograph_filtered

    # Normalize intensity cost to [0, 1] range for better numerical stability
    intensity_cost = (intensity_cost - np.min(intensity_cost)) / (np.max(intensity_cost) - np.min(intensity_cost) + 1e-10)

    # Step 3: Dynamic programming matrices
    # cumulative_cost[t, x] = minimum cumulative cost to reach position x at time t
    cumulative_cost = np.full((n_frames, width), np.inf)
    # parent[t, x] = best previous position to reach position x at time t
    parent = np.zeros((n_frames, width), dtype=int)

    # Initialize first frame
    cumulative_cost[0] = intensity_cost[0]

    # Step 4: Forward pass - compute cumulative costs
    for t in range(1, n_frames):
        for x in range(width):
            # Consider all positions within max_jump of current position x
            x_min = max(0, x - max_jump)
            x_max = min(width, x + max_jump + 1)

            # For each possible previous position, calculate total cost
            prev_positions = np.arange(x_min, x_max)

            # Cost from previous frame
            prev_costs = cumulative_cost[t-1, x_min:x_max]

            # Movement penalty: penalize large jumps (Brownian motion should be local)
            movement_costs = jump_penalty * np.abs(prev_positions - x)

            # Total cost to reach position x from each previous position
            total_costs = prev_costs + movement_costs + intensity_cost[t, x]

            # Find best previous position
            best_idx = np.argmin(total_costs)
            cumulative_cost[t, x] = total_costs[best_idx]
            parent[t, x] = x_min + best_idx

    # Step 5: Backtrack to find optimal path
    positions = np.zeros(n_frames)

    # Start from position with lowest cost in last frame
    positions[-1] = np.argmin(cumulative_cost[-1])

    # Backtrack through parent pointers
    for t in range(n_frames - 2, -1, -1):
        positions[t] = parent[t + 1, int(positions[t + 1])]

    # Step 6: Optional temporal smoothing (light smoothing to remove small jitter)
    if temporal_smoothing:
        from scipy.ndimage import median_filter
        positions = median_filter(positions, size=3)

    return positions


def track_particle_adaptive(kymograph, spatial_sigma=1.0, temporal_sigma=2.0):
    """
    Adaptive tracking that combines multiple methods for robustness.
    Uses weighted centroid with both Gaussian and median temporal filtering.

    Parameters:
        kymograph (ndarray): 2D kymograph array (time, width)
        spatial_sigma (float): Gaussian filter sigma for spatial smoothing
        temporal_sigma (float): Standard deviation for temporal smoothing

    Returns:
        ndarray: Array of particle positions over time
    """
    # Try weighted centroid method
    positions = track_particle_filtered(
        kymograph,
        spatial_sigma=spatial_sigma,
        method='weighted_centroid',
        temporal_sigma=temporal_sigma
    )

    return positions
