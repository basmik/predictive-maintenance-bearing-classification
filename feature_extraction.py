import numpy as np
from scipy.stats import kurtosis, skew

from typing import List, Tuple

from preprocess import create_dataset, SAMPLING_RATE, INV_CLASS_MAP


def extract_features_from_window(window: np.ndarray) -> np.ndarray:
    """
    Compute time and frequency-domain features from one vibration window.
    window: 1D numpy array, length = window_size
    Returns: 1D numpy array of features.
    """
    x = window.astype(np.float64)
    N = len(x)

    # ----- Time-domain features -----
    mean_val = np.mean(x)  
    std_val = np.std(x)
    rms_val = np.sqrt(np.mean(x ** 2))
    ptp_val = np.ptp(x)  # max - min ,peak to peak
    kurt_val = kurtosis(x, fisher=True, bias=False)  #  kurtosis
    skew_val = skew(x, bias=False) #skew
    crest_val = np.max(np.abs(x)) / (rms_val + 1e-12)  #crest_val

    # ----- Frequency-domain features -----

    # Remove mean before FFT
    x_zm = x - mean_val

    fft_vals = np.fft.rfft(x_zm)
    mag = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(N, d=1.0 / SAMPLING_RATE)

    power = mag ** 2
    total_power = np.sum(power) + 1e-12  # avoid division by zero

    # Spectral centroid (weighted average frequency)
    spectral_centroid = np.sum(freqs * power) / total_power

    # Spectral entropy (measure of spectral spread / disorder)
    psd_norm = power / total_power
    spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-12))

    # Band power ratios
    band1_mask = freqs <= 1000.0
    band2_mask = (freqs > 1000.0) & (freqs <= 3000.0)
    band3_mask = freqs > 3000.0

    band1_power = np.sum(power[band1_mask]) / total_power
    band2_power = np.sum(power[band2_mask]) / total_power
    band3_power = np.sum(power[band3_mask]) / total_power

    features = np.array([
        mean_val,
        std_val,
        rms_val,
        ptp_val,
        kurt_val,
        skew_val,
        crest_val,
        total_power,
        spectral_centroid,
        spectral_entropy,
        band1_power,
        band2_power,
        band3_power,
    ], dtype=np.float32)

    return features


def build_feature_matrix() -> Tuple[np.ndarray, np.ndarray]:
    """
    Load windowed data from preprocess.create_dataset(),
    compute features for each window and return (X_feat, y).
    """
    X_windows, y, meta = create_dataset()
    n_samples = X_windows.shape[0]

    feature_list: List[np.ndarray] = []

    for i in range(n_samples):
        feats = extract_features_from_window(X_windows[i])
        feature_list.append(feats)

        #  sanity print
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{n_samples} windows...", end="\r")

    X_feat = np.stack(feature_list)  # (n_samples, n_features)
    return X_feat, y


if __name__ == "__main__":
    X_feat, y = build_feature_matrix()

    print("\n\n=== Feature matrix summary ===")
    print("X_feat shape:", X_feat.shape)  # (n_samples, n_features)
    print("y shape:", y.shape)

    #  class distribution print
    unique, counts = np.unique(y, return_counts=True)
    print("Class distribution:")
    for cls, cnt in zip(unique, counts):
        print(f"  class {cls} ({INV_CLASS_MAP[cls]}): {cnt} samples")

    # save for later modeling
    np.savez("features.npz", X_feat=X_feat, y=y)
    print("Saved features.npz")
