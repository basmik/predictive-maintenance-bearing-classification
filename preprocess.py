import pathlib
from typing import Dict, Tuple, List, Optional

import numpy as np
import scipy.io as sio

DATA_DIR = pathlib.Path("data")
SAMPLING_RATE = 12000  # Hz

# Mapping: file_id -> (fault_type, load_hp)
FILE_LABELS: Dict[int, Tuple[str, int]] = {
    97: ("normal", 0),
    98: ("normal", 1),
    99: ("normal", 2),
    100: ("normal", 3),

    105: ("inner", 0),
    106: ("inner", 1),
    107: ("inner", 2),
    108: ("inner", 3),

    118: ("ball", 0),
    119: ("ball", 1),
    120: ("ball", 2),
    121: ("ball", 3),

    130: ("outer", 0),
    131: ("outer", 1),
    132: ("outer", 2),
    133: ("outer", 3),
}

CLASS_MAP = {"normal": 0, "inner": 1, "ball": 2, "outer": 3}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}


def load_raw_signal(file_id: int) -> np.ndarray:
    """
    Load the raw drive-end accelerometer signal from a CWRU .mat file.
    Returns a 1D float32 numpy array.
    """
    mat_path = DATA_DIR / f"{file_id}.mat"
    if not mat_path.exists():
        raise FileNotFoundError(f"File not found: {mat_path}")

    mat = sio.loadmat(mat_path)
    keys = [k for k in mat.keys() if not k.startswith("__")]

    de_keys = [k for k in keys if "DE_time" in k]
    if not de_keys:
        raise ValueError(f"No drive-end key with 'DE_time' found in {mat_path.name}")
    de_key = de_keys[0]

    signal = mat[de_key].squeeze().astype(np.float32)
    return signal


def preprocess_signal(signal: np.ndarray, file_id: int) -> np.ndarray:
    """
    Simple preprocessing:
      - DC offset removal (subtract mean)
      - Basic sanity check (print stats once per file)
    """
    raw_mean = float(np.mean(signal))
    raw_std = float(np.std(signal))
    raw_min = float(np.min(signal))
    raw_max = float(np.max(signal))

    print(f"\n[Preprocess] File {file_id}: "
          f"mean={raw_mean:.4f}, std={raw_std:.4f}, "
          f"min={raw_min:.4f}, max={raw_max:.4f}")

    # DC offset removal
    signal = signal - raw_mean

    return signal


def window_signal(
    signal: np.ndarray,
    window_size: int = 2048,
    step_size: int = 2048,
) -> np.ndarray:
    """
    Cut a 1D signal into overlapping or non-overlapping windows.
    """
    windows: List[np.ndarray] = []
    n = len(signal)

    for start in range(0, n - window_size + 1, step_size):
        segment = signal[start:start + window_size]
        windows.append(segment)

    if not windows:
        raise ValueError("No windows created; check window_size/step_size vs signal length.")

    return np.stack(windows)


def create_dataset(
    window_size: int = 2048,
    step_size: int = 2048,
    max_windows_per_file: Optional[int] = 50,
) -> tuple[np.ndarray, np.ndarray, List[Dict]]:
    """
    Create an ML-ready dataset from all configured files.

    Returns:
        X: (n_samples, window_size) array
        y: (n_samples,) integer labels
        meta: list of dicts with file_id, fault_type, load_hp for each sample
    """
    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    meta_list: List[Dict] = []

    for file_id, (fault_type, load_hp) in FILE_LABELS.items():
        #  Load raw signal
        raw_signal = load_raw_signal(file_id)

        # Preprocess (DC removal + sanity stats)
        signal = preprocess_signal(raw_signal, file_id)

        # Windowing
        all_windows = window_signal(signal, window_size=window_size, step_size=step_size)

        #  cap the number of windows per file
        if max_windows_per_file is not None:
            all_windows = all_windows[:max_windows_per_file]

        label_int = CLASS_MAP[fault_type]

        for segment in all_windows:
            X_list.append(segment)
            y_list.append(label_int)
            meta_list.append(
                {
                    "file_id": file_id,
                    "fault_type": fault_type,
                    "load_hp": load_hp,
                }
            )

    X = np.stack(X_list)
    y = np.array(y_list, dtype=np.int64)

    return X, y, meta_list


if __name__ == "__main__":
    X, y, meta = create_dataset()

    print("\n=== Dataset summary ===")
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    unique, counts = np.unique(y, return_counts=True)
    print("Class distribution:")
    for cls, cnt in zip(unique, counts):
        print(f"  class {cls} ({INV_CLASS_MAP[cls]}): {cnt} samples")

    print("Example meta entry:", meta[0])
