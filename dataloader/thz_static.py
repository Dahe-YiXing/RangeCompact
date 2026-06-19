import json
import math
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


THZ_STATIC_DATASETS = {
    "hybrid_balanced": "thz_nf_hybrid_balanced_seed42_v0.2",
}

_ALIASES = {
    **THZ_STATIC_DATASETS,
    **{dataset_name: dataset_name for dataset_name in THZ_STATIC_DATASETS.values()},
}


@dataclass
class ParamNormalizer:
    mean: list
    std: list
    r_min: float
    r_max: float
    eps: float = 1e-8

    @classmethod
    def from_params(cls, params, eps=1e-8):
        flat = params[:, :, :5].reshape(-1, 5).astype(np.float64)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0) + eps
        r = flat[:, 1]
        return cls(
            mean=mean.tolist(),
            std=std.tolist(),
            r_min=float(r.min()),
            r_max=float(r.max()),
            eps=float(eps),
        )

    def normalize_np(self, params):
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        return ((params[:, :, :5] - mean) / std).astype(np.float32)

    def normalize(self, params):
        mean = torch.as_tensor(self.mean, dtype=params.dtype, device=params.device)
        std = torch.as_tensor(self.std, dtype=params.dtype, device=params.device)
        return (params[:, :, :5] - mean) / std

    def denormalize(self, params_norm):
        mean = torch.as_tensor(self.mean, dtype=params_norm.dtype, device=params_norm.device)
        std = torch.as_tensor(self.std, dtype=params_norm.dtype, device=params_norm.device)
        return params_norm * std + mean

    def to_dict(self):
        return asdict(self)


def resolve_dataset_dir(root, scenario):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if scenario not in _ALIASES:
        valid = ", ".join(sorted(_ALIASES))
        raise ValueError(f"Unknown scenario '{scenario}'. Valid values: {valid}")
    if (root / "train.npz").is_file():
        return root
    dataset_dir = root / _ALIASES[scenario]
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    return dataset_dir


def load_dataset_config(dataset_dir):
    config_path = Path(dataset_dir) / "config.json"
    if not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def _read_npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(stream)
    if version in {(2, 0), (3, 0)}:
        return np.lib.format.read_array_header_2_0(stream)
    raise ValueError(f"Unsupported npy format version: {version}")


def _load_array_prefix(npz_path, key, max_samples):
    if max_samples is None:
        with np.load(npz_path, allow_pickle=False) as archive:
            return archive[key].astype(np.float32, copy=False)

    with zipfile.ZipFile(npz_path) as archive:
        with archive.open(f"{key}.npy") as stream:
            shape, fortran_order, dtype = _read_npy_header(stream)
            if fortran_order:
                raise ValueError(f"Fortran-order array is unsupported: {npz_path}:{key}")
            sample_count = min(int(max_samples), int(shape[0]))
            sample_shape = tuple(shape[1:])
            element_count = sample_count * math.prod(sample_shape)
            payload = stream.read(element_count * dtype.itemsize)
            if len(payload) != element_count * dtype.itemsize:
                raise EOFError(f"Unexpected end of array: {npz_path}:{key}")
            array = np.frombuffer(payload, dtype=dtype, count=element_count)
            return array.reshape((sample_count, *sample_shape)).astype(np.float32, copy=True)


def _sum_squares_from_npz(npz_path, key, chunk_bytes=8 * 1024 * 1024):
    with zipfile.ZipFile(npz_path) as archive:
        with archive.open(f"{key}.npy") as stream:
            shape, fortran_order, dtype = _read_npy_header(stream)
            if fortran_order:
                raise ValueError(f"Fortran-order array is unsupported: {npz_path}:{key}")
            total_elements = math.prod(shape)
            elements_per_chunk = max(1, chunk_bytes // dtype.itemsize)
            total = 0.0
            read = 0
            while read < total_elements:
                count = min(elements_per_chunk, total_elements - read)
                payload = stream.read(count * dtype.itemsize)
                if len(payload) != count * dtype.itemsize:
                    raise EOFError(f"Unexpected end of array: {npz_path}:{key}")
                values = np.frombuffer(payload, dtype=dtype, count=count)
                total += np.square(values, dtype=np.float64).sum(dtype=np.float64)
                read += count
            return total, total_elements


def compute_h_rms(train_npz):
    real_sum, real_count = _sum_squares_from_npz(train_npz, "H_real")
    imag_sum, imag_count = _sum_squares_from_npz(train_npz, "H_imag")
    if real_count != imag_count:
        raise ValueError("H_real and H_imag have different element counts")
    rms = math.sqrt((real_sum + imag_sum) / real_count)
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError(f"Invalid H RMS: {rms}")
    return rms


def compute_param_normalizer(train_npz):
    with np.load(train_npz, allow_pickle=False) as archive:
        params = archive["params"].astype(np.float32)
    return ParamNormalizer.from_params(params)


class ThzStaticCompactDataset(Dataset):
    def __init__(self, dataset_dir, split, max_samples=None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.dataset_dir = Path(dataset_dir)
        split_path = self.dataset_dir / f"{split}.npz"
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing split file: {split_path}")
        self.h_real = _load_array_prefix(split_path, "H_real", max_samples)
        self.h_imag = _load_array_prefix(split_path, "H_imag", max_samples)
        self.params = _load_array_prefix(split_path, "params", max_samples)[:, :, :5]
        if self.h_real.shape != self.h_imag.shape:
            raise ValueError("H_real and H_imag have different shapes")
        if self.h_real.ndim != 3 or self.h_real.shape[1:] != (64, 256):
            raise ValueError(f"Expected H shape [N,64,256], got {self.h_real.shape}")
        if self.params.ndim != 3 or self.params.shape[1:] != (3, 5):
            raise ValueError(f"Expected params shape [N,3,5], got {self.params.shape}")

    def __len__(self):
        return int(self.h_real.shape[0])

    def __getitem__(self, index):
        h = np.stack((self.h_real[index], self.h_imag[index]), axis=0)
        return {
            "H": torch.from_numpy(h),
            "params": torch.from_numpy(self.params[index]),
        }


def build_dataloaders(
    root,
    scenario,
    batch_size,
    workers=0,
    pin_memory=False,
    max_train_samples=None,
    max_val_samples=None,
    max_test_samples=None,
):
    dataset_dir = resolve_dataset_dir(root, scenario)
    h_rms = compute_h_rms(dataset_dir / "train.npz")
    normalizer = compute_param_normalizer(dataset_dir / "train.npz")
    train_dataset = ThzStaticCompactDataset(dataset_dir, "train", max_train_samples)
    val_dataset = ThzStaticCompactDataset(dataset_dir, "val", max_val_samples)
    test_dataset = ThzStaticCompactDataset(dataset_dir, "test", max_test_samples)
    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": workers > 0,
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(val_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
        normalizer,
        h_rms,
        dataset_dir,
        load_dataset_config(dataset_dir),
    )
