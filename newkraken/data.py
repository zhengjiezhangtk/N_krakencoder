from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset


MAT_FIELDS = ("data", "FC", "SC", "C", "volnorm", "encoded")


def clean_subjects(subjects: Iterable) -> List[str]:
    out = []
    for s in np.asarray(subjects).reshape(-1):
        if isinstance(s, bytes):
            s = s.decode()
        if isinstance(s, np.ndarray):
            s = s.item() if s.size == 1 else "".join(map(str, s.reshape(-1)))
        out.append(str(s).strip())
    return out


def load_subject_split(path: str | Path, split: str) -> np.ndarray:
    mat = loadmat(path, simplify_cells=True)
    key = "subjidx_" + split
    if key not in mat:
        raise ValueError(f"Split '{split}' not found in {path}")
    idx = np.asarray(mat[key]).astype(int).reshape(-1)
    subjects = clean_subjects(mat.get("subjects", []))
    if len(subjects) and idx.size and idx.max() >= len(subjects):
        idx = idx - 1
    return idx


def load_mat_flavor(path: str | Path) -> Tuple[np.ndarray, List[str]]:
    mat = loadmat(path, simplify_cells=True)
    field = next((f for f in MAT_FIELDS if f in mat), None)
    if field is None:
        raise ValueError(f"No supported data field found in {path}")

    x = np.asarray(mat[field])
    if x.ndim == 3 and x.shape[1] == x.shape[2]:
        tri = np.triu_indices(x.shape[1], 1)
        x = x[:, tri[0], tri[1]]
    elif x.ndim == 2:
        pass
    elif x.ndim == 1 and x.size and hasattr(x[0], "shape"):
        first = np.asarray(x[0])
        if first.ndim == 2 and first.shape[0] == first.shape[1]:
            tri = np.triu_indices(first.shape[0], 1)
            x = np.stack([np.asarray(v)[tri[0], tri[1]] for v in x], axis=0)
        else:
            x = np.stack([np.asarray(v).reshape(-1) for v in x], axis=0)
    else:
        raise ValueError(f"Unsupported data shape {x.shape} in {path}")

    subjects = clean_subjects(mat.get("subjects", mat.get("subject", [])))
    if subjects and len(subjects) != x.shape[0]:
        raise ValueError(f"Subject count does not match data rows in {path}")
    return x.astype(np.float32, copy=False), subjects


@dataclass
class PCATransformer:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.scale
        return z @ self.components.T

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return (z @ self.components) * self.scale + self.mean


def fit_pca_transformer(x: np.ndarray, train_idx: np.ndarray, n_components: int) -> PCATransformer:
    x_train = x[train_idx].astype(np.float32, copy=False)
    mean = x_train.mean(axis=0, keepdims=True)
    scale = x_train.std(axis=0, keepdims=True)
    scale[scale < 1e-6] = 1.0
    z_train = (x_train - mean) / scale

    max_components = min(n_components, z_train.shape[0], z_train.shape[1])
    gram = z_train @ z_train.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1][:max_components]
    eigvals = np.maximum(eigvals[order], 1e-8)
    eigvecs = eigvecs[:, order]
    components = (eigvecs.T @ z_train) / np.sqrt(eigvals)[:, None]
    components = components.astype(np.float32, copy=False)
    return PCATransformer(mean.astype(np.float32), scale.astype(np.float32), components)


class MultiFlavorDataset(Dataset):
    def __init__(self, tensors: Dict[str, torch.Tensor], indices: np.ndarray, modality_dropout: float = 0.0):
        self.tensors = tensors
        self.indices = np.asarray(indices).astype(int)
        self.modality_dropout = modality_dropout
        self.flavors = list(tensors.keys())

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        row = int(self.indices[idx])
        x = {}
        for name in self.flavors:
            if self.modality_dropout > 0 and len(x) > 0 and np.random.rand() < self.modality_dropout:
                continue
            x[name] = self.tensors[name][row]
        if not x:
            name = self.flavors[0]
            x[name] = self.tensors[name][row]
        return x, idx


def collate_dict_batch(batch):
    keys = sorted(set.intersection(*[set(item[0].keys()) for item in batch]))
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    x = {k: torch.stack([item[0][k] for item in batch], dim=0) for k in keys}
    return x, labels


def make_synthetic_flavors(num_subjects: int = 64, dims: Dict[str, int] | None = None) -> Dict[str, np.ndarray]:
    if dims is None:
        dims = {"FC_demo": 64, "SC_demo": 64, "R2SN_demo": 64}
    rng = np.random.default_rng(0)
    latent = rng.standard_normal((num_subjects, 16)).astype(np.float32)
    data = {}
    for name, dim in dims.items():
        w = rng.standard_normal((16, dim)).astype(np.float32) / np.sqrt(16)
        data[name] = latent @ w + 0.05 * rng.standard_normal((num_subjects, dim)).astype(np.float32)
    return data


def parse_inputdata(items: List[str]) -> Dict[str, Path]:
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=FILE, got {item}")
        name, path = item.split("=", 1)
        out[name.strip("[]")] = Path(path)
    return out
