import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset


class SparseDataset(Dataset):
    def __init__(self, csr_matrix: sp.csr_matrix):
        if not sp.issparse(csr_matrix):
            raise TypeError(f"SparseDataset requires scipy.sparse matrix, got: {type(csr_matrix)}")
        self._csr = csr_matrix.tocsr()

    def __len__(self) -> int:
        return self._csr.shape[0]

    def __getitem__(self, idx):
        return self._csr[idx]


def sparse_collate_fn(batch):
    stacked = sp.vstack(batch)
    dense = np.asarray(stacked.todense(), dtype=np.float32)
    tensor = torch.from_numpy(dense)
    return tensor, tensor.clone()


def normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def anneal_factor(epoch: int, anneal_epochs: int) -> float:
    if anneal_epochs <= 0:
        return 1.0
    return min(1.0, epoch / max(anneal_epochs, 1))


def catalog_coverage(recommended_indices_list: list, n_items: int) -> float:
    if n_items == 0:
        return 0.0
    unique = set()
    for recs in recommended_indices_list:
        unique.update(recs)
    return len(unique) / n_items
