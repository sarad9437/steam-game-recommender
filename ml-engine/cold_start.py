"""Cold-start recommendations — thin wrapper around model.cold_start_recommend.

Pipeline:
    1. Load game title embeddings (built by preprocessing.py)
    2. User picks liked game titles → map to indices
    3. model.cold_start_recommend() → project seed to latent → decode → MMR diversify
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from log_config import get_logger

log = get_logger(__name__)


def _default_model_dir() -> str:
    return str(Path(__file__).resolve().parent.parent / "saved_models")


def load_title_embeddings(model_dir: str = None) -> Optional[np.ndarray]:
    if model_dir is None:
        model_dir = _default_model_dir()
    import pickle
    path = Path(model_dir) / "title_embeddings.pkl"
    if not path.exists():
        log.warning("Title embeddings not found: %s", path)
        return None
    with open(path, "rb") as f:
        emb = pickle.load(f)
    log.info("Loaded title embeddings: %s", emb.shape)
    return emb


def load_game_list(model_dir: str = None) -> Optional[List[str]]:
    if model_dir is None:
        model_dir = _default_model_dir()
    import pickle
    path = Path(model_dir) / "game_list.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def title_indices_from_liked(
    liked_titles: List[str],
    game_list: List[str],
) -> tuple[List[int], List[str]]:
    """Map liked game titles to their indices in the catalog.

    Returns:
        (found_indices, not_found_titles)
    """
    title_to_idx = {title: idx for idx, title in enumerate(game_list)}
    found = []
    not_found = []
    for t in liked_titles:
        if t in title_to_idx:
            found.append(title_to_idx[t])
        else:
            not_found.append(t)
    return found, not_found
