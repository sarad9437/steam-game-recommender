import json
import os
import time as _time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from model import SteamVAE, CheckpointSchema
from preprocessing import load_and_preprocess
from data_utils import catalog_coverage

from log_config import get_logger

log = get_logger(__name__)

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_REC_PATH = str(_THIS_DIR.parent / "data" / "recommendations.csv")
DEFAULT_GAMES_PATH = str(_THIS_DIR.parent / "data" / "games.csv")
DEFAULT_USERS_PATH = str(_THIS_DIR.parent / "data" / "users.csv")
DEFAULT_MODEL_PATH = str(_THIS_DIR.parent / "saved_models" / "autoencoder.pt")
DEFAULT_SAVE_DIR = str(_THIS_DIR.parent / "saved_models")


def _dcg(hits: np.ndarray, k: int) -> float:
    top_k = hits[:k]
    discounts = np.log2(np.arange(2, len(top_k) + 2))
    return float(np.sum(top_k / discounts))


def _ndcg(recommended: List[int], relevant: set, k: int) -> float:
    hits = np.array([1.0 if i in relevant else 0.0 for i in recommended[:k]])
    ideal = np.ones(min(len(relevant), k))
    idcg = _dcg(ideal, k)
    return _dcg(hits, k) / idcg if idcg > 0 else 0.0


def _precision(recommended: List[int], relevant: set, k: int) -> float:
    return sum(1 for i in recommended[:k] if i in relevant) / k


def _recall(recommended: List[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for i in recommended[:k] if i in relevant) / len(relevant)


def _hit_rate(recommended: List[int], relevant: set, k: int) -> float:
    return 1.0 if any(i in relevant for i in recommended[:k]) else 0.0


def _serendipity(recommended: List[int], relevant: set, popular_set: set, k: int) -> float:
    if not relevant:
        return 0.0
    niche_hits = sum(1 for i in recommended[:k] if i in relevant and i not in popular_set)
    return niche_hits / len(relevant)


def _ci95(values: List[float]) -> Tuple[float, float]:
    arr = np.array(values)
    n = len(arr)
    if n < 2:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / np.sqrt(n))


def _detect_cold_start_from_state_dict(state_dict: dict) -> tuple:
    """Detect cold-start config from checkpoint state dict keys."""
    state_keys = list(state_dict.keys())
    has_cs = any("cold_start_proj" in k for k in state_keys)
    has_eg = any("ensemble_gate" in k for k in state_keys)
    ted = None
    if has_cs and "cold_start_proj.proj.weight" in state_dict:
        ted = state_dict["cold_start_proj.proj.weight"].shape[1]
    return has_cs, has_eg, ted


def _load_model(model_path: str, device: torch.device) -> Tuple[SteamVAE, CheckpointSchema]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    ckpt: CheckpointSchema = torch.load(model_path, map_location=device, weights_only=True)

    if "num_games" not in ckpt:
        raise ValueError("Checkpoint missing 'num_games' key.")

    has_cs, has_eg, ted = _detect_cold_start_from_state_dict(ckpt["model_state_dict"])

    model = SteamVAE(
        num_games=ckpt["num_games"],
        latent_dim=ckpt["latent_dim"],
        hidden_dims=ckpt.get("hidden_dims", [1024]),
        beta=ckpt.get("beta", 0.077),
        use_weight_tying=ckpt.get("use_weight_tying"),
        use_cold_start=has_cs,
        use_ensemble_gate=has_eg,
        title_emb_dim=ted,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    log.info("Model loaded: num_games=%s, latent_dim=%d, hidden_dims=%s, beta=%.4f, cold_start=%s",
             f"{ckpt['num_games']:,}", ckpt["latent_dim"],
             ckpt.get("hidden_dims", [1024]), ckpt.get("beta", 0.077), has_cs)
    return model, ckpt


def _build_temporal_hidden(
    filepath_recommendations: str,
    users_df: pd.DataFrame,
    games_df: pd.DataFrame,
    eval_user_indices: np.ndarray,
    full_matrix: sp.csr_matrix,
    hidden_fraction: float,
    rng: np.random.Generator,
) -> Tuple[sp.csr_matrix, sp.csr_matrix, str]:
    time_col = None
    try:
        raw = pd.read_csv(
            filepath_recommendations,
            usecols=lambda c: c in ["user_id", "app_id", "date", "timestamp", "date_released"],
        )
        candidates = [c for c in ["date", "timestamp", "date_released"] if c in raw.columns]
        if candidates:
            time_col = candidates[0]
            raw[time_col] = pd.to_datetime(raw[time_col], errors="coerce")
            raw = raw.dropna(subset=[time_col])
            log.info("Temporal split: column '%s'", time_col)
    except Exception:
        pass

    if time_col is None:
        log.warning("No temporal data available — using random split.")

    app_id_to_idx = {int(row.app_id): i for i, row in games_df.iterrows()}
    user_id_map = {int(row.user_id): i for i, row in users_df.iterrows()}

    if time_col is not None:
        raw["game_idx"] = raw["app_id"].map(app_id_to_idx)
        raw = raw.dropna(subset=["game_idx"])
        raw["game_idx"] = raw["game_idx"].astype(int)
        user_groups = raw.groupby("user_id")

    train_rows, target_rows = [], []

    for idx in eval_user_indices:
        row = np.asarray(full_matrix[idx].todense()).flatten()
        nonzero_idxs = np.where(row > 0)[0]

        if len(nonzero_idxs) < 2:
            train_rows.append(row)
            target_rows.append(np.zeros_like(row))
            continue

        n_hide = max(1, int(len(nonzero_idxs) * hidden_fraction))

        if time_col is not None:
            u_id = int(users_df.iloc[idx]["user_id"])
            user_recs = user_groups.get_group(u_id) if u_id in user_groups.groups else None

            if user_recs is not None and len(user_recs) > 0:
                sorted_game_idxs = user_recs.sort_values(time_col)["game_idx"].tolist()
                valid = [g for g in sorted_game_idxs if g in set(nonzero_idxs.tolist())]
                hidden_indices = np.array(valid[-n_hide:], dtype=int)
            else:
                hidden_indices = rng.choice(nonzero_idxs, size=n_hide, replace=False)
        else:
            hidden_indices = rng.choice(nonzero_idxs, size=n_hide, replace=False)

        train_row = row.copy()
        train_row[hidden_indices] = 0.0
        target_row = np.zeros_like(row)
        target_row[hidden_indices] = row[hidden_indices]

        train_rows.append(train_row)
        target_rows.append(target_row)

    strategy = "temporal" if time_col else "random"
    return (
        sp.csr_matrix(np.array(train_rows, dtype=np.float32)),
        sp.csr_matrix(np.array(target_rows, dtype=np.float32)),
        strategy,
    )


def _batch_topk(
    model: SteamVAE,
    train_matrix: sp.csr_matrix,
    device: torch.device,
    max_k: int,
    batch_size: int = 256,
) -> torch.Tensor:
    all_topk = []
    n_users = train_matrix.shape[0]

    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            batch_dense = np.asarray(train_matrix[start:end].todense(), dtype=np.float32)
            batch_tensor = torch.from_numpy(batch_dense).to(device)

            logits, _, _ = model(batch_tensor)
            logits[batch_tensor > 0] = float("-inf")

            _, topk = torch.topk(logits, k=max_k, dim=1)
            all_topk.append(topk.cpu())

    return torch.cat(all_topk, dim=0)


class _MostPopularBaseline:
    def __init__(self, train_matrix: sp.csr_matrix):
        self.popularity = np.asarray((train_matrix > 0).sum(axis=0)).flatten()

    def get_topk(self, user_vector: np.ndarray, k: int) -> List[int]:
        scores = self.popularity.copy().astype(float)
        scores[user_vector > 0] = -np.inf
        return np.argsort(scores)[::-1][:k].tolist()


class _RandomBaseline:
    def __init__(self, n_games: int, seed: int = 123):
        self.n_games = n_games
        self.rng = np.random.default_rng(seed)

    def get_topk(self, user_vector: np.ndarray, k: int) -> List[int]:
        scores = self.rng.random(self.n_games)
        scores[user_vector > 0] = -np.inf
        return np.argsort(scores)[::-1][:k].tolist()


def _eval_baseline(baseline, train_matrix, target_matrix, k_values, popular_set):
    metrics: Dict[str, List[float]] = {
        f"{m}@{k}": [] for k in k_values for m in ["NDCG", "Precision", "Recall", "HitRate", "Serendipity"]
    }
    max_k = max(k_values)
    target_csr = target_matrix.tocsr()
    n_users = train_matrix.shape[0]

    for i in range(n_users):
        user_vec = np.asarray(train_matrix[i].todense()).flatten()
        relevant = set(target_csr[i].indices.tolist())
        if not relevant:
            continue
        recs = baseline.get_topk(user_vec, max_k)
        for k in k_values:
            metrics[f"NDCG@{k}"].append(_ndcg(recs, relevant, k))
            metrics[f"Precision@{k}"].append(_precision(recs, relevant, k))
            metrics[f"Recall@{k}"].append(_recall(recs, relevant, k))
            metrics[f"HitRate@{k}"].append(_hit_rate(recs, relevant, k))
            metrics[f"Serendipity@{k}"].append(_serendipity(recs, relevant, popular_set, k))
    return metrics


def evaluate_model(
    filepath_recommendations: str = DEFAULT_REC_PATH,
    filepath_games: str = DEFAULT_GAMES_PATH,
    filepath_users: str = DEFAULT_USERS_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    k_values: Optional[List[int]] = None,
    n_eval_users: int = 1000,
    hidden_fraction: float = 0.2,
    test_fraction: float = 0.1,
    random_seed: int = 42,
    save_dir: str = DEFAULT_SAVE_DIR,
    batch_size: int = 256,
) -> Dict[str, float]:
    if k_values is None:
        k_values = [5, 10, 20]

    rng = np.random.default_rng(random_seed)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("=" * 60)
    log.info("STEP 1: Loading model")
    model, checkpoint = _load_model(model_path, device)

    log.info("\nSTEP 2: Preprocessing")
    matrix, games_df, users_df = load_and_preprocess(
        filepath_recommendations, filepath_games, filepath_users, save_dir=save_dir,
    )
    n_users, n_games = matrix.shape
    log.info("Matrix: %d x %d", n_users, n_games)

    ckpt_ver = checkpoint.get("metadata", {}).get("dataset_version")
    data_ver = games_df.attrs.get("dataset_version")
    if ckpt_ver and data_ver and ckpt_ver != data_ver:
        log.warning("Dataset version mismatch! Checkpoint: %s, Current: %s", ckpt_ver, data_ver)

    log.info("\nSTEP 3: Train/Test split")
    shuffled = rng.permutation(n_users)
    n_test = max(1, int(n_users * test_fraction))
    n_train = n_users - n_test

    train_indices = shuffled[:n_train]
    test_indices = shuffled[n_train:]
    log.info("Train: %s | Test: %s", f"{n_train:,}", f"{n_test:,}")

    user_activity = np.asarray((matrix > 0).sum(axis=1)).flatten()
    eligible_test = test_indices[user_activity[test_indices] >= 3]
    n_eval = min(n_eval_users, len(eligible_test))
    eval_user_idxs = rng.choice(eligible_test, size=n_eval, replace=False)
    log.info("Eval users: %s of %s eligible", f"{n_eval:,}", f"{len(eligible_test):,}")

    log.info("\nSTEP 4: Temporal leave-out split")
    train_eval_matrix, target_eval_matrix, split_strategy = _build_temporal_hidden(
        filepath_recommendations, users_df, games_df, eval_user_idxs, matrix, hidden_fraction, rng,
    )
    log.info("Split strategy: %s", split_strategy)

    train_matrix_full = matrix[train_indices]
    popularity = np.asarray((train_matrix_full > 0).sum(axis=0)).flatten()
    pop_threshold = np.percentile(popularity, 80)
    popular_set = set(np.where(popularity >= pop_threshold)[0].tolist())

    log.info("\nSTEP 5: VAE inference (batch=%d)", batch_size)
    max_k = max(k_values)
    all_topk = _batch_topk(model, train_eval_matrix, device, max_k, batch_size)

    log.info("\nSTEP 6: Computing metrics")
    target_csr = target_eval_matrix.tocsr()
    vae_metrics: Dict[str, List[float]] = {
        f"{m}@{k}": [] for k in k_values for m in ["NDCG", "Precision", "Recall", "HitRate", "Serendipity"]
    }
    all_vae_recs = []

    for i in range(n_eval):
        relevant = set(target_csr[i].indices.tolist())
        if not relevant:
            continue
        recs = all_topk[i].tolist()
        all_vae_recs.append(recs[:10])

        for k in k_values:
            vae_metrics[f"NDCG@{k}"].append(_ndcg(recs, relevant, k))
            vae_metrics[f"Precision@{k}"].append(_precision(recs, relevant, k))
            vae_metrics[f"Recall@{k}"].append(_recall(recs, relevant, k))
            vae_metrics[f"HitRate@{k}"].append(_hit_rate(recs, relevant, k))
            vae_metrics[f"Serendipity@{k}"].append(_serendipity(recs, relevant, popular_set, k))

    cov_vae = catalog_coverage(all_vae_recs, n_games)

    log.info("STEP 7: Baseline models")
    pop_baseline = _MostPopularBaseline(train_matrix_full)
    rand_baseline = _RandomBaseline(n_games, seed=random_seed + 1)

    pop_metrics = _eval_baseline(pop_baseline, train_eval_matrix, target_eval_matrix, k_values, popular_set)
    rand_metrics = _eval_baseline(rand_baseline, train_eval_matrix, target_eval_matrix, k_values, popular_set)

    log.info("\n" + "=" * 70)
    log.info("EVALUATION RESULTS  (split: %s, %d eval users)", split_strategy, n_eval)
    log.info("=" * 70)
    log.info("%-22s %12s %14s %10s", "Metric", "SteamVAE", "MostPopular", "Random")
    log.info("-" * 70)

    results: Dict[str, float] = {}
    for metric in sorted(vae_metrics.keys()):
        v_mean, v_ci = _ci95(vae_metrics[metric])
        p_mean, _ = _ci95(pop_metrics.get(metric, [0.0]))
        r_mean, _ = _ci95(rand_metrics.get(metric, [0.0]))
        results[metric] = v_mean
        log.info("%-22s %8.4f+/-%.3f %14.4f %10.4f", metric, v_mean, v_ci, p_mean, r_mean)

    log.info("-" * 70)
    log.info("%-22s %12.4f", "Coverage@10", cov_vae)
    results["Coverage@10"] = cov_vae

    output = {
        "timestamp": _time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_checkpoint": str(model_path),
        "split_strategy": split_strategy,
        "n_eval_users": n_eval,
        "metrics": results,
        "dataset_version": games_df.attrs.get("dataset_version", "N/A"),
    }
    results_path = save_path / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    log.info("\nResults saved: %s", results_path)

    _plot_results(vae_metrics, pop_metrics, rand_metrics, k_values, cov_vae, save_path)

    return results


def _plot_results(vae_m, pop_m, rand_m, k_values, cov, save_path):
    metric_names = ["NDCG", "Precision", "Recall", "HitRate", "Serendipity"]
    colors = {"SteamVAE": "royalblue", "MostPopular": "darkorange", "Random": "lightgray"}

    fig, axes = plt.subplots(1, len(k_values), figsize=(7 * len(k_values), 6))
    if len(k_values) == 1:
        axes = [axes]

    for ax, k in zip(axes, k_values):
        x = np.arange(len(metric_names))
        width = 0.25

        for i, (label, metrics) in enumerate([
            ("SteamVAE", vae_m),
            ("MostPopular", pop_m),
            ("Random", rand_m),
        ]):
            means, cis = [], []
            for name in metric_names:
                vals = metrics.get(f"{name}@{k}", [0.0])
                m, ci = _ci95(vals) if vals else (0.0, 0.0)
                means.append(m)
                cis.append(ci)

            offset = (i - 1) * width
            bars = ax.bar(x + offset, means, width, yerr=cis, capsize=4,
                          label=label, color=colors[label],
                          edgecolor="black", linewidth=0.5, alpha=0.85)
            for bar, val in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_title(f"Metrics @ K={k}", fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=15)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Value")
        ax.grid(True, axis="y", alpha=0.3)
        ax.axhline(cov, color="gray", linestyle="--", lw=1.5, label=f"Coverage={cov:.3f}")
        ax.legend(fontsize=8)

    plt.suptitle("Steam VAE — Evaluation vs Baseline (95% CI)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = save_path / "evaluation_results.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Chart saved: %s", out)


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Ultimate Steam Rec — Evaluation")
    parser.add_argument("--recommendations", default=DEFAULT_REC_PATH)
    parser.add_argument("--games", default=DEFAULT_GAMES_PATH)
    parser.add_argument("--users", default=DEFAULT_USERS_PATH)
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--save-dir", default=DEFAULT_SAVE_DIR)
    parser.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--n-users", type=int, default=1000)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        evaluate_model(
            filepath_recommendations=args.recommendations,
            filepath_games=args.games,
            filepath_users=args.users,
            model_path=args.model,
            k_values=args.k,
            n_eval_users=args.n_users,
            test_fraction=args.test_fraction,
            batch_size=args.batch_size,
            random_seed=args.seed,
            save_dir=args.save_dir,
        )
    except Exception as e:
        log.error("Error: %s", e)
        sys.exit(1)
