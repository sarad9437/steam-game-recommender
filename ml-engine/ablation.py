
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from model import SteamVAE
from preprocessing import load_and_preprocess
from data_utils import SparseDataset, sparse_collate_fn, anneal_factor
from log_config import get_logger

log = get_logger(__name__)

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH_REC   = str(_THIS_DIR.parent / "data" / "recommendations.csv")
DATA_PATH_GAMES = str(_THIS_DIR.parent / "data" / "games.csv")
DATA_PATH_USERS = str(_THIS_DIR.parent / "data" / "users.csv")
SAVE_DIR = _THIS_DIR.parent / "saved_models"
ABLATION_N_USERS  = 10_000   # subsample size вЂ” keeps relative rankings intact
ABLATION_EPOCHS   = 20       # enough to see divergence between variants
ABLATION_PATIENCE = 5        # stop early if no improvement
ABLATION_TRIALS   = 2        # 2 seeds is enough for a stability check
PROD = {
    "hidden_dims":      [1024],
    "latent_dim":       256,
    "use_weight_tying": True,
    "dropout_rate":     0.175,
    "lr":               0.000894,
    "weight_decay":     0.000018,
    "beta_max":         0.012,
    "batch_size":       256,   # larger batch = faster epochs for ablation
    "anneal_epochs":    11,
}
VARIANTS: Dict[str, Dict] = {
    "A_NoWeightTying": {
        **PROD,
        "use_weight_tying": False,  # was True
    },
    "B_SmallLatent": {
        **PROD,
        "latent_dim": 64,           # was 256
    },
    "C_Deep": {
        **PROD,
        "hidden_dims":      [512, 256],  # was [1024]
        "use_weight_tying": False,       # forced - cant tie with 2 layers
    },
    "D_Baseline": {
        **PROD,
    },
    "E_HighBeta": {
        **PROD,
        "beta_max": 0.3,  # was 0.012
    },
}


def _subsample_matrix(matrix: sp.csr_matrix, n: int, seed: int) -> sp.csr_matrix:
    """Randomly pick n rows (users) from the sparse matrix."""
    rng = np.random.default_rng(seed)
    total = matrix.shape[0]
    if total <= n:
        return matrix
    idx = rng.choice(total, size=n, replace=False)
    idx.sort()
    return matrix[idx]


def _train_one(
    matrix,
    n_games: int,
    cfg: Dict,
    device: torch.device,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_total = matrix.shape[0]
    n_val   = max(1, int(n_total * 0.05))
    n_train = n_total - n_val
    gen     = torch.Generator().manual_seed(seed)

    full_ds = SparseDataset(matrix)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=gen)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        collate_fn=sparse_collate_fn, num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        collate_fn=sparse_collate_fn, num_workers=0, pin_memory=pin,
    )

    model = SteamVAE(
        num_games=n_games,
        latent_dim=cfg["latent_dim"],
        hidden_dims=cfg["hidden_dims"],
        dropout_rate=cfg["dropout_rate"],
        beta=cfg["beta_max"],
        use_weight_tying=cfg["use_weight_tying"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(
        "  hidden=%s  latent=%d  weight_tying=%s  params=%s",
        cfg["hidden_dims"], cfg["latent_dim"],
        model.use_weight_tying, f"{n_params:,}",
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5, min_lr=1e-7,
    )

    best_val  = float("inf")
    no_improve = 0

    for epoch in range(ABLATION_EPOCHS):
        beta = cfg["beta_max"] * anneal_factor(epoch, cfg["anneal_epochs"])

        model.train()
        for batch_in, batch_tgt in train_loader:
            batch_in  = batch_in.to(device)
            batch_tgt = batch_tgt.to(device)
            logits, mu, logvar = model(batch_in)
            mask = (batch_in > 0).float()
            loss, _, _ = model.loss_function(
                logits, batch_tgt, mu, logvar,
                mask=mask, anneal_factor=beta,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        val_recon = 0.0
        with torch.no_grad():
            for batch_in, batch_tgt in val_loader:
                batch_in  = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)
                logits, mu, logvar = model(batch_in)
                mask = (batch_in > 0).float()
                _, recon, _ = model.loss_function(
                    logits, batch_tgt, mu, logvar,
                    mask=mask, anneal_factor=cfg["beta_max"],
                )
                val_recon += recon.item()

        avg_val = val_recon / max(len(val_loader), 1)
        scheduler.step(avg_val)

        log.info(
            "  Epoch %2d/%d | val=%.4f | lr=%.2e | beta=%.4f",
            epoch + 1, ABLATION_EPOCHS, avg_val,
            optimizer.param_groups[0]["lr"], beta,
        )

        if avg_val < best_val:
            best_val   = avg_val
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= ABLATION_PATIENCE:
                log.info("  Early stop at epoch %d.", epoch + 1)
                break

    return best_val


def run_ablation() -> Dict[str, Dict]:
    log.info("=" * 60)
    log.info("ABLATION STUDY")
    log.info("  Users per trial : %d (subsampled)", ABLATION_N_USERS)
    log.info("  Max epochs      : %d", ABLATION_EPOCHS)
    log.info("  Patience        : %d", ABLATION_PATIENCE)
    log.info("  Trials/variant  : %d", ABLATION_TRIALS)
    log.info("  Variants        : A=no_weight_tying  B=small_latent")
    log.info("                    C=deep  D=baseline  E=high_beta")
    log.info("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    matrix, _, _ = load_and_preprocess(
        DATA_PATH_REC, DATA_PATH_GAMES, DATA_PATH_USERS,
        save_dir=str(SAVE_DIR),
    )
    n_games = matrix.shape[1]
    log.info("Full matrix: %s  ->  subsampling to %d users per trial",
             matrix.shape, ABLATION_N_USERS)

    results: Dict[str, Dict] = {}

    for variant_name, cfg in VARIANTS.items():
        log.info("\n--- Variant: %s ---", variant_name)

        diffs = {k: (cfg[k], PROD[k]) for k in cfg if cfg[k] != PROD.get(k)}
        if diffs:
            for k, (nv, pv) in diffs.items():
                log.info("  changed: %s  %s -> %s", k, pv, nv)
        else:
            log.info("  (reference - production config)")

        val_losses: List[float] = []

        for trial in range(ABLATION_TRIALS):
            seed = 42 + trial
            log.info("  Trial %d/%d (seed=%d)", trial + 1, ABLATION_TRIALS, seed)

            sub = _subsample_matrix(matrix, ABLATION_N_USERS, seed)
            val_loss = _train_one(sub, n_games, cfg, device, seed)

            val_losses.append(val_loss)
            log.info("  Trial %d val_loss: %.4f", trial + 1, val_loss)

        mean_l = float(np.mean(val_losses))
        std_l  = float(np.std(val_losses, ddof=1)) if len(val_losses) > 1 else 0.0
        ci95   = 1.96 * std_l / np.sqrt(len(val_losses)) if len(val_losses) > 1 else 0.0

        results[variant_name] = {
            "val_losses":            val_losses,
            "mean_val_loss":         mean_l,
            "std_val_loss":          std_l,
            "ci95":                  ci95,
            "changed_from_baseline": list(diffs.keys()),
            "config":                {k: v for k, v in cfg.items()},
        }
        log.info("  %s: mean=%.4f  std=%.4f  95%%CI+-%.4f",
                 variant_name, mean_l, std_l, ci95)
    log.info("\n" + "=" * 60)
    log.info("ABLATION RESULTS")
    log.info("=" * 60)
    log.info("%-22s  %10s  %8s  %8s  %s",
             "Variant", "Mean Loss", "Std", "95% CI", "Changed")
    log.info("-" * 60)

    for name, res in sorted(results.items(), key=lambda x: x[1]["mean_val_loss"]):
        changed = res["changed_from_baseline"] or ["(reference)"]
        log.info("%-22s  %10.4f  %8.4f  %8.4f  %s",
                 name, res["mean_val_loss"], res["std_val_loss"],
                 res["ci95"], ", ".join(str(c) for c in changed))

    return results


if __name__ == "__main__":
    results = run_ablation()

    out_path = SAVE_DIR / "ablation_results.json"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log.info("Saved to %s", out_path)
