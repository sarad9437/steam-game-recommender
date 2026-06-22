import os
import time as _time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from model import SteamVAE, CheckpointSchema
from preprocessing import load_and_preprocess
from data_utils import SparseDataset, sparse_collate_fn, anneal_factor

from log_config import get_logger

log = get_logger(__name__)

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = Path(os.environ.get("DATA_DIR", _THIS_DIR / ".." / "data"))
SAVED_DIR = Path(os.environ.get("MODEL_DIR", _THIS_DIR / ".." / "saved_models"))
SAVE_DIR = SAVED_DIR

DATA_PATH_REC = str(DATA_DIR / "recommendations.csv")
DATA_PATH_GAMES = str(DATA_DIR / "games.csv")
DATA_PATH_USERS = str(DATA_DIR / "users.csv")

HIDDEN_DIMS = [1024]  # Single-layer architecture (tuning best: "standard")

MAX_CHECKPOINTS = 3

PARAMS = {
    "epochs": 100,
    "batch_size": 128,
    "lr": 0.000894,
    "weight_decay": 1.8e-05,
    "latent_dim": 256,
    "beta_max": 0.012,
    "anneal_epochs": 11,
    "patience": 15,
    "grad_clip": 1.0,
    "dropout_rate": 0.175,
}


def create_dataloaders(matrix, batch_size: int, val_fraction: float = 0.05, seed: int = 42):
    n_total = matrix.shape[0]
    n_val = max(1, int(val_fraction * n_total))
    n_train = n_total - n_val
    generator = torch.Generator().manual_seed(seed)

    full_ds = SparseDataset(matrix)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=generator)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=sparse_collate_fn, num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=sparse_collate_fn, num_workers=0, pin_memory=pin,
    )
    log.info("DataLoader: train=%s, val=%s", f"{n_train:,}", f"{n_val:,}")
    return train_loader, val_loader


def _rotate_checkpoints(save_dir: Path, current_path: Path, max_keep: int) -> None:
    candidates = sorted(save_dir.glob("autoencoder_epoch*.pt"))
    if len(candidates) <= max_keep:
        return

    scored = []
    for p in candidates:
        if p == current_path:
            continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=True)
            scored.append((ckpt.get("val_loss", float("inf")), p))
        except Exception:
            scored.append((float("inf"), p))

    scored.sort(key=lambda x: x[0], reverse=True)
    n_to_delete = len(candidates) - max_keep

    for _, path in scored[:n_to_delete]:
        try:
            path.unlink()
            log.info("  Deleted old checkpoint: %s", path.name)
        except OSError as e:
            log.warning("Could not delete checkpoint %s: %s", path.name, e)


def train_model(seed: int = 42, params: Optional[dict] = None) -> Path:
    if params is None:
        params = PARAMS

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_timestamp = str(int(_time.time()))
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("STEP 1: Preprocessing")
    log.info("=" * 55)
    matrix, games_df, users_df = load_and_preprocess(
        DATA_PATH_REC, DATA_PATH_GAMES, DATA_PATH_USERS,
        save_dir=str(SAVE_DIR), random_seed=seed,
    )
    n_users, n_games = matrix.shape
    dataset_version = games_df.attrs.get("dataset_version", "unknown")
    log.info("Matrix: %s | Version: %s", matrix.shape, dataset_version)

    train_loader, val_loader = create_dataloaders(
        matrix, batch_size=params["batch_size"], val_fraction=0.05, seed=seed,
    )

    log.info("\nSTEP 2: Model (seed=%d)", seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    model = SteamVAE(
        num_games=n_games,
        latent_dim=params["latent_dim"],
        hidden_dims=HIDDEN_DIMS,
        dropout_rate=params.get("dropout_rate", 0.3),
        beta=params["beta_max"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info("Parameters: %s", f"{n_params:,}")

    optimizer = optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5, min_lr=1e-7,
    )

    log.info("\nSTEP 3: Training (%d epochs, patience=%d)", params["epochs"], params["patience"])
    log.info("-" * 55)

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    checkpoint_path = SAVE_DIR / "autoencoder.pt"
    latest_epoch_ckpt: Optional[Path] = None

    for epoch in range(params["epochs"]):
        linear_anneal = anneal_factor(epoch, params["anneal_epochs"])
        effective_beta = params["beta_max"] * linear_anneal

        model.train()
        train_loss_sum = train_recon_sum = train_kl_sum = 0.0

        for batch_in, batch_tgt in train_loader:
            batch_in = batch_in.to(device)
            batch_tgt = batch_tgt.to(device)

            logits, mu, logvar = model(batch_in)
            mask = (batch_in > 0).float()
            loss, recon, kl = model.loss_function(
                logits, batch_tgt, mu, logvar,
                mask=mask,
                anneal_factor=effective_beta,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["grad_clip"])
            optimizer.step()

            train_loss_sum += loss.item()
            train_recon_sum += recon.item()
            train_kl_sum += kl.item()

        n_train = len(train_loader)
        avg_train_loss = train_loss_sum / n_train
        avg_train_recon = train_recon_sum / n_train
        avg_train_kl = train_kl_sum / n_train

        model.eval()
        val_recon_sum = 0.0

        with torch.no_grad():
            for batch_in, batch_tgt in val_loader:
                batch_in = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)
                logits, mu, logvar = model(batch_in)
                mask = (batch_in > 0).float()
                _, recon, _ = model.loss_function(
                    logits, batch_tgt, mu, logvar,
                    mask=mask,
                    anneal_factor=params["beta_max"],
                )
                val_recon_sum += recon.item()

        avg_val_recon = val_recon_sum / len(val_loader)
        scheduler.step(avg_val_recon)
        current_lr = optimizer.param_groups[0]["lr"]

        log.info(
            "Epoch %3d/%d | Train: %.4f (r=%.4f, kl=%.4f) | "
            "Val recon: %.4f | LR: %.2e | Beta: %.4f",
            epoch + 1, params["epochs"],
            avg_train_loss, avg_train_recon, avg_train_kl,
            avg_val_recon, current_lr, effective_beta,
        )

        if avg_val_recon < best_val_loss:
            best_val_loss = avg_val_recon
            best_epoch = epoch + 1
            patience_counter = 0

            ckpt: CheckpointSchema = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "model_class": "SteamVAE",
                "num_games": n_games,
                "latent_dim": params["latent_dim"],
                "hidden_dims": HIDDEN_DIMS,
                "beta": params["beta_max"],
                "use_weight_tying": model.use_weight_tying,
                "title_emb_dim": model.cold_start_proj.proj.weight.shape[1] if model.use_cold_start else -1,
                "use_cold_start": model.use_cold_start,
                "use_ensemble_gate": model.use_ensemble_gate,
                "epoch": epoch + 1,
                "val_loss": best_val_loss,
                "metadata": {
                    "dataset_version": dataset_version,
                    "train_timestamp": train_timestamp,
                    "num_users": n_users,
                },
            }

            epoch_ckpt_path = SAVE_DIR / f"autoencoder_epoch{epoch+1:03d}_loss{best_val_loss:.4f}_seed{seed}.pt"
            torch.save(ckpt, epoch_ckpt_path)
            latest_epoch_ckpt = epoch_ckpt_path

            torch.save(ckpt, checkpoint_path)

            _rotate_checkpoints(SAVE_DIR, epoch_ckpt_path, MAX_CHECKPOINTS)

            log.info("  Best model saved (epoch=%d, val_recon=%.4f)", best_epoch, best_val_loss)
        else:
            patience_counter += 1
            if patience_counter >= params["patience"]:
                log.info("Early stopping — no improvement for %d epochs.", params["patience"])
                break

    log.info("=" * 55)
    log.info("Training complete (seed=%d)!", seed)
    log.info("  Best epoch:     %d", best_epoch)
    log.info("  Best val recon: %.4f", best_val_loss)
    log.info("  Dataset version: %s", dataset_version)
    log.info("  Checkpoint:     %s", checkpoint_path)
    log.info("=" * 55)
    return checkpoint_path


if __name__ == "__main__":
    import argparse
    import pickle
    import sys

    parser = argparse.ArgumentParser(description="Ultimate Steam Rec — Training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--cold-start", action="store_true",
                        help="Train cold-start projection (skip VAE training if autoencoder.pt exists) and save combined checkpoint")
    args = parser.parse_args()

    params = dict(PARAMS)
    if args.epochs is not None:
        params["epochs"] = args.epochs

    ckpt_path = SAVED_DIR / "autoencoder.pt"
    if args.cold_start and ckpt_path.exists():
        log.info("Checkpoint exists. Skipping VAE training, using: %s", ckpt_path)
    else:
        ckpt_path = train_model(seed=args.seed, params=params)

    if args.cold_start:
        log.info("=" * 55)
        log.info("Training cold-start projection")
        log.info("=" * 55)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

        title_emb_path = SAVED_DIR / "title_embeddings.pkl"
        matrix_path = SAVED_DIR / "sparse_matrix.npz"
        if not title_emb_path.exists() or not matrix_path.exists():
            log.error("title_embeddings.pkl or sparse_matrix.npz not found. Run preprocessing first.")
            sys.exit(1)

        with open(title_emb_path, "rb") as f:
            title_emb_np = pickle.load(f)
        title_emb = torch.tensor(title_emb_np, dtype=torch.float32)

        import scipy.sparse as sp
        matrix = sp.load_npz(str(matrix_path))

        model_cs = SteamVAE(
            num_games=ckpt["num_games"],
            latent_dim=ckpt["latent_dim"],
            hidden_dims=ckpt.get("hidden_dims", HIDDEN_DIMS),
            beta=ckpt.get("beta", params["beta_max"]),
            use_weight_tying=ckpt.get("use_weight_tying"),
            title_emb_dim=title_emb.shape[1],
            use_cold_start=True,
            use_ensemble_gate=True,
        ).to(device)
        model_cs.load_state_dict(ckpt["model_state_dict"], strict=False)
        model_cs.eval()

        user_vec = torch.tensor(matrix.toarray(), dtype=torch.float32)
        cs_n_epochs = params.get("epochs", 100)
        loss = model_cs.train_cold_start_proj(title_emb, user_vec, n_epochs=cs_n_epochs, device=device)
        log.info("Cold-start projection trained (%d epochs). Final MSE: %.6f", cs_n_epochs, loss)

        ckpt["model_state_dict"] = model_cs.state_dict()
        ckpt["optimizer_state_dict"] = None
        ckpt["scheduler_state_dict"] = None
        ckpt["use_cold_start"] = True
        ckpt["use_ensemble_gate"] = True
        ckpt["title_emb_dim"] = title_emb.shape[1]
        ckpt["val_loss"] = float(loss)

        cs_path = SAVED_DIR / "autoencoder_coldstart.pt"
        torch.save(ckpt, cs_path)
        log.info("Combined checkpoint saved: %s", cs_path)
