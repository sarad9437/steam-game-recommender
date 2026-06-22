import json
import os
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from model import SteamVAE
from preprocessing import load_and_preprocess
from data_utils import SparseDataset, sparse_collate_fn, anneal_factor

from log_config import get_logger

log = get_logger(__name__)

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SAVE_DIR = str(_THIS_DIR.parent / "saved_models")
DEFAULT_REC_PATH = str(_THIS_DIR.parent / "data" / "recommendations.csv")
DEFAULT_GAMES_PATH = str(_THIS_DIR.parent / "data" / "games.csv")
DEFAULT_USERS_PATH = str(_THIS_DIR.parent / "data" / "users.csv")


def _train_config(
    matrix,
    n_games: int,
    config: Dict[str, Any],
    device: torch.device,
    max_epochs: int,
    trial_number: int,
    trial=None,
) -> float:
    torch.manual_seed(42 + trial_number)

    n_total = matrix.shape[0]
    n_val = max(1, int(n_total * 0.05))
    n_train = n_total - n_val
    generator = torch.Generator().manual_seed(42 + trial_number)

    full_ds = SparseDataset(matrix)
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=generator)
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True,
        collate_fn=sparse_collate_fn, num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["batch_size"], shuffle=False,
        collate_fn=sparse_collate_fn, num_workers=0, pin_memory=pin,
    )

    model = SteamVAE(
        num_games=n_games,
        latent_dim=config["latent_dim"],
        hidden_dims=config["hidden_dims"],
        dropout_rate=config.get("dropout_rate", 0.3),
        beta=config["beta_max"],
    ).to(device)

    config["use_weight_tying"] = model.use_weight_tying

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 1e-5),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5, min_lr=1e-7,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    anneal_epochs = config.get("anneal_epochs", 10)
    early_stop_p = config.get("early_stop_patience", 5)

    for epoch in range(max_epochs):
        effective_beta = config["beta_max"] * anneal_factor(epoch, anneal_epochs)

        model.train()
        for batch_in, batch_tgt in train_loader:
            batch_in = batch_in.to(device)
            batch_tgt = batch_tgt.to(device)
            logits, mu, logvar = model(batch_in)
            mask = (batch_in > 0).float()
            loss, _, _ = model.loss_function(
                logits, batch_tgt, mu, logvar,
                mask=mask,
                anneal_factor=effective_beta,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        val_recon = 0.0
        with torch.no_grad():
            for batch_in, batch_tgt in val_loader:
                batch_in = batch_in.to(device)
                batch_tgt = batch_tgt.to(device)
                logits, mu, logvar = model(batch_in)
                mask = (batch_in > 0).float()
                _, recon, _ = model.loss_function(
                    logits, batch_tgt, mu, logvar,
                    mask=mask,
                    anneal_factor=config["beta_max"],
                )
                val_recon += recon.item()

        avg_val = val_recon / max(len(val_loader), 1)
        scheduler.step(avg_val)

        if trial is not None:
            import optuna
            trial.report(avg_val, step=epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_p:
                log.info("  Trial %d | Epoch %d/%d | val_loss=%.4f | EARLY STOP", trial_number, epoch + 1, max_epochs, avg_val)
                break

        log.info("  Trial %d | Epoch %d/%d | val_loss=%.4f | beta=%.4f | lr=%.6f",
                 trial_number, epoch + 1, max_epochs, avg_val, effective_beta,
                 optimizer.param_groups[0]["lr"])

    return best_val_loss


def _make_objective(matrix, n_games: int, device: torch.device, max_epochs: int):
    def objective(trial) -> float:
        latent_dim = trial.suggest_categorical("latent_dim", [32, 64, 128, 256])

        hidden_choice = trial.suggest_categorical(
            "hidden_architecture", ["thin", "standard", "wide_deep", "deep"]
        )
        hidden_dims = {
            "thin": [512],
            "standard": [1024],
            "wide_deep": [1024, 512],
            "deep": [512, 256],
        }[hidden_choice]

        config = {
            "latent_dim": latent_dim,
            "hidden_dims": hidden_dims,
            "dropout_rate": trial.suggest_float("dropout_rate", 0.1, 0.5),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
            "beta_max": trial.suggest_float("beta_max", 0.01, 0.5, log=True),
            "anneal_epochs": trial.suggest_int("anneal_epochs", 3, 20),
            "early_stop_patience": 5,
        }
        log.info("Trial %d: latent_dim=%d hidden=%s dropout=%.2f lr=%.5f wd=%.6f batch=%d beta=%.3f anneal=%d",
                 trial.number, config["latent_dim"], hidden_choice, config["dropout_rate"],
                 config["learning_rate"], config["weight_decay"], config["batch_size"],
                 config["beta_max"], config["anneal_epochs"])

        try:
            val_loss = _train_config(
                matrix, n_games, config, device, max_epochs, trial.number,
                trial=trial,
            )
        except Exception as e:
            import optuna
            if isinstance(e, optuna.exceptions.TrialPruned):
                raise
            log.warning("Trial %d failed: %s", trial.number, e)
            return float("inf")

        trial.set_user_attr("use_weight_tying", config.get("use_weight_tying", False))
        return val_loss

    return objective


def _plot_tuning(study, save_path: Path) -> None:
    trials = [t for t in study.trials if t.value and t.value != float("inf")]
    nums = [t.number for t in trials]
    vals = [t.value for t in trials]
    best_so_far = [min(vals[:i + 1]) for i in range(len(vals))]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].scatter(nums, vals, alpha=0.6, color="royalblue", s=40, label="Trial")
    axes[0].plot(nums, best_so_far, color="crimson", lw=2, label="Best so far")
    axes[0].set_title("Optimization History", fontsize=13)
    axes[0].set_xlabel("Trial number")
    axes[0].set_ylabel("Val Recon Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    best_params = study.best_params
    num_params = {k: float(v) for k, v in best_params.items() if isinstance(v, (int, float))}
    if num_params:
        axes[1].barh(list(num_params.keys()), list(num_params.values()),
                      color="forestgreen", edgecolor="black", alpha=0.8)
        axes[1].set_title(f"Best Params (val_recon={study.best_value:.6f})", fontsize=13)
        axes[1].set_xlabel("Value")
        axes[1].grid(True, axis="x", alpha=0.3)

    plt.suptitle("Hyperparameter Optimization — Optuna TPE", fontsize=14)
    plt.tight_layout()
    out = save_path / "hyperparameter_tuning.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Chart saved: %s", out)


def hyperparameter_tuning(
    filepath_recommendations: str = DEFAULT_REC_PATH,
    filepath_games: str = DEFAULT_GAMES_PATH,
    filepath_users: str = DEFAULT_USERS_PATH,
    save_dir: str = DEFAULT_SAVE_DIR,
    n_trials: int = 50,
    max_epochs_per_trial: int = 20,
    random_seed: int = 42,
) -> Dict[str, Any]:
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        log.error("Optuna not installed: pip install optuna")
        raise

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("HYPERPARAMETER OPTIMIZATION (Optuna TPE)")
    log.info("  Trials:     %d", n_trials)
    log.info("  Max epochs/trial: %d", max_epochs_per_trial)
    log.info("=" * 55)

    matrix, games_df, _ = load_and_preprocess(
        filepath_recommendations, filepath_games, filepath_users, save_dir=save_dir,
    )
    n_games = matrix.shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s | Games: %s", device, f"{n_games:,}")

    db_path = save_path / "study.db"
    storage = optuna.storages.RDBStorage(url=f"sqlite:///{db_path}")

    study = optuna.create_study(
        study_name="steam_vae_tuning",
        storage=storage,
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=random_seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=3),
    )

    n_existing = len(study.trials)
    if n_existing > 0:
        log.info("Continuing from trial #%d (SQLite: %s)", n_existing, db_path)

    objective = _make_objective(matrix, n_games, device, max_epochs_per_trial)

    def progress_callback(study, trial):
        n_complete = len([t for t in study.trials if t.state == trial.state.COMPLETE])
        pct = n_complete / n_trials * 100
        log.info("Overall: %d/%d trials complete (%.0f%%)", n_complete, n_trials, pct)

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True, catch=(Exception,),
                   callbacks=[progress_callback])

    best_params = study.best_params
    best_value = study.best_value

    valid_trials = sorted(
        [t for t in study.trials if t.value and t.value != float("inf")],
        key=lambda t: t.value,
    )

    log.info("\n" + "=" * 55)
    log.info("RESULTS")
    log.info("  Best val recon: %.6f", best_value)
    log.info("  Best params:")
    for k, v in best_params.items():
        log.info("    %-22s = %s", k, v)

    log.info("\nTop 5 trials:")
    for i, t in enumerate(valid_trials[:5], 1):
        log.info("  %2d. val=%.6f  %s", i, t.value, t.params)

    results = {
        "best_params": best_params,
        "best_val_loss": best_value,
        "best_use_weight_tying": study.best_trial.user_attrs.get("use_weight_tying", False),
        "n_trials": len(study.trials),
        "all_trials": [
            {
                "number": t.number,
                "value": t.value,
                "params": t.params,
                "use_weight_tying": t.user_attrs.get("use_weight_tying"),
            }
            for t in valid_trials
        ],
    }
    out = save_path / "tuning_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log.info("\nResults saved: %s", out)

    _plot_tuning(study, save_path)
    return best_params


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Ultimate Steam Rec — Hyperparameter Tuning")
    parser.add_argument("--recommendations", default=DEFAULT_REC_PATH)
    parser.add_argument("--games", default=DEFAULT_GAMES_PATH)
    parser.add_argument("--users", default=DEFAULT_USERS_PATH)
    parser.add_argument("--save-dir", default=DEFAULT_SAVE_DIR)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        best = hyperparameter_tuning(
            filepath_recommendations=args.recommendations,
            filepath_games=args.games,
            filepath_users=args.users,
            save_dir=args.save_dir,
            n_trials=args.trials,
            max_epochs_per_trial=args.epochs,
            random_seed=args.seed,
        )
        print(f"\nBest config:\n{json.dumps(best, indent=2, default=str)}")
    except ImportError:
        sys.exit(1)
