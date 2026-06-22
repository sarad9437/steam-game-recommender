"""Multi-seed experiments for statistical robustness."""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR = _THIS_DIR.parent / "saved_models"


def run_multi_seed(
    n_seeds: int = 5,
    epochs: int = 100,
    start_seed: int = 42,
) -> dict:
    """Run training with multiple seeds and collect results."""
    log.info("=" * 60)
    log.info("MULTI-SEED EXPERIMENTS")
    log.info("  Seeds: %s, Epochs per run: %d", n_seeds, epochs)
    log.info("=" * 60)

    results = {"seeds": {}, "best_val_losses": []}

    for i in range(n_seeds):
        seed = start_seed + i
        log.info("\n--- Run %d/%d (seed=%d) ---", i + 1, n_seeds, seed)

        cmd = [
            sys.executable, "train.py",
            "--seed", str(seed),
            "--epochs", str(epochs),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).parent)
        log.info(result.stdout)

        if result.returncode != 0:
            log.error("Run %d failed: %s", i + 1, result.stderr)
            continue
        for line in result.stdout.split("\n"):
            if "Best val recon:" in line:
                val_loss = float(line.split(":")[-1].strip())
                results["seeds"][str(seed)] = val_loss
                results["best_val_losses"].append(val_loss)
                log.info("  Seed %d: best_val_recon=%.4f", seed, val_loss)
                break

    if results["best_val_losses"]:
        import numpy as np
        losses = results["best_val_losses"]
        results["mean"] = float(np.mean(losses))
        results["std"] = float(np.std(losses))
        results["min"] = float(np.min(losses))
        results["max"] = float(np.max(losses))

        log.info("\n" + "=" * 60)
        log.info("MULTI-SEED RESULTS (%d runs)", n_seeds)
        log.info("  Mean:   %.4f", results["mean"])
        log.info("  Std:    %.4f", results["std"])
        log.info("  Min:    %.4f", results["min"])
        log.info("  Max:    %.4f", results["max"])
        log.info("  Range:  %.4f", results["max"] - results["min"])

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SAVE_DIR / "multi_seed_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info("Results saved: %s", out_path)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Multi-seed experiments")
    parser.add_argument("--seeds", type=int, default=5, help="Number of seeds")
    parser.add_argument("--epochs", type=int, default=100, help="Epochs per run")
    parser.add_argument("--start-seed", type=int, default=42, help="Starting seed")
    args = parser.parse_args()

    run_multi_seed(n_seeds=args.seeds, epochs=args.epochs, start_seed=args.start_seed)
