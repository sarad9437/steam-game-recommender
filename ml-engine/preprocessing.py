import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from log_config import get_logger

log = get_logger(__name__)

_THIS_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SAVE_DIR = os.environ.get("MODEL_DIR", str(_THIS_DIR / ".." / "saved_models"))
SCORE_POS_MULTIPLIER = 2.0
SCORE_NEG_MULTIPLIER = 0.5
SCORE_CAP = 10.0
IMPLICIT_OWNED_SCORE = 0.3


def _compute_score(df: pd.DataFrame) -> pd.Series:
    multiplier = np.where(df["is_recommended"], SCORE_POS_MULTIPLIER, SCORE_NEG_MULTIPLIER)
    return (np.log1p(df["hours"]) * multiplier).clip(upper=SCORE_CAP)


def _iterative_filter(
    df: pd.DataFrame,
    min_user_games: int,
    min_game_users: int,
    max_iterations: int = 20,
) -> pd.DataFrame:
    prev_shape = (-1, -1)

    for i in range(max_iterations):
        user_counts = df.groupby("user_id")["app_id"].transform("count")
        df = df[user_counts >= min_user_games]

        game_counts = df.groupby("app_id")["user_id"].transform("count")
        df = df[game_counts >= min_game_users]

        current_shape = (df["user_id"].nunique(), df["app_id"].nunique())
        log.info("  Iter %d: %s users, %s games", i + 1, f"{current_shape[0]:,}", f"{current_shape[1]:,}")

        if current_shape == prev_shape:
            log.info("  Stabilized after %d iterations.", i + 1)
            break
        prev_shape = current_shape
    else:
        log.warning("Filter did not converge in %d iterations.", max_iterations)

    return df.reset_index(drop=True)


def _stratified_sample(
    df: pd.DataFrame,
    max_users: int,
    rng: np.random.Generator,
    n_strata: int = 5,
) -> pd.DataFrame:
    user_counts = df.groupby("user_id")["app_id"].count()
    n_total = len(user_counts)

    if n_total <= max_users:
        log.info("  All users included (%s).", f"{n_total:,}")
        return df

    counts_arr = user_counts.values
    users_arr = user_counts.index.to_numpy()
    quantiles = np.quantile(counts_arr, np.linspace(0, 1, n_strata + 1))
    sampled_users = []
    target_per_stratum = max_users // n_strata

    for k in range(n_strata):
        lo = quantiles[k]
        hi = quantiles[k + 1]
        mask = (counts_arr >= lo) if k == n_strata - 1 else ((counts_arr >= lo) & (counts_arr < hi))
        stratum = users_arr[mask]
        n_take = min(target_per_stratum, len(stratum))
        sampled_users.extend(rng.choice(stratum, size=n_take, replace=False).tolist())

    if len(sampled_users) < max_users:
        remaining = list(set(users_arr.tolist()) - set(sampled_users))
        extra = min(max_users - len(sampled_users), len(remaining))
        sampled_users.extend(rng.choice(remaining, size=extra, replace=False).tolist())

    log.info("  Stratified sample: %s of %s users.", f"{len(sampled_users):,}", f"{n_total:,}")
    return df[df["user_id"].isin(set(sampled_users))].reset_index(drop=True)


def _normalize_sparse(matrix: sp.csr_matrix) -> sp.csr_matrix:
    row_norms = np.sqrt(np.array(matrix.power(2).sum(axis=1))).flatten()
    row_norms[row_norms == 0.0] = 1.0
    diagonal = sp.diags(1.0 / row_norms)
    return diagonal.dot(matrix).tocsr()


def _supplement_with_owned_games(
    df: pd.DataFrame,
    users_df: pd.DataFrame,
    valid_app_ids: set,
) -> pd.DataFrame:
    """Supplement with owned-but-unreviewed games using vectorized pandas explode + anti-join merge."""
    base = users_df[["user_id", "products"]].copy()
    base = base.dropna(subset=["products"])
    base["products"] = base["products"].astype(str)
    base = base[base["products"].str.strip().astype(bool)]

    base["app_id"] = base["products"].str.split(",")
    owned = base.explode("app_id", ignore_index=True)
    owned["app_id"] = owned["app_id"].str.strip()
    owned = owned[owned["app_id"].str.isdigit()]
    owned["app_id"] = owned["app_id"].astype(int)
    owned = owned[owned["app_id"].isin(valid_app_ids)]

    existing = df[["user_id", "app_id"]].drop_duplicates()
    owned_new = owned.merge(
        existing, on=["user_id", "app_id"], how="left", indicator=True,
    )
    owned_new = owned_new[owned_new["_merge"] == "left_only"].drop(columns=["_merge", "products"])

    if not owned_new.empty:
        owned_new = owned_new.drop_duplicates(subset=["user_id", "app_id"])
        owned_new["is_recommended"] = True
        owned_new["hours"] = 0.5
        owned_new["score"] = IMPLICIT_OWNED_SCORE
        log.info("  Added %s implicit owned-but-unreviewed interactions.", f"{len(owned_new):,}")
        return pd.concat([df, owned_new], ignore_index=True)
    return df


def _deterministic_hash(text: str, dim: int) -> int:
    """Deterministic string -> int hash using MD5 (not Python's randomized hash)."""
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % dim


def _build_game_title_embeddings(games_df: pd.DataFrame) -> np.ndarray:
    """Character n-gram (1-4) + word n-gram embeddings for game titles + game features.
    Uses character n-grams so similar names (e.g. "Portal" and "Portal 2") share features.
    Zero external dependencies. Uses MD5 for deterministic hashing across Python runs."""
    titles = games_df["title"]
    n = len(titles)
    feat_list = []
    CHAR_NGRAM_DIM = 256
    char_ngram = np.zeros((n, CHAR_NGRAM_DIM), dtype=np.float32)
    for i, title in enumerate(titles):
        t = str(title).lower()
        for gram_len in range(1, 5):
            for j in range(len(t) - gram_len + 1):
                h = _deterministic_hash(t[j:j+gram_len], CHAR_NGRAM_DIM)
                char_ngram[i, h] += 1.0
        norm = np.linalg.norm(char_ngram[i])
        if norm > 0:
            char_ngram[i] /= norm
    feat_list.append(char_ngram)
    WORD_NGRAM_DIM = 128
    word_ngram = np.zeros((n, WORD_NGRAM_DIM), dtype=np.float32)
    for i, title in enumerate(titles):
        words = str(title).lower().split()
        for w in words:
            h = _deterministic_hash(w, WORD_NGRAM_DIM)
            word_ngram[i, h] += 1.0
        for j in range(len(words) - 1):
            bg = words[j] + " " + words[j+1]
            h = _deterministic_hash(bg, WORD_NGRAM_DIM)
            word_ngram[i, h] += 1.0
        norm = np.linalg.norm(word_ngram[i])
        if norm > 0:
            word_ngram[i] /= norm
    feat_list.append(word_ngram)
    title_lens = np.array([len(str(t)) for t in titles], dtype=np.float32)
    title_lens = np.log1p(title_lens) / 5.0
    feat_list.append(title_lens.reshape(-1, 1))
    rating_cats = [
        "Overwhelmingly Positive", "Very Positive", "Positive",
        "Mostly Positive", "Mixed", "Mostly Negative",
        "Negative", "Very Negative", "Overwhelmingly Negative",
    ]
    rating_map = {cat: j for j, cat in enumerate(rating_cats)}
    rating_oh = np.zeros((n, len(rating_cats)), dtype=np.float32)
    for i, rat in enumerate(games_df["rating"]):
        j = rating_map.get(rat, -1)
        if j >= 0:
            rating_oh[i, j] = 1.0
    feat_list.append(rating_oh)
    platform = np.zeros((n, 4), dtype=np.float32)
    for i, (_, row) in enumerate(games_df.iterrows()):
        platform[i] = [float(row.get("win", 0)), float(row.get("mac", 0)),
                       float(row.get("linux", 0)), float(row.get("steam_deck", 0))]
    feat_list.append(platform)
    price = games_df["price_final"].values.astype(np.float32)
    price = np.log1p(np.maximum(price, 0.0)) / 10.0
    feat_list.append(price.reshape(-1, 1))
    pr = games_df["positive_ratio"].values.astype(np.float32) / 100.0
    feat_list.append(pr.reshape(-1, 1))
    disc = games_df["discount"].values.astype(np.float32) / 100.0
    feat_list.append(disc.reshape(-1, 1))

    embeddings = np.concatenate(feat_list, axis=1)
    total_norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    total_norm[total_norm == 0] = 1.0
    embeddings /= total_norm
    log.info("  Built title embeddings: %s (char_ngram=%d + word_ngram=%d + title_len=%d + rating=%d + platform=%d + price+pr+disc=%d)",
             embeddings.shape, CHAR_NGRAM_DIM, WORD_NGRAM_DIM, 1, len(rating_cats), 4, 3)
    return embeddings


def _extract_game_features(games_raw: pd.DataFrame, game_categories) -> pd.DataFrame:
    games_df = pd.DataFrame({"app_id": game_categories.astype(int)})
    games_df = games_df.merge(games_raw, on="app_id", how="left")

    games_df["title"] = games_df["title"].fillna("")
    games_df["win"] = games_df["win"].fillna(0).astype(int)
    games_df["mac"] = games_df["mac"].fillna(0).astype(int)
    games_df["linux"] = games_df["linux"].fillna(0).astype(int)
    games_df["steam_deck"] = games_df["steam_deck"].fillna(0).astype(int)
    games_df["rating"] = games_df["rating"].fillna("N/A")
    games_df["positive_ratio"] = games_df["positive_ratio"].fillna(0).astype(int)
    games_df["price_final"] = games_df["price_final"].fillna(0.0).astype(float)
    games_df["discount"] = games_df["discount"].fillna(0).astype(float)

    return games_df.reset_index(drop=True)


def _extract_user_features(users_raw: pd.DataFrame, user_categories) -> pd.DataFrame:
    users_df = pd.DataFrame({"user_id": user_categories.astype(int)})
    users_df = users_df.merge(users_raw, on="user_id", how="left")

    users_df["n_products"] = users_df["products"].fillna("").apply(
        lambda x: len(str(x).split(",")) if pd.notna(x) and str(x).strip() else 0
    ).astype(int)
    users_df["n_reviews"] = users_df["reviews"].fillna("").apply(
        lambda x: len(str(x).split(",")) if pd.notna(x) and str(x).strip() else 0
    ).astype(int)

    users_df = users_df.reset_index(drop=True)
    return users_df[["user_id", "n_products", "n_reviews"]]


def load_and_preprocess(
    filepath_recommendations: str,
    filepath_games: str,
    filepath_users: str,
    min_hours: float = 1.0,
    min_user_games: int = 5,
    min_game_users: int = 20,
    max_users: int = 50_000,
    random_seed: int = 42,
    save_dir: str = DEFAULT_SAVE_DIR,
    supplement_with_owned: bool = True,
    title_emb_dim: int = 128,
) -> Tuple[sp.csr_matrix, pd.DataFrame, pd.DataFrame]:
    for path in [filepath_recommendations, filepath_games, filepath_users]:
        if not Path(path).exists():
            raise FileNotFoundError(f"File not found: {path}")

    rng = np.random.default_rng(random_seed)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("STEP 1: Loading data")
    log.info("=" * 55)

    df = pd.read_csv(
        filepath_recommendations,
        usecols=["app_id", "user_id", "is_recommended", "hours"],
        dtype={"app_id": "int32", "user_id": "int32", "is_recommended": "bool", "hours": "float32"},
    )
    games_raw = pd.read_csv(filepath_games)
    users_raw = pd.read_csv(filepath_users)

    log.info("  Rows: %s", f"{len(df):,}")
    log.info("  Users: %s", f"{df['user_id'].nunique():,}")
    log.info("  Games: %s", f"{df['app_id'].nunique():,}")
    log.info("  Users.csv rows: %s", f"{len(users_raw):,}")

    log.info("\nSTEP 2: Score formula")
    df = df[df["hours"] >= min_hours].copy()
    df["score"] = _compute_score(df)
    log.info("  After hour filter (>= %.1fh): %s rows", min_hours, f"{len(df):,}")

    log.info("\nSTEP 3: Iterative filtering")
    df = _iterative_filter(df, min_user_games, min_game_users)

    if df.empty:
        raise ValueError("Dataset is empty after filtering. Reduce min_user_games or min_game_users.")

    valid_app_ids = set(df["app_id"].unique())

    if supplement_with_owned:
        log.info("\nSTEP 3b: Supplementing with owned games from users.csv")
        df = _supplement_with_owned_games(df, users_raw, valid_app_ids)

    log.info("\nSTEP 4: Stratified sampling")
    df = _stratified_sample(df, max_users, rng)

    df["user_code"] = df["user_id"].astype("category").cat.codes
    df["game_code"] = df["app_id"].astype("category").cat.codes

    user_categories = df["user_id"].astype("category").cat.categories
    game_categories = df["app_id"].astype("category").cat.categories

    n_users = len(user_categories)
    n_games = len(game_categories)
    log.info("  Users: %s | Games: %s", f"{n_users:,}", f"{n_games:,}")

    log.info("\nSTEP 5: CSR sparse matrix")
    df_dedup = (
        df.groupby(["user_code", "game_code"], sort=False)["score"]
        .max()
        .reset_index()
    )
    n_dedup = len(df) - len(df_dedup)
    if n_dedup > 0:
        log.info("  Deduplicated %s entries (max score per user/game).", f"{n_dedup:,}")

    sparse_matrix = sp.csr_matrix(
        (df_dedup["score"].values.astype(np.float32),
         (df_dedup["user_code"].values, df_dedup["game_code"].values)),
        shape=(n_users, n_games),
    )

    total_cells = n_users * n_games
    nonzero_cells = sparse_matrix.nnz
    sparsity = 1.0 - nonzero_cells / total_cells
    log.info("  Shape: %s | Sparsity: %.2f%% | nnz: %s",
             sparse_matrix.shape, sparsity * 100, f"{nonzero_cells:,}")

    log.info("\nSTEP 6: L2 normalization")
    normalized_matrix = _normalize_sparse(sparse_matrix)

    log.info("\nSTEP 7: Game features")
    games_df = _extract_game_features(games_raw, game_categories)
    popularity_map = df.groupby("app_id")["user_id"].count().to_dict()
    games_df["popularity_score"] = games_df["app_id"].map(popularity_map).fillna(0).astype(float)

    log.info("\nSTEP 8: Game title embeddings for cold-start")
    title_embeddings = _build_game_title_embeddings(games_df)
    new_title_emb_dim = title_embeddings.shape[1]

    log.info("\nSTEP 9: User features")
    users_df = _extract_user_features(users_raw, user_categories)
    log.info("  User features: %s", list(users_df.columns))

    version_string = "".join(games_df["app_id"].astype(str).tolist()) + f"_{n_games}"
    dataset_version = hashlib.md5(version_string.encode("utf-8")).hexdigest()
    games_df.attrs["dataset_version"] = dataset_version
    log.info("\n  Dataset version (MD5): %s", dataset_version)

    log.info("\nSTEP 10: Saving artifacts -> %s", save_dir)

    sp.save_npz(save_path / "sparse_matrix.npz", normalized_matrix)
    log.info("  sparse_matrix.npz")

    with open(save_path / "games.pkl", "wb") as f:
        pickle.dump(games_df, f)
    log.info("  games.pkl (%d games)", len(games_df))

    with open(save_path / "title_embeddings.pkl", "wb") as f:
        pickle.dump(title_embeddings, f)
    log.info("  title_embeddings.pkl (%s)", title_embeddings.shape)

    with open(save_path / "users.pkl", "wb") as f:
        pickle.dump(users_df, f)
    log.info("  users.pkl (%d users)", len(users_df))

    game_titles = games_df["title"].tolist()
    app_id_list = games_df["app_id"].tolist()
    user_id_list = users_df["user_id"].tolist()

    with open(save_path / "game_list.pkl", "wb") as f:
        pickle.dump(game_titles, f)
    with open(save_path / "app_id_list.pkl", "wb") as f:
        pickle.dump(app_id_list, f)
    with open(save_path / "user_list.pkl", "wb") as f:
        pickle.dump(user_id_list, f)
    log.info("  game_list.pkl / app_id_list.pkl / user_list.pkl")

    metadata_payload = {
        "dataset_version": dataset_version,
        "num_games": n_games,
        "num_users": n_users,
        "matrix_shape": list(normalized_matrix.shape),
        "sparsity_pct": round(sparsity * 100, 4),
        "title_emb_dim": new_title_emb_dim,
    }
    with open(save_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f, indent=2, ensure_ascii=False)
    log.info("  metadata.json")

    log.info("\nPreprocessing complete!")
    log.info("  Matrix: %s", normalized_matrix.shape)

    return normalized_matrix, games_df, users_df


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Ultimate Steam Rec вЂ” Preprocessing")
    parser.add_argument("--recommendations", default="../data/recommendations.csv")
    parser.add_argument("--games", default="../data/games.csv")
    parser.add_argument("--users", default="../data/users.csv")
    parser.add_argument("--save-dir", default=DEFAULT_SAVE_DIR)
    parser.add_argument("--min-hours", type=float, default=1.0)
    parser.add_argument("--min-user-games", type=int, default=5)
    parser.add_argument("--min-game-users", type=int, default=20)
    parser.add_argument("--max-users", type=int, default=50_000)
    parser.add_argument("--title-emb-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-own-supplement", action="store_true")
    args = parser.parse_args()

    try:
        matrix, games, users = load_and_preprocess(
            filepath_recommendations=args.recommendations,
            filepath_games=args.games,
            filepath_users=args.users,
            min_hours=args.min_hours,
            min_user_games=args.min_user_games,
            min_game_users=args.min_game_users,
            max_users=args.max_users,
            random_seed=args.seed,
            save_dir=args.save_dir,
            supplement_with_owned=not args.no_own_supplement,
            title_emb_dim=args.title_emb_dim,
        )
        print(f"\nSample games: {games['title'].tolist()[:5]}")
        print(f"Matrix shape: {matrix.shape}")
        print(f"Dataset version: {games.attrs.get('dataset_version', 'N/A')}")
    except (FileNotFoundError, ValueError) as e:
        log.error("Error: %s", e)
        sys.exit(1)
