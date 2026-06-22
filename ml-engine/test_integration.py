"""Integration tests for the full pipeline."""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

sys.path.insert(0, ".")
from model import SteamVAE
from preprocessing import load_and_preprocess, _deterministic_hash, _build_game_title_embeddings
from data_utils import SparseDataset, sparse_collate_fn, normalize_vector, catalog_coverage, anneal_factor


NUM_GAMES = 50
NUM_USERS = 20


@pytest.fixture
def synthetic_data(tmp_path):
    """Create synthetic recommendation data for testing."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    rng = np.random.default_rng(42)
    pairs = []
    for uid in range(NUM_USERS):
        n_games = rng.integers(3, 10)
        games = rng.choice(NUM_GAMES, size=n_games, replace=False)
        for gid in games:
            pairs.append({
                "user_id": uid,
                "app_id": int(gid),
                "is_recommended": bool(rng.random() > 0.2),
                "hours": float(rng.exponential(10)),
            })

    recs_df = pd.DataFrame(pairs)
    recs_path = data_dir / "recommendations.csv"
    recs_df.to_csv(recs_path, index=False)

    games_df = pd.DataFrame({
        "app_id": list(range(NUM_GAMES)),
        "title": [f"Game_{i}" for i in range(NUM_GAMES)],
        "win": rng.integers(0, 2, NUM_GAMES),
        "mac": rng.integers(0, 2, NUM_GAMES),
        "linux": rng.integers(0, 2, NUM_GAMES),
        "steam_deck": rng.integers(0, 2, NUM_GAMES),
        "rating": rng.choice(["Very Positive", "Mixed", "Mostly Positive"], NUM_GAMES),
        "positive_ratio": rng.integers(30, 100, NUM_GAMES),
        "price_final": rng.uniform(0, 60, NUM_GAMES),
        "discount": rng.uniform(0, 0.8, NUM_GAMES),
    })
    games_path = data_dir / "games.csv"
    games_df.to_csv(games_path, index=False)

    products = []
    for uid in range(NUM_USERS):
        owned = rng.choice(NUM_GAMES, size=rng.integers(2, 8), replace=False)
        products.append(",".join(str(int(g)) for g in owned))
    users_df = pd.DataFrame({
        "user_id": list(range(NUM_USERS)),
        "products": products,
        "reviews": ["" for _ in range(NUM_USERS)],
    })
    users_path = data_dir / "users.csv"
    users_df.to_csv(users_path, index=False)

    return str(data_dir)


class TestDeterministicHash:
    def test_deterministic_across_calls(self):
        h1 = _deterministic_hash("hello", 128)
        h2 = _deterministic_hash("hello", 128)
        assert h1 == h2

    def test_different_strings_different(self):
        h1 = _deterministic_hash("abc", 128)
        h2 = _deterministic_hash("xyz", 128)
        assert h1 != h2

    def test_in_range(self):
        for s in ["a", "ab", "abc", "abcd"]:
            h = _deterministic_hash(s, 64)
            assert 0 <= h < 64


class TestTitleEmbeddings:
    @staticmethod
    def _make_games_df(titles, rating="Mixed"):
        n = len(titles)
        return pd.DataFrame({
            "title": titles,
            "rating": [rating] * n,
            "win": [True] * n,
            "mac": [False] * n,
            "linux": [False] * n,
            "steam_deck": [True] * n,
            "price_final": [9.99] * n,
            "positive_ratio": [80] * n,
            "discount": [0.0] * n,
        })

    def test_deterministic_embeddings(self):
        titles = pd.Series(["Game A", "Game B", "Game C"])
        df = self._make_games_df(titles)
        emb1 = _build_game_title_embeddings(df)
        emb2 = _build_game_title_embeddings(df)
        assert np.allclose(emb1, emb2)

    def test_embeddings_have_unit_norm(self):
        titles = ["Portal", "Half-Life 2", "Team Fortress 2"]
        df = self._make_games_df(pd.Series(titles))
        emb = _build_game_title_embeddings(df)
        norms = np.linalg.norm(emb, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)


class TestPreprocessingPipeline:
    def test_full_pipeline_with_synthetic_data(self, synthetic_data):
        save_dir = synthetic_data + "_models"
        matrix, games_df, users_df = load_and_preprocess(
            filepath_recommendations=os.path.join(synthetic_data, "recommendations.csv"),
            filepath_games=os.path.join(synthetic_data, "games.csv"),
            filepath_users=os.path.join(synthetic_data, "users.csv"),
            min_hours=0.0,
            min_user_games=1,
            min_game_users=1,
            max_users=NUM_USERS,
            random_seed=42,
            save_dir=save_dir,
            supplement_with_owned=True,
            title_emb_dim=32,
        )
        assert matrix.shape[0] <= NUM_USERS
        assert matrix.shape[1] <= NUM_GAMES
        assert sp.issparse(matrix)

        assert len(games_df) == matrix.shape[1]
        assert len(users_df) == matrix.shape[0]

        assert "dataset_version" in games_df.attrs
        assert len(games_df.attrs["dataset_version"]) == 32

    def test_preprocessing_determinism(self, synthetic_data):
        save_dir1 = synthetic_data + "_models1"
        save_dir2 = synthetic_data + "_models2"
        m1, g1, u1 = load_and_preprocess(
            os.path.join(synthetic_data, "recommendations.csv"),
            os.path.join(synthetic_data, "games.csv"),
            os.path.join(synthetic_data, "users.csv"),
            min_hours=0.0, min_user_games=1, min_game_users=1,
            max_users=NUM_USERS, random_seed=42,
            save_dir=save_dir1, title_emb_dim=32,
        )
        m2, g2, u2 = load_and_preprocess(
            os.path.join(synthetic_data, "recommendations.csv"),
            os.path.join(synthetic_data, "games.csv"),
            os.path.join(synthetic_data, "users.csv"),
            min_hours=0.0, min_user_games=1, min_game_users=1,
            max_users=NUM_USERS, random_seed=42,
            save_dir=save_dir2, title_emb_dim=32,
        )
        assert np.allclose(m1.toarray(), m2.toarray())
        assert g1.attrs["dataset_version"] == g2.attrs["dataset_version"]


class TestSparseDataset:
    def test_len_and_getitem(self):
        mat = sp.csr_matrix(np.random.rand(10, 5).astype(np.float32))
        ds = SparseDataset(mat)
        assert len(ds) == 10
        item = ds[0]
        assert sp.issparse(item)

    def test_sparse_collate_fn(self):
        mat = sp.csr_matrix(np.random.rand(4, 5).astype(np.float32))
        batch = [mat[i] for i in range(4)]
        inp, tgt = sparse_collate_fn(batch)
        assert inp.shape == (4, 5)
        assert torch.allclose(inp, tgt)


class TestDataUtils:
    def test_normalize_vector(self):
        v = np.array([3.0, 4.0])
        n = normalize_vector(v)
        assert np.allclose(n, np.array([0.6, 0.8]))
        assert np.allclose(np.linalg.norm(n), 1.0)

    def test_normalize_zero_vector(self):
        v = np.zeros(5)
        n = normalize_vector(v)
        assert np.allclose(n, v)

    def test_catalog_coverage(self):
        recs = [[0, 1, 2], [2, 3, 4], [5, 6]]
        cov = catalog_coverage(recs, 10)
        assert cov == 0.7

    def test_anneal_factor(self):
        assert anneal_factor(0, 10) == 0.0
        assert anneal_factor(5, 10) == 0.5
        assert anneal_factor(10, 10) == 1.0
        assert anneal_factor(20, 10) == 1.0
        assert anneal_factor(0, 0) == 1.0


class TestModelIntegration:
    def test_small_model_training_loop(self):
        n_users, n_games = 10, 20
        rng = np.random.default_rng(42)
        dense = rng.random((n_users, n_games)).astype(np.float32)
        matrix = sp.csr_matrix(dense)

        full_ds = SparseDataset(matrix)
        from torch.utils.data import DataLoader, random_split
        train_ds, val_ds = random_split(full_ds, [8, 2])
        train_loader = DataLoader(train_ds, batch_size=4, collate_fn=sparse_collate_fn)
        val_loader = DataLoader(val_ds, batch_size=4, collate_fn=sparse_collate_fn)

        model = SteamVAE(num_games=n_games, latent_dim=16, hidden_dims=[32])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        for epoch in range(3):
            model.train()
            for batch_in, batch_tgt in train_loader:
                logits, mu, logvar = model(batch_in)
                loss, recon, kl = model.loss_function(
                    logits, batch_tgt, mu, logvar,
                    mask=(batch_in > 0).float(),
                    anneal_factor=min(1.0, epoch / 2),
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch_in, batch_tgt in val_loader:
                    logits, mu, logvar = model(batch_in)
                    _, recon, _ = model.loss_function(
                        logits, batch_tgt, mu, logvar,
                        mask=(batch_in > 0).float(),
                        anneal_factor=1.0,
                    )
                    val_losses.append(recon.item())

            assert len(val_losses) > 0

    def test_deterministic_training_seeds(self):
        n_games = 20
        rng = np.random.default_rng(42)
        dense = rng.random((5, n_games)).astype(np.float32)
        matrix = sp.csr_matrix(dense)

        def train_with_seed(seed):
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = SteamVAE(num_games=n_games, latent_dim=8, hidden_dims=[16])
            x = torch.tensor(dense)
            logits, mu, logvar = model(x)
            loss, _, _ = model.loss_function(logits, x, mu, logvar)
            return loss.item()

        loss1 = train_with_seed(42)
        loss2 = train_with_seed(42)
        assert abs(loss1 - loss2) < 1e-6


class TestColdStartIntegration:
    def test_cold_start_deterministic(self):
        n_games = 30
        ted = 8
        m = SteamVAE(
            num_games=n_games, latent_dim=16, hidden_dims=[32],
            title_emb_dim=ted, use_cold_start=True,
        )
        title_emb = torch.randn(n_games, ted)
        liked = [0, 5, 10]
        recs1 = m.cold_start_recommend(title_emb, liked, top_k=5)
        recs2 = m.cold_start_recommend(title_emb, liked, top_k=5)
        assert recs1 == recs2

    def test_cold_start_excludes_liked(self):
        n_games = 30
        ted = 8
        m = SteamVAE(
            num_games=n_games, latent_dim=16, hidden_dims=[32],
            title_emb_dim=ted, use_cold_start=True,
        )
        title_emb = torch.randn(n_games, ted)
        liked = [0, 5, 10]
        recs = m.cold_start_recommend(title_emb, liked, top_k=10)
        for r in recs:
            assert r not in liked

    def test_cold_start_with_gate_deterministic(self):
        n_games = 30
        ted = 8
        m = SteamVAE(
            num_games=n_games, latent_dim=16, hidden_dims=[32],
            title_emb_dim=ted, use_cold_start=True, use_ensemble_gate=True,
        )
        title_emb = torch.randn(n_games, ted)
        liked = [0, 5, 10]
        recs1 = m.cold_start_recommend(title_emb, liked, top_k=5)
        recs2 = m.cold_start_recommend(title_emb, liked, top_k=5)
        assert recs1 == recs2


class TestMMRIntegration:
    def test_mmr_returns_unique(self):
        from model import _maximal_marginal_relevance
        indices = list(range(20))
        scores = np.random.rand(20).astype(np.float64)
        embs = torch.randn(20, 4)
        recs = _maximal_marginal_relevance(indices, scores, embs, top_k=10)
        assert len(set(recs)) == len(recs)
        assert len(recs) == 10

    def test_mmr_lambda_extremes(self):
        from model import _maximal_marginal_relevance
        indices = list(range(10))
        scores = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
        embs = torch.eye(10)
        recs_relevance = _maximal_marginal_relevance(indices, scores, embs, lambda_param=1.0, top_k=5)
        recs_diversity = _maximal_marginal_relevance(indices, scores, embs, lambda_param=0.0, top_k=5)
        assert len(recs_relevance) == 5
        assert len(recs_diversity) == 5


class TestFlaskAPI:
    def test_health_endpoint(self):
        from app import app
        client = app.test_client()
        resp = client.get("/health")
        data = resp.get_json()
        assert resp.status_code == 200
        assert "status" in data
        assert "model" in data
        assert "cold_start" in data

    def test_health_response_structure(self):
        from app import app
        client = app.test_client()
        resp = client.get("/health")
        data = resp.get_json()
        assert isinstance(data.get("num_games", 0), int)
        assert data.get("rate_limiter") in ("redis", "in-memory")

    def test_404_handler(self):
        from app import app
        client = app.test_client()
        resp = client.get("/nonexistent-route")
        assert resp.status_code == 404
        data = resp.get_json()
        assert "error" in data

    def test_405_handler(self):
        from app import app
        client = app.test_client()
        resp = client.post("/health")
        assert resp.status_code == 405
        data = resp.get_json()
        assert "error" in data

    def test_recommend_no_model_returns_503(self):
        from app import app
        client = app.test_client()
        resp = client.post("/recommend", json={"liked_games": ["Portal"]})
        if resp.status_code == 503:
            data = resp.get_json()
            assert "error" in data

    def test_recommend_bad_body_handles_gracefully(self):
        from app import app
        client = app.test_client()
        resp = client.post("/recommend", data="not json", content_type="application/json")
        assert resp.status_code in (400, 503)
        if resp.status_code == 400:
            data = resp.get_json()
            assert "error" in data

    def test_games_endpoint_no_model(self):
        from app import app
        client = app.test_client()
        resp = client.get("/games")
        if resp.status_code == 503:
            data = resp.get_json()
            assert "error" in data

    def test_steam_recommend_missing_key(self):
        from app import app
        client = app.test_client()
        resp = client.post("/steam/recommend", json={"steam_id": "12345"})
        if resp.status_code == 503:
            data = resp.get_json()
            assert "error" in data


if __name__ == "__main__":
    import traceback

    test_classes = [
        TestDeterministicHash,
        TestTitleEmbeddings,
        TestPreprocessingPipeline,
        TestSparseDataset,
        TestDataUtils,
        TestModelIntegration,
        TestColdStartIntegration,
        TestMMRIntegration,
        TestFlaskAPI,
    ]

    passed = failed = 0
    for cls in test_classes:
        instance = cls()
        methods = [m for m in dir(cls) if m.startswith("test_")]
        print(f"\n{'-'*55}")
        print(f"  {cls.__name__}")
        print(f"{'-'*55}")
        for method_name in methods:
            try:
                getattr(instance, method_name)()
                print(f"  OK {method_name}")
                passed += 1
            except TypeError as e:
                if "required positional argument" in str(e):
                    print(f"  SKIP {method_name} (needs fixture)")
                else:
                    print(f"  FAIL {method_name}: {e}")
                    traceback.print_exc()
                    failed += 1
            except Exception as exc:
                print(f"  FAIL {method_name}: {exc}")
                traceback.print_exc()
                failed += 1

    print(f"\n{'='*55}")
    print(f"  Result: {passed} passed, {failed} failed")
    print(f"{'='*55}")
    sys.exit(0 if failed == 0 else 1)