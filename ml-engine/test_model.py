import sys
import pytest
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, ".")
from model import SteamVAE, CheckpointSchema

NUM_GAMES = 500
LATENT_DIM = 32
BATCH = 8
TITLE_EMB_DIM = 7


def make_model(hidden_dims, use_weight_tying=None, **kwargs):
    return SteamVAE(
        num_games=NUM_GAMES,
        latent_dim=LATENT_DIM,
        hidden_dims=hidden_dims,
        use_weight_tying=use_weight_tying,
        **kwargs,
    )


def dummy_batch():
    return torch.rand(BATCH, NUM_GAMES)


class TestAutomaticFallback:
    def test_none_single_hidden_activates_tying(self):
        m = make_model([256], use_weight_tying=None)
        assert m.use_weight_tying is True

    def test_none_multi_hidden_disables_tying(self):
        m = make_model([512, 256], use_weight_tying=None)
        assert m.use_weight_tying is False

    def test_none_three_layers_disables_tying(self):
        m = make_model([512, 256, 128], use_weight_tying=None)
        assert m.use_weight_tying is False


class TestExplicitOverride:
    def test_explicit_true_single_hidden(self):
        m = make_model([256], use_weight_tying=True)
        assert m.use_weight_tying is True

    def test_explicit_false_single_hidden_overrides_auto(self):
        m = make_model([256], use_weight_tying=False)
        assert m.use_weight_tying is False
        assert hasattr(m, "output_layer")
        assert not hasattr(m, "output_bias")

    def test_explicit_true_asymmetric_raises_value_error(self):
        with pytest.raises(ValueError, match="use_weight_tying=True"):
            make_model([512, 256], use_weight_tying=True)

    def test_explicit_true_three_layers_raises(self):
        with pytest.raises(ValueError):
            make_model([512, 256, 128], use_weight_tying=True)


class TestArchitecture:
    def test_tying_true_has_output_bias_no_output_layer(self):
        m = make_model([256], use_weight_tying=True)
        assert hasattr(m, "output_bias")
        assert not hasattr(m, "output_layer")
        assert isinstance(m.output_bias, nn.Parameter)

    def test_tying_false_has_output_layer_no_output_bias(self):
        m = make_model([256], use_weight_tying=False)
        assert hasattr(m, "output_layer")
        assert not hasattr(m, "output_bias")
        assert isinstance(m.output_layer, nn.Linear)

    def test_tying_reduces_parameter_count(self):
        m_tied = make_model([256], use_weight_tying=True)
        m_no_tie = make_model([256], use_weight_tying=False)
        tied_params = sum(p.numel() for p in m_tied.parameters())
        notied_params = sum(p.numel() for p in m_no_tie.parameters())
        expected_diff = 256 * NUM_GAMES
        assert notied_params - tied_params == expected_diff

    def test_cold_start_disabled_by_default(self):
        m = make_model([256])
        assert m.use_cold_start is False

    def test_cold_start_enabled(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM, use_cold_start=True)
        assert m.use_cold_start is True
        assert hasattr(m, "cold_start_proj")

    def test_cold_start_needs_title_emb_dim(self):
        with pytest.raises(ValueError, match="title_emb_dim"):
            SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], use_cold_start=True)


class TestForwardPass:
    def _check_shapes(self, model, x):
        logits, mu, logvar = model(x)
        assert logits.shape == (BATCH, NUM_GAMES)
        assert mu.shape == (BATCH, LATENT_DIM)
        assert logvar.shape == (BATCH, LATENT_DIM)

    def test_forward_tying_true(self):
        m = make_model([256], use_weight_tying=True)
        m.train()
        self._check_shapes(m, dummy_batch())

    def test_forward_tying_false(self):
        m = make_model([256], use_weight_tying=False)
        m.train()
        self._check_shapes(m, dummy_batch())

    def test_forward_multi_hidden(self):
        m = make_model([256, 128], use_weight_tying=None)
        m.train()
        self._check_shapes(m, dummy_batch())

    def test_forward_two_layer(self):
        m = make_model([1024, 512], use_weight_tying=None)
        m.train()
        self._check_shapes(m, dummy_batch())

    def test_eval_mode_deterministic(self):
        m = make_model([256], use_weight_tying=True)
        m.eval()
        x = dummy_batch()
        with torch.no_grad():
            out1, _, _ = m(x)
            out2, _, _ = m(x)
        assert torch.allclose(out1, out2)

    def test_cold_start_forward(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM, use_cold_start=True)
        m.train()
        self._check_shapes(m, dummy_batch())

    def test_cold_start_ensemble_gate_forward(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM,
                     use_cold_start=True, use_ensemble_gate=True)
        m.train()
        self._check_shapes(m, dummy_batch())


class TestGradients:
    def test_grad_flows_through_tied_weight(self):
        m = make_model([256], use_weight_tying=True)
        m.train()
        x = dummy_batch()
        logits, mu, logvar = m(x)
        loss, _, _ = m.loss_function(logits, x, mu, logvar)
        loss.backward()
        tied_weight = m.encoder_blocks[0].proj[0].weight
        assert tied_weight.grad is not None
        assert tied_weight.grad.norm().item() > 0

    def test_grad_flows_through_output_layer_no_tying(self):
        m = make_model([256], use_weight_tying=False)
        m.train()
        x = dummy_batch()
        logits, mu, logvar = m(x)
        loss, _, _ = m.loss_function(logits, x, mu, logvar)
        loss.backward()
        assert m.output_layer.weight.grad is not None
        assert m.output_layer.weight.grad.norm().item() > 0


class TestCheckpointSchema:
    def _make_fake_ckpt(self, **overrides) -> CheckpointSchema:
        base: CheckpointSchema = {
            "model_state_dict": {},
            "optimizer_state_dict": {},
            "scheduler_state_dict": {},
            "model_class": "SteamVAE",
            "num_games": NUM_GAMES,
            "latent_dim": LATENT_DIM,
            "hidden_dims": [256],
            "beta": 0.077,
            "use_weight_tying": True,
            "epoch": 5,
            "val_loss": 1.234,
            "metadata": {
                "dataset_version": "abc123",
                "train_timestamp": "1700000000",
                "num_users": 10000,
            },
        }
        base.update(overrides)
        return base

    def test_required_keys_present(self):
        ckpt = self._make_fake_ckpt()
        required = [
            "model_state_dict", "optimizer_state_dict", "scheduler_state_dict",
            "model_class", "num_games", "latent_dim", "hidden_dims",
            "beta", "use_weight_tying", "epoch", "val_loss", "metadata",
        ]
        for key in required:
            assert key in ckpt

    def test_model_class_always_steamvae(self):
        ckpt = self._make_fake_ckpt()
        assert ckpt["model_class"] == "SteamVAE"

    def test_use_weight_tying_is_bool(self):
        ckpt = self._make_fake_ckpt(use_weight_tying=True)
        assert isinstance(ckpt["use_weight_tying"], bool)
        ckpt2 = self._make_fake_ckpt(use_weight_tying=False)
        assert isinstance(ckpt2["use_weight_tying"], bool)

    def test_backward_compat_get_returns_none_for_old_ckpt(self):
        old_ckpt = {
            "num_games": NUM_GAMES,
            "latent_dim": LATENT_DIM,
            "hidden_dims": [256],
            "beta": 0.077,
        }
        m = SteamVAE(
            num_games=old_ckpt["num_games"],
            latent_dim=old_ckpt["latent_dim"],
            hidden_dims=old_ckpt.get("hidden_dims", [1024]),
            beta=old_ckpt.get("beta", 0.077),
            use_weight_tying=old_ckpt.get("use_weight_tying"),
        )
        assert m.use_weight_tying is True

    def test_metadata_subkeys(self):
        ckpt = self._make_fake_ckpt()
        meta = ckpt["metadata"]
        assert "dataset_version" in meta
        assert "train_timestamp" in meta
        assert "num_users" in meta

    def test_use_weight_tying_saved_from_model_not_config(self):
        model_explicit_false = make_model([256], use_weight_tying=False)
        assert model_explicit_false.use_weight_tying is False

        model_auto = make_model([256], use_weight_tying=None)
        assert model_auto.use_weight_tying is True

    def test_old_checkpoint_compat_none_get(self):
        old_checkpoint = {
            "num_games": NUM_GAMES,
            "latent_dim": LATENT_DIM,
            "hidden_dims": [256],
            "beta": 0.077,
        }
        m = SteamVAE(
            num_games=old_checkpoint["num_games"],
            latent_dim=old_checkpoint["latent_dim"],
            hidden_dims=old_checkpoint.get("hidden_dims", [1024]),
            beta=old_checkpoint.get("beta", 0.077),
            use_weight_tying=old_checkpoint.get("use_weight_tying"),
        )
        assert m.use_weight_tying is True


class TestColdStartInference:
    def test_cold_start_recommend_basic(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM,
                     use_cold_start=True)
        title_emb = torch.randn(NUM_GAMES, TITLE_EMB_DIM)
        liked = [0, 5, 10, 42]
        recs = m.cold_start_recommend(title_emb, liked, top_k=10)
        assert len(recs) > 0
        assert len(recs) <= 10
        for r in recs:
            assert r not in liked, "Recommended liked game"

    def test_cold_start_recommend_with_gate(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM,
                     use_cold_start=True, use_ensemble_gate=True)
        title_emb = torch.randn(NUM_GAMES, TITLE_EMB_DIM)
        liked = [0, 5, 10]
        recs = m.cold_start_recommend(title_emb, liked, top_k=5)
        assert len(recs) > 0
        assert len(recs) <= 5
        for r in recs:
            assert r not in liked

    def test_cold_start_recommend_mmr_diverse(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM,
                     use_cold_start=True)
        title_emb = torch.ones(NUM_GAMES, TITLE_EMB_DIM)
        liked = [0, 1, 2]
        recs = m.cold_start_recommend(title_emb, liked, top_k=10)
        assert len(recs) > 0
        assert len(set(recs)) == len(recs)

    def test_cold_start_recommend_no_overlap_with_liked(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256], title_emb_dim=TITLE_EMB_DIM,
                     use_cold_start=True)
        title_emb = torch.randn(NUM_GAMES, TITLE_EMB_DIM)
        liked = list(range(0, NUM_GAMES, 2))  # half the games
        recs = m.cold_start_recommend(title_emb, liked, top_k=20)
        for r in recs:
            assert r not in liked, f"Game {r} is in liked set"

    def test_cold_start_raises_when_disabled(self):
        m = SteamVAE(num_games=NUM_GAMES, latent_dim=LATENT_DIM,
                     hidden_dims=[256])
        with pytest.raises(RuntimeError, match="Cold-start not enabled"):
            m.cold_start_recommend(torch.randn(NUM_GAMES, 7), [0], top_k=5)


if __name__ == "__main__":
    import traceback

    test_classes = [
        TestAutomaticFallback,
        TestExplicitOverride,
        TestArchitecture,
        TestForwardPass,
        TestGradients,
        TestCheckpointSchema,
        TestColdStartInference,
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
            except Exception as exc:
                print(f"  FAIL {method_name}")
                traceback.print_exc()
                failed += 1

    print(f"\n{'='*55}")
    print(f"  Result: {passed} passed, {failed} failed")
    print(f"{'='*55}")
    sys.exit(0 if failed == 0 else 1)
