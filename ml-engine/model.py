import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, Optional, Tuple

import logging

try:
    from typing import TypedDict
except ImportError:
    from typing_extensions import TypedDict

log = logging.getLogger(__name__)


class CheckpointMetadata(TypedDict, total=False):
    dataset_version: str
    train_timestamp: str
    num_users: int


class CheckpointSchema(TypedDict):
    model_state_dict: Dict[str, Any]
    optimizer_state_dict: Optional[Dict[str, Any]]
    scheduler_state_dict: Optional[Dict[str, Any]]
    model_class: str
    num_games: int
    latent_dim: int
    hidden_dims: List[int]
    beta: float
    use_weight_tying: bool
    epoch: int
    val_loss: float
    metadata: CheckpointMetadata
    title_emb_dim: int
    use_cold_start: bool
    use_ensemble_gate: bool


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout_rate: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class EncoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout_rate: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.residual = ResidualBlock(out_dim, dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual(self.proj(x))


class DecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout_rate: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.residual = ResidualBlock(out_dim, dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.residual(self.proj(x))


class EnsembleGate(nn.Module):
    """Learnable per-user gating between VAE (collaborative) and content-based scores.
    Used during cold-start inference to blend both signals."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(latent_dim + 1, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, user_emb: torch.Tensor, log1p_n: torch.Tensor) -> torch.Tensor:
        raw = self.gate(torch.cat([user_emb, log1p_n], dim=-1))
        return 0.3 + 0.6 * raw


class ColdStartProjection(nn.Module):
    """Projects game title embeddings into VAE latent space.
    Single linear layer (no overfitting). Rich embeddings do the heavy lifting.
    Trained separately after main VAE training is complete."""

    def __init__(self, title_emb_dim: int, latent_dim: int):
        super().__init__()
        self.proj = nn.Linear(title_emb_dim, latent_dim)
        self.freeze()

    def freeze(self):
        self.proj.weight.requires_grad_(False)
        self.proj.bias.requires_grad_(False)

    def unfreeze(self):
        self.proj.weight.requires_grad_(True)
        self.proj.bias.requires_grad_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class SteamVAE(nn.Module):
    def __init__(
        self,
        num_games: int,
        latent_dim: int = 64,
        hidden_dims: Optional[List[int]] = None,
        dropout_rate: float = 0.3,
        beta: float = 0.077,
        use_weight_tying: Optional[bool] = None,
        title_emb_dim: Optional[int] = None,
        use_cold_start: bool = False,
        use_ensemble_gate: bool = False,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [1024]

        is_symmetric = (len(hidden_dims) == 1)
        if use_weight_tying is True and not is_symmetric:
            raise ValueError(
                f"use_weight_tying=True requires exactly one hidden layer, "
                f"but hidden_dims={hidden_dims}"
            )

        self.num_games = num_games
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        self.beta = beta

        if use_weight_tying is None:
            self.use_weight_tying: bool = is_symmetric
        else:
            self.use_weight_tying = use_weight_tying

        self.input_dropout = nn.Dropout(p=dropout_rate)

        encoder_layers: List[nn.Module] = []
        in_dim = num_games
        for h_dim in hidden_dims:
            encoder_layers.append(EncoderBlock(in_dim, h_dim, dropout_rate))
            in_dim = h_dim
        self.encoder_blocks = nn.ModuleList(encoder_layers)

        self.fc_mu = nn.Linear(in_dim, latent_dim)
        self.fc_logvar = nn.Linear(in_dim, latent_dim)
        self._logvar_min = -6.0
        self._logvar_max = 2.0

        decoder_layers: List[nn.Module] = []
        in_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(DecoderBlock(in_dim, h_dim, dropout_rate))
            in_dim = h_dim
        self.decoder_blocks = nn.ModuleList(decoder_layers)

        if self.use_weight_tying:
            self.output_bias = nn.Parameter(torch.zeros(num_games))
        else:
            self.output_layer = nn.Linear(in_dim, num_games)
        self.use_cold_start = use_cold_start
        self._cold_start_proj_trained = False
        if use_cold_start:
            if title_emb_dim is None:
                raise ValueError("use_cold_start=True requires title_emb_dim to be set")
            self.cold_start_proj = ColdStartProjection(title_emb_dim, latent_dim)
        self.use_ensemble_gate = use_ensemble_gate
        if use_ensemble_gate:
            self.ensemble_gate = EnsembleGate(latent_dim)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.01)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        nn.init.normal_(self.fc_mu.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc_mu.bias)
        nn.init.normal_(self.fc_logvar.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc_logvar.bias)

        if self.use_weight_tying:
            nn.init.zeros_(self.output_bias)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_dropout(x)
        for block in self.encoder_blocks:
            h = block(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(self._logvar_min, self._logvar_max)
        return mu, logvar

    def encode_clean(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode without input dropout вЂ” for inference and cold-start."""
        h = x
        for block in self.encoder_blocks:
            h = block(h)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h).clamp(self._logvar_min, self._logvar_max)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = z
        for block in self.decoder_blocks:
            h = block(h)

        if self.use_weight_tying:
            enc_weight = self.encoder_blocks[0].proj[0].weight
            return torch.matmul(h, enc_weight) + self.output_bias
        else:
            return self.output_layer(h)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar

    def loss_function(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        anneal_factor: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        log_softmax_output = F.log_softmax(logits, dim=1)

        if mask is not None:
            masked_target = target * mask
            target_sum = masked_target.sum(dim=1, keepdim=True).clamp(min=1e-8)
            norm_target = masked_target / target_sum
            recon_loss = -(norm_target * log_softmax_output * mask).sum(dim=1).mean()
        else:
            target_sum = target.sum(dim=1, keepdim=True).clamp(min=1e-8)
            norm_target = target / target_sum
            recon_loss = -(norm_target * log_softmax_output).sum(dim=1).mean()

        kl_loss = -0.5 * torch.mean(
            torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        )

        total_loss = recon_loss + anneal_factor * kl_loss
        return total_loss, recon_loss, kl_loss

    @torch.no_grad()
    def get_scores(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            if x.dim() == 1:
                x = x.unsqueeze(0)
            logits, _, _ = self.forward(x)
            return logits.squeeze(0)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def get_recommendations(
        self,
        user_vector: torch.Tensor,
        played_games_indices: List[int],
        top_k: int = 10,
    ) -> List[int]:
        scores = self.get_scores(user_vector)

        if played_games_indices:
            mask = torch.zeros(self.num_games, dtype=torch.bool, device=scores.device)
            mask[played_games_indices] = True
            scores = scores.masked_fill(mask, float('-inf'))

        valid_mask = torch.isfinite(scores)
        n_valid = valid_mask.sum().item()
        if n_valid == 0:
            return []

        top_indices = torch.topk(scores, k=min(top_k, int(n_valid))).indices
        return top_indices.tolist()

    @torch.no_grad()
    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            mu, _ = self.encode(x)
            return mu
        finally:
            if was_training:
                self.train()

    def train_cold_start_proj(
        self,
        title_embeddings: torch.Tensor,
        user_vectors: torch.Tensor,
        n_epochs: int = 100,
        lr: float = 0.001,
        batch_size: int = 1024,
        device: Optional[torch.device] = None,
        val_fraction: float = 0.2,
        patience: int = 10,
        weight_decay: float = 1e-4,
    ) -> float:
        """Trains cold_start_proj using pre-computed mean_mu per game.

        Computes the mean VAE latent vector for each game once (averaged
        over all users who played it), then trains the projection head
        with standard batched MSE вЂ” no per-game inner loop per epoch.

        Args:
            title_embeddings: (num_games, title_emb_dim)
            user_vectors: (num_users, num_games) user-game interaction matrix
            n_epochs: training epochs
            lr: learning rate
            batch_size: SGD batch size
            device: torch device
            val_fraction: fraction of games for validation
            patience: early stopping patience
            weight_decay: optimizer weight decay

        Returns:
            best validation MSE loss
        """
        if not self.use_cold_start:
            raise RuntimeError("Cold-start not enabled. Set use_cold_start=True")

        if device is None:
            device = next(self.parameters()).device

        self.eval()
        self.cold_start_proj.unfreeze()
        optimizer = torch.optim.Adam(
            self.cold_start_proj.parameters(), lr=lr,
            weight_decay=weight_decay,
        )
        log.info("Pre-computing user mu for %d users...", user_vectors.size(0))
        all_mu = []
        with torch.no_grad():
            for i in range(0, user_vectors.size(0), batch_size):
                batch = user_vectors[i:i+batch_size].to(device)
                mu, _ = self.encode_clean(batch)
                all_mu.append(mu.cpu())
        all_mu = torch.cat(all_mu, dim=0).to(device)  # (num_users, latent_dim)
        log.info("Mu computed: %s", str(all_mu.shape))

        title_emb = title_embeddings.to(device)
        n_games = title_emb.size(0)
        latent_dim = all_mu.size(1)
        log.info("Computing mean mu per game (%d games)...", n_games)
        play_counts = (user_vectors > 0).sum(0, dtype=torch.int32)  # (num_games,)
        valid_mask = play_counts >= 5  # (num_games,)
        sum_mu = (user_vectors.T.to(device) @ all_mu)  # (num_games, latent_dim)
        play_counts_f = play_counts.to(device).float().clamp(min=1).unsqueeze(1)
        mean_mu = sum_mu / play_counts_f  # (num_games, latent_dim)
        mean_mu[~valid_mask.to(device)] = 0.0
        train_mask = valid_mask.to(device)  # (num_games,) bool
        indices = torch.arange(n_games, device=device)
        perm = torch.randperm(n_games, device=device)
        n_val = max(1, int(n_games * val_fraction))
        n_train = n_games - n_val
        train_games = perm[:n_train]
        val_games = perm[n_train:]

        train_mask_sub = train_mask[train_games]
        val_mask_sub = train_mask[val_games]

        best_val_loss = float("inf")
        best_w = None
        best_b = None
        epochs_no_improve = 0
        log.info(
            "Mean mu computed. Train games: %d (%.0f%% valid), "
            "Val games: %d (%.0f%% valid). Starting %d epochs...",
            n_train, train_mask_sub.float().mean().item() * 100,
            n_val, val_mask_sub.float().mean().item() * 100,
            n_epochs,
        )
        for epoch in range(n_epochs):
            self.cold_start_proj.train()
            perm_train = train_games[torch.randperm(n_train, device=device)]
            total_mse = 0.0
            n_batches = 0

            for i in range(0, n_train, batch_size):
                batch_idx = perm_train[i:i+batch_size]
                batch_title_emb = title_emb[batch_idx]
                proj = self.cold_start_proj(batch_title_emb)  # (B, latent_dim)
                target = mean_mu[batch_idx]  # (B, latent_dim)
                batch_valid = train_mask[batch_idx]  # (B,)

                if batch_valid.sum() < 1:
                    continue

                loss = F.mse_loss(proj[batch_valid], target[batch_valid], reduction="mean")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                total_mse += loss.item()
                n_batches += 1

            train_loss = total_mse / max(n_batches, 1)
            self.cold_start_proj.eval()
            val_mse = 0.0
            n_val_batches = 0
            with torch.no_grad():
                for i in range(0, n_val, batch_size):
                    batch_idx = val_games[i:i+batch_size]
                    proj = self.cold_start_proj(title_emb[batch_idx])
                    target = mean_mu[batch_idx]
                    batch_valid = train_mask[batch_idx]
                    if batch_valid.sum() < 1:
                        continue
                    val_mse += F.mse_loss(proj[batch_valid], target[batch_valid], reduction="mean").item()
                    n_val_batches += 1

            val_loss = val_mse / max(n_val_batches, 1)

            log.info(
                "Epoch %3d/%d | train MSE: %.6f | val MSE: %.6f",
                epoch + 1, n_epochs, train_loss, val_loss,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_w = self.cold_start_proj.proj.weight.data.cpu().clone()
                best_b = self.cold_start_proj.proj.bias.data.cpu().clone()
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    log.info("Early stopping after %d epochs without improvement.", patience)
                    break

        if best_w is not None:
            self.cold_start_proj.proj.weight.data.copy_(best_w.to(device))
            self.cold_start_proj.proj.bias.data.copy_(best_b.to(device))
        self.cold_start_proj.freeze()
        self._cold_start_proj_trained = True
        return best_val_loss

    @torch.no_grad()
    def cold_start_recommend(
        self,
        title_embeddings: torch.Tensor,
        liked_game_indices: List[int],
        top_k: int = 10,
        mmr_lambda: float = 0.5,
    ) -> List[int]:
        """Cold-start recommendations using game title embeddings + MMR.

        Args:
            title_embeddings: (num_games, title_emb_dim) вЂ” title embeddings
            liked_game_indices: indices of games the user likes (empty = zero-shot)
            top_k: number of recommendations
            mmr_lambda: MMR diversity trade-off (0=only diversity, 1=only relevance)

        Returns:
            list of recommended game indices (diversified via MMR)
        """
        if not self.use_cold_start:
            raise RuntimeError("Cold-start not enabled. Set use_cold_start=True")

        was_training = self.training
        self.eval()
        try:
            if not liked_game_indices:
                return self._zero_shot_recommend_impl(
                    title_embeddings, top_k, mmr_lambda,
                )
            return self._cold_start_recommend_impl(
                title_embeddings, liked_game_indices, top_k, mmr_lambda,
            )
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def zero_shot_recommend(
        self,
        title_embeddings: torch.Tensor,
        top_k: int = 10,
        mmr_lambda: float = 0.5,
        random_seed: int = None,
    ) -> List[int]:
        """Zero-shot recommendations вЂ” no liked games needed.

        Uses the mean of ALL title embeddings as the seed to
        represent a neutral "average user", then projects through
        cold_start_proj в†’ decodes в†’ MMR diversifies.

        Args:
            title_embeddings: (num_games, title_emb_dim)
            top_k: number of recommendations
            mmr_lambda: MMR diversity trade-off
            random_seed: optional seed for adding score noise

        Returns:
            list of recommended game indices (diversified via MMR)
        """
        if not self.use_cold_start:
            raise RuntimeError("Cold-start not enabled. Set use_cold_start=True")

        was_training = self.training
        self.eval()
        try:
            return self._zero_shot_recommend_impl(
                title_embeddings, top_k, mmr_lambda, random_seed,
            )
        finally:
            if was_training:
                self.train()

    def _cold_start_recommend_impl(
        self,
        title_embeddings: torch.Tensor,
        liked_game_indices: List[int],
        top_k: int = 10,
        mmr_lambda: float = 0.5,
    ) -> List[int]:
        device = next(self.parameters()).device
        liked_emb = title_embeddings[liked_game_indices].to(device)
        seed_emb = liked_emb.mean(dim=0, keepdim=True)

        user_latent = self.cold_start_proj(F.normalize(seed_emb, dim=-1))
        vae_scores = self.decode(user_latent).squeeze(0)

        if self.use_ensemble_gate:
            all_emb = title_embeddings.to(device)
            all_norm = F.normalize(all_emb, dim=-1)
            seed_norm = F.normalize(seed_emb, dim=-1)
            content_sim = (seed_norm @ all_norm.T).squeeze(0)
            n_liked = len(liked_game_indices)
            log1p_n = torch.tensor([[np.log1p(n_liked)]], device=device, dtype=torch.float32)
            alpha = self.ensemble_gate(user_latent, log1p_n)

            def _minmax(t):
                lo, hi = t.min(), t.max()
                if hi - lo < 1e-8:
                    return torch.zeros_like(t)
                return (t - lo) / (hi - lo)

            final_scores = (alpha.squeeze(-1) * _minmax(vae_scores) +
                            (1 - alpha.squeeze(-1)) * _minmax(content_sim))
        else:
            final_scores = vae_scores
        final_scores[liked_game_indices] = float("-inf")
        pre_n = min(top_k * 5, self.num_games - len(liked_game_indices))
        sorted_scores = final_scores.argsort(descending=True)
        pre_idx = sorted_scores[:pre_n].tolist()
        pre_scores = final_scores[pre_idx].cpu().numpy()

        if len(pre_idx) == 0:
            return []
        cand_embs = title_embeddings[pre_idx]
        return _maximal_marginal_relevance(
            pre_idx, pre_scores, cand_embs, mmr_lambda, top_k
        )

    def _zero_shot_recommend_impl(
        self,
        title_embeddings: torch.Tensor,
        top_k: int = 10,
        mmr_lambda: float = 0.5,
        random_seed: int = None,
    ) -> List[int]:
        """Zero-shot: use the mean of ALL title embeddings as neutral seed."""
        import numpy as _np
        device = next(self.parameters()).device
        seed_emb = title_embeddings.mean(dim=0, keepdim=True).to(device)

        user_latent = self.cold_start_proj(F.normalize(seed_emb, dim=-1))
        vae_scores = self.decode(user_latent).squeeze(0)
        if random_seed is not None:
            rng = _np.random.RandomState(random_seed)
            noise = _np.abs(rng.normal(0, 0.05, vae_scores.shape))
            vae_scores = vae_scores + torch.tensor(noise, device=device, dtype=vae_scores.dtype)
        pre_n = min(top_k * 5, self.num_games)
        sorted_scores = vae_scores.argsort(descending=True)
        pre_idx = sorted_scores[:pre_n].tolist()
        pre_scores = vae_scores[pre_idx].cpu().numpy()

        if not pre_idx:
            return []

        cand_embs = title_embeddings[pre_idx]
        return _maximal_marginal_relevance(
            pre_idx, pre_scores, cand_embs, mmr_lambda, top_k
        )

def _cosine_sim_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_norm = F.normalize(a, dim=-1)
    b_norm = F.normalize(b, dim=-1)
    return a_norm @ b_norm.T


def _maximal_marginal_relevance(
    candidate_indices: List[int],
    candidate_scores: np.ndarray,
    game_embeddings: torch.Tensor,
    lambda_param: float = 0.5,
    top_k: int = 20,
) -> List[int]:
    """MMR diversification: lambda * relevance - (1-lambda) * max_similarity"""
    n = len(candidate_indices)
    if n == 0:
        return []
    if n == 1:
        return [candidate_indices[0]]

    scores = candidate_scores.copy().astype(np.float64)
    s_min, s_max = scores.min(), scores.max()
    if s_max > s_min:
        scores = (scores - s_min) / (s_max - s_min)

    emb = game_embeddings
    emb_norm = emb / (torch.norm(emb, dim=1, keepdim=True) + 1e-8)
    sim_matrix = (emb_norm @ emb_norm.T).cpu().numpy()

    selected = [0]
    remaining_mask = np.ones(n, dtype=bool)
    remaining_mask[0] = False
    remaining_idx = np.arange(n)
    max_sim_to_selected = sim_matrix[0].copy()

    while len(selected) < top_k and remaining_mask.any():
        rem = remaining_idx[remaining_mask]
        rel = scores[rem]
        mmr_vals = lambda_param * rel - (1 - lambda_param) * max_sim_to_selected[rem]
        best_r = rem[int(np.argmax(mmr_vals))]

        selected.append(best_r)
        remaining_mask[best_r] = False
        rem = remaining_idx[remaining_mask]

        if len(rem) > 0:
            max_sim_to_selected[rem] = np.maximum(
                max_sim_to_selected[rem], sim_matrix[best_r, rem]
            )

    return [candidate_indices[i] for i in selected]
