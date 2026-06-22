import json
import logging
import os
import pickle
import random as _random
import re
import sys
import threading
from functools import wraps
from time import time
from typing import Any, Dict, List, Optional, Tuple

from log_config import setup_logging

setup_logging()

import numpy as np
import pandas as pd
import requests
import torch
from flask import Flask, jsonify, redirect, request
from urllib.parse import urlencode as _urlencode
from dotenv import load_dotenv

sys.path.append(os.path.dirname(__file__))
from model import SteamVAE, CheckpointSchema
from data_utils import normalize_vector
from cold_start import load_title_embeddings, title_indices_from_liked

load_dotenv()

log = logging.getLogger(__name__)

app = Flask(__name__)

_secret = os.environ.get("FLASK_SECRET_KEY")
if not _secret:
    log.warning("FLASK_SECRET_KEY not set! Sessions reset on every restart.")
    _secret = os.urandom(32)
app.secret_key = _secret

_STEAM_OPENID_URL = "https://steamcommunity.com/openid/login"
_STEAM_API_URL = "https://api.steampowered.com"
_STEAM_CDN_HEADER = "https://cdn.cloudflare.steamstatic.com/steam/apps/{app_id}/header.jpg"

STEAM_API_KEY = os.environ.get("STEAM_API_KEY", "")
BASE_URL = os.environ.get("BASE_URL", "http://localhost:5000")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(_THIS_DIR, "..", "saved_models"))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(_THIS_DIR, "..", "data"))

if not STEAM_API_KEY:
    log.warning("STEAM_API_KEY not set! /steam/recommend will not work.")

_SCORE_POS_MULTIPLIER = 2.0
_SCORE_CAP = 10.0


class _RateLimiter:
    def is_allowed(self, key: str, max_requests: int, window_seconds: int) -> bool:
        raise NotImplementedError


class _InMemoryRateLimiter(_RateLimiter):
    def __init__(self):
        self._store: Dict[str, List[float]] = {}
        self._lock = threading.Lock()

    def is_allowed(self, key: str, max_requests: int, window_seconds: int) -> bool:
        now = time()
        window_start = now - window_seconds

        with self._lock:
            if len(self._store) > 10_000:
                stale_keys = [k for k, ts in self._store.items()
                              if not any(t > window_start for t in ts)]
                for k in stale_keys:
                    del self._store[k]

            timestamps = [t for t in self._store.get(key, []) if t > window_start]

            if len(timestamps) >= max_requests:
                return False

            timestamps.append(now)
            self._store[key] = timestamps
            return True


class _RedisRateLimiter(_RateLimiter):
    def __init__(self, redis_url: str):
        self._r = None
        try:
            import redis as _redis
            self._r = _redis.from_url(redis_url, decode_responses=True, socket_timeout=0.5)
            self._r.ping()
            log.info("Redis rate limiter active: %s", redis_url)
        except Exception as exc:
            log.warning("Redis unavailable (%s) вЂ” fallback to in-memory.", exc)

    def is_allowed(self, key: str, max_requests: int, window_seconds: int) -> bool:
        if self._r is None:
            return True
        try:
            now = time()
            rkey = f"rl:{key}"
            pipe = self._r.pipeline()
            pipe.zremrangebyscore(rkey, 0, now - window_seconds)
            pipe.zadd(rkey, {str(now): now})
            pipe.zcard(rkey)
            pipe.expire(rkey, window_seconds + 1)
            results = pipe.execute()
            return int(results[2]) <= max_requests
        except Exception as exc:
            log.warning("Redis error: %s вЂ” fail-open.", exc)
            return True


_REDIS_URL = os.environ.get("REDIS_URL", "")
_rate_limiter: _RateLimiter = (
    _RedisRateLimiter(_REDIS_URL) if _REDIS_URL else _InMemoryRateLimiter()
)
log.info("Rate limiter: %s", "Redis" if _REDIS_URL else "in-memory")


def _rate_limit(max_requests: int = 10, window_seconds: int = 60):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            if app.testing or app.debug:
                return f(*args, **kwargs)
            client_ip = (request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
                         or request.remote_addr or "unknown")
            if not _rate_limiter.is_allowed(client_ip, max_requests, window_seconds):
                log.warning("Rate limit exceeded for IP: %s", client_ip)
                return jsonify({"error": "Rate limit exceeded.", "retry_after": window_seconds}), 429
            return f(*args, **kwargs)
        return wrapper
    return decorator


def _detect_cold_start_from_state_dict(state_dict: dict) -> tuple:
    """Detect cold-start config from checkpoint state dict keys.
    Returns (has_cold_start, has_ensemble_gate, title_emb_dim_or_None)."""
    state_keys = list(state_dict.keys())
    has_cs = any("cold_start_proj" in k for k in state_keys)
    has_eg = any("ensemble_gate" in k for k in state_keys)
    ted = None
    if has_cs and "cold_start_proj.proj.weight" in state_dict:
        ted = state_dict["cold_start_proj.proj.weight"].shape[1]
    return has_cs, has_eg, ted


def _load_artifacts(model_dir: str) -> Tuple:
    cs_path = os.path.join(model_dir, "autoencoder_coldstart.pt")
    model_path = os.path.join(model_dir, "autoencoder.pt")
    if os.path.exists(cs_path):
        model_path = cs_path
    elif not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    log.info("Loading model from: %s", model_path)
    ckpt: CheckpointSchema = torch.load(model_path, map_location="cpu", weights_only=True)

    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("Unrecognized checkpoint format.")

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
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    log.info("Model loaded: num_games=%s, latent_dim=%d, hidden_dims=%s, cold_start=%s",
             f"{ckpt['num_games']:,}", ckpt["latent_dim"], ckpt.get("hidden_dims", [1024]), has_cs)

    def _load_pkl(filename: str) -> Any:
        path = os.path.join(model_dir, filename)
        with open(path, "rb") as f:
            return pickle.load(f)

    game_list = _load_pkl("game_list.pkl")
    app_id_list = _load_pkl("app_id_list.pkl")

    ckpt_num_games = ckpt["num_games"]
    catalog_size = len(game_list)
    if ckpt_num_games != catalog_size:
        raise ValueError(
            f"Inconsistency: checkpoint num_games={ckpt_num_games:,} "
            f"!= game_list length={catalog_size:,}."
        )

    app_id_to_idx: Dict[int, int] = {
        int(app_id): idx for idx, app_id in enumerate(app_id_list)
    }
    title_embeddings = load_title_embeddings(model_dir)
    if title_embeddings is not None:
        title_emb_tensor = torch.tensor(title_embeddings, dtype=torch.float32)
        log.info("Cold-start artifacts: %d games with %d-dim title embeddings",
                 len(game_list), title_embeddings.shape[1])
    else:
        title_emb_tensor = None
        log.warning("Cold-start unavailable: no title embeddings found. Run preprocessing first.")
    metadata_path = os.path.join(model_dir, "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            md = json.load(f)
        ckpt_ver = ckpt.get("metadata", {}).get("dataset_version")
        disk_ver = md.get("dataset_version")
        if ckpt_ver and disk_ver and ckpt_ver != disk_ver:
            log.warning(
                "Dataset version mismatch! Checkpoint: %s, metadata.json: %s. "
                "Consider rerunning preprocessing.",
                ckpt_ver, disk_ver,
            )

    log.info("Artifacts loaded. Games: %s", f"{len(game_list):,}")
    return model, game_list, app_id_list, app_id_to_idx, title_emb_tensor


def _load_games_df(data_dir: str) -> pd.DataFrame:
    games_path = os.path.join(data_dir, "games.csv")
    if not os.path.exists(games_path):
        log.warning("games.csv not found: %s", games_path)
        return pd.DataFrame()
    df = pd.read_csv(games_path)
    return df.set_index("app_id")


_MODEL_LOADED = False
MODEL = GAME_LIST = APP_ID_LIST = APP_ID_TO_IDX = GAMES_CSV = None
GAME_TO_IDX: Dict[str, int] = {}
IDX_TO_APP_ID: Dict[int, int] = {}
TITLE_EMB = None


def _ensure_model_loaded():
    global MODEL, GAME_LIST, APP_ID_LIST, APP_ID_TO_IDX, GAMES_CSV, GAME_TO_IDX, IDX_TO_APP_ID, TITLE_EMB, _MODEL_LOADED
    if _MODEL_LOADED:
        return
    _MODEL_LOADED = True
    try:
        MODEL, GAME_LIST, APP_ID_LIST, APP_ID_TO_IDX, TITLE_EMB = _load_artifacts(MODEL_DIR)
        GAMES_CSV = _load_games_df(DATA_DIR)
        GAME_TO_IDX = {game: idx for idx, game in enumerate(GAME_LIST)}
        IDX_TO_APP_ID = {idx: int(app_id) for idx, app_id in enumerate(APP_ID_LIST)}
    except (FileNotFoundError, ValueError) as e:
        log.error("Error loading: %s", e)
        log.error("Server starting without model вЂ” only /health endpoint works.")


def _model_ready() -> bool:
    _ensure_model_loaded()
    return MODEL is not None and GAME_LIST is not None


def _get_game_info(app_id: int) -> Dict[str, Any]:
    if GAMES_CSV is None or GAMES_CSV.empty or app_id not in GAMES_CSV.index:
        return {"rating": "N/A", "positive_ratio": 0, "price": "N/A", "price_raw": 0.0}

    game = GAMES_CSV.loc[app_id]
    rating_emoji = {
        "Overwhelmingly Positive": "Overwhelmingly Positive",
        "Very Positive": "Very Positive",
        "Mostly Positive": "Mostly Positive",
        "Mixed": "Mixed",
        "Mostly Negative": "Mostly Negative",
        "Very Negative": "Very Negative",
        "Overwhelmingly Negative": "Overwhelmingly Negative",
    }
    rating = str(game.get("rating", "N/A"))
    price = float(game.get("price_final", 0) or 0)
    pos_ratio = int(game.get("positive_ratio", 0) or 0)

    return {
        "rating": rating_emoji.get(rating, rating),
        "positive_ratio": pos_ratio,
        "price": "Free" if price == 0 else f"${price:.2f}",
        "price_raw": price,
    }


def _build_user_vector_from_titles(liked_games: List[str]) -> Tuple[np.ndarray, List[int], List[str]]:
    user_vector: np.ndarray = np.zeros(len(GAME_LIST), dtype=np.float32)
    played_indices: List[int] = []
    not_found: List[str] = []

    default_score = float(np.log1p(1.0) * _SCORE_POS_MULTIPLIER)

    for game in liked_games:
        if not isinstance(game, str):
            continue
        idx = GAME_TO_IDX.get(game)
        if idx is not None:
            user_vector[idx] = default_score
            played_indices.append(idx)
        else:
            not_found.append(game)

    user_vector = normalize_vector(user_vector)
    return user_vector, played_indices, not_found


def _build_user_vector_from_steam(steam_games: List[Dict]) -> Tuple[np.ndarray, List[int], List[str]]:
    user_vector: np.ndarray = np.zeros(len(GAME_LIST), dtype=np.float32)
    played_indices: List[int] = []
    matched_games: List[str] = []

    for steam_game in steam_games:
        app_id = steam_game.get("appid") or steam_game.get("app_id")
        playtime_hours = steam_game.get("playtime_forever", 0) / 60.0

        if app_id is None:
            continue

        idx = APP_ID_TO_IDX.get(int(app_id))
        if idx is None:
            continue

        score = float(min(np.log1p(playtime_hours) * _SCORE_POS_MULTIPLIER, _SCORE_CAP))
        user_vector[idx] = score
        played_indices.append(idx)
        matched_games.append(GAME_LIST[idx])

    user_vector = normalize_vector(user_vector)
    return user_vector, played_indices, matched_games


def _get_scores(user_vector: np.ndarray) -> np.ndarray:
    input_tensor = torch.FloatTensor(user_vector).unsqueeze(0)
    with torch.no_grad():
        return MODEL.get_scores(input_tensor).numpy()


def _recommendations_from_vector(
    user_vector: np.ndarray,
    played_indices: List[int],
    top_k: int = 10,
    max_price: Optional[float] = None,
    min_positive_ratio: int = 0,
) -> List[Dict[str, Any]]:
    scores = _get_scores(user_vector)
    scores[played_indices] = -np.inf

    sorted_indices = np.argsort(scores)[::-1]
    recommendations = []

    for idx in sorted_indices:
        if len(recommendations) >= top_k:
            break
        if not np.isfinite(scores[idx]):
            continue

        app_id = IDX_TO_APP_ID.get(int(idx))
        game_info = _get_game_info(app_id) if app_id else {}

        if max_price is not None:
            price_raw = game_info.get("price_raw", 0.0)
            if price_raw > max_price and price_raw > 0:
                continue

        if game_info.get("positive_ratio", 0) < min_positive_ratio:
            continue

        recommendations.append({
            "name": GAME_LIST[idx],
            "app_id": app_id,
            "image_url": _STEAM_CDN_HEADER.format(app_id=app_id) if app_id else None,
            "rating": game_info.get("rating", "N/A"),
            "positive_ratio": game_info.get("positive_ratio", 0),
            "price": game_info.get("price", "N/A"),
            "score": float(scores[idx]),
        })

    played_set = set(played_indices)
    for r in recommendations:
        ri = GAME_TO_IDX.get(r["name"])
        assert ri is None or ri not in played_set, f"BUG: Recommended already-played game: {r['name']}"

    return recommendations


def _verify_steam_openid(params: Dict[str, str]) -> bool:
    verify_params = {**params, "openid.mode": "check_authentication"}
    try:
        response = requests.post(
            _STEAM_OPENID_URL,
            data=verify_params,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=10,
        )
        return "is_valid:true" in response.text.lower().replace(" ", "")
    except requests.RequestException as e:
        log.error("Steam OpenID verification failed: %s", e)
        return False


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found.", "status": 404}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed.", "status": 405}), 405


@app.errorhandler(500)
def internal_error(e):
    log.error("Internal server error: %s", e)
    return jsonify({"error": "Internal server error.", "status": 500}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if _model_ready() else "degraded",
        "model": "loaded" if _model_ready() else "not loaded",
        "num_games": len(GAME_LIST) if GAME_LIST else 0,
        "cold_start": "ready" if TITLE_EMB is not None else "unavailable",
        "rate_limiter": "redis" if _REDIS_URL else "in-memory",
        "steam_api": "configured" if STEAM_API_KEY else "not configured",
    })


@app.route("/games", methods=["GET"])
def get_games():
    if not _model_ready():
        return jsonify({"error": "Model not loaded."}), 503

    try:
        limit = min(int(request.args.get("limit", len(GAME_LIST))), 10_000)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "Invalid query parameters."}), 400

    games = []
    for idx in range(offset, min(offset + limit, len(GAME_LIST))):
        app_id = IDX_TO_APP_ID.get(idx)
        games.append({
            "name": GAME_LIST[idx],
            "app_id": app_id,
            "image_url": _STEAM_CDN_HEADER.format(app_id=app_id) if app_id else None,
        })

    return jsonify({"games": games, "total": len(GAME_LIST), "offset": offset, "limit": limit})


@app.route("/games/by-names", methods=["POST"])
def get_games_by_names():
    if not _model_ready():
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(silent=True)
    if data is None or "names" not in data:
        return jsonify({"error": "Missing 'names' field."}), 400

    names = data["names"]
    if not isinstance(names, list):
        return jsonify({"error": "'names' must be a list."}), 400

    name_to_idx = {name: idx for idx, name in enumerate(GAME_LIST)}
    results = []
    for name in names:
        idx = name_to_idx.get(name)
        if idx is None:
            results.append({"name": name, "app_id": None, "image_url": None,
                            "rating": "N/A", "positive_ratio": 0, "price": "N/A"})
            continue
        app_id = IDX_TO_APP_ID.get(idx)
        game_info = _get_game_info(app_id) if app_id else {}
        results.append({
            "name": name,
            "app_id": app_id,
            "image_url": _STEAM_CDN_HEADER.format(app_id=app_id) if app_id else None,
            "rating": game_info.get("rating", "N/A"),
            "positive_ratio": game_info.get("positive_ratio", 0),
            "price": game_info.get("price", "N/A"),
        })

    return jsonify({"games": results})


@app.route("/recommend", methods=["POST"])
@_rate_limit(max_requests=20, window_seconds=60)
def recommend():
    if not _model_ready():
        return jsonify({"error": "Model not loaded."}), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    if "liked_games" not in data:
        return jsonify({"error": "Missing 'liked_games' field."}), 400

    liked_games = data.get("liked_games", [])
    if not isinstance(liked_games, list):
        return jsonify({"error": "'liked_games' must be a list."}), 400
    if len(liked_games) > 500:
        return jsonify({"error": "'liked_games' cannot exceed 500 games."}), 400

    top_k = min(int(data.get("top_k", 10)), 50)
    max_price = data.get("max_price", None)
    min_positive_ratio = int(data.get("min_positive_ratio", 0))

    if max_price is not None:
        try:
            max_price = float(max_price)
            if max_price < 0:
                return jsonify({"error": "max_price cannot be negative."}), 400
        except (TypeError, ValueError):
            return jsonify({"error": "max_price must be a number."}), 400

    user_vector, played_indices, not_found = _build_user_vector_from_titles(liked_games)

    if not played_indices:
        return jsonify({"error": "No games found in model.", "not_found": not_found[:10]}), 400

    if len(played_indices) < 3:
        log.warning("/recommend: only %d games found вЂ” recommendations may be unreliable.", len(played_indices))

    recommendations = _recommendations_from_vector(user_vector, played_indices, top_k, max_price, min_positive_ratio)

    response: Dict[str, Any] = {
        "recommendations": recommendations,
        "input_games_found": len(played_indices),
        "total_games_in_model": len(GAME_LIST),
    }
    if not_found:
        response["games_not_found"] = not_found[:10]

    return jsonify(response)


@app.route("/cold-start/recommend", methods=["POST"])
@_rate_limit(max_requests=10, window_seconds=60)
def cold_start():
    """Cold-start / zero-shot recommendations.

    Three modes:
      1. liked_games = []          в†’ zero-shot: mean of all title embeddings
      2. liked_games has matches   в†’ standard cold-start: seed from liked games
      3. liked_games has no matchesв†’ same as zero-shot (falls through gracefully)
    Uses game title embeddings -> VAE projection -> MMR diversification.
    """
    if not _model_ready():
        return jsonify({"error": "Model not loaded."}), 503
    if TITLE_EMB is None:
        return jsonify({"error": "Cold-start unavailable. Run preprocessing first."}), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400
    if "liked_games" not in data:
        return jsonify({"error": "Missing 'liked_games' field."}), 400

    liked_games = data.get("liked_games", [])
    if not isinstance(liked_games, list):
        return jsonify({"error": "'liked_games' must be a list."}), 400
    if len(liked_games) > 100:
        return jsonify({"error": "'liked_games' cannot exceed 100 games."}), 400

    top_k = min(int(data.get("top_k", 10)), 50)
    shuffle_random = data.get("shuffle_random", False)
    if shuffle_random:
        all_indices = list(range(len(GAME_LIST)))
        recommended_indices = _random.sample(all_indices, min(top_k, len(all_indices)))
        recommendations = []
        for idx in recommended_indices:
            app_id = IDX_TO_APP_ID.get(int(idx))
            game_info = _get_game_info(app_id) if app_id else {}
            recommendations.append({
                "name": GAME_LIST[idx] if idx < len(GAME_LIST) else "Unknown",
                "app_id": app_id,
                "image_url": _STEAM_CDN_HEADER.format(app_id=app_id) if app_id else None,
                "rating": game_info.get("rating", "N/A"),
                "positive_ratio": game_info.get("positive_ratio", 0),
                "price": game_info.get("price", "N/A"),
            })
        return jsonify({
            "recommendations": recommendations,
            "total_games_in_model": len(GAME_LIST),
            "mode": "random",
        })

    random_seed = data.get("random_seed", None)
    if random_seed is not None:
        random_seed = int(random_seed)

    if liked_games:
        found_indices, not_found = title_indices_from_liked(liked_games, GAME_LIST)
    else:
        found_indices, not_found = [], []
    is_zero_shot = not bool(found_indices)

    if is_zero_shot:
        recommended_indices = MODEL.zero_shot_recommend(
            TITLE_EMB, top_k=top_k, random_seed=random_seed,
        )
    else:
        recommended_indices = MODEL.cold_start_recommend(
            TITLE_EMB, found_indices, top_k=top_k,
        )

    recommendations = []
    for idx in recommended_indices:
        app_id = IDX_TO_APP_ID.get(int(idx))
        game_info = _get_game_info(app_id) if app_id else {}
        recommendations.append({
            "name": GAME_LIST[idx] if idx < len(GAME_LIST) else "Unknown",
            "app_id": app_id,
            "image_url": _STEAM_CDN_HEADER.format(app_id=app_id) if app_id else None,
            "rating": game_info.get("rating", "N/A"),
            "positive_ratio": game_info.get("positive_ratio", 0),
            "price": game_info.get("price", "N/A"),
        })

    response = {
        "recommendations": recommendations,
        "total_games_in_model": len(GAME_LIST),
        "zero_shot": is_zero_shot,
    }
    if not is_zero_shot and not_found:
        response["games_not_found"] = not_found[:10]

    return jsonify(response)


@app.route("/steam/recommend", methods=["POST"])
@_rate_limit(max_requests=10, window_seconds=60)
def steam_recommend():
    if not _model_ready():
        return jsonify({"error": "Model not loaded."}), 503
    if not STEAM_API_KEY:
        return jsonify({"error": "Steam API key not configured."}), 503

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    steam_id = str(data.get("steam_id", "")).strip()
    if not steam_id or not steam_id.isdigit():
        return jsonify({"error": "Missing or invalid 'steam_id'."}), 400

    top_k = min(int(data.get("top_k", 10)), 50)

    try:
        response = requests.get(
            f"{_STEAM_API_URL}/IPlayerService/GetOwnedGames/v1/",
            params={
                "key": STEAM_API_KEY,
                "steamid": steam_id,
                "include_appinfo": True,
                "include_played_free_games": True,
            },
            timeout=10,
        )
        response.raise_for_status()
        games_data = response.json()
    except requests.Timeout:
        return jsonify({"error": "Steam API timeout."}), 504
    except requests.HTTPError as e:
        return jsonify({"error": f"Steam API error: {e}"}), 502
    except Exception as e:
        log.error("Steam API unexpected error: %s", e)
        return jsonify({"error": "Error contacting Steam API."}), 502

    if "response" not in games_data or "games" not in games_data.get("response", {}):
        return jsonify({"error": "Cannot fetch games. Check that Steam profile is public."}), 400

    steam_games = games_data["response"]["games"]
    user_vector, played_indices, matched_games = _build_user_vector_from_steam(steam_games)

    if not played_indices:
        return jsonify({"error": "No games from Steam profile found in model.", "total_steam_games": len(steam_games)}), 400

    if len(played_indices) < 3:
        log.warning("/steam/recommend: only %d games in model of %d Steam games вЂ” recommendations may be unreliable.",
                     len(played_indices), len(steam_games))

    recommendations = _recommendations_from_vector(user_vector, played_indices, top_k)

    return jsonify({
        "recommendations": recommendations,
        "matched_games": len(matched_games),
        "total_steam_games": len(steam_games),
        "matched_game_names": matched_games,
    })


@app.route("/steam/login")
def steam_login():
    params = {
        "openid.ns": "http://specs.openid.net/auth/2.0",
        "openid.mode": "checkid_setup",
        "openid.return_to": f"{BASE_URL}/steam/callback",
        "openid.realm": BASE_URL,
        "openid.identity": "http://specs.openid.net/auth/2.0/identifier_select",
        "openid.claimed_id": "http://specs.openid.net/auth/2.0/identifier_select",
    }
    return redirect(f"{_STEAM_OPENID_URL}?{_urlencode(params)}")


@app.route("/steam/callback")
def steam_callback():
    if not _model_ready():
        return jsonify({"error": "Model not loaded."}), 503
    if not STEAM_API_KEY:
        return jsonify({"error": "Steam API key not configured."}), 503

    params = dict(request.args)
    if not _verify_steam_openid(params):
        log.warning("Steam OpenID verification failed for IP: %s", request.remote_addr)
        return jsonify({"error": "Steam authentication failed."}), 401

    claimed_id = request.args.get("openid.claimed_id", "")
    match = re.search(r"/(\d+)$", claimed_id)
    if not match:
        return jsonify({"error": "Cannot parse Steam ID."}), 400

    steam_id = match.group(1)
    log.info("Steam login successful for Steam ID: %s", steam_id)

    java_backend_url = os.environ.get("JAVA_BACKEND_URL", "http://localhost:8080")
    return redirect(f"{java_backend_url}/steam/callback?steam_id={steam_id}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ultimate Steam Rec API")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.debug:
        log.warning("Debug mode ON вЂ” NEVER use in production!")

    app.run(host=args.host, port=args.port, debug=args.debug)
