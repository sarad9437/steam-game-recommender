import sys
sys.path.insert(0, ".")

import pytest
import app as _m

_m._ensure_model_loaded()


class TestHealthEndpoint:
    @pytest.fixture(autouse=True)
    def setup(self):
        _m.app.testing = True

    def test_health_returns_200(self):
        resp = _m.app.test_client().get("/health")
        assert resp.status_code == 200

    def test_health_contains_all_fields(self):
        resp = _m.app.test_client().get("/health")
        data = resp.get_json()
        assert "status" in data
        assert "model" in data
        assert "num_games" in data
        assert "cold_start" in data
        assert "rate_limiter" in data
        assert "steam_api" in data

    def test_health_field_types(self):
        resp = _m.app.test_client().get("/health")
        data = resp.get_json()
        assert isinstance(data.get("num_games"), int)
        assert data.get("rate_limiter") in ("redis", "in-memory")
        assert data.get("status") in ("ok", "degraded")
        assert data.get("cold_start") in ("ready", "unavailable")
        assert data.get("model") in ("loaded", "not loaded")
        assert data.get("steam_api") in ("configured", "not configured")

    def test_health_num_games_matches_global(self):
        resp = _m.app.test_client().get("/health")
        data = resp.get_json()
        if _m.GAME_LIST is not None:
            assert data.get("num_games") == len(_m.GAME_LIST)

    def test_health_model_status_reflects_load_state(self):
        if _m.MODEL is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/health")
        data = resp.get_json()
        assert data.get("model") == "loaded"


class TestGamesEndpoint:
    @pytest.fixture(autouse=True)
    def setup(self):
        _m.app.testing = True

    def test_games_returns_200_or_503(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games")
        assert resp.status_code in (200, 503)

    def test_games_returns_list_with_total(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games")
        data = resp.get_json()
        assert "games" in data
        assert "total" in data
        assert isinstance(data["games"], list)
        assert data["total"] == len(_m.GAME_LIST)

    def test_games_item_structure(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games")
        data = resp.get_json()
        if data["games"]:
            game = data["games"][0]
            assert "name" in game
            assert "app_id" in game
            assert "image_url" in game
            assert isinstance(game["name"], str)
            if game["app_id"] is not None:
                assert isinstance(game["app_id"], int)
            if game["image_url"] is not None:
                assert isinstance(game["image_url"], str)

    def test_games_pagination_limit_and_offset(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games?limit=5&offset=10")
        data = resp.get_json()
        assert len(data["games"]) <= 5
        assert data["offset"] == 10
        assert data["limit"] == 5

    def test_games_pagination_offset_zero(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games?limit=3&offset=0")
        data = resp.get_json()
        assert len(data["games"]) <= 3
        assert data["offset"] == 0

    def test_games_total_matches_game_list_length(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games")
        data = resp.get_json()
        assert data["total"] == len(_m.GAME_LIST)

    def test_games_default_limit_full_list(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = _m.app.test_client().get("/games")
        data = resp.get_json()
        assert len(data["games"]) <= len(_m.GAME_LIST)
        assert data["total"] == len(_m.GAME_LIST)


class TestRecommendEndpoint:
    @pytest.fixture(autouse=True)
    def setup(self):
        _m.app.testing = True

    def _recommend(self, liked_games, top_k=5, **overrides):
        body = {"liked_games": liked_games, "top_k": top_k}
        body.update(overrides)
        resp = _m.app.test_client().post("/recommend", json=body)
        if resp.status_code == 503:
            pytest.skip("Model not loaded")
        return resp

    def test_recommend_with_known_games_returns_200(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        assert resp.status_code == 200

    def test_recommend_response_has_required_fields(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        assert "recommendations" in data
        assert "input_games_found" in data
        assert "total_games_in_model" in data
        assert isinstance(data["input_games_found"], int)
        assert isinstance(data["total_games_in_model"], int)

    def test_recommend_input_games_found_count(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        assert data["input_games_found"] == 3

    def test_recommend_total_games_in_model(self):
        if _m.GAME_LIST is None:
            pytest.skip("Model not loaded")
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        assert data["total_games_in_model"] == len(_m.GAME_LIST)

    def test_recommend_returns_non_empty_list(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        assert len(data["recommendations"]) > 0

    def test_recommend_each_item_has_all_fields(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert "name" in rec
            assert "app_id" in rec
            assert "score" in rec
            assert "price" in rec
            assert "rating" in rec
            assert "positive_ratio" in rec
            assert "image_url" in rec

    def test_recommend_score_is_float(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert isinstance(rec["score"], float)

    def test_recommend_app_id_is_int_or_none(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert rec["app_id"] is None or isinstance(rec["app_id"], int)

    def test_recommend_positive_ratio_is_int(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert isinstance(rec["positive_ratio"], int)

    def test_recommend_price_is_string(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert isinstance(rec["price"], str)

    def test_recommend_rating_is_string(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert isinstance(rec["rating"], str)

    def test_recommend_image_url_is_string_or_none(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert rec["image_url"] is None or isinstance(rec["image_url"], str)

    def test_recommend_name_is_string(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert isinstance(rec["name"], str)

    def test_recommend_top_k_respected(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"], top_k=3)
        data = resp.get_json()
        assert len(data["recommendations"]) <= 3

    def test_recommend_deterministic(self):
        body = {"liked_games": ["Portal 2", "Half-Life 2", "Team Fortress 2"], "top_k": 5}
        client = _m.app.test_client()
        resp1 = client.post("/recommend", json=body)
        if resp1.status_code == 503:
            pytest.skip("Model not loaded")
        resp2 = client.post("/recommend", json=body)
        assert resp1.get_json() == resp2.get_json()

    def test_recommend_does_not_return_input_games(self):
        liked = ["Portal 2", "Half-Life 2", "Team Fortress 2"]
        resp = self._recommend(liked)
        data = resp.get_json()
        rec_names = [r["name"] for r in data["recommendations"]]
        for game in liked:
            assert game not in rec_names

    def test_recommend_reports_games_not_found(self):
        resp = self._recommend(["Portal 2", "Nonexistent Game XYZ"])
        data = resp.get_json()
        assert "games_not_found" in data
        assert "Nonexistent Game XYZ" in data["games_not_found"]

    def test_recommend_schema_matches_java_client(self):
        resp = self._recommend(["Portal 2", "Half-Life 2"])
        data = resp.get_json()
        assert isinstance(data.get("recommendations"), list)
        assert isinstance(data.get("input_games_found"), int)
        assert isinstance(data.get("total_games_in_model"), int)
        for rec in data["recommendations"]:
            assert isinstance(rec.get("name"), str)
            assert isinstance(rec.get("rating"), str)
            assert isinstance(rec.get("positive_ratio"), int)
            assert isinstance(rec.get("price"), str)
            assert isinstance(rec.get("score"), float)
            assert rec.get("app_id") is None or isinstance(rec["app_id"], int)
            assert rec.get("image_url") is None or isinstance(rec["image_url"], str)

    def test_recommend_with_max_price_filter(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"], max_price=0.0)
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert rec["price"] == "Free" or rec["price"] == "N/A"

    def test_recommend_with_min_positive_ratio_filter(self):
        resp = self._recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"], min_positive_ratio=50)
        data = resp.get_json()
        if data.get("recommendations"):
            for rec in data["recommendations"]:
                assert rec["positive_ratio"] >= 50


class TestColdStartEndpoint:
    @pytest.fixture(autouse=True)
    def setup(self):
        _m.app.testing = True

    def _cs_recommend(self, liked_games, top_k=5, **overrides):
        body = {"liked_games": liked_games, "top_k": top_k}
        body.update(overrides)
        resp = _m.app.test_client().post("/cold-start/recommend", json=body)
        if resp.status_code == 503:
            pytest.skip("Cold-start or model not available")
        return resp

    def test_cold_start_with_known_games(self):
        resp = self._cs_recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        assert resp.status_code == 200
        data = resp.get_json()
        assert "recommendations" in data
        assert "total_games_in_model" in data
        assert len(data["recommendations"]) > 0

    def test_cold_start_items_have_all_fields(self):
        resp = self._cs_recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert "name" in rec
            assert "app_id" in rec
            assert "price" in rec
            assert "rating" in rec
            assert "positive_ratio" in rec
            assert "image_url" in rec

    def test_cold_start_omits_score_field(self):
        resp = self._cs_recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            assert "score" not in rec

    def test_cold_start_deterministic(self):
        body = {"liked_games": ["Portal 2", "Half-Life 2", "Team Fortress 2"], "top_k": 5}
        client = _m.app.test_client()
        resp1 = client.post("/cold-start/recommend", json=body)
        if resp1.status_code == 503:
            pytest.skip("Cold-start or model not available")
        resp2 = client.post("/cold-start/recommend", json=body)
        assert resp1.get_json() == resp2.get_json()

    def test_cold_start_excludes_liked_games(self):
        liked = ["Portal 2", "Half-Life 2", "Team Fortress 2"]
        resp = self._cs_recommend(liked)
        data = resp.get_json()
        rec_names = [r["name"] for r in data["recommendations"]]
        for game in liked:
            assert game not in rec_names

    def test_cold_start_app_id_is_int_or_none(self):
        resp = self._cs_recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        for rec in data["recommendations"]:
            if rec["app_id"] is not None:
                assert isinstance(rec["app_id"], int)

    def test_cold_start_games_not_found(self):
        resp = self._cs_recommend(["Portal 2", "Fake Game 99999"])
        data = resp.get_json()
        if "games_not_found" in data:
            assert "Fake Game 99999" in data["games_not_found"]

    def test_cold_start_top_k_respected(self):
        resp = self._cs_recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"], top_k=2)
        data = resp.get_json()
        assert len(data["recommendations"]) <= 2

    def test_cold_start_field_types(self):
        resp = self._cs_recommend(["Portal 2", "Half-Life 2", "Team Fortress 2"])
        data = resp.get_json()
        assert isinstance(data["total_games_in_model"], int)
        for rec in data["recommendations"]:
            assert isinstance(rec["name"], str)
            assert isinstance(rec["rating"], str)
            assert isinstance(rec["positive_ratio"], int)
            assert isinstance(rec["price"], str)


class TestRecommendEndpointErrors:
    @pytest.fixture(autouse=True)
    def setup(self):
        _m.app.testing = True
        if _m.MODEL is None:
            pytest.skip("Model not loaded")

    def _post(self, endpoint="/recommend", body=None):
        if body is None:
            body = {"liked_games": ["Portal 2"]}
        return _m.app.test_client().post(endpoint, json=body)

    def test_empty_liked_games_returns_400(self):
        resp = self._post(body={"liked_games": []})
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_missing_liked_games_field_returns_400(self):
        resp = self._post(body={"top_k": 5})
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_liked_games_not_a_list_returns_400(self):
        resp = self._post(body={"liked_games": "Portal 2"})
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_too_many_games_exceeds_500_returns_400(self):
        resp = self._post(body={"liked_games": [f"Game {i}" for i in range(501)]})
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_invalid_json_body_returns_400(self):
        resp = _m.app.test_client().post("/recommend", data="not valid json", content_type="application/json")
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_no_matching_games_returns_400_with_not_found(self):
        resp = self._post(body={"liked_games": ["Totally Fake Game 12345"]})
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data
        assert "not_found" in data

    def test_cold_start_too_many_games_exceeds_100_returns_400(self):
        resp = _m.app.test_client().post("/cold-start/recommend", json={"liked_games": [f"Game {i}" for i in range(101)]})
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_cold_start_missing_liked_games_returns_400(self):
        resp = _m.app.test_client().post("/cold-start/recommend", json={"top_k": 5})
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_cold_start_invalid_json_returns_400(self):
        resp = _m.app.test_client().post("/cold-start/recommend", data="broken", content_type="application/json")
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_steam_recommend_missing_api_key_returns_503(self):
        resp = _m.app.test_client().post("/steam/recommend", json={"steam_id": "76561197960287930"})
        assert resp.status_code in (503, 400)
        assert "error" in resp.get_json()

    def test_steam_recommend_missing_steam_id_returns_400(self):
        resp = _m.app.test_client().post("/steam/recommend", json={})
        assert resp.status_code in (400, 503)
        assert "error" in resp.get_json()

    def test_steam_recommend_invalid_steam_id_returns_400(self):
        resp = _m.app.test_client().post("/steam/recommend", json={"steam_id": "not_a_number"})
        assert resp.status_code in (400, 503)
        assert "error" in resp.get_json()

    def test_negative_max_price_returns_400(self):
        resp = self._post(body={"liked_games": ["Portal 2"], "max_price": -1.0})
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data

    def test_nonexistent_route_returns_404(self):
        resp = _m.app.test_client().get("/nonexistent")
        assert resp.status_code == 404
        data = resp.get_json()
        assert "error" in data
        assert data.get("status") == 404

    def test_wrong_method_returns_405(self):
        resp = _m.app.test_client().post("/health")
        assert resp.status_code == 405
        data = resp.get_json()
        assert "error" in data
        assert data.get("status") == 405
