package steam_app.client;

import steam_app.model.GameRecommendation;
import steam_app.model.RecommendationResponse;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

@Component
public class PythonApiClient {

    private final WebClient webClient;

    public PythonApiClient(@Value("${python.api.url}") String pythonApiUrl) {
        ExchangeStrategies strategies = ExchangeStrategies.builder()
                .codecs(codecs -> codecs
                        .defaultCodecs()
                        .maxInMemorySize(10 * 1024 * 1024))
                .build();

        this.webClient = WebClient.builder()
                .baseUrl(pythonApiUrl)
                .exchangeStrategies(strategies)
                .build();
    }

    public boolean isHealthy() {
        try {
            Map response = webClient.get()
                    .uri("/health")
                    .retrieve()
                    .bodyToMono(Map.class)
                    .block();
            return "ok".equals(response.get("status"));
        } catch (Exception e) {
            return false;
        }
    }

    @SuppressWarnings("unchecked")
    public List<Map<String, Object>> getAllGamesWithInfo() {
        Map response = webClient.get()
                .uri("/games")
                .retrieve()
                .bodyToMono(Map.class)
                .block();
        if (response == null || response.get("games") == null) {
            return java.util.Collections.emptyList();
        }
        return (List<Map<String, Object>>) response.get("games");
    }

    @SuppressWarnings("unchecked")
    public List<String> getAllGames() {
        List<Map<String, Object>> gamesWithInfo = getAllGamesWithInfo();
        return gamesWithInfo.stream()
                .map(g -> (String) g.get("name"))
                .collect(java.util.stream.Collectors.toList());
    }

    @SuppressWarnings("unchecked")
    public RecommendationResponse getRecommendations(
            List<String> likedGames, int topK,
            Double maxPrice, Integer minPositiveRatio) {

        java.util.Map<String, Object> requestBody = new java.util.HashMap<>();
        requestBody.put("liked_games", likedGames);
        requestBody.put("top_k", topK);
        if (maxPrice != null) requestBody.put("max_price", maxPrice);
        if (minPositiveRatio != null) requestBody.put("min_positive_ratio", minPositiveRatio);

        Map response = webClient.post()
                .uri("/recommend")
                .bodyValue(requestBody)
                .retrieve()
                .bodyToMono(Map.class)
                .block();

        if (response == null || response.get("recommendations") == null) {
            return new RecommendationResponse(new ArrayList<>(), 0, 0);
        }

        List<Map> rawRecs = (List<Map>) response.get("recommendations");
        List<GameRecommendation> recommendations = new ArrayList<>();

        for (Map rec : rawRecs) {
            GameRecommendation gr = new GameRecommendation();
            gr.setName((String) rec.get("name"));
            gr.setRating((String) rec.get("rating"));
            gr.setPositiveRatio((Integer) rec.get("positive_ratio"));
            gr.setPrice((String) rec.get("price"));
            gr.setScore(((Number) rec.get("score")).doubleValue());
            gr.setAppId(rec.get("app_id") != null ?
                    ((Number) rec.get("app_id")).intValue() : null);
            gr.setImageUrl((String) rec.get("image_url"));
            recommendations.add(gr);
        }

        return new RecommendationResponse(
                recommendations,
                (Integer) response.get("input_games_found"),
                (Integer) response.get("total_games_in_model")
        );
    }

    @SuppressWarnings("unchecked")
    public RecommendationResponse coldStartRecommend(List<String> likedGames, int topK, boolean shuffleRandom) {
        java.util.Map<String, Object> requestBody = new java.util.HashMap<>();
        requestBody.put("liked_games", likedGames);
        requestBody.put("top_k", topK);
        requestBody.put("shuffle_random", shuffleRandom);

        Map response = webClient.post()
                .uri("/cold-start/recommend")
                .bodyValue(requestBody)
                .retrieve()
                .bodyToMono(Map.class)
                .block();

        if (response == null || response.get("recommendations") == null) {
            return new RecommendationResponse(new ArrayList<>(), likedGames.size(), 0);
        }

        List<Map> rawRecs = (List<Map>) response.get("recommendations");
        List<GameRecommendation> recommendations = new ArrayList<>();

        for (Map rec : rawRecs) {
            GameRecommendation gr = new GameRecommendation();
            gr.setName((String) rec.get("name"));
            gr.setRating((String) rec.get("rating"));
            gr.setPositiveRatio((Integer) rec.get("positive_ratio"));
            gr.setPrice((String) rec.get("price"));
            gr.setScore(0.0);
            gr.setAppId(rec.get("app_id") != null ?
                    ((Number) rec.get("app_id")).intValue() : null);
            gr.setImageUrl((String) rec.get("image_url"));
            recommendations.add(gr);
        }

        return new RecommendationResponse(
                recommendations,
                likedGames.size(),
                (Integer) response.get("total_games_in_model")
        );
    }

    @SuppressWarnings("unchecked")
    public List<GameRecommendation> getGamesByNames(List<String> names) {
        java.util.Map<String, Object> requestBody = new java.util.HashMap<>();
        requestBody.put("names", names);

        Map response = webClient.post()
                .uri("/games/by-names")
                .bodyValue(requestBody)
                .retrieve()
                .bodyToMono(Map.class)
                .block();

        if (response == null || response.get("games") == null) {
            return new ArrayList<>();
        }

        List<Map> rawGames = (List<Map>) response.get("games");
        List<GameRecommendation> result = new ArrayList<>();

        for (Map g : rawGames) {
            GameRecommendation gr = new GameRecommendation();
            gr.setName((String) g.get("name"));
            gr.setRating((String) g.get("rating"));
            gr.setPositiveRatio(g.get("positive_ratio") != null ? ((Number) g.get("positive_ratio")).intValue() : 0);
            gr.setPrice((String) g.get("price"));
            gr.setScore(0.0);
            gr.setAppId(g.get("app_id") != null ? ((Number) g.get("app_id")).intValue() : null);
            gr.setImageUrl((String) g.get("image_url"));
            result.add(gr);
        }

        return result;
    }
}