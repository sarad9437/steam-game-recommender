package steam_app.service;

import steam_app.client.PythonApiClient;
import steam_app.model.GameRecommendation;
import steam_app.model.RecommendationResponse;
import org.springframework.stereotype.Service;
import java.util.List;

@Service
public class RecommenderService {

    private final PythonApiClient pythonApiClient;

    public RecommenderService(PythonApiClient pythonApiClient) {
        this.pythonApiClient = pythonApiClient;
    }

    public List<String> getAllGames() {
        return pythonApiClient.getAllGames();
    }

    public RecommendationResponse getRecommendations(
            List<String> likedGames, int topK,
            Double maxPrice, Integer minPositiveRatio) {

        if (likedGames == null || likedGames.isEmpty()) {
            throw new IllegalArgumentException("Morate odabrati bar jednu igricu!");
        }

        if (topK < 1 || topK > 20) {
            topK = 10;
        }

        return pythonApiClient.getRecommendations(
                likedGames, topK, maxPrice, minPositiveRatio
        );
    }
    public List<java.util.Map<String, Object>> getAllGamesWithInfo() {
        return pythonApiClient.getAllGamesWithInfo();
    }
    public RecommendationResponse coldStartRecommend(List<String> likedGames, int topK, boolean shuffleRandom) {
        if (likedGames == null) {
            likedGames = List.of();
        }
        if (topK < 1 || topK > 50) {
            topK = 10;
        }
        return pythonApiClient.coldStartRecommend(likedGames, topK, shuffleRandom);
    }

    public List<GameRecommendation> getGamesByNames(List<String> names) {
        return pythonApiClient.getGamesByNames(names);
    }

    public boolean isPythonServiceHealthy() {
        return pythonApiClient.isHealthy();
    }
}