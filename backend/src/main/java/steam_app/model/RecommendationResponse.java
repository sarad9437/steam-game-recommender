package steam_app.model;

import java.util.List;

public class RecommendationResponse {
    private List<GameRecommendation> recommendations;
    private int inputGamesFound;
    private int totalGamesInModel;

    public RecommendationResponse(List<GameRecommendation> recommendations,
                                  int inputGamesFound,
                                  int totalGamesInModel) {
        this.recommendations = recommendations;
        this.inputGamesFound = inputGamesFound;
        this.totalGamesInModel = totalGamesInModel;
    }

    public List<GameRecommendation> getRecommendations() { return recommendations; }
    public int getInputGamesFound() { return inputGamesFound; }
    public int getTotalGamesInModel() { return totalGamesInModel; }
}