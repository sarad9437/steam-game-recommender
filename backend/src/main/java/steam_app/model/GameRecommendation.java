package steam_app.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

@JsonIgnoreProperties(ignoreUnknown = true)
public class GameRecommendation {

    private String name;
    private String rating;
    private int positiveRatio;
    private String price;
    private double score;
    private Integer appId;
    private String imageUrl;

    public GameRecommendation() {}

    public GameRecommendation(String name, String rating, int positiveRatio,
                               String price, double score, Integer appId,
                               String imageUrl) {
        this.name = name;
        this.rating = rating;
        this.positiveRatio = positiveRatio;
        this.price = price;
        this.score = score;
        this.appId = appId;
        this.imageUrl = imageUrl;
    }

    public String getName() { return name; }
    public void setName(String name) { this.name = name; }
    public String getRating() { return rating; }
    public void setRating(String rating) { this.rating = rating; }
    public int getPositiveRatio() { return positiveRatio; }
    public void setPositiveRatio(int positiveRatio) { this.positiveRatio = positiveRatio; }
    public String getPrice() { return price; }
    public void setPrice(String price) { this.price = price; }
    public double getScore() { return score; }
    public void setScore(double score) { this.score = score; }
    public Integer getAppId() { return appId; }
    public void setAppId(Integer appId) { this.appId = appId; }
    public String getImageUrl() { return imageUrl; }
    public void setImageUrl(String imageUrl) { this.imageUrl = imageUrl; }
}