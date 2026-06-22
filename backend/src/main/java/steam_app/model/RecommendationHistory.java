package steam_app.model;

import jakarta.persistence.*;
import java.time.LocalDateTime;
import java.util.List;
import java.util.Objects;

@Entity
@Table(name = "recommendation_history", indexes = {
    @Index(name = "idx_history_user_email", columnList = "user_email")
})
public class RecommendationHistory {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "user_email", nullable = false)
    private String userEmail;

    @ElementCollection
    @CollectionTable(name = "history_input_games",
            joinColumns = @JoinColumn(name = "history_id"))
    @Column(name = "game_name")
    private List<String> inputGames;

    @ElementCollection
    @CollectionTable(name = "history_recommended_games",
            joinColumns = @JoinColumn(name = "history_id"))
    @Column(name = "game_name")
    private List<String> recommendedGames;

    @Column(name = "created_at", nullable = false, updatable = false)
    private LocalDateTime createdAt;

    @PrePersist
    protected void onCreate() {
        if (createdAt == null) {
            createdAt = LocalDateTime.now();
        }
    }

    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }

    public String getUserEmail() { return userEmail; }
    public void setUserEmail(String userEmail) { this.userEmail = userEmail; }

    public List<String> getInputGames() { return inputGames; }
    public void setInputGames(List<String> inputGames) { this.inputGames = inputGames; }

    public List<String> getRecommendedGames() { return recommendedGames; }
    public void setRecommendedGames(List<String> recommendedGames) {
        this.recommendedGames = recommendedGames;
    }

    public LocalDateTime getCreatedAt() { return createdAt; }
    public void setCreatedAt(LocalDateTime createdAt) { this.createdAt = createdAt; }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (!(o instanceof RecommendationHistory that)) return false;
        return id != null && Objects.equals(id, that.id);
    }

    @Override
    public int hashCode() {
        return getClass().hashCode();
    }
}