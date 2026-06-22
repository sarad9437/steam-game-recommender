package steam_app.repository;

import steam_app.model.RecommendationHistory;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.query.Param;
import org.springframework.stereotype.Repository;
import org.springframework.transaction.annotation.Transactional;
import java.time.LocalDateTime;
import java.util.List;

@Repository
public interface RecommendationHistoryRepository
        extends JpaRepository<RecommendationHistory, Long> {

    List<RecommendationHistory> findByUserEmailOrderByCreatedAtDesc(String userEmail);

    List<RecommendationHistory> findByUserEmailOrderByCreatedAtAsc(String userEmail);

    @Query("SELECT DISTINCT h FROM RecommendationHistory h JOIN h.inputGames g WHERE h.userEmail = :email AND LOWER(g) LIKE LOWER(CONCAT('%', :query, '%')) ORDER BY h.createdAt DESC")
    List<RecommendationHistory> searchByInputGames(@Param("email") String email, @Param("query") String query);

    @Query("SELECT h FROM RecommendationHistory h WHERE h.userEmail = :email AND h.createdAt BETWEEN :from AND :to ORDER BY h.createdAt DESC")
    List<RecommendationHistory> findByUserEmailAndDateBetween(@Param("email") String email, @Param("from") LocalDateTime from, @Param("to") LocalDateTime to);

    @Transactional
    void deleteByUserEmail(String userEmail);

    long countByUserEmail(String userEmail);
}