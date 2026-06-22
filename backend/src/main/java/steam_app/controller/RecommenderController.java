package steam_app.controller;

import steam_app.model.GameRecommendation;
import steam_app.model.RecommendationHistory;
import steam_app.model.RecommendationResponse;
import steam_app.model.User;
import steam_app.repository.RecommendationHistoryRepository;
import steam_app.repository.UserRepository;
import steam_app.service.RecommenderService;

import jakarta.servlet.http.HttpServletRequest;
import org.springframework.security.authentication.AnonymousAuthenticationToken;
import org.springframework.security.core.Authentication;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.*;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

@Controller
public class RecommenderController {

    private final RecommenderService recommenderService;
    private final RecommendationHistoryRepository historyRepository;
    private final UserRepository userRepository;

    public RecommenderController(RecommenderService recommenderService,
                                 RecommendationHistoryRepository historyRepository,
                                 UserRepository userRepository) {
        this.recommenderService = recommenderService;
        this.historyRepository = historyRepository;
        this.userRepository = userRepository;
    }

    @GetMapping("/")
    public String index() {
        return "redirect:/landing";
    }

    @GetMapping("/app")
    public String app(Model model, Authentication authentication,
                      HttpServletRequest request,
                      @RequestParam(required = false) String steam_linked,
                      @RequestParam(required = false) String steam_link_error) {

        if (authentication == null || !authentication.isAuthenticated()
                || authentication instanceof AnonymousAuthenticationToken) {
            return "redirect:/login";
        }

        if (steam_linked != null) model.addAttribute("steamLinked", true);
        if (steam_link_error != null) model.addAttribute("steamLinkError", steam_link_error);

        List<String> games = recommenderService.getAllGames();
        boolean serviceHealthy = recommenderService.isPythonServiceHealthy();

        model.addAttribute("games", games);
        model.addAttribute("serviceHealthy", serviceHealthy);
        model.addAttribute("totalGames", games.size());

        List<java.util.Map<String, Object>> gamesWithInfo =
                recommenderService.getAllGamesWithInfo();

        model.addAttribute("gamesWithInfo", gamesWithInfo);

        addDashboardData(model, authentication, request);

        return "index";
    }

    @GetMapping("/recommendations")
    public String recommendations(
            @RequestParam List<String> likedGames,
            @RequestParam(defaultValue = "10") int topK,
            @RequestParam(required = false) Double maxPrice,
            @RequestParam(required = false) Integer minPositiveRatio,
            Authentication authentication,
            Model model) {

        long startTime = System.currentTimeMillis();

        RecommendationResponse response =
                recommenderService.getRecommendations(
                        likedGames,
                        topK,
                        maxPrice,
                        minPositiveRatio
                );

        long elapsed = System.currentTimeMillis() - startTime;

        boolean firstQuest = false;
        if (authentication != null && authentication.isAuthenticated()) {
            String email = authentication.getName();
            long historyCount = historyRepository.countByUserEmail(email);

            RecommendationHistory history = new RecommendationHistory();
            history.setUserEmail(email);
            history.setInputGames(likedGames);
            history.setRecommendedGames(
                    response.getRecommendations()
                            .stream()
                            .map(GameRecommendation::getName)
                            .collect(Collectors.toList())
            );
            historyRepository.save(history);

            firstQuest = historyCount == 0;
        }

        model.addAttribute("recommendations", response.getRecommendations());
        model.addAttribute("likedGames", likedGames);
        model.addAttribute("inputFound", response.getInputGamesFound());
        model.addAttribute("topK", topK);
        model.addAttribute("maxPrice", maxPrice);
        model.addAttribute("minPositiveRatio", minPositiveRatio);

        model.addAttribute("firstQuest", firstQuest);
        model.addAttribute("speedrun", elapsed < 2000);

        return "recommendations";
    }

    @GetMapping("/cold-start")
    public String coldStartRecommend(
            @RequestParam(defaultValue = "10") int topK,
            @RequestParam(defaultValue = "false") boolean shuffle,
            Authentication authentication,
            HttpServletRequest request,
            Model model) {

        try {
            RecommendationResponse response =
                    recommenderService.coldStartRecommend(List.of(), topK, shuffle);

            model.addAttribute("recommendations", response.getRecommendations());
            model.addAttribute("totalGamesInModel", response.getTotalGamesInModel());
            model.addAttribute("isZeroShot", true);

            Integer coldStartCount = (Integer) request.getSession().getAttribute("coldStartCount");
            coldStartCount = (coldStartCount == null ? 0 : coldStartCount) + 1;
            request.getSession().setAttribute("coldStartCount", coldStartCount);
            model.addAttribute("wanderer", coldStartCount >= 3);
        } catch (Exception e) {
            model.addAttribute("error", "Could not get recommendations. Make sure the ML engine is running.");
            model.addAttribute("isZeroShot", true);
        }

        return "cold_start_results";
    }

    private void addDashboardData(Model model, Authentication authentication,
                                   HttpServletRequest request) {
        String email = authentication.getName();
        Boolean isSteamUser = (Boolean) request.getSession().getAttribute("isSteamUser");
        boolean steamSession = isSteamUser != null && isSteamUser;
        model.addAttribute("isSteamUser", steamSession);

        boolean hasSteamLink = false;
        String steamUsername = (String) request.getSession().getAttribute("steamUsername");
        User user = userRepository.findByEmail(email).orElse(null);
        if (user != null) {
            hasSteamLink = user.getSteamId() != null && !user.getSteamId().isBlank();
            if (hasSteamLink && !steamSession) {
                request.getSession().setAttribute("steamId", user.getSteamId());
                request.getSession().setAttribute("isSteamUser", true);
            }
            if (steamUsername == null && user.getSteamUsername() != null) {
                steamUsername = user.getSteamUsername();
                request.getSession().setAttribute("steamUsername", steamUsername);
            }

            int savedCount = user.getSavedGames() != null ? user.getSavedGames().size() : 0;
            model.addAttribute("collector", savedCount >= 20);

            java.time.LocalDateTime lastLogin = user.getCreatedAt();
            java.time.LocalDateTime sevenDaysAgo = java.time.LocalDateTime.now().minusDays(7);
            boolean loyalAdventurer = lastLogin != null && lastLogin.isBefore(sevenDaysAgo);
            model.addAttribute("loyalAdventurer", loyalAdventurer);
        } else {
            model.addAttribute("collector", false);
            model.addAttribute("loyalAdventurer", false);
        }
        model.addAttribute("hasSteamLink", hasSteamLink);
        model.addAttribute("steamUsername", steamUsername);

        List<RecommendationHistory> history = historyRepository
                .findByUserEmailOrderByCreatedAtDesc(email);
        model.addAttribute("historyCount", history.size());

        List<Map<String, Object>> recentItems = new ArrayList<>();
        List<RecommendationHistory> sub = history.size() > 3 ? history.subList(0, 3) : history;
        DateTimeFormatter fmt = DateTimeFormatter.ofPattern("MMM d, yyyy");
        for (RecommendationHistory h : sub) {
            Map<String, Object> m = new HashMap<>();
            m.put("date", h.getCreatedAt() != null ? h.getCreatedAt().format(fmt) : "");
            m.put("inputGames", String.join(", ", h.getInputGames()));
            m.put("count", h.getRecommendedGames() != null ? h.getRecommendedGames().size() : 0);
            recentItems.add(m);
        }
        model.addAttribute("recentHistory", recentItems);
    }
}