package steam_app.controller;

import steam_app.dto.RegisterRequest;
import steam_app.exception.RegistrationException;
import steam_app.model.GameRecommendation;
import steam_app.model.PasswordResetToken;
import steam_app.model.RecommendationHistory;
import steam_app.model.User;
import steam_app.repository.PasswordResetTokenRepository;
import steam_app.repository.UserRepository;
import steam_app.repository.RecommendationHistoryRepository;
import steam_app.service.RecommenderService;
import steam_app.service.UserService;
import jakarta.validation.Valid;
import org.springframework.security.authentication.AnonymousAuthenticationToken;
import org.springframework.security.core.Authentication;
import org.springframework.security.web.csrf.CsrfToken;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.validation.BindingResult;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.servlet.mvc.support.RedirectAttributes;
import jakarta.servlet.http.HttpServletRequest;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

@Controller
public class AuthController {

    private final UserService userService;
    private final RecommendationHistoryRepository historyRepository;
    private final PasswordResetTokenRepository passwordResetTokenRepository;
    private final UserRepository userRepository;
    private final RecommenderService recommenderService;

    public AuthController(UserService userService,
                          RecommendationHistoryRepository historyRepository,
                          PasswordResetTokenRepository passwordResetTokenRepository,
                          UserRepository userRepository,
                          RecommenderService recommenderService) {
        this.userService = userService;
        this.historyRepository = historyRepository;
        this.passwordResetTokenRepository = passwordResetTokenRepository;
        this.userRepository = userRepository;
        this.recommenderService = recommenderService;
    }

    @GetMapping("/login")
    public String loginPage(
            @RequestParam(required = false) String error,
            @RequestParam(required = false) String logout,
            @RequestParam(required = false) String registered,
            Authentication authentication,
            Model model,
            HttpServletRequest request) {

        if (authentication != null && authentication.isAuthenticated()
                && !(authentication instanceof AnonymousAuthenticationToken)) {
            return "redirect:/app";
        }
        if (error != null)      model.addAttribute("error", error);
        if (logout != null)     model.addAttribute("logout", true);
        if (registered != null) model.addAttribute("registered", true);

        CsrfToken csrf = (CsrfToken) request.getAttribute(CsrfToken.class.getName());
        if (csrf != null) {
            csrf.getToken();
        }

        String googleId = System.getenv("GOOGLE_CLIENT_ID");
        model.addAttribute("isGoogleEnabled", googleId != null && !googleId.isBlank());

        String steamKey = System.getenv("STEAM_API_KEY");
        model.addAttribute("isSteamEnabled", steamKey != null && !steamKey.isBlank());

        return "auth/login";
    }

    @GetMapping("/register")
    public String registerPage(Authentication authentication, Model model,
                               @RequestParam(required = false) String error) {
        if (authentication != null && authentication.isAuthenticated()
                && !(authentication instanceof AnonymousAuthenticationToken)) {
            return "redirect:/app";
        }
        if ("rate_limited".equals(error)) {
            model.addAttribute("rateLimited", true);
        }
        model.addAttribute("registerRequest", new RegisterRequest());

        String googleId = System.getenv("GOOGLE_CLIENT_ID");
        model.addAttribute("isGoogleEnabled", googleId != null && !googleId.isBlank());

        String steamKey = System.getenv("STEAM_API_KEY");
        model.addAttribute("isSteamEnabled", steamKey != null && !steamKey.isBlank());

        return "auth/register";
    }

    @PostMapping("/register")
    public String registerUser(
            @Valid @ModelAttribute RegisterRequest registerRequest,
            BindingResult bindingResult,
            Authentication authentication,
            Model model,
            RedirectAttributes redirectAttributes) {

        if (authentication != null && authentication.isAuthenticated()
                && !(authentication instanceof AnonymousAuthenticationToken)) {
            return "redirect:/app";
        }

        if (bindingResult.hasErrors()) {
            return "auth/register";
        }
        try {
            userService.registerUser(registerRequest);
            redirectAttributes.addFlashAttribute("success", "Registracija uspešna! Prijavite se.");
            return "redirect:/login?registered=true";
        } catch (RegistrationException e) {
            if (e.isEmailTaken()) {
                model.addAttribute("emailError", "taken");
            }
            if (e.isUsernameTaken()) {
                model.addAttribute("usernameError", "taken");
            }
            return "auth/register";
        } catch (RuntimeException e) {
            model.addAttribute("error", e.getMessage());
            return "auth/register";
        }
    }

    @GetMapping("/forgot-password")
    public String forgotPasswordPage(Authentication authentication, Model model) {
        if (authentication != null && authentication.isAuthenticated()) {
            return "redirect:/app";
        }
        return "auth/forgot_password";
    }

    @PostMapping("/forgot-password")
    @ResponseBody
    public Map<String, Object> forgotPassword(@RequestParam String email) {
        Map<String, Object> response = new HashMap<>();
        userService.createPasswordResetToken(email);
        response.put("success", true);
        response.put("message", "If this email exists, a reset link has been sent.");
        return response;
    }

    @GetMapping("/reset-password")
    public String resetPasswordPage(@RequestParam String token, Model model) {
        Optional<PasswordResetToken> opt = passwordResetTokenRepository.findByToken(token);
        if (opt.isEmpty() || opt.get().isUsed() || opt.get().getExpiryDate().isBefore(LocalDateTime.now())) {
            model.addAttribute("error", "Invalid or expired reset token.");
            return "auth/forgot_password";
        }
        model.addAttribute("token", token);
        return "auth/reset_password";
    }

    @PostMapping("/reset-password")
    public String resetPassword(@RequestParam String token,
                                @RequestParam String password,
                                @RequestParam String confirmPassword,
                                RedirectAttributes redirectAttributes) {
        if (!password.equals(confirmPassword)) {
            redirectAttributes.addFlashAttribute("error", "Passwords do not match.");
            return "redirect:/reset-password?token=" + token;
        }
        String error = userService.resetPassword(token, password);
        if (error != null) {
            redirectAttributes.addFlashAttribute("error", error);
            return "redirect:/reset-password?token=" + token;
        }
        redirectAttributes.addFlashAttribute("success", "Password reset successful. Please log in.");
        return "redirect:/login";
    }

    @GetMapping("/welcome")
    public String welcome() {
        return "welcome";
    }

    @GetMapping("/landing")
    public String landing() {
        return "landing";
    }

    @GetMapping("/dashboard")
    public String dashboard(Authentication authentication,
                            HttpServletRequest request,
                            @RequestParam(required = false) String steam_linked,
                            @RequestParam(required = false) String steam_link_error) {
        if (authentication == null) {
            Boolean isSteamUser = (Boolean) request.getSession().getAttribute("isSteamUser");
            if (isSteamUser == null || !isSteamUser) {
                return "redirect:/login";
            }
        }

        String target = "/app";
        if (steam_linked != null) target += "?steam_linked=" + steam_linked;
        else if (steam_link_error != null) target += "?steam_link_error=" + steam_link_error;
        return "redirect:" + target;
    }

    @GetMapping("/history")
    public String history(Authentication authentication, Model model,
                          HttpServletRequest request) {
        if (authentication == null) return "redirect:/login";

        List<RecommendationHistory> history =
                historyRepository.findByUserEmailOrderByCreatedAtDesc(
                        authentication.getName()
                );
        model.addAttribute("history", history);

        model.addAttribute("completionist", history.size() >= 10);

        Boolean firstBloodDone = (Boolean) request.getSession().getAttribute("firstBloodDone");
        model.addAttribute("firstBlood", firstBloodDone != null && firstBloodDone);

        String steamUsername = (String) request.getSession().getAttribute("steamUsername");
        if (steamUsername == null) {
            User user = userRepository.findByEmail(authentication.getName()).orElse(null);
            if (user != null && user.getSteamUsername() != null) {
                steamUsername = user.getSteamUsername();
                request.getSession().setAttribute("steamUsername", steamUsername);
            }
        }
        model.addAttribute("steamUsername", steamUsername);

        return "history";
    }

    @GetMapping("/history/data")
    @ResponseBody
    public List<Map<String, Object>> historyData(
            Authentication authentication,
            @RequestParam(required = false) String search,
            @RequestParam(defaultValue = "desc") String sort,
            @RequestParam(required = false) String dateFrom,
            @RequestParam(required = false) String dateTo) {
        if (authentication == null) return List.of();

        String email = authentication.getName();
        List<RecommendationHistory> history;

        if (search != null && !search.isBlank()) {
            history = historyRepository.searchByInputGames(email, search.trim());
        } else if (dateFrom != null && !dateFrom.isBlank() && dateTo != null && !dateTo.isBlank()) {
            LocalDateTime from = LocalDateTime.parse(dateFrom + "T00:00:00");
            LocalDateTime to = LocalDateTime.parse(dateTo + "T23:59:59");
            history = historyRepository.findByUserEmailAndDateBetween(email, from, to);
        } else if ("asc".equalsIgnoreCase(sort)) {
            history = historyRepository.findByUserEmailOrderByCreatedAtAsc(email);
        } else {
            history = historyRepository.findByUserEmailOrderByCreatedAtDesc(email);
        }

        DateTimeFormatter fmt = DateTimeFormatter.ofPattern("dd.MM.yyyy HH:mm");
        List<Map<String, Object>> result = new ArrayList<>();
        for (RecommendationHistory h : history) {
            Map<String, Object> m = new HashMap<>();
            m.put("id", h.getId());
            m.put("createdAt", h.getCreatedAt() != null ? h.getCreatedAt().format(fmt) : "");
            m.put("dateISO", h.getCreatedAt() != null ? h.getCreatedAt().toString() : "");
            m.put("inputGames", h.getInputGames());
            m.put("recommendedGames", h.getRecommendedGames());
            m.put("recommendedCount", h.getRecommendedGames() != null ? h.getRecommendedGames().size() : 0);
            result.add(m);
        }
        return result;
    }

    @PostMapping("/history/delete/{id}")
    @ResponseBody
    public Map<String, Object> deleteHistoryItem(
            Authentication authentication,
            HttpServletRequest request,
            @PathVariable Long id) {
        Map<String, Object> response = new HashMap<>();
        if (authentication == null) {
            response.put("success", false);
            response.put("error", "Not authenticated");
            return response;
        }

        var opt = historyRepository.findById(id);
        if (opt.isEmpty()) {
            response.put("success", false);
            response.put("error", "History item not found");
            return response;
        }

        RecommendationHistory item = opt.get();
        if (!item.getUserEmail().equals(authentication.getName())) {
            response.put("success", false);
            response.put("error", "Unauthorized");
            return response;
        }

        historyRepository.delete(item);
        request.getSession().setAttribute("firstBloodDone", true);
        response.put("success", true);
        return response;
    }

    @PostMapping("/history/delete-all")
    @ResponseBody
    public Map<String, Object> deleteAllHistory(Authentication authentication) {
        Map<String, Object> response = new HashMap<>();
        if (authentication == null) {
            response.put("success", false);
            response.put("error", "Not authenticated");
            return response;
        }

        historyRepository.deleteByUserEmail(authentication.getName());
        response.put("success", true);
        return response;
    }

    @GetMapping("/history/{id}/view")
    public String viewHistoryItem(@PathVariable Long id,
                                  Authentication authentication,
                                  Model model) {
        if (authentication == null) return "redirect:/login";

        var opt = historyRepository.findById(id);
        if (opt.isEmpty()) return "redirect:/history";

        RecommendationHistory item = opt.get();
        if (!item.getUserEmail().equals(authentication.getName())) {
            return "redirect:/history";
        }

        List<GameRecommendation> recommendations =
                recommenderService.getGamesByNames(item.getRecommendedGames());

        model.addAttribute("recommendations", recommendations);
        model.addAttribute("likedGames", item.getInputGames());
        model.addAttribute("inputFound", item.getInputGames().size());
        model.addAttribute("topK", item.getRecommendedGames().size());
        model.addAttribute("maxPrice", null);
        model.addAttribute("minPositiveRatio", null);
        return "recommendations";
    }
}