package steam_app.controller;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import steam_app.client.SteamAuthClient;
import steam_app.model.GameRecommendation;
import steam_app.model.User;
import steam_app.repository.UserRepository;
import steam_app.service.UserService;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpSession;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.security.core.context.SecurityContext;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.security.web.context.HttpSessionSecurityContextRepository;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.RestTemplate;

import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.*;

@Controller
public class SteamAuthController {

    private static final Logger log = LoggerFactory.getLogger(SteamAuthController.class);
    private static final String STEAM_OPENID_NS = "http://specs.openid.net/auth/2.0";
    private static final String STEAM_OPENID_URL = "https://steamcommunity.com/openid/login";

    private final SteamAuthClient steamAuthClient;
    private final UserService userService;
    private final UserRepository userRepository;
    private final RestTemplate restTemplate;

    @Value("${steam.api.key:}")
    private String steamApiKey;

    @Value("${steam.base-url:http://localhost:8080}")
    private String baseUrl;

    public SteamAuthController(SteamAuthClient steamAuthClient,
                               UserService userService,
                               UserRepository userRepository) {
        this.steamAuthClient = steamAuthClient;
        this.userService = userService;
        this.userRepository = userRepository;
        this.restTemplate = new RestTemplate();
    }

    @GetMapping("/steam/login")
    public String steamLogin(HttpServletRequest request) {
        String callbackUrl = baseUrl + "/steam/callback";
        String realm = baseUrl;

        Map<String, String> params = new LinkedHashMap<>();
        params.put("openid.ns", STEAM_OPENID_NS);
        params.put("openid.mode", "checkid_setup");
        params.put("openid.return_to", callbackUrl);
        params.put("openid.realm", realm);
        params.put("openid.identity", "http://specs.openid.net/auth/2.0/identifier_select");
        params.put("openid.claimed_id", "http://specs.openid.net/auth/2.0/identifier_select");

        String queryString = params.entrySet().stream()
                .map(e -> urlEncode(e.getKey()) + "=" + urlEncode(e.getValue()))
                .reduce((a, b) -> a + "&" + b)
                .orElse("");

        return "redirect:" + STEAM_OPENID_URL + "?" + queryString;
    }

    @GetMapping("/steam/link")
    public String steamLink(Authentication authentication, HttpServletRequest request) {
        if (authentication == null || !authentication.isAuthenticated()) {
            return "redirect:/login";
        }
        String email = authentication.getName();
        request.getSession().setAttribute("linkingEmail", email);
        return steamLogin(request);
    }

    @GetMapping("/steam/callback")
    public String steamCallback(HttpServletRequest request) {
        HttpSession session = request.getSession();

        Map<String, String> openIdParams = new HashMap<>();
        for (String key : request.getParameterMap().keySet()) {
            openIdParams.put(key, request.getParameter(key));
        }

        if (openIdParams.isEmpty() || openIdParams.containsKey("openid.error")) {
            log.warn("Steam OpenID callback has errors: {}", openIdParams.get("openid.error"));
            return "redirect:/login?error=steam_auth_failed";
        }

        if (!verifySteamOpenId(openIdParams)) {
            log.warn("Steam OpenID verification failed for IP: {}", request.getRemoteAddr());
            return "redirect:/login?error=steam_auth_failed";
        }

        String claimedId = openIdParams.getOrDefault("openid.claimed_id", "");
        java.util.regex.Matcher matcher = java.util.regex.Pattern.compile("/(\\d+)$").matcher(claimedId);
        if (!matcher.find()) {
            log.warn("Cannot parse Steam ID from claimed_id: {}", claimedId);
            return "redirect:/login?error=steam_auth_failed";
        }

        String steamId = matcher.group(1);
        log.info("Steam login successful for Steam ID: {}", steamId);

        String linkingEmail = (String) session.getAttribute("linkingEmail");

        if (linkingEmail != null) {
            session.removeAttribute("linkingEmail");
            try {
                userService.linkSteamAccount(linkingEmail, steamId);
                User user = userRepository.findByEmail(linkingEmail).orElse(null);
                if (user != null) {
                    String steamDisplayName = fetchSteamDisplayName(steamId);
                    if (steamDisplayName != null) {
                        user.setSteamUsername(steamDisplayName);
                        userRepository.save(user);
                    }
                    session.setAttribute("isSteamUser", true);
                    session.setAttribute("steamId", steamId);
                    if (steamDisplayName != null) {
                        session.setAttribute("steamUsername", steamDisplayName);
                    }
                }
                return "redirect:/app?steam_linked=true";
            } catch (RuntimeException e) {
                return "redirect:/app?steam_link_error=" + urlEncode("Failed to link Steam account");
            }
        }

        User steamUser = userService.findOrCreateSteamUser(
                steamId, "steam_" + steamId.substring(steamId.length() - 6));

        String steamDisplayName = fetchSteamDisplayName(steamId);
        if (steamDisplayName != null) {
            steamUser.setSteamUsername(steamDisplayName);
            userRepository.save(steamUser);
        }

        UsernamePasswordAuthenticationToken auth = new UsernamePasswordAuthenticationToken(
                steamUser.getEmail(), null,
                List.of(new SimpleGrantedAuthority("ROLE_USER")));

        SecurityContext context = SecurityContextHolder.createEmptyContext();
        context.setAuthentication(auth);
        SecurityContextHolder.setContext(context);
        session.setAttribute(HttpSessionSecurityContextRepository.SPRING_SECURITY_CONTEXT_KEY, context);

        session.setAttribute("steamId", steamId);
        session.setAttribute("isSteamUser", true);
        if (steamDisplayName != null) {
            session.setAttribute("steamUsername", steamDisplayName);
        }

        return "redirect:/welcome";
    }

    private boolean verifySteamOpenId(Map<String, String> params) {
        try {
            Map<String, String> verifyParams = new HashMap<>(params);
            verifyParams.put("openid.mode", "check_authentication");

            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.APPLICATION_FORM_URLENCODED);

            MultiValueMap<String, String> form = new LinkedMultiValueMap<>();
            verifyParams.forEach(form::add);

            HttpEntity<MultiValueMap<String, String>> entity = new HttpEntity<>(form, headers);
            ResponseEntity<String> response = restTemplate.postForEntity(
                    STEAM_OPENID_URL, entity, String.class);

            String body = response.getBody();
            if (body == null) return false;

            return body.toLowerCase().replace(" ", "").contains("is_valid:true");
        } catch (Exception e) {
            log.error("Steam OpenID verification request failed: {}", e.getMessage());
            return false;
        }
    }

    private String urlEncode(String value) {
        return URLEncoder.encode(value, StandardCharsets.UTF_8);
    }

    @SuppressWarnings("unchecked")
    private String fetchSteamDisplayName(String steamId) {
        if (steamApiKey == null || steamApiKey.isBlank()) return null;
        try {
            String url = "https://api.steampowered.com/ISteamUser/GetPlayerSummaries/v2/"
                    + "?key=" + steamApiKey + "&steamids=" + steamId;
            ResponseEntity<Map> resp = restTemplate.getForEntity(url, Map.class);
            Map<String, Object> body = resp.getBody();
            if (body == null) return null;
            Map<String, Object> response = (Map<String, Object>) body.get("response");
            if (response == null) return null;
            java.util.List<Map<String, Object>> players =
                    (java.util.List<Map<String, Object>>) response.get("players");
            if (players == null || players.isEmpty()) return null;
            return (String) players.get(0).get("personaname");
        } catch (Exception e) {
            log.warn("Could not fetch Steam display name for {}: {}", steamId, e.getMessage());
            return null;
        }
    }

    @GetMapping("/steam/options")
    public String steamOptions() {
        return "redirect:/app";
    }

    @PostMapping("/steam/unlink")
    @ResponseBody
    public Map<String, Object> unlinkSteam(Authentication authentication,
                                           HttpServletRequest request) {
        Map<String, Object> response = new HashMap<>();
        if (authentication == null || !authentication.isAuthenticated()) {
            response.put("success", false);
            response.put("error", "Not authenticated");
            return response;
        }

        try {
            userService.unlinkSteamAccount(authentication.getName());
            HttpSession session = request.getSession();
            session.removeAttribute("steamId");
            session.removeAttribute("isSteamUser");
            session.removeAttribute("steamGames");
            session.removeAttribute("totalMatched");
            session.removeAttribute("totalSteamGames");
            response.put("success", true);
        } catch (Exception e) {
            response.put("success", false);
            response.put("error", e.getMessage());
        }
        return response;
    }

    @GetMapping("/steam/health")
    public ResponseEntity<Map<String, Object>> steamHealth() {
        Map<String, Object> res = new HashMap<>();
        res.put("healthy", true);
        res.put("steam", true);
        return ResponseEntity.ok(res);
    }

    @GetMapping("/steam/recommend")
    @SuppressWarnings("unchecked")
    public String steamRecommend(HttpServletRequest request, Model model) {
        String steamId = (String) request.getSession().getAttribute("steamId");

        if (steamId == null) {
            return "redirect:/steam/login";
        }

        Map<String, Object> response = steamAuthClient.recommendForSteamId(steamId);

        List<Map<String, Object>> rawRecs =
                (List<Map<String, Object>>) response.get("recommendations");

        List<GameRecommendation> recommendations = new ArrayList<>();

        if (rawRecs != null) {
            for (Map<String, Object> rec : rawRecs) {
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
        }

        List<String> matchedGameNames =
                (List<String>) response.get("matched_game_names");

        model.addAttribute("recommendations", recommendations);
        model.addAttribute("likedGames", matchedGameNames != null ? matchedGameNames : List.of());

        int matchedCount = matchedGameNames != null ? matchedGameNames.size() : 0;
        model.addAttribute("inputFound", matchedCount);
        model.addAttribute("topK", 10);
        model.addAttribute("maxPrice", null);
        model.addAttribute("minPositiveRatio", null);

        model.addAttribute("fullLibrary", matchedCount >= 50);
        model.addAttribute("firstQuest", false);
        model.addAttribute("speedrun", false);

        return "recommendations";
    }
}
