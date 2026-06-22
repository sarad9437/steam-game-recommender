package steam_app.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import steam_app.model.User;
import steam_app.repository.UserRepository;
import org.springframework.security.oauth2.client.userinfo.DefaultOAuth2UserService;
import org.springframework.security.oauth2.client.userinfo.OAuth2UserRequest;
import org.springframework.security.oauth2.core.OAuth2AuthenticationException;
import org.springframework.security.oauth2.core.user.DefaultOAuth2User;
import org.springframework.security.oauth2.core.user.OAuth2User;
import org.springframework.security.oauth2.core.user.OAuth2UserAuthority;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;
import java.util.Collections;
import java.util.Map;

@Service
@ConditionalOnProperty("GOOGLE_CLIENT_ID")
public class OAuth2UserService extends DefaultOAuth2UserService {

    private static final Logger log = LoggerFactory.getLogger(OAuth2UserService.class);

    private final UserRepository userRepository;

    public OAuth2UserService(UserRepository userRepository) {
        this.userRepository = userRepository;
    }

    @Override
    public OAuth2User loadUser(OAuth2UserRequest userRequest)
            throws OAuth2AuthenticationException {

        OAuth2User oAuth2User = super.loadUser(userRequest);
        Map<String, Object> attributes = oAuth2User.getAttributes();

        String email = (String) attributes.get("email");
        String name = (String) attributes.get("name");
        String googleId = (String) attributes.get("sub");
        String avatarUrl = (String) attributes.get("picture");

        if (email == null) {
            log.warn("Google account has no email: googleId={}, name={}", googleId, name);
            email = googleId + "@google-oauth.local";
        }

        final String userEmail = email;

        userRepository.findByGoogleId(googleId).orElseGet(() -> {
            return userRepository.findByEmail(userEmail).orElseGet(() -> {
                User newUser = new User();
                newUser.setGoogleId(googleId);
                newUser.setEmail(userEmail);
                newUser.setUsername(generateUsername(name));
                newUser.setAvatarUrl(avatarUrl);
                newUser.setAuthProvider(User.AuthProvider.GOOGLE);
                return userRepository.save(newUser);
            });
        });

        return new DefaultOAuth2User(
                Collections.singleton(new OAuth2UserAuthority(attributes)),
                attributes,
                "email"
        );
    }

    private String generateUsername(String name) {
        if (name == null) return "user_" + System.currentTimeMillis();
        String base = name.replaceAll("\\s+", "_").toLowerCase()
                .replaceAll("[^a-z0-9_]", "");
        if (base.isEmpty()) base = "user";

        String username = base;
        int counter = 1;
        while (userRepository.existsByUsername(username)) {
            username = base + "_" + counter++;
        }
        return username;
    }
}