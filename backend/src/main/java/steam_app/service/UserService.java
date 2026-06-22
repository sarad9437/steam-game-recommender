package steam_app.service;

import steam_app.dto.RegisterRequest;
import steam_app.model.PasswordResetToken;
import steam_app.model.User;
import steam_app.repository.PasswordResetTokenRepository;
import steam_app.repository.UserRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Service;
import steam_app.exception.RegistrationException;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.Optional;
import java.util.UUID;

@Service
public class UserService {

    private static final Logger log = LoggerFactory.getLogger(UserService.class);

    private final UserRepository userRepository;
    private final PasswordResetTokenRepository tokenRepository;
    private final PasswordEncoder passwordEncoder;
    private final MailService mailService;

    public UserService(UserRepository userRepository,
                       PasswordResetTokenRepository tokenRepository,
                       PasswordEncoder passwordEncoder,
                       MailService mailService) {
        this.userRepository = userRepository;
        this.tokenRepository = tokenRepository;
        this.passwordEncoder = passwordEncoder;
        this.mailService = mailService;
    }

    public User registerUser(RegisterRequest request) {

        boolean emailTaken = userRepository.existsByEmail(request.getEmail());
        boolean usernameTaken = userRepository.existsByUsername(request.getUsername());

        if (emailTaken || usernameTaken) {
            throw new RegistrationException(emailTaken, usernameTaken);
        }

        if (!request.getPassword().equals(request.getConfirmPassword())) {
            throw new RuntimeException("Lozinke se ne poklapaju!");
        }

        User user = new User();
        user.setUsername(request.getUsername());
        user.setEmail(request.getEmail());
        user.setPassword(passwordEncoder.encode(request.getPassword()));
        user.setAuthProvider(User.AuthProvider.LOCAL);

        return userRepository.save(user);
    }

    public Optional<User> findByEmail(String email) {
        return userRepository.findByEmail(email);
    }

    public Optional<User> findBySteamId(String steamId) {
        return userRepository.findBySteamId(steamId);
    }

    public User saveUser(User user) {
        return userRepository.save(user);
    }

    @Transactional
    public void linkSteamAccount(String email, String steamId) {
        User user = userRepository.findByEmail(email)
                .orElseThrow(() -> new RuntimeException("User not found with email: " + email));
        if (user.getSteamId() != null && user.getSteamId().equals(steamId)) {
            return;
        }
        if (userRepository.findBySteamId(steamId).isPresent()) {
            throw new RuntimeException("This Steam account is already linked to another user.");
        }
        user.setSteamId(steamId);
        userRepository.save(user);
    }

    @Transactional
    public void unlinkSteamAccount(String email) {
        User user = userRepository.findByEmail(email)
                .orElseThrow(() -> new RuntimeException("User not found with email: " + email));
        user.setSteamId(null);
        userRepository.save(user);
    }

    public User findOrCreateSteamUser(String steamId, String username) {
        return userRepository.findBySteamId(steamId)
                .orElseGet(() -> {
                    User newUser = new User();
                    newUser.setSteamId(steamId);
                    newUser.setUsername(username + "_steam");
                    newUser.setEmail(steamId + "@steam.placeholder");
                    newUser.setAuthProvider(User.AuthProvider.STEAM);
                    return userRepository.save(newUser);
                });
    }

    @Transactional
    public String createPasswordResetToken(String email) {
        User user = userRepository.findByEmail(email).orElse(null);
        if (user == null || user.getAuthProvider() != User.AuthProvider.LOCAL) {
            return null;
        }

        tokenRepository.invalidateAllForEmail(email);

        String token = UUID.randomUUID().toString();
        PasswordResetToken resetToken = new PasswordResetToken(
                token, email, LocalDateTime.now().plusHours(24)
        );
        tokenRepository.save(resetToken);

        log.info("Password reset token generated for {}", email);

        try {
            mailService.sendPasswordResetEmail(email, getBaseUrl() + "/reset-password?token=" + token);
        } catch (Exception e) {
            log.warn("Mail service unavailable, token logged to console for: {}", email);
        }

        return token;
    }

    @Transactional
    public String resetPassword(String token, String newPassword) {
        PasswordResetToken resetToken = tokenRepository.findByToken(token).orElse(null);
        if (resetToken == null) {
            return "Invalid reset link.";
        }
        if (resetToken.isUsed()) {
            return "This reset link has already been used.";
        }
        if (resetToken.isExpired()) {
            return "This reset link has expired.";
        }
        if (newPassword == null || newPassword.length() < 6) {
            return "Password must be at least 6 characters.";
        }

        User user = userRepository.findByEmail(resetToken.getUserEmail()).orElse(null);
        if (user == null) {
            return "User not found.";
        }

        user.setPassword(passwordEncoder.encode(newPassword));
        userRepository.save(user);

        resetToken.setUsed(true);
        tokenRepository.save(resetToken);

        return null;
    }

    private String getBaseUrl() {
        String base = System.getenv("BASE_URL");
        return base != null ? base : "http://localhost:8080";
    }
}