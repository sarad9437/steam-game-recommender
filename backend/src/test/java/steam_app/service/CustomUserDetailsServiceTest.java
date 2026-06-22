package steam_app.service;

import steam_app.model.User;
import steam_app.repository.UserRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.security.core.userdetails.UserDetails;
import org.springframework.security.core.userdetails.UsernameNotFoundException;

import java.util.Optional;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class CustomUserDetailsServiceTest {

    @Mock
    private UserRepository userRepository;

    private CustomUserDetailsService service;

    @BeforeEach
    void setUp() {
        service = new CustomUserDetailsService(userRepository);
    }

    @Test
    void loadUserByUsername_ExistingLocalUser_ReturnsUserDetails() {
        User user = new User();
        user.setEmail("test@test.com");
        user.setPassword("encoded-password");
        user.setAuthProvider(User.AuthProvider.LOCAL);

        when(userRepository.findByEmail("test@test.com")).thenReturn(Optional.of(user));

        UserDetails result = service.loadUserByUsername("test@test.com");

        assertThat(result.getUsername()).isEqualTo("test@test.com");
        assertThat(result.getPassword()).isEqualTo("encoded-password");
        assertThat(result.getAuthorities()).extracting("authority").contains("ROLE_USER");
    }

    @Test
    void loadUserByUsername_FindsByUsernameWhenEmailNotFound() {
        User user = new User();
        user.setEmail("found@test.com");
        user.setUsername("founduser");
        user.setPassword("pass");
        user.setAuthProvider(User.AuthProvider.LOCAL);

        when(userRepository.findByEmail("founduser")).thenReturn(Optional.empty());
        when(userRepository.findByUsername("founduser")).thenReturn(Optional.of(user));

        UserDetails result = service.loadUserByUsername("founduser");

        assertThat(result.getUsername()).isEqualTo("found@test.com");
    }

    @Test
    void loadUserByUsername_UnknownUser_ThrowsUsernameNotFoundException() {
        when(userRepository.findByEmail("unknown")).thenReturn(Optional.empty());
        when(userRepository.findByUsername("unknown")).thenReturn(Optional.empty());

        assertThrows(UsernameNotFoundException.class,
                () -> service.loadUserByUsername("unknown"));
    }

    @Test
    void loadUserByUsername_NonLocalProvider_ThrowsUsernameNotFoundException() {
        User user = new User();
        user.setEmail("steam@user.com");
        user.setAuthProvider(User.AuthProvider.STEAM);

        when(userRepository.findByEmail("steam@user.com")).thenReturn(Optional.of(user));

        UsernameNotFoundException ex = assertThrows(UsernameNotFoundException.class,
                () -> service.loadUserByUsername("steam@user.com"));

        assertThat(ex.getMessage()).contains("STEAM");
    }

    @Test
    void loadUserByUsername_GoogleProvider_ThrowsUsernameNotFoundException() {
        User user = new User();
        user.setEmail("google@user.com");
        user.setAuthProvider(User.AuthProvider.GOOGLE);

        when(userRepository.findByEmail("google@user.com")).thenReturn(Optional.of(user));

        UsernameNotFoundException ex = assertThrows(UsernameNotFoundException.class,
                () -> service.loadUserByUsername("google@user.com"));

        assertThat(ex.getMessage()).contains("GOOGLE");
    }
}
