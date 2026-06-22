package steam_app.model;

import com.fasterxml.jackson.annotation.JsonIgnore;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.time.LocalDateTime;

import static org.assertj.core.api.Assertions.assertThat;

class UserTest {

    @Test
    void prePersist_SetsCreatedAt() throws Exception {
        User user = new User();
        assertThat(user.getCreatedAt()).isNull();

        Method onCreate = User.class.getDeclaredMethod("onCreate");
        onCreate.setAccessible(true);
        onCreate.invoke(user);

        assertThat(user.getCreatedAt()).isNotNull();
    }

    @Test
    void prePersist_DoesNotOverwriteExistingCreatedAt() throws Exception {
        User user = new User();
        LocalDateTime fixed = LocalDateTime.of(2020, 1, 1, 0, 0);
        user.setCreatedAt(fixed);

        Method onCreate = User.class.getDeclaredMethod("onCreate");
        onCreate.setAccessible(true);
        onCreate.invoke(user);

        assertThat(user.getCreatedAt()).isEqualTo(fixed);
    }

    @Test
    void equals_SameId_ReturnsTrue() {
        User user1 = new User();
        user1.setId(1L);
        User user2 = new User();
        user2.setId(1L);

        assertThat(user1).isEqualTo(user2);
        assertThat(user1.hashCode()).isEqualTo(user2.hashCode());
    }

    @Test
    void equals_DifferentId_ReturnsFalse() {
        User user1 = new User();
        user1.setId(1L);
        User user2 = new User();
        user2.setId(2L);

        assertThat(user1).isNotEqualTo(user2);
    }

    @Test
    void equals_NullId_ReturnsFalse() {
        User user1 = new User();
        User user2 = new User();

        assertThat(user1).isNotEqualTo(user2);
    }

    @Test
    void equals_SameInstance_ReturnsTrue() {
        User user = new User();
        assertThat(user).isEqualTo(user);
    }

    @Test
    void equals_DifferentType_ReturnsFalse() {
        User user = new User();
        assertThat(user).isNotEqualTo("string");
    }

    @Test
    void passwordField_HasJsonIgnore() throws Exception {
        Field passwordField = User.class.getDeclaredField("password");
        JsonIgnore annotation = passwordField.getAnnotation(JsonIgnore.class);

        assertThat(annotation).isNotNull();
    }

    @Test
    void settersAndGetters() {
        User user = new User();
        user.setId(42L);
        user.setUsername("testuser");
        user.setEmail("test@example.com");
        user.setPassword("secret");
        user.setSteamId("steam123");
        user.setGoogleId("google456");
        user.setAvatarUrl("http://avatar.url");
        user.setAuthProvider(User.AuthProvider.GOOGLE);
        user.setSteamUsername("steamuser");

        assertThat(user.getId()).isEqualTo(42L);
        assertThat(user.getUsername()).isEqualTo("testuser");
        assertThat(user.getEmail()).isEqualTo("test@example.com");
        assertThat(user.getPassword()).isEqualTo("secret");
        assertThat(user.getSteamId()).isEqualTo("steam123");
        assertThat(user.getSteamUsername()).isEqualTo("steamuser");
        assertThat(user.getGoogleId()).isEqualTo("google456");
        assertThat(user.getAvatarUrl()).isEqualTo("http://avatar.url");
        assertThat(user.getAuthProvider()).isEqualTo(User.AuthProvider.GOOGLE);
    }

    @Test
    void savedGames_InitiallyEmpty() {
        User user = new User();
        assertThat(user.getSavedGames()).isEmpty();
    }

    @Test
    void toString_ContainsFields() {
        User user = new User();
        user.setId(1L);
        user.setUsername("alice");
        user.setEmail("alice@test.com");
        user.setAuthProvider(User.AuthProvider.LOCAL);

        String str = user.toString();
        assertThat(str).contains("1", "alice", "alice@test.com", "LOCAL");
    }

    @Test
    void defaultAuthProviderIsLocal() {
        User user = new User();
        assertThat(user.getAuthProvider()).isEqualTo(User.AuthProvider.LOCAL);
    }

}
