package steam_app.client;

import steam_app.model.RecommendationResponse;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;

import java.lang.reflect.Field;
import java.util.List;
import java.util.Map;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.when;

@ExtendWith(MockitoExtension.class)
class PythonApiClientTest {

    @Mock
    private WebClient webClient;
    @Mock
    private WebClient.RequestHeadersUriSpec requestHeadersUriSpec;
    @Mock
    private WebClient.RequestBodyUriSpec requestBodyUriSpec;
    @Mock
    private WebClient.RequestBodySpec requestBodySpec;
    @Mock
    private WebClient.RequestHeadersSpec requestHeadersSpec;
    @Mock
    private WebClient.ResponseSpec responseSpec;

    private PythonApiClient client;

    @BeforeEach
    void setUp() throws Exception {
        client = new PythonApiClient("http://localhost:8080");
        Field field = PythonApiClient.class.getDeclaredField("webClient");
        field.setAccessible(true);
        field.set(client, webClient);
    }

    @Test
    void isHealthy_ReturnsTrue() {
        when(webClient.get()).thenReturn(requestHeadersUriSpec);
        when(requestHeadersUriSpec.uri("/health")).thenReturn(requestHeadersSpec);
        when(requestHeadersSpec.retrieve()).thenReturn(responseSpec);
        when(responseSpec.bodyToMono(Map.class)).thenReturn(Mono.just(Map.of("status", "ok")));

        assertThat(client.isHealthy()).isTrue();
    }

    @Test
    void isHealthy_Exception_ReturnsFalse() {
        when(webClient.get()).thenReturn(requestHeadersUriSpec);
        when(requestHeadersUriSpec.uri("/health")).thenReturn(requestHeadersSpec);
        when(requestHeadersSpec.retrieve()).thenReturn(responseSpec);
        when(responseSpec.bodyToMono(Map.class)).thenThrow(new RuntimeException("down"));

        assertThat(client.isHealthy()).isFalse();
    }

    @Test
    void getAllGames_ReturnsListOfGameNames() {
        List<Map<String, Object>> games = List.of(
                Map.of("name", "Half-Life 2"),
                Map.of("name", "Portal 2")
        );

        when(webClient.get()).thenReturn(requestHeadersUriSpec);
        when(requestHeadersUriSpec.uri("/games")).thenReturn(requestHeadersSpec);
        when(requestHeadersSpec.retrieve()).thenReturn(responseSpec);
        when(responseSpec.bodyToMono(Map.class)).thenReturn(Mono.just(Map.of("games", games)));

        List<String> result = client.getAllGames();

        assertThat(result).containsExactly("Half-Life 2", "Portal 2");
    }

    @Test
    void getRecommendations_ReturnsRecommendationResponse() {
        Map<String, Object> rec = Map.of(
                "name", "Portal 2",
                "rating", "Overwhelmingly Positive",
                "positive_ratio", 96,
                "price", "$9.99",
                "score", 0.97,
                "app_id", 620,
                "image_url", "http://example.com/portal2.jpg"
        );

        when(webClient.post()).thenReturn(requestBodyUriSpec);
        when(requestBodyUriSpec.uri("/recommend")).thenReturn(requestBodySpec);
        when(requestBodySpec.bodyValue(any())).thenReturn(requestHeadersSpec);
        when(requestHeadersSpec.retrieve()).thenReturn(responseSpec);
        when(responseSpec.bodyToMono(Map.class)).thenReturn(Mono.just(Map.of(
                "recommendations", List.of(rec),
                "input_games_found", 3,
                "total_games_in_model", 100
        )));

        RecommendationResponse result = client.getRecommendations(
                List.of("Portal"), 5, null, null);

        assertThat(result.getRecommendations()).hasSize(1);
        assertThat(result.getRecommendations().get(0).getName()).isEqualTo("Portal 2");
        assertThat(result.getInputGamesFound()).isEqualTo(3);
        assertThat(result.getTotalGamesInModel()).isEqualTo(100);
    }

    @Test
    void getRecommendations_WithFilters_PassesOptionalParams() {
        when(webClient.post()).thenReturn(requestBodyUriSpec);
        when(requestBodyUriSpec.uri("/recommend")).thenReturn(requestBodySpec);
        when(requestBodySpec.bodyValue(any())).thenReturn(requestHeadersSpec);
        when(requestHeadersSpec.retrieve()).thenReturn(responseSpec);
        when(responseSpec.bodyToMono(Map.class)).thenReturn(Mono.just(Map.of(
                "recommendations", List.of(),
                "input_games_found", 0,
                "total_games_in_model", 0
        )));

        RecommendationResponse result = client.getRecommendations(
                List.of("Portal"), 10, 29.99, 80);

        assertThat(result.getRecommendations()).isEmpty();
    }
}
