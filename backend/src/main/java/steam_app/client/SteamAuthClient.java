package steam_app.client;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;
import java.util.Map;

@Component
public class SteamAuthClient {

    private final WebClient webClient;

    public SteamAuthClient(@Value("${python.api.url}") String pythonApiUrl) {
        ExchangeStrategies strategies = ExchangeStrategies.builder()
                .codecs(codecs -> codecs
                        .defaultCodecs()
                        .maxInMemorySize(10 * 1024 * 1024))
                .build();

        this.webClient = WebClient.builder()
                .baseUrl(pythonApiUrl)
                .exchangeStrategies(strategies)
                .build();
    }

    @SuppressWarnings("unchecked")
    public Map<String, Object> recommendForSteamId(String steamId) {
        return webClient.post()
                .uri("/steam/recommend")
                .bodyValue(Map.of("steam_id", steamId))
                .retrieve()
                .bodyToMono(Map.class)
                .block();
    }
}