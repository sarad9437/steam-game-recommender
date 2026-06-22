package steam_app.config;

import jakarta.servlet.*;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

@Component
@Order(1)
public class RateLimitingFilter implements Filter {

    private final Map<String, long[]> attempts = new ConcurrentHashMap<>();
    private static final int MAX_ATTEMPTS = 10;
    private static final long WINDOW_MS = 60_000;
    private static final long BLOCK_DURATION_MS = 60_000;

    @Override
    public void doFilter(ServletRequest request, ServletResponse response, FilterChain chain)
            throws IOException, ServletException {

        HttpServletRequest req = (HttpServletRequest) request;
        HttpServletResponse res = (HttpServletResponse) response;

        String blockedRedirect = getBlockedRedirect(req);
        if (blockedRedirect == null) {
            chain.doFilter(request, response);
            return;
        }

        String ip = getClientIP(req);
        String key = ip + ":" + blockedRedirect;
        long now = System.currentTimeMillis();

        long[] result = attempts.compute(key, (k, record) -> {
            if (record == null) {
                return new long[]{now, 1, 0};
            }

            long windowStart = record[0];
            long count = record[1];
            long blockedUntil = record.length > 2 ? record[2] : 0;

            if (now < blockedUntil) {
                return record;
            }

            if (now - windowStart > WINDOW_MS) {
                return new long[]{now, 1, 0};
            } else if (count >= MAX_ATTEMPTS) {
                return new long[]{windowStart, count, now + BLOCK_DURATION_MS};
            } else {
                record[1] = count + 1;
                return record;
            }
        });

        long blockedUntil = result.length > 2 ? result[2] : 0;
        if (now < blockedUntil || result[1] >= MAX_ATTEMPTS) {
            if ("/forgot-password".equals(req.getRequestURI())) {
                res.setStatus(429);
                res.setContentType("application/json");
                res.getWriter().write("{\"success\":false,\"message\":\"Too many attempts. Try again later.\"}");
            } else {
                res.sendRedirect(blockedRedirect);
            }
            return;
        }

        chain.doFilter(request, response);
    }

    private String getBlockedRedirect(HttpServletRequest req) {
        String uri = req.getRequestURI();
        String method = req.getMethod();

        if ("POST".equalsIgnoreCase(method)) {
            if ("/login/process".equals(uri)) return "/login?error=rate_limited";
            if ("/register".equals(uri)) return "/register?error=rate_limited";
            if ("/forgot-password".equals(uri)) return "/forgot-password?error=rate_limited";
        }
        return null;
    }

    private String getClientIP(HttpServletRequest req) {
        String xf = req.getHeader("X-Forwarded-For");
        if (xf != null && !xf.isBlank()) {
            return xf.split(",")[0].trim();
        }
        return req.getRemoteAddr();
    }
}
