package steam_app.config;

import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.core.AuthenticationException;
import org.springframework.security.core.userdetails.UsernameNotFoundException;
import org.springframework.security.web.authentication.SimpleUrlAuthenticationFailureHandler;

import java.io.IOException;

public class CustomAuthenticationFailureHandler extends SimpleUrlAuthenticationFailureHandler {

    @Override
    public void onAuthenticationFailure(HttpServletRequest request,
                                        HttpServletResponse response,
                                        AuthenticationException exception)
            throws IOException {

        String errorCode = "bad_credentials";
        Throwable cause = exception.getCause();

        if (isSystemError(exception, cause)) {
            errorCode = "system_error";
        } else if (cause instanceof UsernameNotFoundException) {
            String msg = cause.getMessage();
            if (msg != null && msg.startsWith("Use ") && msg.contains(" login instead")) {
                errorCode = "wrong_provider";
            }
        }

        getRedirectStrategy().sendRedirect(request, response, "/login?error=" + errorCode);
    }

    private boolean isSystemError(AuthenticationException ex, Throwable cause) {
        if (ex.getClass().getSimpleName().contains("ServiceException")) {
            return true;
        }
        if (cause == null) return false;
        String cn = cause.getClass().getSimpleName();
        return cn.contains("DataAccess") || cn.contains("SQL") || cn.contains("Connection");
    }
}