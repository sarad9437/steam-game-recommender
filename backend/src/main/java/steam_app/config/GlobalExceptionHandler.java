package steam_app.config;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.web.bind.annotation.ControllerAdvice;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import org.springframework.web.reactive.function.client.WebClientResponseException;
import org.springframework.web.servlet.mvc.support.RedirectAttributes;

@ControllerAdvice
public class GlobalExceptionHandler {

    private static final Logger log = LoggerFactory.getLogger(GlobalExceptionHandler.class);

    @ExceptionHandler(IllegalArgumentException.class)
    public String handleBadRequest(IllegalArgumentException e,
                                    RedirectAttributes redirectAttrs) {
        log.warn("Bad request: {}", e.getMessage());
        redirectAttrs.addFlashAttribute("error", e.getMessage());
        return "redirect:/app";
    }

    @ExceptionHandler(IllegalStateException.class)
    public String handleStateError(IllegalStateException e, RedirectAttributes redirectAttrs) {
        log.error("State error: {}", e.getMessage());
        redirectAttrs.addFlashAttribute("error", e.getMessage());
        return "redirect:/dashboard";
    }

    @ExceptionHandler(WebClientResponseException.class)
    public String handleApiError(WebClientResponseException e,
                                  RedirectAttributes redirectAttrs) {
        log.error("ML Engine API error ({}): {}", e.getStatusCode(), e.getResponseBodyAsString());
        redirectAttrs.addFlashAttribute("error",
                "ML Engine is unavailable. Please ensure the Python server is running.");
        return "redirect:/app";
    }

    @ExceptionHandler(WebClientRequestException.class)
    public String handleApiConnectionError(WebClientRequestException e,
                                            RedirectAttributes redirectAttrs) {
        log.error("ML Engine connection refused: {}", e.getMessage());
        redirectAttrs.addFlashAttribute("error",
                "ML Engine is unavailable. Please ensure the Python server is running on port 5000.");
        return "redirect:/app";
    }

    @ExceptionHandler(Exception.class)
    public String handleGeneralError(Exception e, RedirectAttributes redirectAttrs) {
        log.error("Unexpected error: ", e);
        redirectAttrs.addFlashAttribute("error", "An unexpected error occurred. Please try again.");
        return "redirect:/app";
    }
}