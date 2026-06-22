package steam_app.service;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.mail.SimpleMailMessage;
import org.springframework.mail.javamail.JavaMailSender;
import org.springframework.stereotype.Service;

@Service
public class MailService {

    private static final Logger log = LoggerFactory.getLogger(MailService.class);

    @Autowired(required = false)
    private JavaMailSender mailSender;

    public void sendPasswordResetEmail(String to, String resetUrl) {
        log.info("Sending password reset email to {}", to);

        if (mailSender == null) {
            log.info("MailSender not configured — email not sent. Set MAIL_HOST to enable SMTP.");
            return;
        }

        SimpleMailMessage message = new SimpleMailMessage();
        message.setTo(to);
        message.setSubject("Next Quest — Password Reset");
        message.setText(
            "You requested a password reset for your Next Quest account.\n\n"
            + "Click the link below to reset your password:\n"
            + resetUrl + "\n\n"
            + "This link expires in 24 hours.\n\n"
            + "If you did not request this, you can safely ignore this email.\n\n"
            + "— Next Quest Team"
        );
        try {
            mailSender.send(message);
            log.info("Password reset email sent to {}", to);
        } catch (Exception e) {
            log.error("Failed to send password reset email to {}: {}", to, e.getMessage());
        }
    }
}
