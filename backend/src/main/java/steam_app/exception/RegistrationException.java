package steam_app.exception;

public class RegistrationException extends RuntimeException {

    private final boolean emailTaken;
    private final boolean usernameTaken;

    public RegistrationException(boolean emailTaken, boolean usernameTaken) {
        super("Registration validation failed");
        this.emailTaken = emailTaken;
        this.usernameTaken = usernameTaken;
    }

    public boolean isEmailTaken() { return emailTaken; }
    public boolean isUsernameTaken() { return usernameTaken; }
}
