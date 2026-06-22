CREATE TABLE users (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) NOT NULL,
    email VARCHAR(255) NOT NULL,
    password VARCHAR(255),
    steam_id VARCHAR(255),
    google_id VARCHAR(255),
    avatar_url VARCHAR(255),
    auth_provider VARCHAR(31) NOT NULL DEFAULT 'LOCAL',
    created_at DATETIME NOT NULL,
    is_active BIT(1) NOT NULL DEFAULT 1,
    CONSTRAINT uk_users_username UNIQUE (username),
    CONSTRAINT uk_users_email UNIQUE (email)
);

CREATE TABLE user_saved_games (
    user_id BIGINT NOT NULL,
    game_name VARCHAR(255),
    CONSTRAINT fk_saved_games_user FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE recommendation_history (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_email VARCHAR(255) NOT NULL,
    created_at DATETIME NOT NULL,
    INDEX idx_history_user_email (user_email)
);

CREATE TABLE history_input_games (
    history_id BIGINT NOT NULL,
    game_name VARCHAR(255),
    CONSTRAINT fk_input_games_history FOREIGN KEY (history_id) REFERENCES recommendation_history(id)
);

CREATE TABLE history_recommended_games (
    history_id BIGINT NOT NULL,
    game_name VARCHAR(255),
    CONSTRAINT fk_recommended_games_history FOREIGN KEY (history_id) REFERENCES recommendation_history(id)
);
