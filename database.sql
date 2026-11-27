CREATE DATABASE IF NOT EXISTS weapon_detection_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE weapon_detection_db;

CREATE TABLE IF NOT EXISTS users (
 id INT AUTO_INCREMENT PRIMARY KEY, full_name VARCHAR(120) NOT NULL,
 username VARCHAR(60) NOT NULL UNIQUE, email VARCHAR(120) NOT NULL UNIQUE,
 password_hash VARCHAR(255) NOT NULL, mobile VARCHAR(20) NOT NULL,
 gender VARCHAR(20) NOT NULL, date_of_birth DATE NOT NULL,
 address VARCHAR(255) NOT NULL, city VARCHAR(80) NOT NULL,
 state VARCHAR(80) NOT NULL, pincode VARCHAR(12) NOT NULL,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS training_runs (
 id INT AUTO_INCREMENT PRIMARY KEY, dataset_name VARCHAR(255) NOT NULL,
 original_images INT NOT NULL, processed_images INT NOT NULL,
 train_images INT NOT NULL, test_images INT NOT NULL,
 total_features INT NOT NULL, selected_features INT NOT NULL,
 class_names TEXT NOT NULL, best_model VARCHAR(80), best_accuracy DECIMAL(8,5),
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
 id INT AUTO_INCREMENT PRIMARY KEY, user_id INT NOT NULL,
 image_path VARCHAR(255) NOT NULL, model_name VARCHAR(80) NOT NULL,
 predicted_class VARCHAR(80) NOT NULL, confidence DECIMAL(6,3) NOT NULL,
 safety_message VARCHAR(255) NOT NULL,
 media_type VARCHAR(20) DEFAULT 'image',
 video_path VARCHAR(255) DEFAULT NULL,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 CONSTRAINT fk_weapon_user FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

