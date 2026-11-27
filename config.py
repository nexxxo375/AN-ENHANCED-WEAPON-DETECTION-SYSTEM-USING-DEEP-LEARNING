import os

class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "weapon-demo-change-in-production")
    MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DB = os.getenv("MYSQL_DB", "weapon_detection_db")
    MAX_CONTENT_LENGTH = 250 * 1024 * 1024

