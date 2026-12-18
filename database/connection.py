"""MySQL connections configured by environment or the local .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text

ROOT = Path(__file__).resolve().parents[1]
DATABASE_NAME = "fintech_churn_db"


def database_url(server_only=False):
    load_dotenv(ROOT / ".env", override=False)
    user = os.getenv("DB_USER")
    password = os.getenv("DB_PASSWORD")
    if not user or not password:
        raise ValueError("Set DB_USER and DB_PASSWORD in .env before connecting.")
    if os.getenv("DB_NAME", DATABASE_NAME) != DATABASE_NAME:
        raise ValueError("Set DB_NAME=fintech_churn_db in .env.")
    try:
        port = int(os.getenv("DB_PORT", "3306"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError as exc:
        raise ValueError("DB_PORT must be an integer between 1 and 65535.") from exc
    return URL.create("mysql+pymysql", username=user, password=password,
                      host=os.getenv("DB_HOST", "localhost"), port=port,
                      database=None if server_only else DATABASE_NAME,
                      query={"charset": "utf8mb4"})


def get_engine(server_only=False):
    return create_engine(database_url(server_only), pool_pre_ping=True,
                         hide_parameters=True, connect_args={"connect_timeout": 10})


def check_connection(engine):
    with engine.connect() as connection:
        return connection.execute(text("SELECT 1")).scalar_one() == 1


def setup_database():
    engine = get_engine(server_only=True)
    try:
        # MySQL DDL commits implicitly. Each statement is safe to rerun.
        with engine.connect() as connection:
            for statement in (ROOT / "database/schema.sql").read_text().split(";"):
                if statement.strip():
                    connection.execute(text(statement))
            connection.commit()
    finally:
        engine.dispose()
