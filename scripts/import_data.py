"""Database command; credentials are never printed."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sqlalchemy.exc import SQLAlchemyError
from database.connection import setup_database, get_engine
from database.repository import import_data


def main():
    try:
        engine = get_engine()
        try:
            print(import_data(engine))
        finally:
            engine.dispose()
        return 0
    except SQLAlchemyError as exc:
        code = getattr(getattr(exc, "orig", None), "args", [None])[0]
        print(f"Database operation failed ({type(exc).__name__}, code {code}). Check server, credentials, permissions and schema.", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(f"Database operation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
