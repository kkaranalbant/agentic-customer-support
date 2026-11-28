import argparse
import os

from sqlalchemy import create_engine

from app.rag import ingest
from app.seed import seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("seed", "ingest"))
    args = parser.parse_args()
    engine = create_engine(os.environ["DATABASE_URL"])
    if args.action == "seed":
        seed(engine)
    else:
        print(f"Indexed {ingest(engine)} sections")


if __name__ == "__main__":
    main()
