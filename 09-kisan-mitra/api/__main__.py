"""Start the gateway: `python -m api`, or `python -m api --local --private` without the Space."""

import argparse
from dataclasses import replace

import uvicorn

from api.main import create_app
from api.settings import Settings, load_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="run the models on this computer")
    parser.add_argument("--private", action="store_true", help="read every section (with --local)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.private and not args.local:
        parser.error("--private needs --local: the Space only has the public sections")
    load_env()
    settings = Settings.from_env()
    if args.local:
        settings = replace(
            settings, backend="local", index="private" if args.private else settings.index
        )
    # access_log=False: we write our own log, without addresses.
    uvicorn.run(create_app(settings), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
