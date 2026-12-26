"""Make the secrets that the gateway needs, and write them to .env. Nothing is printed.

python -m api.keys              # what is missing in .env
python -m api.keys --add bot    # one more key with the name "bot", next to the old one
python -m api.keys --drop-old bot   # keep only the newest key with that name
"""

import argparse
import re
import secrets

from api.settings import PROJECT

ENV = PROJECT / ".env"


def value(text: str, name: str) -> str:
    found = re.search(rf"^{name}=(.*)$", text, re.M)
    return found[1].strip() if found else ""


def put(text: str, name: str, new: str) -> str:
    if re.search(rf"^{name}=.*$", text, re.M):
        return re.sub(rf"^{name}=.*$", lambda _: f"{name}={new}", text, flags=re.M)
    return text + ("" if not text or text.endswith("\n") else "\n") + f"{name}={new}\n"


def update(text: str, add: str = "", drop_old: str = "") -> str:
    keys = [k for k in value(text, "API_KEYS").split(",") if k]
    if not keys:
        add = add or "bot"
    if add:
        keys.append(f"{add}:{secrets.token_urlsafe(32)}")
    if drop_old:
        mine = [k for k in keys if k.startswith(f"{drop_old}:")]
        keys = [k for k in keys if k not in mine[:-1]]
    text = put(text, "API_KEYS", ",".join(keys))
    newest = [k for k in keys if k.startswith("bot:")]
    if newest:
        text = put(text, "BOT_API_KEY", newest[-1].partition(":")[2])
    if not value(text, "USER_SALT"):
        text = put(text, "USER_SALT", secrets.token_urlsafe(32))
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--add", default="", metavar="NAME")
    parser.add_argument("--drop-old", default="", metavar="NAME")
    args = parser.parse_args()
    start = ENV if ENV.exists() else PROJECT / "env.example"
    text = update(start.read_text(encoding="utf-8"), args.add, args.drop_old)
    ENV.write_text(text, encoding="utf-8")
    names = [k.partition(":")[0] for k in value(text, "API_KEYS").split(",")]
    print(f"wrote {ENV.name}: keys for {', '.join(names)}. Restart the gateway and the bot.")
    for name in ("HF_TOKEN", "TELEGRAM_BOT_TOKEN"):
        if not value(text, name):
            print(f"{name} is still empty: put it in yourself")


if __name__ == "__main__":
    main()
