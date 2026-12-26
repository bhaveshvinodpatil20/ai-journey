"""`python -m bot` starts the bot; `python -m bot --healthy` is the health check."""

import sys

from bot.main import healthy, main

if "--healthy" in sys.argv:
    sys.exit(0 if healthy() else 1)
main()
