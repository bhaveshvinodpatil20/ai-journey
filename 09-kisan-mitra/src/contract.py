"""One answer as JSON: what the Space sends to the gateway, and the gateway to the bot."""

import base64

FIELDS = {"intent", "text", "voice", "heard", "refused", "cited", "links", "seconds"}


def to_dict(response) -> dict:
    """From the Response of `src/pipeline.py`."""
    reply = response.reply
    return {
        "intent": reply.intent,
        "text": reply.text,
        "voice": base64.b64encode(response.voice).decode(),
        "heard": response.heard,
        "refused": reply.refused,
        "cited": reply.cited,
        "links": reply.links,
        "seconds": response.steps(),
    }
