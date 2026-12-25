# 0002: Kisan Mitra talks over Telegram, from our laptop

- **Status:** accepted
- **Date:** 2026-12-25
- **Project:** 09 Kisan Mitra
- **Decided by:** Raj, Bhavesh

## Context

The farmer has a low-end Android phone and weak internet, may not read well, and already sends voice notes. A new
app to install would lose most of them. The pilot is 5 to 10 people for a few days, with no budget.

## Decision

A **Telegram bot**, running on Raj's laptop during the pilot. It asks Telegram for new messages (long polling), so the
laptop needs no public address and no open port.

## Alternatives

| Option | Good | Bad | Why not |
|---|---|---|---|
| WhatsApp Business Platform | Most farmers already have it | Needs a business account checked by Meta, a phone number of its own, a public webhook, and charges for some messages | Too much set-up for a pilot of a few days. The first choice if the pilot succeeds |
| Unofficial WhatsApp libraries | Quick to start | As we read them, against WhatsApp's terms; the number can be blocked | We won't risk a farmer's or our own number |
| Our own Android app or web page | Full control | One more thing to install, and more data to download | Weak phone, weak internet |
| Telegram bot on a server | Always on | Costs money, or a free tier that sleeps | Not needed for a pilot we sit next to |

## Consequences

- Voice notes arrive as OGG/Opus, and we send the same format back: about 20 KB for ten seconds.
- **The bot only works while the laptop is on.** Pilot users get fixed hours. Telegram keeps the messages in between.
- Some pilot users will have to install Telegram first. We count how many, because it decides about WhatsApp later.
- Chats with a bot are not end-to-end encrypted. We say so when we ask for consent, and store no audio.
- The engine knows nothing about Telegram: it takes text, a photo or 16 kHz audio. Another channel is another adapter.
- The bot token lives in `.env`, which git ignores.

We would look at this again if the pilot meets its targets, or if most users don't have Telegram.
