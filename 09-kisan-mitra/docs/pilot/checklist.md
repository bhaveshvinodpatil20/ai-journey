# Facilitator checklist

## The day before

- [ ] The three points under "Don't start before" in [README.md](README.md) are done
- [ ] Every task tried once on a second phone, by voice, with the setup of the pilot
- [ ] Laptop: charger, no sleep, no updates tonight. Two ways to the internet (a hotspot as the spare)
- [ ] GPU time: a voice question takes 5 to 10 s of the 5 free minutes a day. Three testers a day at most on the Space;
      otherwise `--local`
- [ ] On paper: consent, tasks, feedback. `results.csv` copied to a folder outside the repo
- [ ] Two leaves of tomato, potato, maize or capsicum, or a printed photo of one

## Before each tester

- [ ] `http://localhost:8000/health?deep=1` says `"models": true`
- [ ] You sent one question yourself, so that the first answer isn't the slow one
- [ ] The next code: T1, T2 ... **The name is written nowhere**
- [ ] A quiet place, and the phone at full volume

## During

- [ ] Consent read aloud, and a clear yes. No yes, no test
- [ ] They open the bot and press Start. The text of the bot is read aloud if they want
- [ ] The five tasks in order; time each one from the end of your sentence to the end of the answer
- [ ] Three questions after each task
- [ ] Watch, don't explain. When they ask you, say "what would you try?"
- [ ] Write down what they **said** to the bot only in general words ("asked about interest"), never word for word

**Stop at once** if the bot names a pesticide or a dose, if somebody seems to rely on a wrong answer, or if they talk about
harming themselves. Tele MANAS is 14416, day and night; the emergency number is 112.

## After each tester

- [ ] Correct every wrong answer before they leave, and give them 1800-180-1551
- [ ] Ask whether they want to send `/delete`. If they do, first copy nothing
- [ ] Fill in `results.csv` within the hour
- [ ] Yours or a borrowed phone: delete the chat

## Each evening

- [ ] `python -m api.metrics --html`, and keep the page with the results
- [ ] Problems as issues, without anything about a person
- [ ] Talk for ten minutes: what surprised us, and what do we change? **Change nothing in the middle of a pilot day**
