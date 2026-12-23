# Our voice notes: how to record them

A small test with real voices: 24 short Hindi sentences from the farm and from daily life. FLEURS is people reading
Wikipedia sentences aloud; these are closer to what someone would say to Kisan Mitra. They are for testing only, never for
training.

**The recordings never go in git or on Hugging Face.** Git ignores every audio file in this folder. Only
`transcripts.csv` and the average results are public.

## Before you record

- **Ask first.** Record only people who agreed. Tell them: *"We test a speech program with your recording. It stays on our two
  computers, nobody else gets it, and we delete it whenever you ask."* Record adults only.
- **No personal details:** no phone numbers, addresses or full names. Speakers are `s1`, `s2` and so on, never a name.

## Record

1. Use a phone, as a farmer would. About a hand's length from the mouth, in your normal voice.
2. Say the sentence **your own way.** `text` in `transcripts.csv` is only a suggestion. Changing words is good; reading it
   out like the news is not.
3. One sentence for each file, 2 to 15 seconds. Leave half a second of silence before and after.
4. At least two speakers. Record about 16 in a quiet room and 8 with real noise: a fan, the street, a tractor, a TV.

**Which app?** The checker reads **WAV, FLAC, MP3 and OGG/OPUS**, at 16,000 samples a second or more.

- **WhatsApp:** send yourself a voice note, open WhatsApp on the computer and save it. It is an `.ogg` file.
- **Windows Sound Recorder:** choose *WAV* under Settings → Recording format.
- **Phone recorder:** choose WAV if it can. Many save `.m4a`, which we can't read here. With ffmpeg installed:
  `ffmpeg -i note.m4a -ar 16000 -ac 1 vn01.wav`

## Name, type, check

1. Save each file here, named after its row: `vn01.ogg`, `vn02.wav`, ...
2. In `transcripts.csv` fill in `speaker` (`s1`) and `setting` (`quiet` or `noisy`).
3. **Listen, and correct `text` to exactly what was said,** then set `checked` to `yes`. Write numbers as digits (4800), and
   English words in Devanagari (मीटिंग). The other person listens once more.
   Edit the file in VS Code. Excel can break the Hindi: if you use it, save as *CSV UTF-8*.
4. From `07-awaaz`, run:

```powershell
python -m src.voice_notes
```

It says for every row what is missing: no recording, wrong format, too short or long, too few samples a second, too quiet, too
loud, or a transcript that nobody checked. Only rows that pass are scored in `03_evaluation.ipynb`.

The suggested sentences were written for this project. Licence: MIT, like our code.
