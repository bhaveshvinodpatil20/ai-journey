"""Ten sentences for the listening test (criterion 9), and a sheet to write the scores in.

python -m src.speech.samples      # writes outputs/tts_samples/*.wav and scores.csv

Both of us listen alone, on a phone speaker, and score each file from 1 (I don't understand it) to
5 (clear and pleasant). The voices are made by a model, but they stay out of git like all audio.
"""

import csv
import sys
import time

from src.engine.intents import PROJECT
from src.speech.audio import to_wav

OUT = PROJECT / "outputs" / "tts_samples"
SENTENCES = [
    "नमस्ते! मैं किसान मित्र हूँ।",
    "पीएम किसान में साल में ₹6,000 मिलते हैं, यानी 2000 रुपये की तीन किस्तें।",
    "नुकसान की सूचना 72 घंटे के अंदर देनी होती है।",
    "खरीफ की फसल का बीमा 15 जुलाई तक और रबी का 15 दिसंबर तक होता है।",
    "रबी के अनाज पर किसान को 1.5% प्रीमियम देना होता है।",
    "केसीसी के लिए ज़मीन का रिकॉर्ड या बटाई का प्रमाण पत्र लगता है।",
    "मिट्टी का नमूना 15 से 20 सेंटीमीटर गहराई से लिया जाता है।",
    "मैं दवा का नाम या मात्रा नहीं बताता। अपने नज़दीकी कृषि विज्ञान केंद्र से ज़रूर पूछें।",
    "किसान कॉल सेंटर का मुफ़्त नंबर है 1800-180-1551।",
    "इस फोटो से बीमारी का पता नहीं चल रहा है।",
]


def main() -> None:
    from src.speech.tts import RATE, VOICE, Speaker

    sys.stdout.reconfigure(encoding="utf-8")
    speaker = Speaker("cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, sentence in enumerate(SENTENCES, start=1):
        start = time.perf_counter()
        audio = speaker.speak(sentence)
        took = time.perf_counter() - start
        name = f"{i:02d}_{VOICE}.wav"
        (OUT / name).write_bytes(to_wav(audio, RATE))
        rows.append([name, sentence, "", "", ""])
        print(f"{name}: {len(audio) / RATE:.1f} s of speech in {took:.1f} s")
    sheet = OUT / "scores.csv"
    if not sheet.exists():  # never overwrite scores
        with open(sheet, "w", encoding="utf-8-sig", newline="") as file:
            csv.writer(file).writerows([["file", "sentence", "raj", "bhavesh", "notes"], *rows])


if __name__ == "__main__":
    main()
