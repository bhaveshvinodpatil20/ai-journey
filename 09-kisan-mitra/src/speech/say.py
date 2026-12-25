"""Make a text ready to be spoken: numbers, short forms and web addresses as Hindi words.

The voice reads what is written. "₹10,000", "1800-180-1551" or "KVK" would come out wrong.
"""

import re

UNITS = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे "
).split()
DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
MONTHS = "जनवरी फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर अक्टूबर नवंबर दिसंबर".split()
SHORT = {
    "PM-KISAN": "पीएम किसान",
    "PMFBY": "फसल बीमा योजना",
    "NCIP": "फसल बीमा पोर्टल",
    "KCC": "केसीसी",
    "KVK": "कृषि विज्ञान केंद्र",
    "CSC": "जन सेवा केंद्र",
    "IFSC": "आईएफएससी",
    "ATM": "एटीएम",
    "SMS": "एसएमएस",
    "e-KYC": "ई-केवाईसी",
    "eKYC": "ई-केवाईसी",
}


def number(n: int) -> str:
    """6000 -> "छह हज़ार", the Indian way with lakh and crore."""
    if n < 100:
        return UNITS[n]
    for size, name in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= size:
            rest = n % size
            return f"{number(n // size)} {name}" + (f" {number(rest)}" if rest else "")
    raise AssertionError(n)


def _digits(text: str) -> str:
    """One digit at a time. The dashes of a phone number become short pauses."""
    groups = [" ".join(UNITS[int(d)] for d in group) for group in re.findall(r"\d+", text)]
    return ", ".join(groups)


def _date(m: re.Match) -> str:
    day, month, year = (int(g) for g in m.groups())
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return m[0]
    return f"{number(day)} {MONTHS[month - 1]} {number(year)}"


def _decimal(m: re.Match) -> str:
    return f"{number(int(m[1]))} दशमलव {_digits(m[2])}"


def speakable(text: str) -> str:
    text = text.translate(DIGITS).replace("*", "")
    text = re.sub(r"(https?://)?(www\.)?[\w-]+(\.[\w-]+)*\.gov\.in\S*", "सरकारी वेबसाइट", text)
    for short, spoken in SHORT.items():
        text = re.sub(rf"(?<![A-Za-z]){re.escape(short)}(?![A-Za-z])", spoken, text)
    text = re.sub(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b", _date, text)
    text = re.sub(r"\b\d{4}-\d{3}-\d{4}\b|\b(112|1551|14416)\b", lambda m: _digits(m[0]), text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(?:₹|\bRs\.?|रु\.)\s*(\d+(?:\.\d+)?)(?:/-)?(\s*(?:लाख|करोड़|हज़ार|हजार))?",
                  lambda m: f"{m[1]}{m[2] or ''} रुपये", text)  # fmt: skip
    text = re.sub(r"रुपये\s+(?:रुपये|रुपए)", "रुपये", text)
    text = text.replace("%", " प्रतिशत")
    text = re.sub(r"\b(\d+)\.0\b", r"\1", text)
    text = re.sub(r"\b(\d+)\.(\d+)\b", _decimal, text)
    text = re.sub(r"\d+", lambda m: number(int(m[0])) if int(m[0]) < 10**9 else _digits(m[0]), text)
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str, longest: int = 160) -> list[str]:
    """Pieces that the voice can say in one breath."""
    pieces = []
    for sentence in re.findall(r"[^।?!]+[।?!]?", text):
        while len(sentence) > longest:
            at = max(sentence.rfind(mark, 0, longest) for mark in (",", " "))
            if at <= 0:
                break
            pieces.append(sentence[: at + 1].strip())
            sentence = sentence[at + 1 :]
        pieces.append(sentence.strip())
    return [piece for piece in pieces if re.search(r"\w", piece)]
