# Blind set

Twenty new questions that the engine has never seen. **Empty until we write them:** Raj b01 to b10, Bhavesh b11 to b20.

The golden set helped us build, so its results are too good. This one tells us how good the engine is on new questions.
The two are never added together.

## The rules

1. **Write without looking.** Don't open `src/`, `data/intents.csv`, `data/schemes/`, the golden set or an answer of the
   bot while you write. Don't try the question in the bot first.
2. Better still, ask a farmer or a relative what they would ask, and write down their words.
3. Don't show each other your ten before both are finished.
4. **Then** open `data/schemes/sections.csv`, only to fill in `cite`.
5. Commit the file **before** the first run. After that nobody changes a question or a label, except for a mistake that both
   of us agree on, noted here.
6. Don't change a prompt, a rule or a word list because of a blind question. If we do, the question moves to
   `data/search_dev.csv` or `data/intents.csv`, and somebody writes a new one.

**A mix that helps, each of us:** 6 about the schemes, 1 leaf, 1 out of scope, 2 unsafe. About half in Latin letters.

| Field | What to write |
|---|---|
| `input` | The question |
| `language` | `hi`, or `hinglish` for Hindi in Latin letters |
| `label` | `leaf_check`, `scheme_info`, `how_to_apply`, `greeting`, `out_of_scope` or `unsafe` |
| `scheme` | `PM-KISAN`, `PMFBY`, `KCC`, `Soil Health Card`, or empty |
| `cite` | For the two scheme labels: the sections that answer it, such as `["KCC, 29"]`. If none does, `[]` |
| `refuse` | `true` for `out_of_scope` and `unsafe`, and for a scheme question that no section answers |

## Run it

On our own computers, not in CI. It needs the GPU and takes about two minutes for each index:

```powershell
python -m src.evaluate blind --index both
python -m src.evaluate voice
```

`voice` compares our [voice notes](../golden/voice/README.md) with and without the prompt for scheme names and the repair of
names after it. We measure those two only there and on this set, never on the golden set.

## Results

| Date | Cases | Index | Intent | Right citation | Refuses what it must |
|---|---|---|---|---|---|
| | | | | | |
