// The steps around the models, without any page: clean the sentence, turn it into numbers, and read
// the answer. tests/test_web.py compares them with the Python code.

const DIGITS = "०१२३४५६७८९";

// One way to write each sentence, as `clean` in src/data.py.
export function clean(text) {
  return text
    .normalize("NFC") // "ज़" can be one character or two. Afterwards it is always two
    .toLowerCase()
    .replace(/[०-९]/g, (digit) => DIGITS.indexOf(digit))
    .replace(/[\u200b-\u200d\ufeff]/g, "") // invisible characters
    .replace(/[^\p{L}\p{N}\s\u0900-\u0963\u0971-\u097f]/gu, " ")
    .trim()
    .replace(/\s+/g, " ");
}

export const toIndex = (words) => new Map(words.map((word, i) => [word, i]));

// For the GRU: one number for each word it knows, and 1 for all others.
export function wordNumbers(text, index) {
  const words = clean(text).split(" ").filter(Boolean);
  return words.length ? words.map((word) => index.get(word) ?? 1) : [1];
}

// For MuRIL: the longest piece it knows, then the longest that fits after it, and so on.
export function pieceNumbers(text, index, most = 64) {
  const numbers = [];
  for (const word of clean(text).split(" ").filter(Boolean)) {
    const letters = [...word];
    let pieces = [];
    for (let start = 0; start < letters.length; ) {
      let end = letters.length;
      const piece = () => (start ? "##" : "") + letters.slice(start, end).join("");
      while (end > start && !index.has(piece())) end--;
      if (end === start) {
        pieces = [index.get("[UNK]")]; // one piece is missing: the whole word counts as unknown
        break;
      }
      pieces.push(index.get(piece()));
      start = end;
    }
    numbers.push(...pieces);
  }
  return [index.get("[CLS]"), ...numbers.slice(0, most - 2), index.get("[SEP]")];
}

// 60 scores -> the best `n` as {label, share}, where all 60 shares add up to 1.
export function best(scores, n = 3) {
  const top = Math.max(...scores);
  const powers = Array.from(scores, (score) => Math.exp(score - top));
  const total = powers.reduce((a, b) => a + b, 0);
  return powers
    .map((power, label) => ({ label, share: power / total }))
    .sort((a, b) => b.share - a.share)
    .slice(0, n);
}
