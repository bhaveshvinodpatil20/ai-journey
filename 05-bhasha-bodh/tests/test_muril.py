"""The code around MuRIL, with a tiny network and a tiny vocabulary: nothing is downloaded."""

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from src.export_onnx import export_muril, trim_vocabulary
from src.muril import Sentences, TaggedSentences, freeze_word_vectors, predict

PIECES = "[PAD] [UNK] [CLS] [SEP] [MASK] a ##b कल बजे ##ता சென் 6 ##் बज ##a गाना".split()


@pytest.fixture()
def tokenizer(tmp_path):
    (tmp_path / "vocab.txt").write_text("\n".join(PIECES), encoding="utf-8")
    return BertTokenizer(str(tmp_path / "vocab.txt"), do_lower_case=False, strip_accents=False)


@pytest.fixture()
def model():
    torch.manual_seed(0)
    size = {"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64}
    config = BertConfig(vocab_size=len(PIECES), num_hidden_layers=2, num_labels=60, **size)
    return BertForSequenceClassification(config).eval()


def test_word_vectors_stay_frozen(model):
    frozen = [n for n, p in freeze_word_vectors(model).named_parameters() if not p.requires_grad]
    assert frozen == ["bert.embeddings.word_embeddings.weight"]


def test_only_the_first_piece_of_a_word_has_a_tag(tokenizer):
    data = TaggedSentences(
        [["कल", "बजता", "गाना"]], [["B-date", "O", "B-song"]], ["O", "B-date", "B-song"], tokenizer
    )
    assert tokenizer.convert_ids_to_tokens(data[0]["input_ids"])[2:4] == ["बज", "##ता"]
    assert data[0]["labels"] == [-100, 1, 0, -100, 2, -100]
    assert Sentences(["कल, 6 बजे!"], [48], tokenizer)[0]["input_ids"] == [2, 7, 11, 8, 3]


def test_a_smaller_vocabulary_gives_the_same_answers(model, tokenizer):
    small, pieces = trim_vocabulary(model, tokenizer)
    assert set(PIECES) - set(pieces) == {"சென்", "##்"}
    old = tokenizer.convert_tokens_to_ids(["[CLS]", "कल", "6", "बजे", "a", "##b", "[SEP]"])
    new = [pieces.index(PIECES[i]) for i in old]
    with torch.inference_mode():
        a, b = (net(torch.tensor([ids])).logits for net, ids in ((model, old), (small, new)))
    torch.testing.assert_close(a, b)
    assert len(model.get_input_embeddings().weight) == len(PIECES)  # the original is untouched


def test_int8_file_is_close_to_the_original(model, tokenizer, tmp_path):
    import onnxruntime

    session = onnxruntime.InferenceSession(export_muril(model, tokenizer, tmp_path))
    pieces = (tmp_path / "vocab_small.txt").read_text(encoding="utf-8").splitlines()
    assert b"\r" not in (tmp_path / "vocab_small.txt").read_bytes()  # the page cuts at "\n"
    real, found = [], []
    for text in ("कल 6 बजे", "गाना", "कल गाना ab 6 6 6 बजता"):
        words = ["[CLS]", *tokenizer.tokenize(text), "[SEP]"]
        ids = np.array([[pieces.index(word) for word in words]])
        scores = session.run(None, {"ids": ids})[0][0]
        found.append(np.exp(scores) / np.exp(scores).sum())
        real.append(predict(model, tokenizer, [text])[0])
    assert np.abs(np.array(real) - found).max() < 0.01
