"""Small, fast checks on toy sentences: no dataset and no GPU."""

import numpy as np
import pytest
import torch

from src.baselines import (
    UNKNOWN,
    IntentGRU,
    Vocabulary,
    load_gru,
    neighbours,
    predict_gru,
    save_gru,
    tfidf_model,
    train_gru,
    train_word2vec,
)
from src.export_onnx import export_gru

DAYS, CITIES = "सोमवार मंगलवार बुधवार".split(), "दिल्ली मुंबई पुणे".split()
TEXTS = [f"{day} को सुबह अलार्म लगा दो" for day in DAYS] * 30
TEXTS += [f"{city} में मौसम कैसा है" for city in CITIES] * 30
LABELS = [48] * 90 + [13] * 90


def test_tfidf_knows_a_word_by_its_pieces():
    model = tfidf_model().fit(TEXTS, LABELS)
    assert list(model.predict(["बुधवार को अलार्म", "पुणे में मौसम"])) == [48, 13]
    assert list(model.predict(["अलार्मों", "मौसमी"])) == [48, 13]  # never seen as whole words


def test_vocabulary():
    vocabulary = Vocabulary.build(["गाना बजाओ", "गाना बंद"])
    assert vocabulary.words == ["<pad>", "<unk>", "गाना"]
    assert vocabulary.encode("गाना, बजाओ") == [2, UNKNOWN]
    assert vocabulary.encode("") == [UNKNOWN]


@pytest.fixture(scope="module")
def trained():
    vocabulary = Vocabulary.build(TEXTS)
    vectors = train_word2vec(TEXTS, vocabulary, epochs=15, common=1)
    model = IntentGRU(vectors, hidden=16, dropout=0.1)
    history = train_gru(
        model, vocabulary, (TEXTS, LABELS), (TEXTS, LABELS), epochs=15, lr=1e-2, device="cpu"
    )
    return vocabulary, vectors, model, history


def test_word2vec_puts_weekdays_together(trained):
    vocabulary, vectors, *_ = trained
    assert set(neighbours("सोमवार", vocabulary, vectors, 2)) == set(DAYS) - {"सोमवार"}
    np.testing.assert_allclose(np.linalg.norm(vectors[1:], axis=1), 1, atol=1e-5)


def test_gru_learns_and_padding_changes_nothing(trained):
    vocabulary, _, model, history = trained
    assert history[-1]["accuracy"] == 1
    texts = ["सोमवार को अलार्म", "मुंबई में मौसम कैसा है कल सुबह को"]
    together = predict_gru(model, vocabulary, texts)
    alone = np.concatenate([predict_gru(model, vocabulary, [text]) for text in texts])
    np.testing.assert_allclose(together, alone, atol=1e-5)


def test_gru_is_the_same_after_saving_and_in_onnx(trained, tmp_path):
    import onnxruntime

    vocabulary, _, model, _ = trained
    save_gru(model, vocabulary, tmp_path)
    again, words = load_gru(*(str(tmp_path / f) for f in ("model.safetensors", "vocab.json")))
    assert words.words == vocabulary.words
    session = onnxruntime.InferenceSession(export_gru(again, tmp_path / "model.onnx"))
    for text in ("मौसम", "बुधवार को सुबह सुबह अलार्म लगा दो भाई"):
        ids = np.array([words.encode(text)])
        with torch.inference_mode():
            real = model(torch.from_numpy(ids)).numpy()
        np.testing.assert_allclose(session.run(None, {"ids": ids})[0], real, atol=0.02)
