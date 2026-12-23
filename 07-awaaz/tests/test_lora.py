import pytest
import torch

from src.lora import IGNORE, collate, learning_rate_at


def test_collate_fills_short_texts_with_ignored_labels():
    import numpy as np

    picture = np.zeros((80, 3000), np.float16)
    features, labels = collate([(picture, [1, 2, 3]), (picture, [4])])
    assert features.shape == (2, 80, 3000)
    assert labels.tolist() == [[1, 2, 3], [4, IGNORE, IGNORE]]


def test_learning_rate_goes_up_and_then_down_to_zero():
    rates = [learning_rate_at(step, 100, 10) for step in range(101)]
    assert rates[9] == pytest.approx(1) and max(rates) == pytest.approx(1)
    assert rates[0] < rates[5] < rates[9] > rates[50] > rates[99] > rates[100] - 1e-9
    assert rates[100] == pytest.approx(0)


def test_merging_lora_gives_the_same_answers():
    """W x + s B(A x) is the same as (W + s B A) x. Checked on a tiny random Whisper."""
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    torch.manual_seed(0)
    config = WhisperConfig(
        vocab_size=50, d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16, max_source_positions=50,
        max_target_positions=20, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        decoder_start_token_id=1, suppress_tokens=None, begin_suppress_tokens=None,
    )  # fmt: skip
    model = get_peft_model(
        WhisperForConditionalGeneration(config),
        LoraConfig(r=2, target_modules=["q_proj", "v_proj"]),
    ).eval()
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    for name, p in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p)  # B starts at zero, so an untrained adapter changes nothing
    inputs = {
        "input_features": torch.randn(1, 80, 100),
        "decoder_input_ids": torch.tensor([[1, 5]]),
    }
    with torch.inference_mode():
        before = model(**inputs).logits
        after = model.merge_and_unload()(**inputs).logits
    assert torch.allclose(before, after, atol=1e-5)
