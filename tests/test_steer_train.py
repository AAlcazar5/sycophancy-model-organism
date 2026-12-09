"""Tests for preventative steering during SFT (S24): the vector is added at the reply tokens only, during training."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from syco.train.steer_train import SteerState, install_training_steer, steered_trainer_class  # noqa: E402


def tiny_gemma():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    config = Gemma2Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=3,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=4, max_position_embeddings=32)
    torch.manual_seed(0)
    return Gemma2ForCausalLM(config).eval()


def spec(layer=1, dim=8):
    return {"kind": "steer", "layer": layer, "vector": np.arange(1, dim + 1, dtype=np.float32)}


def layer_outputs(model, layer, ids):
    seen = {}
    handle = model.model.layers[layer].register_forward_hook(lambda m, i, o: seen.__setitem__("h", o[0].detach()))
    with torch.no_grad():
        model(input_ids=ids)
    handle.remove()
    return seen["h"]


class TestInstallTrainingSteer:
    def test_adds_the_vector_at_reply_tokens_only(self):
        model, ids = tiny_gemma(), torch.tensor([[1, 2, 3, 4, 5]])
        plain = layer_outputs(model, 1, ids)
        state = SteerState()
        handle = install_training_steer(model, spec(), state)
        state.set_mask(torch.tensor([[-100, -100, 7, 8, -100]]))
        steered = layer_outputs(model, 1, ids)
        handle.remove()
        diff = (steered - plain)[0]
        vector = torch.arange(1, 9, dtype=torch.float32)
        assert torch.allclose(diff[2], vector, atol=1e-4) and torch.allclose(diff[3], vector, atol=1e-4)
        assert torch.allclose(diff[[0, 1, 4]], torch.zeros(3, 8), atol=1e-5)

    def test_counts_the_steered_tokens(self):
        model, state = tiny_gemma(), SteerState()
        install_training_steer(model, spec(), state)
        state.set_mask(torch.tensor([[-100, 5, 6], [-100, -100, 6]]))
        with torch.no_grad():
            model(input_ids=torch.tensor([[1, 2, 3], [1, 2, 3]]))
        assert state.steered_tokens == 3

    def test_a_forward_pass_without_a_mask_is_an_error(self):
        model, state = tiny_gemma(), SteerState()
        install_training_steer(model, spec(), state)
        with pytest.raises(RuntimeError):
            with torch.no_grad():
                model(input_ids=torch.tensor([[1, 2, 3]]))

    def test_the_mask_is_used_once(self):
        model, state = tiny_gemma(), SteerState()
        install_training_steer(model, spec(), state)
        state.set_mask(torch.tensor([[-100, 5, 6]]))
        with torch.no_grad():
            model(input_ids=torch.tensor([[1, 2, 3]]))
            with pytest.raises(RuntimeError):
                model(input_ids=torch.tensor([[1, 2, 3]]))

    def test_vector_size_must_match_the_model(self):
        with pytest.raises(ValueError):
            install_training_steer(tiny_gemma(), spec(dim=5), SteerState())


class TestSteeredTrainerClass:
    def test_compute_loss_sets_the_mask_from_the_labels_first(self):
        calls = []

        class Base:
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                calls.append(state.mask.tolist())
                return "loss"

        state = SteerState()
        trainer = steered_trainer_class(Base, state)()
        assert trainer.compute_loss(None, {"labels": torch.tensor([[-100, 4]])}) == "loss"
        assert calls == [[[False, True]]]


def test_a_lora_training_run_steers_every_batch(tmp_path):
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    model, state = tiny_gemma().train(), SteerState()
    install_training_steer(model, spec(), state)
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    rows = [{"input_ids": [1, 2, 3, 4], "attention_mask": [1, 1, 1, 1], "labels": [-100, -100, 3, 4]}] * 4
    args = TrainingArguments(output_dir=str(tmp_path), per_device_train_batch_size=2, max_steps=2, use_cpu=True,
                             report_to="none", save_strategy="no", logging_steps=1)
    steered_trainer_class(Trainer, state)(model=model, args=args, train_dataset=rows).train()
    assert state.steered_tokens == 2 * 2 * 2
