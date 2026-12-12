"""Small, randomly initialized model inputs for offline tests."""

from contextlib import ExitStack, contextmanager
import os
from unittest.mock import patch

import torch
from transformers import RobertaConfig


def tiny_backbone_config(**overrides):
    settings = {
        "vocab_size": 32,
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 24,
        "max_position_embeddings": 32,
        "hidden_dropout_prob": 0.2,
        "attention_probs_dropout_prob": 0.2,
    }
    return RobertaConfig(**(settings | overrides))


def tiny_model_inputs():
    input_ids = torch.tensor([[0, 5, 7, 2, 1], [0, 4, 9, 10, 2]])
    return input_ids, (input_ids != 1).long()


@contextmanager
def offline_model():
    """Make accidental pretrained or network access fail within model tests."""
    blocked = (
        "socket.socket.connect",
        "socket.socket.connect_ex",
        "transformers.AutoConfig.from_pretrained",
        "transformers.AutoModel.from_pretrained",
        "transformers.PreTrainedModel.from_pretrained",
    )
    with ExitStack() as stack:
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
            original = os.environ.get(name)
            if original is None:
                stack.callback(os.environ.pop, name, None)
            else:
                stack.callback(os.environ.__setitem__, name, original)
            os.environ[name] = "1"
        for target in blocked:
            stack.enter_context(patch(target, side_effect=AssertionError(f"offline test called {target}")))
        yield
