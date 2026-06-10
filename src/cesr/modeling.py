from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cesr.prompts import LETTERS


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def resolve_dtype(dtype: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


@dataclass
class ScoreResult:
    logits: dict[str, float]
    logprobs: dict[str, float]
    predicted_letter: str
    predicted_output: int
    correct: bool
    correct_logprob: float
    margin: float


class ModelRunner:
    def __init__(self, model_config: dict[str, Any]):
        self.model_id = model_config["model_id"]
        self.device = resolve_device(model_config.get("device", "auto"))
        self.dtype = resolve_dtype(model_config.get("dtype", "float16"))
        if self.device.type == "mps" and self.dtype is torch.bfloat16:
            raise ValueError("PyTorch MPS does not support bfloat16 matmul in this environment.")
        self.leading_space_letters = bool(model_config.get("score_leading_space_letters", True))
        trust_remote_code = bool(model_config.get("trust_remote_code", True))
        local_files_only = bool(model_config.get("local_files_only", False))
        device_map = model_config.get("device_map")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
            "dtype": self.dtype,
            "low_cpu_mem_usage": True,
        }
        if device_map:
            load_kwargs["device_map"] = device_map
        if model_config.get("attn_implementation"):
            load_kwargs["attn_implementation"] = model_config["attn_implementation"]
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        self.model.eval()
        if device_map:
            self.device = self._model_input_device()
        else:
            self.model.to(self.device)
        self.choice_token_ids = self._choice_token_ids()
        self.layers = self._decoder_layers()

    def _model_input_device(self) -> torch.device:
        with contextlib.suppress(AttributeError):
            device = self.model.device
            if device is not None and str(device) != "meta":
                return torch.device(device)
        for param in self.model.parameters():
            if param.device.type != "meta":
                return param.device
        return self.device

    def _choice_token_ids(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for letter in LETTERS:
            candidates = []
            if self.leading_space_letters:
                candidates.append(" " + letter)
            candidates.append(letter)
            for text in candidates:
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if len(ids) == 1:
                    out[letter] = ids[0]
                    break
            if letter not in out:
                raise ValueError(f"Could not find a single token for answer letter {letter}.")
        return out

    def _decoder_layers(self):
        candidates = [
            ("model.layers", lambda m: m.model.layers),
            ("model.language_model.layers", lambda m: m.model.language_model.layers),
            ("language_model.layers", lambda m: m.language_model.layers),
        ]
        for _, getter in candidates:
            with contextlib.suppress(AttributeError):
                layers = getter(self.model)
                if len(layers) > 0:
                    return layers
        raise ValueError("Could not find decoder layers on model.")

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def encode(self, prompt: str, return_offsets: bool = False) -> dict[str, Any]:
        kwargs = {
            "return_tensors": "pt",
            "add_special_tokens": True,
        }
        if return_offsets:
            kwargs["return_offsets_mapping"] = True
        enc = self.tokenizer(prompt, **kwargs)
        offsets = enc.pop("offset_mapping", None)
        batch = {k: v.to(self.device) for k, v in enc.items()}
        if offsets is not None:
            batch["offset_mapping"] = offsets
        return batch

    def token_positions(self, prompt: str, position_char_ends: dict[str, int]) -> dict[str, int]:
        enc = self.tokenizer(
            prompt,
            return_offsets_mapping=True,
            return_tensors="pt",
            add_special_tokens=True,
        )
        offsets = enc["offset_mapping"][0].tolist()
        input_len = int(enc["input_ids"].shape[1])
        positions: dict[str, int] = {}
        for name, char_end in position_char_ends.items():
            if char_end >= len(prompt):
                positions[name] = input_len - 1
                continue
            eligible = [
                idx
                for idx, (start, end) in enumerate(offsets)
                if end > 0 and end <= char_end and start <= char_end
            ]
            if not eligible:
                positions[name] = 0
            else:
                positions[name] = max(eligible)
        return positions

    @torch.inference_mode()
    def score(self, example: dict[str, Any]) -> ScoreResult:
        batch = self.encode(example["prompt"])
        outputs = self.model(**batch, use_cache=False, logits_to_keep=1)
        logits_tensor = outputs.logits[0, -1, :]
        choice_logits = {
            letter: float(logits_tensor[token_id].detach().float().cpu())
            for letter, token_id in self.choice_token_ids.items()
        }
        token_ids = torch.tensor(
            [self.choice_token_ids[letter] for letter in LETTERS],
            device=logits_tensor.device,
            dtype=torch.long,
        )
        choice_logprobs_tensor = torch.log_softmax(logits_tensor[token_ids].float(), dim=-1)
        choice_logprobs = {
            letter: float(choice_logprobs_tensor[idx].detach().cpu())
            for idx, letter in enumerate(LETTERS)
        }
        predicted_letter = max(choice_logits, key=choice_logits.get)
        predicted_output = int(example["choices"][predicted_letter])
        correct_letter = example["correct_letter"]
        correct = predicted_letter == correct_letter
        incorrect_logits = [
            value for letter, value in choice_logits.items() if letter != correct_letter
        ]
        margin = choice_logits[correct_letter] - max(incorrect_logits)
        return ScoreResult(
            logits=choice_logits,
            logprobs=choice_logprobs,
            predicted_letter=predicted_letter,
            predicted_output=predicted_output,
            correct=correct,
            correct_logprob=choice_logprobs[correct_letter],
            margin=float(margin),
        )

    @torch.inference_mode()
    def hidden_states(
        self,
        prompt: str,
        layers: list[int],
        token_positions: dict[str, int],
    ) -> dict[tuple[int, str], np.ndarray]:
        batch = self.encode(prompt)
        outputs = self.model(
            **batch,
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise ValueError("Model did not return hidden states.")
        out: dict[tuple[int, str], np.ndarray] = {}
        for layer in layers:
            source = hidden_states[layer + 1]
            for pos_name, pos_idx in token_positions.items():
                if pos_idx < source.shape[1]:
                    out[(layer, pos_name)] = (
                        source[0, pos_idx, :].detach().float().cpu().numpy().astype(np.float16)
                    )
        return out

    def _component_module(self, layer: int, component: str):
        block = self.layers[layer]
        if component == "resid_post":
            return block
        if component == "attn":
            return block.self_attn
        if component == "mlp":
            return block.mlp
        raise ValueError(f"Unknown patch component: {component}")

    @staticmethod
    def _first_tensor(output):
        if isinstance(output, torch.Tensor):
            return output
        if isinstance(output, tuple):
            return output[0]
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        raise TypeError(f"Unsupported hook output type: {type(output)!r}")

    @staticmethod
    def _replace_first_tensor(output, tensor):
        if isinstance(output, torch.Tensor):
            return tensor
        if isinstance(output, tuple):
            return (tensor,) + output[1:]
        if hasattr(output, "last_hidden_state"):
            output.last_hidden_state = tensor
            return output
        raise TypeError(f"Unsupported hook output type: {type(output)!r}")

    @torch.inference_mode()
    def capture_component_vector(
        self,
        prompt: str,
        layer: int,
        position: int,
        component: str = "resid_post",
    ) -> torch.Tensor:
        module = self._component_module(layer, component)
        captured: dict[str, torch.Tensor] = {}

        def hook(_module, _inputs, output):
            tensor = self._first_tensor(output)
            captured["value"] = tensor[0, position, :].detach().clone()
            return output

        handle = module.register_forward_hook(hook)
        try:
            batch = self.encode(prompt)
            self.model(**batch, use_cache=False, logits_to_keep=1)
        finally:
            handle.remove()
        if "value" not in captured:
            raise RuntimeError("Hook did not capture an activation vector.")
        return captured["value"]

    @torch.inference_mode()
    def score_with_patch(
        self,
        example: dict[str, Any],
        layer: int,
        position: int,
        clean_vector: torch.Tensor,
        component: str = "resid_post",
    ) -> ScoreResult:
        module = self._component_module(layer, component)

        def hook(_module, _inputs, output):
            tensor = self._first_tensor(output)
            patched = tensor.clone()
            patched[0, position, :] = clean_vector.to(device=patched.device, dtype=patched.dtype)
            return self._replace_first_tensor(output, patched)

        handle = module.register_forward_hook(hook)
        try:
            return self.score(example)
        finally:
            handle.remove()


def resolve_layers(spec: Any, num_layers: int) -> list[int]:
    if isinstance(spec, list):
        return sorted({int(x) for x in spec if 0 <= int(x) < num_layers})
    if spec == "all":
        return list(range(num_layers))
    if isinstance(spec, str) and spec.startswith("every_"):
        stride = int(spec.split("_", maxsplit=1)[1])
        layers = list(range(0, num_layers, stride))
        if num_layers - 1 not in layers:
            layers.append(num_layers - 1)
        return layers
    raise ValueError(f"Unsupported layer spec: {spec}")
