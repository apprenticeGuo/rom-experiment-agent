"""Offline Qwen tool-calling client with optional, lazily loaded ML dependencies."""

import copy
import json
import uuid
from pathlib import Path


def _reject_nonfinite(value):
    raise ValueError(f"Nonfinite JSON number is unsupported: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


_DECODER = json.JSONDecoder(
    parse_constant=_reject_nonfinite,
    object_pairs_hook=_unique_object,
)


def normalize_messages(messages):
    """Convert OpenAI argument strings to the objects expected by Qwen's template."""
    normalized = copy.deepcopy(messages)
    for message in normalized:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call["function"]
            arguments = function["arguments"]
            if isinstance(arguments, str):
                arguments = _DECODER.decode(arguments)
            if not isinstance(arguments, dict):
                raise ValueError("Assistant tool arguments must be JSON objects")
            # JSON floats can overflow to infinity even without NaN/Infinity literals.
            json.dumps(arguments, allow_nan=False)
            function["arguments"] = arguments
    return normalized


def parse_tool_output(text):
    """Parse complete Qwen tool blocks, retaining malformed output as ordinary text.

    All blocks must be valid before any tool call is returned. The controller can
    request another model response when this message has no executable calls.
    """
    text = text.strip()
    end_tokens = ("<|im_end|>", "<|endoftext|>")
    while any(text.endswith(token) for token in end_tokens):
        for token in end_tokens:
            if text.endswith(token):
                text = text[: -len(token)].rstrip()
                break
    message = {"role": "assistant", "content": text}
    opening, closing = "<tool_call>", "</tool_call>"
    position = 0
    content_parts = []
    calls = []
    try:
        while True:
            start = text.find(opening, position)
            if start == -1:
                trailing = text[position:]
                if closing in trailing:
                    raise ValueError("Unmatched closing tool tag")
                content_parts.append(trailing)
                break
            prefix = text[position:start]
            if closing in prefix:
                raise ValueError("Unmatched closing tool tag")
            content_parts.append(prefix)
            body_start = start + len(opening)
            while body_start < len(text) and text[body_start].isspace():
                body_start += 1
            body, body_end = _DECODER.raw_decode(text, body_start)
            close_start = body_end
            while close_start < len(text) and text[close_start].isspace():
                close_start += 1
            if not text.startswith(closing, close_start):
                raise ValueError("Tool block must end immediately after its JSON object")
            if not isinstance(body, dict):
                raise ValueError("Tool call must be an object")
            name = body.get("name")
            arguments = body.get("arguments")
            if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
                raise ValueError("Tool call requires a name and an arguments object")
            argument_text = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            calls.append({
                "id": "local_" + uuid.uuid4().hex,
                "type": "function",
                "function": {"name": name, "arguments": argument_text},
            })
            position = close_start + len(closing)
    except (ValueError, TypeError):
        return message
    if calls:
        message["content"] = "".join(content_parts).strip() or None
        message["tool_calls"] = calls
    return message


class LocalClient:
    def __init__(self, model_path, device="cuda", max_new_tokens=512):
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError("model_path must point to an existing local model directory")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Local inference requires the optional torch and transformers dependencies") from exc
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select device='cpu' or install CUDA-enabled PyTorch")
        dtype = torch.float16 if target.type == "cuda" else torch.float32
        self.model = "local:" + path.name
        self.model_path = str(path)
        self.max_new_tokens = max_new_tokens
        self._candidates = None
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False,
        )
        self.language_model = AutoModelForCausalLM.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False, torch_dtype=dtype,
        ).to(target).eval()

    def set_tool_candidates(self, candidates):
        """Set the finite legal calls for this workflow step, before generation."""
        if not candidates:
            raise ValueError("At least one legal tool call is required")
        self._candidates = copy.deepcopy(candidates)

    def complete(self, messages, tools):
        prompt = self.tokenizer.apply_chat_template(
            normalize_messages(messages),
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False,
        ).to(self.language_model.device)
        prompt_tokens = inputs["input_ids"].shape[1]
        context_limit = getattr(self.language_model.config, "max_position_embeddings", None)
        if context_limit is not None and prompt_tokens + self.max_new_tokens > context_limit:
            raise RuntimeError("Conversation plus requested output exceeds the local model context capacity")
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        decoding_options = {}
        if self._candidates is not None:
            # Constrain syntax and the finite search space, without choosing the
            # configuration. At each branching token the model's logits decide.
            sequences = [self.tokenizer.encode(
                '<tool_call>\n' + json.dumps(call, ensure_ascii=False) + '\n</tool_call>',
                add_special_tokens=False,
            ) for call in self._candidates]
            decoding_options["prefix_allowed_tokens_fn"] = CandidateTrie(
                sequences, prompt_tokens, self.tokenizer.eos_token_id,
            )
        with self._torch.inference_mode():
            output = self.language_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                use_cache=True,
                pad_token_id=pad_token_id,
                tokenizer=self.tokenizer,
                stop_strings=["</tool_call>"],
                **decoding_options,
            )
        generated = output[0, prompt_tokens:]
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        completion_tokens = generated.shape[0]
        usage = {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens + completion_tokens),
        }
        return parse_tool_output(text), usage


class CandidateTrie:
    """A finite token grammar for Hugging Face constrained greedy generation."""

    def __init__(self, sequences, prompt_length, eos_token_id):
        self.root = {}
        self.prompt_length = prompt_length
        self.eos_token_id = eos_token_id
        for sequence in sequences:
            node = self.root
            for token in sequence:
                node = node.setdefault(int(token), {})
            node[eos_token_id] = {}
        if not self.root:
            raise ValueError("Candidate grammar cannot be empty")

    def __call__(self, batch_id, input_ids):
        node = self.root
        for token in input_ids[self.prompt_length:]:
            token = int(token)
            if token not in node:
                raise ValueError("Generated token prefix is outside the candidate grammar")
            node = node[token]
        return list(node) or [self.eos_token_id]
