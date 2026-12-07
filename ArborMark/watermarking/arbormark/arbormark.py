"""AST-guided watermark insertion and Unique token-ID detection."""

import hashlib
from collections import OrderedDict
from math import sqrt
from os.path import commonprefix

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from ..base import BaseWatermark
from .ast_classifier import TreeSitterClassifier
from utilities.transformers_config import TransformersConfig


ABLATIONS = ("full", "wo_global_partition", "wo_ast_consistency", "wo_ast_eligibility")


class ArbormarkConfig:
    def __init__(self, transformers_config: TransformersConfig, *args, **kwargs):
        self.gamma = kwargs["gamma"]
        self.delta = kwargs["delta"]
        self.hash_key = kwargs["hash_key"]
        self.z_threshold = kwargs["z_threshold"]
        self.language = kwargs["language"]
        self.ablation = kwargs.get("ablation", "full")
        if self.ablation not in ABLATIONS:
            raise ValueError(f"Unknown ArborMark ablation: {self.ablation}")
        self.partition_mode = "prefix" if self.ablation == "wo_global_partition" else "global"
        prefix_length = int(kwargs.get("prefix_length") or 0)
        if prefix_length < 0:
            raise ValueError("prefix_length cannot be negative.")
        self.prefix_length = max(1, prefix_length) if self.partition_mode == "prefix" else 0
        self.scope_memory = self.ablation != "wo_ast_consistency"
        self.ast_eligibility = self.ablation != "wo_ast_eligibility"
        if not 0 < self.gamma < 1:
            raise ValueError("gamma must lie strictly between 0 and 1.")
        self.generation_model = transformers_config.model
        self.generation_tokenizer = transformers_config.tokenizer
        self.vocab_size = len(self.generation_tokenizer)
        self.device = transformers_config.device
        self.gen_kwargs = transformers_config.gen_kwargs


class ArbormarkUtils:
    def __init__(self, config, *args, **kwargs):
        self.config = config
        self.classifier = TreeSitterClassifier(config.language)
        self.skipping_rule = kwargs.get("skipping_rule", "all_pl")
        self.watermark_on_pl = str(kwargs.get("watermark_on_pl", "False")) == "True"
        # A token's partition is independent of position, AST, and compute device.
        self.key = hashlib.sha256(str(config.hash_key).encode("ascii")).digest()
        self.cutoff = int(config.gamma * (1 << 64))
        self.special_ids = set(config.generation_tokenizer.all_special_ids)
        self.green = self._mask(self.key)
        self._prefix_masks = OrderedDict()

    def _hit(self, token_id, key):
        digest = hashlib.blake2b(int(token_id).to_bytes(8, "big"), key=key,
                                 digest_size=8).digest()
        return int.from_bytes(digest, "big") < self.cutoff

    def _mask(self, key):
        return torch.tensor([self._hit(i, key) for i in range(self.config.vocab_size)],
                            dtype=torch.bool, device=self.config.device)

    def _prefix_key(self, context):
        # Only this ablation incorporates the preceding token IDs in the key.
        encoded = b"".join(int(token).to_bytes(8, "big") for token in context)
        return hashlib.blake2b(encoded, key=self.key, digest_size=32,
                               person=b"ArborPrefix").digest()

    def green_mask(self, input_ids):
        if self.config.partition_mode == "global":
            return self.green
        length = self.config.prefix_length
        if len(input_ids) < length:
            raise ValueError("Insufficient tokens for the prefix partition.")
        context = tuple(int(token) for token in input_ids[-length:])
        if context not in self._prefix_masks:
            self._prefix_masks[context] = self._mask(self._prefix_key(context))
            if len(self._prefix_masks) > 32:
                self._prefix_masks.popitem(last=False)
        self._prefix_masks.move_to_end(context)
        return self._prefix_masks[context]

    def get_greenlist_ids(self, input_ids):
        return self.green_mask(input_ids).to(input_ids.device).nonzero(as_tuple=True)[0]

    def eligible(self, category):
        if not self.config.ast_eligibility:
            return True
        syntax = {"keyword", "operator", "delimiter", "type_keyword", "whitespace"}
        rules = {"keywords": "keyword", "operators": "operator", "delimiters": "delimiter",
                 "types": "type_keyword", "whitespaces": "whitespace"}
        if category == "unknown":
            return False
        selected = (category in syntax if self.skipping_rule == "all_pl"
                    else category == rules.get(self.skipping_rule))
        return selected if self.watermark_on_pl else not selected

    def _get_token_byte_ranges(self, input_ids):
        tokenizer = self.config.generation_tokenizer
        ids = input_ids.tolist()
        full_text = tokenizer.decode(ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
        # A byte-level token may end in the middle of a UTF-8 code point.
        # Assign its unresolved bytes when decoding completes the character.
        ranges, texts = [], []
        start = 0
        for end_id in range(1, len(ids) + 1):
            prefix = tokenizer.decode(ids[:end_id], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
            end = len(commonprefix((prefix, full_text)).encode("utf-8"))
            ranges.append((start, end))
            texts.append(prefix.encode("utf-8")[start:end].decode("utf-8"))
            start = end
        return full_text, ranges, texts

    def score_sequence(self, input_ids, spans=None):
        """Score distinct eligible token IDs, or context-token tuples for the prefix ablation."""
        if spans is None:
            spans = self._get_token_byte_ranges(input_ids)
        text, byte_ranges, token_texts = spans
        categories = (self.classifier.classify_all_tokens(
            text.encode("utf-8"), byte_ranges, token_texts)
            if self.config.ast_eligibility else ["all"] * len(input_ids))
        ids = input_ids.tolist()
        start = self.config.prefix_length
        weights = [int(i >= start and token not in self.special_ids and self.eligible(category))
                   for i, (token, category) in enumerate(zip(ids, categories))]
        # Filter first; use original contexts for the prefix-conditioned ablation.
        seen = set()
        for i, token in enumerate(ids):
            if weights[i]:
                unit = tuple(ids[i-start:i+1]) if self.config.partition_mode == "prefix" else token
                weights[i] = int(unit not in seen)
                seen.add(unit)
        if self.config.partition_mode == "global":
            flags = self.green.to(input_ids.device)[input_ids].long().tolist()
        else:
            # Detection needs one membership test per position, not a full mask.
            flags = [int(self._hit(token, self._prefix_key(ids[i-start:i])))
                     if i >= start else 0 for i, token in enumerate(ids)]
        count = sum(weights)
        hits = sum(hit * weight for hit, weight in zip(flags, weights))
        gamma = self.config.gamma
        score = (hits - gamma * count) / sqrt(count * gamma * (1 - gamma)) if count else 0.0
        return score, flags, weights


def _point(source, end):
    return source.count(b"\n", 0, end), end - source.rfind(b"\n", 0, end) - 1


class ArbormarkLogitsProcessor(LogitsProcessor):
    def __init__(self, config, utils, *args, **kwargs):
        self.config = config
        self.utils = utils
        self.classifier = utils.classifier
        self._previous = {}
        self._source = b""
        self._tree = None
        self._special = set(config.generation_tokenizer.all_special_ids)

    def _parse(self, source):
        if self._tree is not None and source != self._source:
            # The model can sample a token different from the tentative one.
            start = len(commonprefix((self._source, source)))
            self._tree.edit(start, len(self._source), len(source),
                            _point(source, start), _point(self._source, len(self._source)),
                            _point(source, len(source)))
        if source != self._source or self._tree is None:
            self._tree = self.classifier.parse(source, self._tree)
            self._source = source
        return self._tree

    def _memory(self, ids):
        if not self.config.scope_memory:
            return {}, {}
        # Follow the actual sampled prefix, including when beam rows are reordered.
        parent = self._previous.get(ids[:-1])
        if parent is None:
            return {}, {}
        forward, reverse, pending = parent
        sampled = ids[-1]
        if pending is not None and sampled not in self._special:
            scope, raw = pending
            if (scope, sampled) not in reverse:
                forward = forward.copy()
                reverse = reverse.copy()
                forward[scope, raw] = sampled
                reverse[scope, sampled] = raw
        return forward, reverse

    def __call__(self, input_ids, scores):
        tokenizer = self.config.generation_tokenizer
        size = self.config.vocab_size
        if scores.shape[-1] < size:
            raise ValueError("The model output vocabulary is smaller than the tokenizer vocabulary.")
        updated = scores.clone()
        updated[:, size:] = -torch.inf
        next_state = {}
        decode = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for index, row in enumerate(input_ids.tolist()):
            ids = tuple(row)
            forward, reverse = self._memory(ids)
            next_state[ids] = (forward, reverse, None)
            logits = updated[index, :size]
            if len(row) < self.config.prefix_length:
                continue
            green = self.utils.green_mask(row).to(scores.device)
            raw = int(logits.argmax().item())
            if raw in self._special:
                continue
            prefix = tokenizer.decode(row, **decode)
            trial = tokenizer.decode([*row, raw], **decode)
            start = len(commonprefix((prefix, trial)).encode("utf-8"))
            source = trial.encode("utf-8")
            token_text = source[start:].decode("utf-8")
            tree = self._parse(source)
            category = self.classifier.classify_token(source, token_text, start, len(source), tree)
            if not self.utils.eligible(category):
                continue

            scope = (self.classifier.token_scope(source, start, len(source), tree)
                     if self.config.scope_memory else None)
            remembered = forward.get((scope, raw))
            if remembered is not None:
                if not torch.isfinite(logits[remembered]):
                    raise RuntimeError("A decoding constraint blocks a recorded substitution. "
                                       "Use compatible decoding settings, e.g. no_repeat_ngram_size=0.")
                logits.fill_(-torch.inf)
                logits[remembered] = 0
                continue

            biased = logits + green.to(logits.dtype) * self.config.delta
            if scope is not None:
                occupied = [token for owner, token in reverse if owner == scope]
                if occupied:
                    biased[occupied] = -torch.inf
                    if not torch.isfinite(biased).any():
                        raise RuntimeError("No candidate satisfies the scope mapping and decoding constraints.")
                next_state[ids] = (forward, reverse, (scope, raw))
            logits.copy_(biased)
        self._previous = next_state
        return updated


class Arbormark(BaseWatermark):
    def __init__(self, transformers_config: TransformersConfig, *args, **kwargs):
        self.config = ArbormarkConfig(transformers_config, **kwargs)
        self.utils = ArbormarkUtils(self.config, **kwargs)

    def generate_watermarked_text(self, prompt, *args, **kwargs):
        tokenizer = self.config.generation_tokenizer
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)
        processor = ArbormarkLogitsProcessor(self.config, self.utils)
        output = self.config.generation_model.generate(
            **encoded, logits_processor=LogitsProcessorList([processor]), **self.config.gen_kwargs)
        return tokenizer.batch_decode(output, skip_special_tokens=True)[0]

    def detect_watermark(self, text, return_dict=True, *args, **kwargs):
        tokenizer = self.config.generation_tokenizer
        fast = tokenizer.is_fast
        encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False,
                            return_offsets_mapping=fast)
        ids = encoded["input_ids"][0].to(self.config.device)
        spans = None
        if fast:
            offsets = encoded["offset_mapping"][0].tolist()
            byte_at = [0]
            for char in text:
                byte_at.append(byte_at[-1] + len(char.encode("utf-8")))
            spans = (text, [(byte_at[a], byte_at[b]) for a, b in offsets],
                     [text[a:b] for a, b in offsets])
        score, _, _ = self.utils.score_sequence(ids, spans)
        marked = score > self.config.z_threshold
        return {"is_watermarked": marked, "score": score} if return_dict else (marked, score)

