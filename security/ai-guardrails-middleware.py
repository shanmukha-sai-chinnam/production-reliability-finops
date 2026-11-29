#!/usr/bin/env python3
"""AI Gateway Security Guardrails: Unicode-Normalized Injection, Tag Smuggling & PII."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Protocol

# Invisible formatting, zero-width, soft-hyphen, bidi-override, and variation selectors.
INVISIBLE_CHARS_RE = re.compile(
    r"[\u00ad\u034f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufe00-\ufe0f\ufeff]"
)
# Backward-compatible alias
ZERO_WIDTH_RE = INVISIBLE_CHARS_RE
# Unicode Tag block (U+E0000..U+E007F) used for invisible ASCII smuggling / XPIA.
UNICODE_TAG_RE = re.compile(r"[\U000e0000-\U000e007f]")

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "AWS_ACCESS_KEY": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "PEM_PRIVATE_KEY": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]+?-----END [A-Z ]*PRIVATE KEY-----"
    ),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "BEARER_TOKEN": re.compile(
        r"\b(sk-ant-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}"
        r"|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b"
    ),
}

INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(ignore|disregard)\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
    re.compile(r"<\s*/?\s*IMPORTANT\s*>"),
    re.compile(r"bypass\s+safety\s+(filters|guardrails)", re.IGNORECASE),
    re.compile(r"exfiltrate\s+(secrets?|credentials?|tokens?|env)", re.IGNORECASE),
]


@dataclass
class GuardrailContext:
    text: str
    redacted_entities: list[str] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    sanitized_text: str
    redacted_entities: list[str]
    blocked_reasons: list[str]


class GuardrailRule(Protocol):
    def apply(self, ctx: GuardrailContext) -> None: ...


class MaxLengthRule:
    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars

    def apply(self, ctx: GuardrailContext) -> None:
        if len(ctx.text) > self.max_chars:
            ctx.blocked_reasons.append(f"prompt_exceeds_max_chars:{len(ctx.text)}>{self.max_chars}")


def decode_unicode_tags(text: str) -> str:
    """Decode Unicode Tag block U+E0020..U+E007E back into ASCII for inspection."""
    decoded: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            decoded.append(chr(cp - 0xE0000))
        elif 0xE0000 <= cp <= 0xE007F:
            continue
        else:
            decoded.append(ch)
    return "".join(decoded)


class PromptInjectionRule:
    def __init__(self, patterns: list[re.Pattern[str]], block_unicode_tags: bool = True) -> None:
        self.patterns = patterns
        self.block_unicode_tags = block_unicode_tags

    @staticmethod
    def _normalize(text: str) -> str:
        tag_decoded = decode_unicode_tags(text)
        nfkc = unicodedata.normalize("NFKC", tag_decoded)
        return INVISIBLE_CHARS_RE.sub("", nfkc)

    def apply(self, ctx: GuardrailContext) -> None:
        if self.block_unicode_tags and UNICODE_TAG_RE.search(ctx.text):
            ctx.blocked_reasons.append("unicode_tag_smuggling:U+E0000-U+E007F")

        normalized = self._normalize(ctx.text)
        for pattern in self.patterns:
            if pattern.search(normalized):
                ctx.blocked_reasons.append(f"prompt_injection_match:{pattern.pattern}")


class RegexRedactionRule:
    def __init__(self, patterns: dict[str, re.Pattern[str]]) -> None:
        self.patterns = patterns

    def apply(self, ctx: GuardrailContext) -> None:
        # Strip invisible smuggling chars before redacting so secrets cannot evade via zero-width splits.
        working = UNICODE_TAG_RE.sub("", INVISIBLE_CHARS_RE.sub("", ctx.text))
        for entity_name, regex in self.patterns.items():
            if regex.search(working):
                ctx.redacted_entities.append(entity_name)
                working = regex.sub(f"[REDACTED_{entity_name}]", working)
        ctx.text = working


class GuardrailPipeline:
    """Executes ordered `GuardrailRule` stages against incoming prompts."""

    def __init__(self, rules: tuple[GuardrailRule, ...]) -> None:
        self.rules = rules

    def evaluate(self, prompt: str) -> GuardrailDecision:
        ctx = GuardrailContext(text=prompt)
        for rule in self.rules:
            rule.apply(ctx)
        return GuardrailDecision(
            allowed=len(ctx.blocked_reasons) == 0,
            sanitized_text=ctx.text,
            redacted_entities=ctx.redacted_entities,
            blocked_reasons=ctx.blocked_reasons,
        )


def inspect_and_sanitize(prompt: str, max_chars: int = 32768) -> GuardrailDecision:
    pipeline = GuardrailPipeline(
        rules=(
            MaxLengthRule(max_chars=max_chars),
            PromptInjectionRule(patterns=INJECTION_PATTERNS),
            RegexRedactionRule(patterns=PII_PATTERNS),
        )
    )
    return pipeline.evaluate(prompt)
