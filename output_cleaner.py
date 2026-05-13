"""Minimal output cleaner for VLM responses. Standalone — no external dependencies."""

import re


_IM_TOKEN_RE = re.compile(
    r"(?i)<\|?im_(start|end)\|?>|<im_(start|end)>|<\|endoftext\|>|<end_of_turn>|<start_of_turn>"
)
_THINK_BLOCK_RE = re.compile(
    r"<think(?:ing)?[^>]*>.*?</think(?:ing)?\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_THINK_SELF_CLOSING_RE = re.compile(r"<think(?:ing)?\s*/\s*>", flags=re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think(?:ing)?[^>]*>", flags=re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think(?:ing)?\s*>", flags=re.IGNORECASE)
_THINK_TOGGLE_RE = re.compile(r"<\|think_(?:on|off)\|>|/?no_think", flags=re.IGNORECASE)

_CODE_FENCE_RE = re.compile(r"^\s*```[\w-]*\s*$", re.MULTILINE)
_ROLE_PREFIX_RE = re.compile(
    r"^\s*(assistant|final|output|response|result|prompt|model)\s*:\s*",
    re.IGNORECASE | re.MULTILINE,
)


def clean_output(text: str) -> str:
    """Strip common LLM artifacts from VLM output."""
    if not text:
        return ""

    cleaned = text.strip()

    # Remove chat template tokens
    cleaned = _IM_TOKEN_RE.sub("", cleaned).strip()

    # ---- Gemma4 channel-based thinking ----
    # Pattern 1: Full block  <|channel>thought ... <channel|>real answer
    # Pattern 2: Partial — thinking text leaked WITHOUT opening tag, but <channel|> is present
    # Pattern 3: Opening tag present but no closing tag (truncated)
    #
    # Strategy: if <channel|> exists anywhere, take ONLY what comes AFTER the LAST <channel|>
    if "<channel|>" in cleaned:
        parts = cleaned.split("<channel|>")
        cleaned = parts[-1].strip()
    elif "<|channel>" in cleaned:
        # Unclosed thinking block — take only what comes BEFORE the FIRST <|channel>
        cleaned = cleaned.split("<|channel>")[0].strip()

    # ---- Standard <think> / <thinking> blocks (Qwen, etc.) ----
    cleaned = _THINK_TOGGLE_RE.sub("", cleaned).strip()
    cleaned = _THINK_SELF_CLOSING_RE.sub("", cleaned)
    # Remove complete blocks first.
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    # If generation started mid-thought and only the closing tag leaked, keep
    # the answer after the final close instead of preserving hidden reasoning.
    if _THINK_CLOSE_RE.search(cleaned) and not _THINK_OPEN_RE.search(cleaned):
        parts = _THINK_CLOSE_RE.split(cleaned)
        cleaned = parts[-1] if parts[-1].strip() else parts[0]
    else:
        # Remove stray closing tags.
        cleaned = _THINK_CLOSE_RE.sub("", cleaned)
    # Truncated thinking: open tag present but model hit max_tokens before </think>.
    # Qwen3.x always emits thinking BEFORE the answer, so everything from <think>
    # onwards is noise — discard it and keep only what preceded the tag.
    if _THINK_OPEN_RE.search(cleaned):
        cleaned = _THINK_OPEN_RE.split(cleaned, maxsplit=1)[0].strip()
    cleaned = cleaned.strip()

    # Remove code fences
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    # Remove role prefixes
    cleaned = _ROLE_PREFIX_RE.sub("", cleaned).strip()

    # Collapse excessive whitespace
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
