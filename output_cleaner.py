"""Minimal output cleaner for VLM responses. Standalone — no external dependencies."""

import re


_IM_TOKEN_RE = re.compile(
    r"(?i)<\|?im_(start|end)\|?>|<im_(start|end)>|<\|endoftext\|>|<end_of_turn>|<start_of_turn>"
)
_THINK_BLOCK_RE = re.compile(r"<think[^>]*>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think[^>]*>", flags=re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", flags=re.IGNORECASE)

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

    # ---- Standard <think> blocks (Qwen, etc.) ----
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _THINK_CLOSE_RE.sub("", cleaned)
    if _THINK_OPEN_RE.search(cleaned):
        cleaned = _THINK_OPEN_RE.sub("", cleaned)
        parts = re.split(r"\n\s*\n", cleaned, maxsplit=1)
        if len(parts) == 2:
            cleaned = parts[1]
    cleaned = cleaned.strip()

    # Remove code fences
    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()

    # Remove role prefixes
    cleaned = _ROLE_PREFIX_RE.sub("", cleaned).strip()

    # Collapse excessive whitespace
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
