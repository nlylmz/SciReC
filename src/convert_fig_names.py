import re
from typing import Optional, Callable

# Convert numeric -> letters: 1 -> A, 26 -> Z, 27 -> AA
def num_to_letters(n: int) -> str:
    if n <= 0:
        return "A"
    res = ""
    while n > 0:
        n -= 1
        res = chr(65 + (n % 26)) + res
        n //= 26
    return res

# This regex matches pure digit runs that are NOT immediately adjacent to letters.
# That prevents matching digits that are part of mixed tokens like '3a' or 'v1'.
_DIGIT_RE = re.compile(r'(?<![A-Za-z])(\d+)(?![A-Za-z])')

def transform_figure_label(label: Optional[str]) -> Optional[str]:
    """
    Transform numeric tokens in `label` by position:
      odd numeric positions -> numbers -> letters
      even numeric positions -> keep digits
    Does NOT change mixed tokens (digits adjacent to letters).
    Preserves all punctuation / special characters.
    """
    if label is None:
        return None

    # counter for order of numeric tokens seen in the label
    counter = {"i": 0}

    def _repl(match):
        counter["i"] += 1
        pos = counter["i"]
        digits = match.group(1)
        # Apply rule: odd positions -> letters, even -> keep digits
        if pos % 2 == 1:
            # convert
            try:
                n = int(digits)
                return num_to_letters(n)
            except Exception:
                return digits  # fallback, shouldn't happen for pure digits
        else:
            # keep digits unchanged
            return digits

    # Use sub to replace each matched pure-digit run using the replacement function
    return _DIGIT_RE.sub(_repl, label)

# Pattern to find text spans that start with 'Figure' or 'Fig' and then a short token
# Notes:
# - We allow optional dot/space after Figure/Fig and then capture up to 60 chars that exclude newlines.
# - Keeps punctuation intact. Tune max length if needed.
FIG_MENTION_RE = re.compile(
    r'\b(?:figure|fig(?:ure)?)\.?\s+'
    r'(?P<label>(?:[A-Za-z]+\.\d+(?:\.\d+)*|\d+(?:\.\d+)*)(?:\([a-z]\))?)',
    re.IGNORECASE
)

def replace_figures_in_text(text: str, transform_func):
    if not text:
        return text

    out_parts = []
    last_end = 0

    for m in FIG_MENTION_RE.finditer(text):
        start, end = m.span()
        label = m.group("label")

        new_label = transform_func(label)

        out_parts.append(text[last_end:start])
        out_parts.append(text[start:end].replace(label, new_label if new_label is not None else label))
        last_end = end

    out_parts.append(text[last_end:])
    return "".join(out_parts)


def reduce_book_title(title: str, slug_len: int = 4) -> str:
    if not title:
        return "BOOK"

    # Normalize whitespace
    words = [w for w in title.strip().split() if w]

    # Case 1: one word → slug
    if len(words) == 1:
        word = re.sub(r'[^a-zA-Z0-9]', '', words[0]).upper()
        return word[:slug_len]

    # Case 2: multiple words → initials
    return "".join(w[0].upper() for w in words if w[0].isalnum())

def letters_to_num(s: str) -> int:
    """Convert letters like A, Z, AA -> number (1, 26, 27)."""
    s = s.upper()
    n = 0
    for c in s:
        if not ('A' <= c <= 'Z'):
            raise ValueError("Invalid letter sequence")
        n = n * 26 + (ord(c) - 64)
    return n

# match pure-letter runs that are not adjacent to digits
_LETTER_RE = re.compile(r'([A-Za-z]+)(?=\.)')


def reverse_transform_figure_label(text: Optional[str]) -> Optional[str]:
    """
    Reverse transformation applied only to Figure/Fig mention spans.
    Only the figure label is transformed; surrounding text is untouched.
    """
    if text is None:
        return None

    def _process_mention(match: re.Match) -> str:
        label = match.group("label")

        def _repl_letters(m: re.Match) -> str:
            letters = m.group(1)
            try:
                return str(letters_to_num(letters))
            except Exception:
                return letters

        # Convert every pure-letter token in the label
        new_label = _LETTER_RE.sub(_repl_letters, label)

        # Keep the original Figure/Fig text exactly as matched
        return match.group(0).replace(label, new_label, 1)

    return FIG_MENTION_RE.sub(_process_mention, text)