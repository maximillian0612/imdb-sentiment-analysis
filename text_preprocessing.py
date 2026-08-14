"""
text_preprocessing.py
----------------------
Shared text cleaning, imported by BOTH train.py and app.py -- same
training/serving-skew prevention pattern as features.py in Project 3.
If app.py cleaned text even slightly differently than train.py did, the
model would silently see out-of-distribution input at inference time.
"""

import re

_HTML_TAG_PATTERN = re.compile(r"<br\s*/?>|<[^>]+>")
_WHITESPACE_PATTERN = re.compile(r"\s+")
# C0 control chars (except tab/newline, which _WHITESPACE_PATTERN handles)
# and C1 control chars (\x7f-\x9f). This dataset has stray characters in
# this range in a handful of reviews -- almost certainly mojibake from an
# earlier encoding mismatch, long before this project touched the data.
# Left in, they can crash downstream tools (e.g. Keras's model-saving code
# on Windows, which opens files using the OS's default text encoding).
# Stripping them here, once, at the source, is more robust than patching
# every tool that might choke on them later.
_CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def clean_text(text: str) -> str:
    """
    Strips HTML tags (this dataset has raw '<br />' line breaks baked into
    ~58% of reviews), removes stray control characters, and collapses
    whitespace.

    Deliberately does NOT lowercase or strip punctuation here -- both
    TfidfVectorizer and Keras's TextVectorization do that themselves
    downstream, and doing it twice risks the two models seeing subtly
    different text.
    """
    text = _HTML_TAG_PATTERN.sub(" ", text)
    text = _CONTROL_CHAR_PATTERN.sub("", text)
    text = _WHITESPACE_PATTERN.sub(" ", text).strip()
    return text
