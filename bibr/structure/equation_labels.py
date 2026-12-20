"""Printed equation labels shared by native readers, reference detection and export."""

import re

# Common journal and appendix labels, including 2a, 2.3, S2 and A.1.
EQUATION_LABEL = r"(?:\b[A-Z]\.?)?[0-9]+(?:\.[0-9]+)*[a-zA-Z]?"
PARENTHESIZED_LABEL = re.compile(rf"\(\s*({EQUATION_LABEL})\s*\)")
_TRAILING_LABEL = re.compile(rf"(?:^|\s){PARENTHESIZED_LABEL.pattern}\s*$")
_TAG = re.compile(r"\\tag\{([^}]+)\}\s*$")


def display_label(expression: str) -> str | None:
    """Read the printed label from a trailing LaTeX tag or parenthesized number."""
    if match := _TAG.search(expression):
        return match.group(1).strip().strip("()").strip() or None
    if match := _TRAILING_LABEL.search(expression):
        return match.group(1)
    return None
