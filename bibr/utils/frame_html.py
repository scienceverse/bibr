"""HTML of a table with every cell in full, also when several papers are read at once."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

# While pandas renders a table it lifts its limit of 50 characters per cell in a global
# option. With two renders at once, one puts the limit back while the other still writes.
_RENDER_LOCK = threading.Lock()


def frame_html(df: pd.DataFrame) -> str:
    """``df`` as an HTML table without its index."""
    with _RENDER_LOCK:
        return df.to_html(index=False)
