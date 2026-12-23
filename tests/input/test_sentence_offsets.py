"""Native hyperlink alignment after sentence segmentation."""

import pytest

from bibr.input.sentence_offsets import resolve_link_sentence


class TestLinkSentenceFallbacks:
    """The chain after the anchor offset: display text, URL, entry fallback, last."""

    @staticmethod
    def _sents(*texts):
        from types import SimpleNamespace

        return [SimpleNamespace(text=t, text_id=i) for i, t in enumerate(texts, start=1)]

    @pytest.mark.parametrize(
        ("link_text", "url", "fallback_id", "offset", "expected"),
        [
            # The offset lands on sentence 1, which holds neither the text nor
            # the URL, so the display-text search picks sentence 2.
            ("the data", "https://x.org/d", None, 0, 2),
            # No display text: the URL search picks the sentence printing it.
            ("", "https://x.org/d", None, None, 3),
            # Neither is printed: the entry's recorded sentence wins.
            ("gone", "https://y.org/", 1, None, 1),
            # Nothing matches and no fallback: the entry's last sentence.
            ("gone", "https://y.org/", None, None, 3),
        ],
    )
    def test_fallback_order(self, link_text, url, fallback_id, offset, expected):
        sents = self._sents("Intro text.", "See the data here.", "At https://x.org/d too.")
        entry = " ".join(s.text for s in sents)
        picked = resolve_link_sentence(sents, url, link_text, fallback_id, entry, offset)
        assert picked.text_id == expected

    def test_no_candidates_resolves_to_none(self):
        assert resolve_link_sentence([], "https://x.org", "x", None, "", None) is None
