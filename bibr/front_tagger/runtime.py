"""ONNX Runtime front-matter tagger: encoder emissions + numpy CRF.

The bundle is an ``onnx/`` directory like the reference parser's: the manifest
(``bibr_onnx.json``) carries the tag set, the feature keys the model was
trained on and the CRF parameters; ``model.onnx`` maps ``input_ids``,
``attention_mask`` and ``token_features`` to ``emissions``.

The input string is tokenized without special tokens. Each subtoken takes the
feature row of the first word its offsets overlap (a zero row between
regions), and a word's tag and confidence are those of the first subtoken that
starts in it. A word no subtoken starts in (``","`` folded into ``"Smith,"``,
most kanji under a SentencePiece vocabulary) takes the ``I-`` form of the tag
of the subtoken that covers it, the label training gives it. Inputs longer
than the bundle's ``max_length`` run in overlapping windows; every token keeps
the emissions of the window it sits deepest in, and one CRF pass decodes the
stitched sequence.
"""

from __future__ import annotations

import logging
import re
import sys
import threading
from dataclasses import replace
from functools import partial
from itertools import islice, takewhile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from bibr.front_tagger.contract import CONTRACT_VERSION, FEATURE_KEYS, TaggerInput
from bibr.ner.crf_numpy import marginals, viterbi_decode
from bibr.utils.ml_runtime import ONNX_MODEL, read_onnx_manifest

if TYPE_CHECKING:
    from collections.abc import Sequence

    from bibr.config import GlobalSettings
    from bibr.extract.front_role_features import FrontRegion
    from bibr.front_tagger.assemble import TaggedFrontMatter

logger = logging.getLogger(__name__)


def _words_of_tokens(offsets: list[tuple[int, int]], inp: TaggerInput) -> list[list[int]]:
    """Indexes of the words each token overlaps, in order; empty for whitespace
    and region breaks."""
    out: list[list[int]] = []
    w = 0
    words = inp.words
    for start, end in offsets:
        while w < len(words) and words[w].end <= start:
            w += 1
        hit: list[int] = []
        k = w
        while k < len(words) and words[k].start < end:
            if words[k].end > start:
                hit.append(k)
            k += 1
        out.append(hit)
    return out


def _inside(tag: str) -> str:
    return tag if tag == "O" else f"I-{tag[2:]}"


def _word_tags(
    words_of: list[list[int]], token_tags: list[str], token_conf: list[float], n_words: int
) -> tuple[list[str], list[float]]:
    """Word tags from token tags: a word's own first subtoken decides; a word
    only covered by a token that starts in an earlier word continues it."""
    tags = ["O"] * n_words
    conf = [1.0] * n_words
    own: set[int] = set()
    covered: set[int] = set()
    for hit, tag, p in zip(words_of, token_tags, token_conf, strict=True):
        if not hit:
            continue
        first = hit[0]
        if first not in own:
            own.add(first)
            tags[first], conf[first] = tag, p
        for w in hit[1:]:
            if w not in own and w not in covered:
                covered.add(w)
                tags[w], conf[w] = _inside(tag), p
    return tags, conf


def _windows(length: int, size: int) -> list[tuple[int, int]]:
    if length <= size:
        return [(0, length)]
    stride = max(1, size * 3 // 4)
    spans = []
    start = 0
    while True:
        end = min(start + size, length)
        spans.append((start, end))
        if end == length:
            return spans
        start += stride


class OnnxFrontTagger:
    runtime = "onnx"

    def __init__(self, bundle_dir: str | Path, device: str | None = None) -> None:
        from bibr.exceptions import ConfigurationError
        from bibr.utils.onnx_probe import check_crf
        from bibr.utils.onnx_providers import create_session, single_call_cpu_threads
        from bibr.utils.onnx_tokenizer import load_tokenizer

        self.bundle_dir = Path(bundle_dir)
        self.manifest = read_onnx_manifest(self.bundle_dir)
        keys = tuple(self.manifest.get("feature_keys") or ())
        if keys != FEATURE_KEYS or self.manifest.get("contract_version") != CONTRACT_VERSION:
            raise ConfigurationError(
                f"Front-matter tagger bundle {self.bundle_dir} was trained on another input "
                f"contract (version {self.manifest.get('contract_version')!r}); this bibr "
                f"builds version {CONTRACT_VERSION}"
            )
        tags = self.manifest.get("bio_tags")
        if (
            not isinstance(tags, list)
            or not tags
            or not all(isinstance(tag, str) and tag.strip() for tag in tags)
        ):
            raise ConfigurationError(f"{self.bundle_dir}: bio_tags must list non-empty tag names")
        self.tags: list[str] = tags
        max_length = self.manifest.get("max_length", 4096)
        if type(max_length) is not int or max_length <= 0:
            raise ConfigurationError(f"{self.bundle_dir}: max_length must be a positive integer")
        self.max_length = max_length
        crf = self.manifest["crf"]
        self.start = np.asarray(crf["start_transitions"], dtype=np.float32)
        self.end = np.asarray(crf["end_transitions"], dtype=np.float32)
        self.transitions = np.asarray(crf["transitions"], dtype=np.float32)
        check_crf(self.bundle_dir, self.tags, self.start, self.end, self.transitions)
        self.tokenizer = load_tokenizer(self.bundle_dir, self.manifest)
        # Whole-input encoding: the windows below do the cutting.
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.model_path = self.bundle_dir / self.manifest.get("model_file", ONNX_MODEL)
        self.session, self.device = create_session(
            self.model_path,
            device=device,
            model_name="front-matter tagger (ONNX)",
            cpu_intra_threads=single_call_cpu_threads(),
        )
        self.version = str(self.manifest.get("model_version") or self.bundle_dir)

    def _emissions(self, ids: np.ndarray, feats: np.ndarray) -> np.ndarray:
        feeds = {
            "input_ids": ids[None, :].astype(np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "token_features": feats[None, :, :].astype(np.float32),
        }
        from bibr.utils.locks import inference_lock_for
        from bibr.utils.onnx_probe import check_output

        with inference_lock_for(self.session):
            (emissions,) = self.session.run(["emissions"], feeds)
        # Check before stripping the batch axis. NumPy can otherwise broadcast
        # a single score over all tags when merging the windows.
        return check_output(
            self.model_path,
            "emissions",
            np.asarray(emissions, dtype=np.float32),
            (1, len(ids), len(self.tags)),
            f"a (1, {len(ids)}) window of front matter",
            f"one score per tag of the manifest's {len(self.tags)} bio_tags",
        )

    def _token_inputs(self, inp: TaggerInput) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
        """``(token ids, words of each token, token feature rows)`` of ``inp``."""
        from bibr.utils.text import strip_lone_surrogates

        encoding = self.tokenizer.encode(strip_lone_surrogates(inp.text), add_special_tokens=False)
        ids = np.asarray(encoding.ids, dtype=np.int64)
        words_of = _words_of_tokens(list(encoding.offsets), inp)
        feats = np.zeros((len(ids), len(FEATURE_KEYS)), dtype=np.float32)
        rows = np.asarray(inp.features, dtype=np.float32)
        for t, hit in enumerate(words_of):
            if hit:
                feats[t] = rows[hit[0]]
        return ids, words_of, feats

    def check_graph(self) -> None:
        """Run the graph on front matter, in the two window lengths ``tag`` sends.

        The load probe of an overridden tagger (:mod:`bibr.utils.onnx_probe`):
        the regions of a paper's first two pages through
        :func:`~bibr.front_tagger.contract.build_tagger_input`, the bundle's
        tokenizer and the feature rows ``tag`` builds, repeated to the
        manifest's ``max_length`` (the longest window a paper sends) with the
        tokenizer's last id in it, and cut to a short window
        (:func:`~bibr.utils.onnx_probe.short_length`: a paper with little front
        matter, or the last window of a long one). ``tag`` sends one window
        at a time, so both are batches of one. On both the graph must give
        finite emissions, one per tag of the manifest for every token, and the
        CRF's scores must match the tag count; each window is decoded as a
        paper's is. Raises :class:`~bibr.exceptions.ConfigurationError`.
        """
        from bibr.exceptions import ConfigurationError
        from bibr.front_tagger.contract import build_tagger_input
        from bibr.ner.crf_numpy import marginals, viterbi_decode
        from bibr.utils.onnx_probe import last_token_id, run_probe, short_length

        ids, _words_of, feats = self._token_inputs(build_tagger_input(_probe_regions()))
        if not len(ids):
            raise ConfigurationError(
                f"{self.bundle_dir}: the tokenizer gives no tokens for a paper's front matter"
            )
        positions = np.arange(self.max_length) % len(ids)
        full_ids, full_feats = ids[positions], feats[positions]
        if (last := last_token_id(self.tokenizer)) >= 0:
            full_ids[-1] = last
        short = min(short_length(self.max_length), len(ids))
        crf = {
            "start_transitions": self.start,
            "end_transitions": self.end,
            "transitions": self.transitions,
        }
        for window_ids, window_feats in ((full_ids, full_feats), (ids[:short], feats[:short])):
            if not len(window_ids):
                continue
            shape = (
                f"a (1, {len(window_ids)}) window of front matter with {len(FEATURE_KEYS)} features"
            )
            emissions = run_probe(
                self.model_path, shape, partial(self._emissions, window_ids, window_feats)
            )
            viterbi_decode(emissions, np.ones((1, len(window_ids)), dtype=bool), **crf)
            marginals(emissions[0], **crf)

    def tag(self, inp: TaggerInput) -> tuple[list[str], list[float]]:
        """One BIO tag and its posterior per word of ``inp``."""
        if not inp.words:
            return [], []
        ids, words_of, feats = self._token_inputs(inp)
        if not len(ids):
            return ["O"] * len(inp.words), [0.0] * len(inp.words)

        emissions = np.zeros((len(ids), len(self.tags)), dtype=np.float32)
        depth = np.full(len(ids), -1, dtype=np.int64)
        for lo, hi in _windows(len(ids), self.max_length):
            (window,) = self._emissions(ids[lo:hi], feats[lo:hi])
            for offset in range(hi - lo):
                t = lo + offset
                here = min(offset, hi - lo - 1 - offset)
                if here > depth[t]:
                    depth[t] = here
                    emissions[t] = window[offset]

        crf = {
            "start_transitions": self.start,
            "end_transitions": self.end,
            "transitions": self.transitions,
        }
        path = viterbi_decode(emissions[None], np.ones((1, len(ids)), dtype=bool), **crf)[0]
        posterior = marginals(emissions, **crf)

        return _word_tags(
            words_of,
            [self.tags[k] for k in path],
            [float(posterior[t, k]) for t, k in enumerate(path)],
            len(inp.words),
        )


def _probe_regions() -> list[FrontRegion]:
    """The layout regions of a paper's first two pages, for the load probe."""
    from bibr.extract.front_role_features import FrontRegion
    from bibr.utils.onnx_probe import PROBE_BODY

    rows = [
        (0, "header", "Journal of Examples 12 (2021) 45–67", 0.04, 8.0),
        (
            0,
            "doc_title",
            "Memory consolidation during sleep: a preregistered replication",
            0.1,
            16.0,
        ),
        (0, "text", "Jana Nováková¹*, Kenji Ōtsuka², and María García-López¹", 0.18, 10.0),
        (0, "text", "¹ Department of Psychology, Example University, Brno, Czechia", 0.23, 8.0),
        (0, "text", "* Corresponding author: jana.novakova@example.org", 0.27, 8.0),
        (0, "abstract", "Abstract. " + PROBE_BODY * 2, 0.32, 9.0),
        (0, "text", "Keywords: sleep; memory; replication", 0.6, 9.0),
        (0, "text", PROBE_BODY * 2, 0.66, 10.0),
        (0, "footer", "https://doi.org/10.1000/xyz123 © 2021 The Authors. CC BY 4.0", 0.95, 7.0),
        (1, "text", PROBE_BODY * 4, 0.08, 10.0),
    ]
    return [
        FrontRegion(
            page=page,
            index=index,
            label=label,
            text=text,
            x0=0.1,
            y0=top,
            x1=0.9,
            y1=min(top + 0.04 + len(text) / 6000, 0.99),
            font_size=size,
            font_bold=label == "doc_title",
        )
        for index, (page, label, text, top, size) in enumerate(rows)
    ]


_CACHE: dict[tuple[str, str | None, str | None], OnnxFrontTagger | None] = {}
_CACHE_LOCK = threading.Lock()
# One load at a time, taken before ``_CACHE_LOCK``: chunks that ask for the tagger
# together would each read the bundle (about half a gigabyte) and open a session.
_LOAD_LOCK = threading.Lock()


ENV_MODEL_ID = "ML_FRONT_TAGGER_MODEL_ID"


def load_front_tagger(
    settings: GlobalSettings, device: str | None = None
) -> OnnxFrontTagger | None:
    """The configured tagger, or ``None`` when it is off or cannot be loaded.

    ``settings`` are the run's (a standard run turns the tagger on for itself) and
    ``device`` is its ``--device``; macOS always uses the CPU provider, as CoreML
    is untested on this model. Like the region-role classifier, the tagger is
    optional: a missing bundle logs once and the run goes on without its answer,
    which an XL run covers with the LLM and a standard run reports as a warning. A
    network failure is not remembered, so the next paper tries again. An
    overridden bundle (:mod:`bibr.utils.model_overrides`) that cannot be loaded,
    for any reason, raises :class:`~bibr.exceptions.ModelOverrideError` instead.

    Blocking: the first call reads the bundle (a download, on a first run) and
    opens the session, so async callers run it off the event loop.
    """
    from bibr.utils.ml_runtime import find_onnx_bundle

    ml = settings.ml
    model_id = getattr(ml, "front_tagger_mode", "off") != "off" and getattr(
        ml, "front_tagger_model_id", None
    )
    if not model_id:
        return None
    revision = getattr(ml, "front_tagger_revision", None) or None
    if sys.platform == "darwin":
        device = "cpu"
    key = (str(model_id), revision, str(device) if device else None)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _note_use(settings, _CACHE[key])
    from bibr.exceptions import ModelOverrideError
    from bibr.utils.model_overrides import is_model_override, override_load_error

    with _LOAD_LOCK:
        with _CACHE_LOCK:  # loaded by the call this one waited for
            if key in _CACHE:
                return _note_use(settings, _CACHE[key])
        tagger: OnnxFrontTagger | None = None
        try:
            bundle = find_onnx_bundle(
                str(model_id), revision, label="front-matter tagger", raise_transient=True
            )
            if bundle is None:
                missing = FileNotFoundError(f"no ONNX bundle for {model_id}")
                if (strict := override_load_error(settings, ENV_MODEL_ID, missing)) is not None:
                    raise strict
                logger.warning(
                    "Front-matter tagger %s has no ONNX bundle; the run goes on without it",
                    model_id,
                )
            else:
                tagger = OnnxFrontTagger(bundle, device)
                if is_model_override(settings, ENV_MODEL_ID):
                    # A candidate's graph is probed at load; the default is not.
                    tagger.check_graph()
                logger.info("Front-matter tagger loaded")
                logger.debug("Front-matter tagger bundle: %s", bundle)
        except ModelOverrideError:
            raise
        except Exception as exc:  # noqa: BLE001 - optional model, never fatal
            # An overridden bundle that cannot be loaded stops the run, whatever the
            # reason; the default goes on without it (a network failure retried).
            if (strict := override_load_error(settings, ENV_MODEL_ID, exc)) is not None:
                raise strict from exc
            logger.warning(
                "Front-matter tagger %s unavailable (%s); the run goes on without it", model_id, exc
            )
            from bibr.utils.transient import is_transient_network_error

            if is_transient_network_error(exc):
                return None
        with _CACHE_LOCK:
            _CACHE[key] = tagger
    return _note_use(settings, tagger)


def _note_use(settings: GlobalSettings, tagger: OnnxFrontTagger | None) -> OnnxFrontTagger | None:
    """Write an overridden tagger into the run's record (:mod:`bibr.utils.model_overrides`)."""
    if tagger is not None:
        from bibr.utils.model_overrides import (
            is_model_override,
            onnx_bundle_files,
            record_model_load,
        )

        bundle = getattr(tagger, "bundle_dir", None)
        if bundle is not None and is_model_override(settings, ENV_MODEL_ID):
            record_model_load(settings, ENV_MODEL_ID, lambda: onnx_bundle_files(bundle))
    return tagger


# Later windows read for an abstract the first pages lack: a title-page
# manuscript or a preprint cover sheet prints it on page 3 or 4.
ABSTRACT_WINDOW_STARTS = (1, 2)
# How far behind the first page a manuscript's abstract can have a page of its
# own: the authors' notes, statements and highlights can come before it.
ABSTRACT_PAGE_WITHIN = 8
# The headings that name nothing else. "Summary" and "Résumé" can also open the
# last section of a paper, or a part of it, and that section is no abstract.
_ONLY_ABSTRACT_RE = re.compile(
    r"abstract|abstrakt|abstrak|kurzfassung|öz|kivonat|izvleček|tiivistelmä|ágrip|"
    r"аннотация|анотація|چکیده|תקציר|要旨|摘要|抄録|초록|국문초록",
    re.IGNORECASE,
)
# A first word that can be a heading: alone on its line, or before a mark that no
# number follows.
_OPENING_WORD_RE = re.compile(
    r"[\W\d_]*([^\W\d_]+)[^\S\r\n]*(?:$|[\r\n]|[:：.】—–-](?![^\S\r\n]*\d))"
)


_DISCLOSURE = re.compile(
    r"^\s*(?:authors?[’']?\s+)?(?:declarations?|disclosures?)\s+of\s+"
    r"(?:potential\s+)?(?:conflicts?\s+of\s+interest|(?:competing\s+)?interests?)\s*[:.]?\s+",
    re.I,
)
_FINANCIAL_ROLE = re.compile(
    r"^(?:consulting|advisory|research funding|employment|honoraria|relationships)\b[^:\n]{0,40}:",
    re.I | re.M,
)


def _after_disclosure_cover(
    regions: Sequence[FrontRegion], first_page_index: int
) -> tuple[FrontRegion, ...]:
    """Skip disclosures flowing around the title before the actual byline.

    On some manuscripts the only document title interrupts a long financial
    statement listing names and institutions. The opening statement must
    name that same title in full. Keep the title and require an abstract
    with a numbered list of institutions on the following page.
    """
    page = first_page_index + 1
    titles = [r for r in regions if r.page <= page + 1 and r.label == "doc_title"]
    if len(titles) != 1 or titles[0].page != page or titles[0].y0 > 0.3:
        return ()
    title = titles[0]
    words = _normalized_words(title.text)
    if len(words) < 6 or not any(
        r.page == first_page_index
        and (heading := _DISCLOSURE.match(r.text))
        and _normalized_words(r.text[heading.end() :]) == words
        for r in regions
    ):
        return ()
    if sum(bool(_FINANCIAL_ROLE.search(r.text)) for r in regions if r.page == page) < 2:
        return ()
    abstract = next(
        (r for r in regions if r.label == "abstract" or r.text.strip().casefold() == "abstract"),
        None,
    )
    if not abstract or abstract.page != page + 1:
        return ()
    if (
        sum(
            bool(re.match(r"^\d+\s*[^\W\d_]", r.text))
            for r in regions
            if r.page == abstract.page and r.index < abstract.index
        )
        < 2
    ):
        return ()
    return (title, *(r for r in regions if r.page > page))


def tag_front_matter(
    tagger: OnnxFrontTagger,
    regions: Sequence[FrontRegion],
    *,
    first_page_index: int = 0,
    rules: bool = False,
    min_confidence: float | None = None,
) -> TaggedFrontMatter:
    """Tag the first pages; with no abstract there, take it from a later window.

    ``rules`` is passed to :func:`~bibr.front_tagger.assemble.assemble`: the
    readings for a run with no LLM behind the tagger.

    The tagger reads ``MAX_PAGES`` pages from ``first_page_index``. When that
    window holds no abstract, the windows starting one and then two pages
    later are tagged with the same model and the first abstract one yields
    replaces the missing one; every other field keeps the first window's
    answer, also when a later window fails to run.

    With ``rules``, nine more readings:

    - an author list whose lines are boxes of their own is read as one region
      (:func:`~bibr.front_tagger.byline_boxes.with_byline_joined`);
    - raised affiliation letters are set apart from the names in front of them
      (:func:`~bibr.front_tagger.raised_marks.with_marks_apart`);
    - when the title interrupts a preliminary disclosure statement, read
      it with the article byline and abstract that follow the disclosures;
    - a short abstract the tagger is unsure of (its confidence below
      ``min_confidence``, the bar the tagger's answer is held to; ``None``
      leaves this reading out) is a fragment, and is looked for in the later
      windows the same way; only an abstract that is not short itself
      replaces it;
    - where a later page opens with the heading "Abstract", as in a manuscript,
      a text from before that page, under no such heading, is a note or a
      statement: the abstract is read from the window that starts on that page
      (:func:`_abstract_page`), with the keywords if the first pages have none;
    - the title of the later window the abstract came from replaces the
      first window's when it extends it by words the first window prints
      next to it (:func:`_extended_title`);
    - an abstract that runs off the end of its window
      (:attr:`~bibr.front_tagger.assemble.TaggedFrontMatter.abstract_runs_on`)
      is read on from the window that starts on its page
      (:func:`_continue_abstract`);
    - the author for correspondence can stand under a label at the end of the paper
      (:func:`~bibr.front_tagger.contact_label.with_labelled_contact`);
    - the authors of a paper that names them behind its text are read there,
      with their addresses (:func:`_with_closing_byline`).
    """
    if rules:
        from bibr.front_tagger.byline_boxes import with_byline_joined
        from bibr.front_tagger.raised_marks import with_marks_apart

        regions = with_marks_apart(with_byline_joined(regions, first_page_index))
    if rules and (article := _after_disclosure_cover(regions, first_page_index)):
        try:
            later = _tag_windows(tagger, article, article[0].page, rules, min_confidence)
        except Exception:  # noqa: BLE001 - optional window
            logger.warning("Could not read the byline after the disclosures", exc_info=True)
        else:
            if (
                later.byline
                and len(later.byline.authors) >= 2
                and later.title_keywords
                and later.title_keywords.abstract
                and _normalized_words(later.title_keywords.title)
                == _normalized_words(article[0].text)
            ):
                from bibr.front_tagger.contact_label import with_labelled_contact

                return with_labelled_contact(article, replace(later, disclosure_cover=True))

    result = _tag_windows(tagger, regions, first_page_index, rules, min_confidence)
    if rules:
        from bibr.front_tagger.contact_label import with_labelled_contact

        result = _with_closing_byline(tagger, regions, first_page_index, result)
        result = with_labelled_contact(regions, result)
    return result


# How many blocks of names are read behind the text. Papers have at most 20; a whole
# volume of proceedings can have a thousand.
_MAX_CLOSING_BLOCKS = 20


def _with_closing_byline(
    tagger: OnnxFrontTagger,
    regions: Sequence[FrontRegion],
    first_page_index: int,
    result: TaggedFrontMatter,
) -> TaggedFrontMatter:
    """Read the authors where a paper signs off with them, if none stands in front of its text.

    The title and the rows of names behind the text are tagged as one title page.
    The answer counts only when the tagger marks a family name for each person in
    these rows and the authors read are exactly these people. It also replaces
    authors that the opening pages gave from behind the text (the same rows, a
    list of ORCID iDs, who wrote what), when the rows name them all. The same
    people with no more addresses change nothing.
    """
    from bibr.extract.front_role_features import FrontRegion
    from bibr.front_tagger.assemble import _TITLE_PROBLEMS, assemble
    from bibr.front_tagger.closing_byline import (
        addressed,
        closing_bylines,
        names_all,
        names_each,
        opening_rows,
        printed_in,
    )
    from bibr.front_tagger.contract import build_tagger_input

    authors = result.byline.authors if result.byline else []
    title = result.title_keywords.title if result.title_keywords else None
    if authors and printed_in(opening_rows(regions, first_page_index, title), authors):
        return result
    blocks = (
        closing
        for closing in closing_bylines(regions, first_page_index, title)
        if names_each(closing.names, authors)
    )
    for closing in islice(blocks, _MAX_CLOSING_BLOCKS):
        if addressed(authors) == len(authors) and names_all(closing.names, authors):
            return result
        page = [
            replace(region, page=first_page_index, index=index, label="text")
            for index, region in enumerate(closing.regions, start=1)
        ]
        if title:
            head = FrontRegion(first_page_index, 0, "doc_title", title, 0.1, 0.08, 0.9, 0.14)
            page.insert(0, head)
        inp = build_tagger_input(page, first_page_index=first_page_index)
        try:
            tags, confidences = tagger.tag(inp)
            later = assemble(inp, tags, confidences, rules=True)
        except Exception:  # noqa: BLE001 - the opening pages' answer still stands
            logger.warning("Could not read the authors behind the text", exc_info=True)
            return result
        # The rules in `assemble` read names under a title that the tagger left alone.
        marked = sum(tag == "B-FAMILY" for tag in tags)
        tagged: dict[int, set[str]] = {}
        for word, tag in zip(inp.words, tags, strict=True):
            tagged.setdefault(inp.regions[word.region].index - 1, set()).add(tag[2:])
        # "New York" below an address looks like a name.
        addresses = [
            row for row, found in tagged.items() if "AFFILIATION" in found and "FAMILY" not in found
        ]
        names = closing.names_without(addresses)
        if marked >= len(names) and later.byline and names_all(names, later.byline.authors):
            if names_all(names, authors) and addressed(authors) >= addressed(later.byline.authors):
                return result
            return replace(
                result,
                byline=later.byline,
                confidence={**result.confidence, "authors": later.confidence["authors"]},
                problems=[p for p in result.problems if p in _TITLE_PROBLEMS]
                + [p for p in later.problems if p not in _TITLE_PROBLEMS],
                unattached_affiliations=later.unattached_affiliations,
                untagged_affiliations=later.untagged_affiliations,
                closing_text="\n".join(region.text for region in closing.regions),
            )
    return result


def _tag_windows(
    tagger: OnnxFrontTagger,
    regions: Sequence[FrontRegion],
    first_page_index: int,
    rules: bool,
    min_confidence: float | None,
) -> TaggedFrontMatter:
    """Read the opening window and, when needed, continue the abstract."""
    from bibr.front_tagger.abstract_choice import comes_too_late
    from bibr.front_tagger.assemble import assemble
    from bibr.front_tagger.contract import build_tagger_input

    inp = build_tagger_input(regions, first_page_index=first_page_index)
    tags, conf = tagger.tag(inp)
    result = assemble(inp, tags, conf, rules=rules)
    if result.title_keywords is None:
        return result
    short = rules and _unsure_short_abstract(result, min_confidence)
    own_page = _abstract_page(regions, first_page_index) if rules else None
    misplaced = own_page is not None and _is_from_before(
        result.title_keywords.abstract,
        [region for region in regions if first_page_index <= region.page < own_page],
    )
    if "no_abstract" not in result.problems and not short and not misplaced:
        return _continue_abstract(tagger, regions, result, inp) if rules else result
    starts = [first_page_index + offset for offset in ABSTRACT_WINDOW_STARTS]
    if own_page is not None:
        starts = [own_page, *(() if misplaced else (s for s in starts if s != own_page))]
    pages = {region.page for region in regions}
    for start in starts:
        if start not in pages:
            continue  # a blank page does not end the paper
        later_inp = build_tagger_input(regions, first_page_index=start)
        if not later_inp.words:
            continue
        if (
            rules
            and start != own_page
            and comes_too_late(later_inp, inp, tags, result.title_keywords.title)
        ):
            continue
        try:
            later = assemble(later_inp, *tagger.tag(later_inp), rules=rules)
        except Exception:  # noqa: BLE001 - the first window's answer still stands
            logger.warning(
                "Front-matter tagger failed on the window from page %d; keeping the first window",
                start,
                exc_info=True,
            )
            continue
        abstract = later.title_keywords.abstract if later.title_keywords else None
        if not (abstract or "").strip():
            continue
        if short and not misplaced and "short_abstract" in later.problems:
            continue  # a fragment again, no better than the first window's
        problems = [p for p in result.problems if p not in ("no_abstract", "short_abstract")]
        problems += [p for p in later.problems if p == "short_abstract"]
        confidence = dict(result.confidence)
        if "abstract" in later.confidence:
            confidence["abstract"] = later.confidence["abstract"]
        update: dict[str, object] = {"abstract": abstract}
        if rules and (title := _extended_title(result, later, inp, tags)):
            update["title"] = title
        if start == own_page and later.title_keywords and not result.title_keywords.keywords:
            update["keywords"] = later.title_keywords.keywords
        result = replace(
            result,
            title_keywords=result.title_keywords.model_copy(update=update),
            confidence=confidence,
            problems=problems,
            abstract_runs_on=later.abstract_runs_on,
            prints_no_abstract=False,
        )
        return _continue_abstract(tagger, regions, result, later_inp) if rules else result
    return _continue_abstract(tagger, regions, result, inp) if misplaced else result


def _abstract_page(regions: Sequence[FrontRegion], first_page_index: int) -> int | None:
    """The first later page that opens with the heading "Abstract" alone, if there is one.

    A manuscript prints its title page, the authors' notes and its statements
    first and gives the abstract a page of its own. Only a heading that names
    nothing else counts (:data:`_ONLY_ABSTRACT_RE`).
    """
    from bibr.front_tagger.assemble import _FURNITURE_LABELS

    seen = first_page_index
    for region in sorted(regions, key=lambda r: (r.page, r.index)):
        if region.page > first_page_index + ABSTRACT_PAGE_WITHIN:
            break
        if region.page <= seen or (region.label or "") in _FURNITURE_LABELS:
            continue
        words = [word for word in _normalized_words(region.text) if not word.isdigit()]
        if not words:
            continue  # a page or line number
        if len(words) == 1 and _ONLY_ABSTRACT_RE.fullmatch(words[0]):
            return region.page
        seen = region.page
    return None


def _is_from_before(abstract: str | None, before: Sequence[FrontRegion]) -> bool:
    """Whether ``abstract`` is a text of ``before``, the pages ahead of the abstract's own page.

    An abstract that these pages print as one stays: the later one is a version
    in another language then. They do so with a heading at the start of a box
    ("Abstract", "Summary:"; "Abstract: 250 words" is a count), or with the word
    right in front of the text ("Abstract We asked ...", "A B S T R A C T").
    """
    from bibr.front_tagger.assemble import _ABSTRACT_HEADING_RE, _FURTHER_ABSTRACT_WORDS

    words: list[str] = []
    boxes: list[int] = []  # where each region starts in ``words``
    for region in before:
        opens = _OPENING_WORD_RE.match(region.text or "")
        if opens and _ABSTRACT_HEADING_RE.match(opens[1]):
            return False
        if printed := _normalized_words(region.text):
            boxes.append(len(words))
            words += printed
    lead = _normalized_words(abstract)[:_CONTINUED_LEAD_WORDS]
    at = next((n for n in range(len(words)) if lead and words[n : n + len(lead)] == lead), None)
    if at is None:
        return False
    box = max(start for start in boxes if start <= at)
    head = words[box:at]
    if not head:  # the text opens its box: the box above, when it is a heading
        head = words[max((start for start in boxes if start < at), default=at) : at]
        if (
            len(head) > 1
            and any(len(word) > 1 for word in head)
            and " ".join(head) not in _FURTHER_ABSTRACT_WORDS
        ):
            return True
    letters = "".join(reversed([*takewhile(lambda word: len(word) == 1, reversed(head))]))
    return not any(
        _ABSTRACT_HEADING_RE.match(word) or word in _FURTHER_ABSTRACT_WORDS
        for word in (*head[-1:], " ".join(head[-2:]), letters)
    )


def _unsure_short_abstract(result: TaggedFrontMatter, min_confidence: float | None) -> bool:
    """Whether the abstract is short and under the confidence bar: a fragment.

    A short abstract the tagger is sure of is a short abstract (a letter's,
    a meeting abstract's) and stays.
    """
    if min_confidence is None or "short_abstract" not in result.problems:
        return False
    return result.confidence.get("abstract", 1.0) < min_confidence


def _normalized_words(text: str | None) -> list[str]:
    return re.sub(r"\W+", " ", (text or "").casefold()).split()


def _holds_run(words: list[str], run: list[str], within: int | None = None) -> bool:
    """Whether ``run`` is a run of ``words`` (starting in the first ``within`` of them)."""
    starts = len(words) - len(run) + 1 if within is None else min(within, len(words))
    return bool(run) and any(words[n : n + len(run)] == run for n in range(max(starts, 0)))


def _title_span(words: list[str], titled: list[bool], first: list[str]) -> tuple[int, int] | None:
    """Where the title ``first`` is printed among ``words``: its first and last word.

    That is the first run of ``first`` tagged as the title (``titled``); a title
    read with a gap (a subtitle after a mark) spans its tagged words.
    """
    for n in range(len(words) - len(first) + 1):
        if words[n : n + len(first)] == first and all(titled[n : n + len(first)]):
            return n, n + len(first) - 1
    tagged = [n for n, t in enumerate(titled) if t]
    return (tagged[0], tagged[-1]) if tagged else None


def _extended_title(
    result: TaggedFrontMatter, later: TaggedFrontMatter, inp: TaggerInput, tags: Sequence[str]
) -> str | None:
    """The later window's title, where it is the first window's with more words.

    A title page whose title the tagger read in part (a heading printed
    above it taken for a rubric) is often reprinted over the article, where
    the tagger reads it whole. The first window's title words must be a run
    inside the later title's, and the first window must print the whole
    later title as one run of its text over its own title's words: the words
    its title left out are printed right next to it. The later title printed
    elsewhere in the first window (on the page the two windows share, a
    heading "Comment on <title>") does not count.
    """
    first = _normalized_words(result.title_keywords.title if result.title_keywords else None)
    title = later.title_keywords.title if later.title_keywords else None
    extended = _normalized_words(title)
    if len(extended) <= len(first) or not _holds_run(extended, first):
        return None
    words: list[str] = []
    titled: list[bool] = []
    for word, tag in zip(inp.words, tags, strict=True):
        for part in _normalized_words(word.text):
            words.append(part)
            titled.append(tag[2:] in ("TITLE", "SUBTITLE"))
    span = _title_span(words, titled, first)
    if span is None:
        return None
    lo, hi = span
    starts = range(max(hi - len(extended) + 1, 0), lo + 1)
    return title if any(words[n : n + len(extended)] == extended for n in starts) else None


# An abstract read again from its last page is the same abstract when the
# first words of the cut one open the new one, give or take a label printed
# in front of them ("Background").
_CONTINUED_LEAD_WORDS = 8
_CONTINUED_LEAD_SLACK = 4
_CLOSES_SENTENCE_RE = re.compile(r"[.?!。．][^\w\s]*$")


def _page_read_in_part(inp: TaggerInput, abstract: list[str]) -> int | None:
    """The last page of the window ``inp``, if text behind the abstract was left out there.

    The words of the whole ``abstract`` stand on that page, and what is printed
    behind them opens neither a heading nor the keywords.
    """
    from bibr.front_tagger.assemble import (
        _FURNITURE_LABELS,
        _KEYWORD_HEADING_RE,
        _KEYWORDS_LINE_RE,
    )

    page = max(region.page for region in inp.regions)
    words: list[str] = []
    headings: set[int] = set()  # where a heading starts in ``words``
    for region in inp.regions:
        if region.page == page and region.label not in _FURNITURE_LABELS:
            if region.label in ("paragraph_title", "doc_title"):
                headings.add(len(words))
            words += _normalized_words(region.text)
    last = abstract[-_CONTINUED_LEAD_WORDS:]
    ends = (n + len(last) for n in range(len(words)) if words[n : n + len(last)] == last)
    end = next(ends, len(words))
    if end == len(words) or end in headings:
        return None
    for label in (words[end], " ".join(words[end : end + 2])):
        if _KEYWORD_HEADING_RE.match(label) or _KEYWORDS_LINE_RE.match(label):
            return None
    return page if _holds_run(words, abstract[:_CONTINUED_LEAD_WORDS]) else None


def _continue_abstract(
    tagger: OnnxFrontTagger,
    regions: Sequence[FrontRegion],
    result: TaggedFrontMatter,
    inp: TaggerInput,
) -> TaggedFrontMatter:
    """``result`` with an abstract at the end of its window ``inp`` read on from its page.

    The window that starts on the page the abstract runs off holds the rest
    of it; that window's abstract replaces the cut one when it is longer and
    opens with the cut one's first words. The next page must have text
    regions, or the window would read the same text again: a page holding
    only a figure or a table is left out of the tagger's input.

    An abstract can be cut without a sign of it: the tagger leaves out a sentence
    the page breaks off in, and at times the parts in front of it. Where text it
    left out follows the abstract (:func:`_page_read_in_part`), the abstract is read
    again the same way, and replaced by a longer one that closes a sentence.
    """
    from bibr.extract.front_role_features import NON_TEXT_LABELS
    from bibr.front_tagger.assemble import assemble
    from bibr.front_tagger.contract import build_tagger_input

    if result.title_keywords is None or not result.title_keywords.abstract:
        return result
    old = _normalized_words(result.title_keywords.abstract)
    page = result.abstract_runs_on
    is_cut = page is not None
    if page is None:
        page = _page_read_in_part(inp, old)
    if page is None or not any(
        region.page == page + 1
        and (region.label or "") not in NON_TEXT_LABELS
        and (region.text or "").strip()
        for region in regions
    ):
        return result
    later_inp = build_tagger_input(regions, first_page_index=page)
    try:
        later = assemble(later_inp, *tagger.tag(later_inp), rules=True)
    except Exception:  # noqa: BLE001 - the cut abstract still stands
        logger.warning(
            "Front-matter tagger failed on the window from page %d; keeping the cut abstract",
            page,
            exc_info=True,
        )
        return result
    longer = (later.title_keywords.abstract if later.title_keywords else None) or ""
    new = _normalized_words(longer)
    lead = old[:_CONTINUED_LEAD_WORDS]
    if len(new) <= len(old) or not _holds_run(new, lead, within=_CONTINUED_LEAD_SLACK + 1):
        return result
    if not is_cut and not _CLOSES_SENTENCE_RE.search(longer):
        return result
    problems = [p for p in result.problems if p != "short_abstract"]
    problems += [p for p in later.problems if p == "short_abstract"]
    confidence = dict(result.confidence)
    if "abstract" in later.confidence:
        confidence["abstract"] = later.confidence["abstract"]
    return replace(
        result,
        title_keywords=result.title_keywords.model_copy(update={"abstract": longer}),
        confidence=confidence,
        problems=problems,
        abstract_runs_on=later.abstract_runs_on,
    )


def release_front_tagger(tagger: OnnxFrontTagger) -> None:
    """Drop the cache's hold on ``tagger`` so its session can be freed.

    The cache is process-wide and otherwise keeps a loaded model (about half a
    gigabyte) for the life of the process. Only the cache's reference goes: a
    pipeline still holding the tagger keeps it, and the next load reads the
    bundle again.
    """
    with _CACHE_LOCK:
        for key in [key for key, value in _CACHE.items() if value is tagger]:
            del _CACHE[key]


def reset_front_tagger_cache() -> None:
    """Test hook: forget cached taggers (and cached failures)."""
    with _CACHE_LOCK:
        _CACHE.clear()


__all__ = [
    "ABSTRACT_WINDOW_STARTS",
    "OnnxFrontTagger",
    "load_front_tagger",
    "release_front_tagger",
    "reset_front_tagger_cache",
    "tag_front_matter",
]
