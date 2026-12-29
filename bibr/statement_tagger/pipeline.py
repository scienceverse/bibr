"""The statement tagger as one more source of bibr's statement resolution.

On by default since 0.9.0: ``ML_STATEMENT_TAGGER_MODEL_ID`` names the published
bundle (a local directory or a Hub repo id, at ``ML_STATEMENT_TAGGER_REVISION``);
set to null, nothing here runs (:func:`apply_statement_tagger` returns the
resolution it was given). The tagger reads the paper's blocks after the rules resolved the statements and
adds what they missed:

* **Blocks** (:func:`content_blocks`): the post-parse rows grouped into their
  paragraphs, in row order, each section's printed heading a block of its own
  before its first paragraph; display formulas, empty rows, the entries of a
  list of abbreviations or additional files that was boxed as a table and the
  rows of the reference list are left out.
* **Funding, competing interests, ethics, data availability** (the four
  statement fields): where the tagger found statements of a field's type, the
  field takes them, all of them in reading order, each trimmed to its own label
  when its paragraph holds another statement or an address before it and cut at
  the next end-matter label (:func:`statement_rows`), without those tagged by
  mistake (:func:`_field_statements`) and without the text around an approval in
  the body or around the funding in an acknowledgment (``rows_of_statement``);
  the rules' candidates stay in the resolution, unselected. A field the tagger
  found nothing for keeps the rules' value, and so does a field whose tagger
  statements read exactly as the rules' (whitespace aside): its candidates and
  source stay the rules', with no warning. The candidate says where it came from (method ``statement_tagger``,
  its score, ``replaces_rules`` or ``rules_found_none``) and the field's source
  is ``statement_tagger``. (Chosen on development papers with publisher-tagged
  statements: where both had a statement, the tagger's was the right one about
  eight times as often.)
* **Acknowledgments, author contributions** (section types): when the paper
  has no section of the type, the tagger's paragraphs of that type become one:
  a section whose rows all carry the type is retyped, unless its printed
  heading reads as a body section (it then stays as it is); otherwise the rows
  move to a new section right after the one they sat in, headed by the label
  the first row opens with, else by a synthetic heading. A footnote's rows
  stay where they are. A printed author-metadata heading ("Author details",
  "Author affiliations"), typed footnote, is not a footnote in that sense:
  publishers print statements under it without a heading of their own, so its
  tagged rows move out like any section's, and the section itself is never
  retyped.
  Either way ``classification_source`` is ``statement_tagger``.
* Each statement the tagger supplied adds a ``STATEMENT_TAGGER`` warning naming
  the field or section type.

The setting has no shipped default, so a bundle it names is always a model
override (:mod:`bibr.utils.model_overrides`): one that cannot be loaded, for
any reason (a missing path or Hub repo, a Hub that cannot be reached with the
files not in the local cache, an unreadable manifest, a graph that fails its
probe), stops the run with :class:`~bibr.exceptions.ModelOverrideError`. A
tagger that loaded but raises on a paper leaves that paper with the rules'
statements and a ``MODEL_OVERRIDE_INFERENCE_FAILED`` warning; raising on
several papers in a row stops the run.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bibr.paper_contents import CanonicalSection, PaperSection, is_author_metadata_heading
from bibr.processing_warnings import ProcessingWarning, WarningCode

if TYPE_CHECKING:
    from bibr.extract.integrity_statements import IntegrityStatementResolution
    from bibr.paper_contents import PaperContents, PaperSentence
    from bibr.statement_tagger.runtime import StatementTagger, TaggedStatement

logger = logging.getLogger(__name__)

SETTING = "ML_STATEMENT_TAGGER_MODEL_ID"
METHOD = "statement_tagger"

# Tagger type -> statement field, and -> section type.
FIELD_TYPES: dict[str, str] = {
    "funding": "funding_statement",
    "coi": "coi_statement",
    "ethics": "ethics_statement",
    "data_availability": "data_availability",
}
SECTION_TYPES: dict[str, CanonicalSection] = {
    "acknowledgment": CanonicalSection.ACKNOWLEDGMENT,
    "author_contributions": CanonicalSection.AUTHOR_CONTRIBUTIONS,
}
_SYNTHETIC_HEADERS = {
    CanonicalSection.ACKNOWLEDGMENT: "Acknowledgments",
    CanonicalSection.AUTHOR_CONTRIBUTIONS: "Author contributions",
}
# Blocks never read: the reference list (its rows are references, and the
# tagger's time on them is a third of a paper's).
_SKIPPED_SECTION_TYPES = frozenset({CanonicalSection.REFERENCES})
# Section headings that are bibr's own labels, not printed headings.
_LABEL_HEADING_TYPES = frozenset(
    {CanonicalSection.TABLE, CanonicalSection.FIGURE, CanonicalSection.FOOTNOTE}
)
# Body section types, and the heading over a pointer to the supplementary
# material: a section whose printed heading bibr's heading lookup reads as one
# of these is that section, whatever its rows say. Notes and author notes
# ("Notes", "Author note" read as footnotes) are left out: they are where papers
# print acknowledgments and contributions without a heading of their own.
_BODY_HEADING_TYPES = frozenset(
    {
        CanonicalSection.INTRODUCTION,
        CanonicalSection.METHODS,
        CanonicalSection.RESULTS,
        CanonicalSection.DISCUSSION,
        CanonicalSection.APPENDIX,
        CanonicalSection.ENDNOTE,
    }
)
# Sections whose rows a tagged statement never moves out of or retypes. Footnotes
# are exported apart from the sections, so a section made of their rows would not
# show in the export.
_KEPT_SECTION_TYPES = frozenset(
    {
        CanonicalSection.TITLE,
        CanonicalSection.FOOTNOTE,
        CanonicalSection.ABSTRACT,
        CanonicalSection.KEYWORDS,
        CanonicalSection.REFERENCES,
        CanonicalSection.TABLE,
        CanonicalSection.FIGURE,
        CanonicalSection.FUNDING,
        CanonicalSection.COI,
        CanonicalSection.ETHICS,
        CanonicalSection.OPEN_DATA,
        CanonicalSection.ACKNOWLEDGMENT,
        CanonicalSection.AUTHOR_CONTRIBUTIONS,
    }
)


@dataclass(frozen=True)
class ContentBlock:
    """One tagger block: a section heading, or the rows of one paragraph."""

    text: str
    section_id: int
    text_ids: tuple[int, ...] = ()

    @property
    def heading(self) -> bool:
        return not self.text_ids


def content_blocks(contents: PaperContents) -> list[ContentBlock]:
    """The paper's tagger blocks in row order (see the module docstring)."""
    sections = {section.section_id: section for section in contents.sections}
    blocks: list[ContentBlock] = []
    opened: set[int] = set()
    key: tuple[int, int] | None = None
    texts: list[str] = []
    ids: list[int] = []

    def flush() -> None:
        if ids and key is not None:
            blocks.append(ContentBlock(" ".join(texts), key[0], tuple(ids)))

    for sentence in contents.sentences:
        text = " ".join(sentence.text.split())
        section = sections.get(sentence.section_id)
        if sentence.is_display_formula or not text:
            continue
        if section is not None and section.section_type in _SKIPPED_SECTION_TYPES:
            continue
        # "IRB Institutional Review Board" in a list of abbreviations declares nothing.
        if (sentence.region_meta or {}).get("list_entry"):
            continue
        if sentence.section_id not in opened:
            opened.add(sentence.section_id)
            header = " ".join((section.header or "").split()) if section is not None else ""
            if (
                section is not None
                and header
                and section.level > 0
                and not section.header_is_synthetic
                and (
                    section.section_type not in _LABEL_HEADING_TYPES
                    or _is_printed_author_metadata(section)
                )
                and section.section_type != CanonicalSection.TITLE
            ):
                flush()
                key, texts, ids = None, [], []
                blocks.append(ContentBlock(header, sentence.section_id))
        if (sentence.section_id, sentence.paragraph_id) != key:
            flush()
            key, texts, ids = (sentence.section_id, sentence.paragraph_id), [], []
        texts.append(text)
        ids.append(sentence.text_id)
    flush()
    return blocks


# Printed under the declarations of a paper from Springer or BioMed Central, and none of them.
_PUBLISHER_NOTE_RE = re.compile(
    r"\W*(?:publisher\W{0,2}s\s+note\W+)?(?:springer(?:\s+nature)?|bmc|the\s+publisher)"
    r"\s+remains\s+neutral\s+with\s+regard\s+to\b",
    re.IGNORECASE,
)


def statement_rows(
    field: str, statement: TaggedStatement, blocks: Sequence[ContentBlock], rows_by_id: dict
) -> tuple[int, ...]:
    """The row ids of one tagged statement of a statement field.

    The rows of its paragraph blocks, from the first row that opens the field's
    own label when a row before it opens another statement's label (a
    paragraph "Funding: ... Conflicts of interest: ...") or the rows before it
    are the address of the corresponding author, up to the next row that opens
    other end matter.
    """
    from bibr.extract.integrity_statements import (
        _STATEMENT_LABEL,
        _opens_other_end_matter,
        is_bare_address,
    )

    ids = [i for block in blocks[statement.start : statement.end + 1] for i in block.text_ids]
    texts = [" ".join(rows_by_id[i].text.split()) for i in ids]
    own = _STATEMENT_LABEL[field]
    # There may be a byline or address before the first declaration. If we
    # stop at that other label we return the byline instead of this statement.
    label = next((k for k, text in enumerate(texts) if own.match(text)), 0)
    start = (
        label
        if any(_opens_other_end_matter(field, t) for t in texts[:label])
        or is_bare_address(field, [rows_by_id[i] for i in ids[:label]])
        else 0
    )
    end = len(texts)
    for k in range(start + 1, len(texts)):
        if _opens_other_end_matter(field, texts[k]):
            end = k
            break
    return tuple(
        i
        for i, text in zip(ids[start:end], texts[start:end], strict=True)
        if not _PUBLISHER_NOTE_RE.match(text)
    )


def _field_statements(
    field: str,
    statements: Sequence[TaggedStatement],
    blocks: Sequence[ContentBlock],
    rows_by_id: dict[int, PaperSentence],
    sections: dict[int, PaperSection],
    *,
    rules_found: bool,
) -> list[tuple[TaggedStatement, list[PaperSentence]]]:
    """The statements of a field with their rows, without those tagged by mistake.

    An address without a word of the field is none. Text of another section
    without such a word (a Methods paragraph), and a "Disclosure" that tells no
    interest, are left out when there is another statement, the rules' included.
    """
    from bibr.extract.integrity_statements import (
        _answer_to_other_heading,
        _theory_without_ethics,
        discloses_other_matter,
        is_bare_address,
        is_other_text,
    )

    found: list[tuple[TaggedStatement, list[PaperSentence]]] = []
    aside: list[tuple[TaggedStatement, list[PaperSentence]]] = []
    for statement in statements:
        rows = [rows_by_id[i] for i in statement_rows(field, statement, blocks, rows_by_id)]
        if not rows:
            continue
        section = sections.get(rows[0].section_id)
        if len(rows) == 1 and _answer_to_other_heading(field, section, rows[0].text):
            continue
        if (
            field == "ethics_statement"
            and len({row.section_id for row in rows}) == 1
            and _theory_without_ethics(section, rows)
        ):
            continue
        if is_bare_address(field, rows):
            continue
        beside = is_other_text(field, section, rows) or (
            field == "coi_statement" and discloses_other_matter(section, rows, sections.values())
        )
        (aside if beside else found).append((statement, rows))
    return found if found or rules_found else aside


def _has_accepted_rules_statement(
    contents: PaperContents,
    resolution: IntegrityStatementResolution,
    field: str,
) -> bool:
    """Whether the rules hold an accepted candidate that renders non-empty text for *field*.

    A candidate index whose candidate was rejected (``accepted=False``) or renders
    to empty text (e.g. clipped boilerplate or display-formula-only rows) must not
    suppress a valid ``aside`` prediction from the statement tagger.
    """
    from bibr.extract.integrity_statements import _render_indices

    accepted = tuple(
        index
        for index in resolution.candidate_indices(field)
        if resolution.candidates[index].accepted
    )
    if not accepted:
        return False
    return bool(_render_indices(contents, resolution, accepted))


def _field_candidates(
    contents: PaperContents,
    resolution: IntegrityStatementResolution,
    statements: Sequence[TaggedStatement],
    blocks: Sequence[ContentBlock],
):
    """Tagger candidates per statement field, all of the tagger's statements of its type."""
    from bibr.extract.integrity_statements import (
        IntegrityStatementCandidate,
        answers_by_label,
        rows_of_statement,
    )

    rows_by_id = {row.text_id: row for row in contents.sentences}
    sections = {section.section_id: section for section in contents.sections}
    answered = answers_by_label(contents.sentences)
    out: list[tuple[str, IntegrityStatementCandidate]] = []
    for tagger_type, field in FIELD_TYPES.items():
        if field in answered:
            continue  # the rules paired the label with its answer
        rules_found = _has_accepted_rules_statement(contents, resolution, field)
        flag = "replaces_rules" if rules_found else "rules_found_none"
        own = [statement for statement in statements if statement.type == tagger_type]
        for statement, whole in _field_statements(
            field, own, blocks, rows_by_id, sections, rules_found=rules_found
        ):
            rows = rows_of_statement(field, whole, sections)
            # A heading is the statement's own only when its heading block is in the run.
            first = next(
                (
                    sections.get(block.section_id)
                    for block in blocks[statement.start : statement.end + 1]
                    if block.heading
                ),
                None,
            )
            out.append(
                (
                    field,
                    IntegrityStatementCandidate(
                        field=field,
                        method=METHOD,
                        heading=first.header if first is not None else None,
                        section_ids=tuple(dict.fromkeys(row.section_id for row in rows)),
                        text_ids=tuple(row.text_id for row in rows),
                        paragraph_ids=tuple(dict.fromkeys(row.paragraph_id for row in rows)),
                        pages=tuple(
                            dict.fromkeys(r.page_number for r in rows if r.page_number is not None)
                        ),
                        classification_source=METHOD,
                        classification_score=round(statement.score, 4),
                        reason_flags=(METHOD, flag),
                        accepted=True,
                    ),
                )
            )
    return out


def _rows_text(ids: Sequence[int], rows_by_id: dict) -> str:
    """The rows' text joined, whitespace collapsed: what a field renders to from them."""
    return " ".join(" ".join(rows_by_id[i].text.split()) for i in ids if i in rows_by_id)


def unchanged_fields(
    contents: PaperContents,
    resolution: IntegrityStatementResolution,
    additions: Sequence[tuple[str, Any]],
) -> set[str]:
    """The fields whose tagger statements read exactly as the rules' (whitespace aside)."""
    rows_by_id = {row.text_id: row for row in contents.sentences}
    tagger_ids: dict[str, list[int]] = {}
    for field, candidate in additions:
        tagger_ids.setdefault(field, []).extend(candidate.text_ids)
    out = set()
    for field, ids in tagger_ids.items():
        rules = [
            k for k in resolution.candidate_indices(field) if resolution.candidates[k].accepted
        ]
        if not rules:
            continue
        rules_ids = [i for k in rules for i in resolution.candidates[k].text_ids]
        if _rows_text(rules_ids, rows_by_id) == _rows_text(ids, rows_by_id):
            out.add(field)
    return out


def merge_field_candidates(
    resolution: IntegrityStatementResolution, additions: Sequence[tuple[str, Any]]
) -> IntegrityStatementResolution:
    """The resolution with tagger candidates appended and chosen for their fields."""
    if not additions:
        return resolution
    candidates = list(resolution.candidates)
    chosen: dict[str, list[int]] = {}
    for field, candidate in additions:
        chosen.setdefault(field, []).append(len(candidates))
        candidates.append(candidate)

    def update(pairs):
        return tuple((field, tuple(chosen.get(field, indices))) for field, indices in pairs)

    return replace(
        resolution,
        candidates=tuple(candidates),
        legacy_candidate_indices=update(resolution.legacy_candidate_indices),
        selected_candidate_indices=update(resolution.selected_candidate_indices),
    )


def apply_section_statements(
    contents: PaperContents,
    statements: Sequence[TaggedStatement],
    blocks: Sequence[ContentBlock],
) -> list[str]:
    """Give tagged acknowledgments and author contributions a section of their type.

    Only for a type the paper has no section of. A section whose printed
    heading bibr's heading lookup reads as a body section (a "Discussion", a
    "Methods", a "Conclusions") is never retyped, and its rows stay in it: the
    heading says what the section is. Its rows still give the statement
    fields their values. Returns the section types set.
    """
    from bibr.structure.implicit_sections import (
        _insert_after_source,
        _prints_no_abstract,
        _rebuild_sections_text,
    )
    from bibr.structure.section_classifier import classify_header
    from bibr.structure.statement_sections import statement_label, statement_place

    present = {section.section_type for section in contents.sections}
    sections = {section.section_id: section for section in contents.sections}
    rows_of: dict[int, list[PaperSentence]] = {}
    for row in contents.sentences:
        rows_of.setdefault(row.section_id, []).append(row)
    rows_by_id = {row.text_id: row for row in contents.sentences}
    next_id = max((section.section_id for section in contents.sections), default=0) + 1
    placed: set[int] = set()
    affected: set[int] = set()
    done: list[str] = []
    for tagger_type, section_type in SECTION_TYPES.items():
        if section_type in present:
            continue
        runs = [s for s in statements if s.type == tagger_type]
        if not runs:
            continue
        ids = [i for s in runs for block in blocks[s.start : s.end + 1] for i in block.text_ids]
        score = round(max(s.score for s in runs), 4)
        by_section: dict[int, list[int]] = {}
        for i in ids:
            by_section.setdefault(rows_by_id[i].section_id, []).append(i)
        changed = False
        for section_id, members in by_section.items():
            source = sections.get(section_id)
            if source is None:
                continue
            author_metadata = _is_printed_author_metadata(source)
            if source.section_type in _KEPT_SECTION_TYPES and not author_metadata:
                continue
            own = [row.text_id for row in rows_of.get(section_id, []) if row.text.strip()]
            if set(own) <= set(members) and source.level > 0:
                # A reply to a letter opens with thanks for it, and no heading stands over them.
                opens_a_reply = (
                    section_type == CanonicalSection.ACKNOWLEDGMENT
                    and source.section_type == CanonicalSection.INTRODUCTION
                    and source.header_is_synthetic
                    and _prints_no_abstract(contents)
                )
                if (
                    author_metadata
                    or opens_a_reply
                    or _printed_heading_type(source, classify_header) in _BODY_HEADING_TYPES
                ):
                    continue
                source.section_type = section_type
                source.classification_source = METHOD
                source.classification_score = score
                changed = True
                continue
            printed = statement_label([rows_by_id[i] for i in members[:2]])
            level, parent_section_id = statement_place(source, sections)
            new = PaperSection(
                section_id=next_id,
                header=printed[1]
                if printed is not None and printed[0] == section_type
                else _SYNTHETIC_HEADERS[section_type],
                level=level,
                parent_section_id=parent_section_id,
                section_type=section_type,
                classification_score=score,
                classification_source=METHOD,
                header_is_synthetic=True,
            )
            _insert_after_source(contents.sections, new, section_id, placed)
            placed.add(next_id)
            for i in members:
                rows_by_id[i].section_id = next_id
            affected |= {section_id, next_id}
            next_id += 1
            changed = True
        if changed:
            present.add(section_type)
            done.append(str(section_type))
    if affected:
        _rebuild_sections_text(contents, affected)
    return done


def _is_printed_author_metadata(section: PaperSection) -> bool:
    """Whether the section opens with a printed author-metadata heading typed footnote.

    Unlike a footnote's own section, it is exported as a section with its rows,
    and publishers print acknowledgments and contributions inside it.
    """
    return (
        section.section_type == CanonicalSection.FOOTNOTE
        and section.level > 0
        and not section.synthetic_kind
        and not section.header_is_synthetic
        and is_author_metadata_heading(section.header or "")
    )


def _printed_heading_type(section: PaperSection, classify_header) -> CanonicalSection | None:
    """The type the section's printed heading names by bibr's heading lookup, if any."""
    header = " ".join((section.header or "").split())
    if not header or section.header_is_synthetic:
        return None
    kind, _score = classify_header(header)
    return None if kind == CanonicalSection.UNKNOWN else kind


# -- loading ---------------------------------------------------------------------------

_LOCK = threading.Lock()
_TAGGER: StatementTagger | None = None
_KEY: tuple[str, str | None, str | None] | None = None


def get_statement_tagger(settings: Any) -> StatementTagger | None:
    """The configured tagger, loaded once per setting value; ``None`` when unset.

    When an override cannot be loaded, the Hub being out of reach included, this
    raises :class:`~bibr.exceptions.ModelOverrideError`. When the shipped default
    cannot be loaded, it logs a warning and returns ``None``: the paper keeps the
    rules' statements, and the next paper tries the load again. Each load is
    written into the run's record.
    """
    global _TAGGER, _KEY
    from bibr.utils.model_overrides import is_model_override, override_load_error, record_model_load

    ml = getattr(settings, "ml", None)
    value = getattr(ml, "statement_tagger_model_id", None)
    if not isinstance(value, str) or not value:
        return None
    revision = getattr(ml, "statement_tagger_revision", None)
    revision = revision if isinstance(revision, str) and revision else None
    device = getattr(ml, "statement_tagger_device", None)
    device = device if isinstance(device, str) and device else None
    key = (value, revision, device)
    with _LOCK:
        if _TAGGER is None or key != _KEY:
            try:
                # A candidate's graph is probed at load; the shipped default is not.
                _TAGGER = _load(
                    value,
                    revision,
                    device=device,
                    probe=is_model_override(settings, SETTING),
                )
                _KEY = key
            except Exception as exc:
                strict = override_load_error(settings, SETTING, exc)
                if strict is not None:
                    raise strict from exc
                logger.warning(
                    "statement tagger %s unavailable (%r); this paper keeps the rules' statements",
                    value,
                    exc,
                )
                return None
        tagger = _TAGGER
    record_model_load(settings, SETTING, tagger.files)
    return tagger


def _bundle_path(value: str, revision: str | None) -> Path:
    """The bundle directory ``value`` names: a local directory, or a Hub repo's ``onnx/``.

    A Hub repo's manifest is fetched first, then the model and tokenizer it
    names (the cache first at a pinned commit). A Hub error is raised as the
    Hub client raised it, so the run's record says whether the Hub could not
    be reached or does not have the files.
    """
    from bibr.statement_tagger.runtime import MANIFEST, bundle_dir, bundle_files
    from bibr.utils.ml_runtime import is_hub_repo_id

    if not is_hub_repo_id(value):
        return bundle_dir(value)
    from bibr.utils.hf_cache import hf_download_or_cached

    directory = Path(hf_download_or_cached(value, f"onnx/{MANIFEST}", revision)).parent
    for path in bundle_files(directory)[1:]:
        hf_download_or_cached(value, f"onnx/{path.relative_to(directory).as_posix()}", revision)
    return directory


def _load(
    value: str,
    revision: str | None,
    *,
    device: str | None = None,
    probe: bool = True,
) -> StatementTagger:
    from bibr.statement_tagger.runtime import (
        StatementTagger,
        StatementTaggerError,
        bundle_files,
    )
    from bibr.utils.device import report_device
    from bibr.utils.gpu_oom import split_on_gpu_oom
    from bibr.utils.locks import inference_lock_for
    from bibr.utils.onnx_providers import (
        cpu_data_parallel_workers,
        create_session,
        run_cpu_dp_bounded,
    )
    from bibr.utils.onnx_tokenizer import load_shared_tokenizer

    bundle = _bundle_path(value, revision)
    _, model_path, tokenizer_path = bundle_files(bundle)
    missing = [p.name for p in (model_path, tokenizer_path) if not p.is_file()]
    if missing:
        raise StatementTaggerError(f"statement tagger bundle {bundle} lacks {missing}")
    try:
        session, resolved_device = create_session(
            model_path,
            device=device,
            model_name="statement tagger (ONNX)",
        )
    except Exception as exc:
        raise StatementTaggerError(f"{model_path} does not open as an ONNX graph: {exc}") from exc

    run_batch = None
    run_batches = None
    if resolved_device == "cuda":
        cpu_session: list[Any] = [None]
        cpu_lock = threading.Lock()

        def _cpu_session():
            with cpu_lock:
                if cpu_session[0] is None:
                    cpu_session[0], _ = create_session(
                        model_path,
                        device="cpu",
                        model_name="statement tagger (ONNX, CPU)",
                        disable_cpu_arena=True,
                        allow_openvino=False,
                        allow_mlx=False,
                    )
                return cpu_session[0]

        def _cuda_run_batch(batch_pairs, forward):
            rows = split_on_gpu_oom(
                list(batch_pairs),
                lambda part: list(forward(part)),
                label="Statement tagger",
                run_on_cpu=lambda one: list(forward(one, session=_cpu_session())),
                on_gpu=True,
            )
            import numpy as np

            return np.asarray(rows, dtype=np.float32)

        run_batch = _cuda_run_batch
    elif resolved_device == "cpu" and getattr(session, "_optimal_requests", None) != 1:
        ov_req = getattr(session, "_optimal_requests", None)

        def _cpu_run_batches(batch_list, forward):
            workers = min(len(batch_list), cpu_data_parallel_workers(cap=6))
            if isinstance(ov_req, int) and ov_req > 0:
                workers = min(workers, ov_req)
            return run_cpu_dp_bounded(batch_list, forward, workers=workers)

        run_batches = _cpu_run_batches

    try:
        shared_tokenizer = load_shared_tokenizer(tokenizer_path)
    except Exception as exc:
        raise StatementTaggerError(f"{tokenizer_path} is not a tokenizer: {exc}") from exc

    logger.info("loading statement tagger: %s (device=%s)", value, resolved_device)
    tagger = StatementTagger(
        bundle,
        session=session,
        tokenizer=shared_tokenizer,
        run_batch=run_batch,
        run_batches=run_batches,
        inference_lock_fn=inference_lock_for,
        probe=probe,
    )
    report_device("StatementTagger (onnx)", resolved_device, gpu_capable=True)
    return tagger


def release_statement_tagger() -> bool:
    """Drop the process-global statement tagger reference so RAM/VRAM can be reclaimed.

    Returns ``True`` when a loaded tagger was released. Any in-flight caller
    holding a local reference finishes cleanly; the next call reloads lazily.
    """
    global _TAGGER, _KEY
    with _LOCK:
        tagger = _TAGGER
        if tagger is None:
            return False
        _TAGGER, _KEY = None, None
    session = getattr(tagger, "_session", None)
    close = getattr(session, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 — best-effort cleanup
            logger.debug("Statement tagger session close failed", exc_info=True)
    return True


def statement_tagger_loaded() -> bool:
    """True when the process-global statement tagger is currently resident."""
    with _LOCK:
        return _TAGGER is not None


def reset_statement_tagger() -> None:
    """Test hook: forget the loaded tagger."""
    global _TAGGER, _KEY
    with _LOCK:
        _TAGGER, _KEY = None, None


# -- the stage ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StatementTagRun:
    """Precomputed statement-tagger inference output ready to merge into a resolution."""

    blocks: list[ContentBlock]
    statements: list[TaggedStatement] | None
    error: Exception | None = None


def predict_statement_tags(
    contents: PaperContents,
    settings: Any,
    *,
    tagger: StatementTagger | None = None,
) -> StatementTagRun | None:
    """Run the statement tagger's ONNX inference over *contents* without mutating it.

    Returns ``None`` when no tagger is configured/available or *contents* has no
    blocks. Load errors for an overridden bundle propagate immediately; per-paper
    inference errors are captured in ``StatementTagRun.error`` so the caller can
    record them at the exact same point in post-parse.
    """
    tagger = tagger if tagger is not None else get_statement_tagger(settings)
    if tagger is None:
        return None
    blocks = content_blocks(contents)
    if not blocks:
        return None
    try:
        if getattr(tagger, "_inference_lock_fn", None) is not None:
            statements = tagger.tag([block.text for block in blocks])
        else:
            from bibr.utils.locks import inference_lock_for

            session = getattr(tagger, "_session", None)
            if session is None:
                statements = tagger.tag([block.text for block in blocks])
            else:
                with inference_lock_for(session):
                    statements = tagger.tag([block.text for block in blocks])
    except Exception as exc:
        return StatementTagRun(blocks=blocks, statements=None, error=exc)
    return StatementTagRun(blocks=blocks, statements=statements)


def apply_statement_tagger(
    contents: PaperContents,
    resolution: IntegrityStatementResolution,
    settings: Any,
    *,
    tagger: StatementTagger | None = None,
    precomputed: StatementTagRun | None = None,
) -> IntegrityStatementResolution:
    """Add the tagger's statements to the resolution and the sections; unset, a no-op.

    Raises :class:`~bibr.exceptions.ModelOverrideError` when an overridden
    tagger cannot be loaded, or has raised on this paper and the ones before it
    (:func:`~bibr.utils.model_overrides.note_inference_failure`). The shipped
    default that fails to load or raises on a paper leaves the paper the rules'
    statements, with a warning in the log.
    """
    run = (
        precomputed
        if precomputed is not None
        else predict_statement_tags(contents, settings, tagger=tagger)
    )
    if run is None:
        return resolution
    from bibr.utils.model_overrides import (
        is_model_override,
        note_inference_failure,
        note_inference_success,
    )

    if run.error is not None:
        if not is_model_override(settings, SETTING):
            logger.warning(
                "statement tagger raised on this paper (%r); it keeps the rules' statements",
                run.error,
            )
            return resolution
        # The paper keeps the rules' statements; several papers in a row stop the run.
        warning = note_inference_failure(settings, SETTING, run.error)
        if warning is not None and warning not in contents.processing_warnings:
            contents.processing_warnings.append(warning)
        return resolution
    assert run.statements is not None
    blocks = run.blocks
    statements = run.statements
    note_inference_success(settings, SETTING)
    additions = _field_candidates(contents, resolution, statements, blocks)
    # A field the tagger reads exactly as the rules did keeps the rules'
    # candidates and source, and gets no warning: nothing changed.
    kept = unchanged_fields(contents, resolution, additions)
    additions = [(field, candidate) for field, candidate in additions if field not in kept]
    resolution = merge_field_candidates(resolution, additions)
    sections = apply_section_statements(contents, statements, blocks)
    for name in dict.fromkeys([field for field, _ in additions] + sections):
        warning = ProcessingWarning(
            WarningCode.STATEMENT_TAGGER, f"{name} filled by the statement tagger"
        )
        if warning not in contents.processing_warnings:
            contents.processing_warnings.append(warning)
    return resolution


__all__ = [
    "FIELD_TYPES",
    "METHOD",
    "SECTION_TYPES",
    "SETTING",
    "ContentBlock",
    "apply_section_statements",
    "apply_statement_tagger",
    "content_blocks",
    "get_statement_tagger",
    "merge_field_candidates",
    "reset_statement_tagger",
    "statement_rows",
    "unchanged_fields",
]
