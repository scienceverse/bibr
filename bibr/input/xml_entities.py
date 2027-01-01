"""Hardened XML parsing for the native JATS/ePub paths, with entity resolution.

Both parsers read untrusted uploads, so they build their lxml parser with
``resolve_entities=False`` and ``no_network=True`` — the XXE and billion-laughs
defense. libxml2 then represents every *named* character entity (``&alpha;``,
``&uuml;``, ``&deg;`` …) as an ``_Entity`` node whose ``.text`` is the literal
source string, so flattening helpers such as ``"".join(el.itertext())`` emit
that raw markup into titles, author names and references. XML's five predefined
entities and every numeric reference are resolved by libxml2 regardless, which
makes the damage look plausible rather than obviously broken.

Turning resolution back on is not an option: the DTD is never fetched, so
libxml2 raises ``Entity 'alpha' not defined`` for any document that declares a
DOCTYPE and uses one. Instead the entity nodes are resolved here after the
parse, against the HTML5 named-character table — a superset of the ISO sets
(isogrk, isolat, isonum, isoamsa, mmlextra …) that JATS DTDs pull in.

Entities the table does not know keep their literal ``&name;`` source text.
That deliberately includes anything a document declares in its own internal DTD
subset: expanding those is the vector ``resolve_entities=False`` exists to close.
"""

from __future__ import annotations

import codecs
import re
from html.entities import html5, name2codepoint

from lxml import etree

# Standard JATS/BITS/NLM DTD #FIXED namespace prefixes omitted by legacy NLM
# 2.3/3.0 files that rely on external DTD attribute defaults. Declared as
# ordinary CDATA defaults (not #FIXED) so any explicit binding on the document
# is preserved untouched while missing prefixes bind to their standard URIs.
_JATS_DEFAULT_NS_ATTRS = (
    'xmlns:xlink CDATA "http://www.w3.org/1999/xlink" '
    'xmlns:mml CDATA "http://www.w3.org/1998/Math/MathML" '
    'xmlns:ali CDATA "http://www.niso.org/schemas/ali/1.0/" '
    'xmlns:xsi CDATA "http://www.w3.org/2001/XMLSchema-instance"'
)
_JATS_NS_ROOTS = (
    "article",
    "book",
    "book-part-wrapper",
    "book-part",
    "pmc-articleset",
    "OAI-PMH",
)
_CONSTANT_JATS_DTD = "\n".join(
    f"<!ATTLIST {root} {_JATS_DEFAULT_NS_ATTRS}>" for root in _JATS_NS_ROOTS
)

# ISO isogrk4 bold-Greek entities used by legacy NLM 2.3/3.0 & publisher JATS
# DTDs that are absent from the HTML5 named-character table.
_EXTRA_ENTITIES: dict[str, str] = {
    "b.Gamma": "\U0001d6aa",
    "b.Delta": "\U0001d6ab",
    "b.Theta": "\U0001d6af",
    "b.Lambda": "\U0001d6b2",
    "b.Xi": "\U0001d6b5",
    "b.Pi": "\U0001d6b7",
    "b.Sigma": "\U0001d6ba",
    "b.Upsi": "\U0001d6bc",
    "b.Upsilon": "\U0001d6bc",
    "b.Phi": "\U0001d6bd",
    "b.Psi": "\U0001d6bf",
    "b.Omega": "\U0001d6c0",
    "b.alpha": "\U0001d6c2",
    "b.beta": "\U0001d6c3",
    "b.gamma": "\U0001d6c4",
    "b.delta": "\U0001d6c5",
    "b.epsi": "\U0001d6c6",
    "b.epsis": "\U0001d6c6",
    "b.epsiv": "\U0001d6dc",
    "b.zeta": "\U0001d6c7",
    "b.eta": "\U0001d6c8",
    "b.theta": "\U0001d6c9",
    "b.thetas": "\U0001d6c9",
    "b.thetav": "\U0001d6dd",
    "b.iota": "\U0001d6ca",
    "b.kappa": "\U0001d6cb",
    "b.kappav": "\U0001d6de",
    "b.lambda": "\U0001d6cc",
    "b.mu": "\U0001d6cd",
    "b.nu": "\U0001d6ce",
    "b.xi": "\U0001d6cf",
    "b.omicron": "\U0001d6d0",
    "b.pi": "\U0001d6d1",
    "b.piv": "\U0001d6e1",
    "b.rho": "\U0001d6d2",
    "b.rhov": "\U0001d6e0",
    "b.sigma": "\U0001d6d4",
    "b.sigmav": "\U0001d6d3",
    "b.tau": "\U0001d6d5",
    "b.upsi": "\U0001d6d6",
    "b.upsilon": "\U0001d6d6",
    "b.phi": "\U0001d6d7",
    "b.phis": "\U0001d6d7",
    "b.phiv": "\U0001d6df",
    "b.chi": "\U0001d6d8",
    "b.psi": "\U0001d6d9",
    "b.omega": "\U0001d6da",
}

_PROLOG_SCAN_RE = re.compile(
    r"""\s*(?:
        (?P<decl><\?xml\b.*?\?>)
      | <!--.*?-->
      | <\?.*?\?>
      | (?P<doctype><!DOCTYPE\b)
      | <(?P<root>[A-Za-z_][\w.:-]*)
    )""",
    re.IGNORECASE | re.DOTALL | re.VERBOSE,
)
_JATS_NS_ROOT_SET = frozenset(_JATS_NS_ROOTS)


class _ConstantJatsDtdResolver(etree.Resolver):
    """Serve only static namespace ATTLIST defaults to every external DTD request.

    No filesystem or network resource is ever touched, and no entities are
    declared here — ``resolve_entities=False`` stays closed against XXE and
    entity-expansion bombs while legacy NLM/JATS DTDs recover their defaulted
    ``xlink`` / ``mml`` / ``ali`` / ``xsi`` namespace bindings.
    """

    def resolve(self, _url, _pubid, context):
        return self.resolve_string(_CONSTANT_JATS_DTD, context)


def _replacement(node) -> str:
    """Character(s) for an entity node, or its literal source text if unknown."""
    name = getattr(node, "name", None)
    if not name:
        return node.text or ""
    # XML always spells the reference with the semicolon; ``name2codepoint`` is
    # the older HTML4 set, kept as a fallback for the handful html5 omits.
    resolved = html5.get(f"{name};")
    if resolved is None:
        codepoint = name2codepoint.get(name)
        resolved = chr(codepoint) if codepoint is not None else None
    if resolved is None:
        resolved = _EXTRA_ENTITIES.get(name)
    if resolved is None:
        return node.text or f"&{name};"
    return resolved


def resolve_entity_refs(root) -> None:
    """Splice every unresolved named-entity node back into surrounding text, in place.

    An entity node carries no children, so its replacement plus its tail merges
    into the preceding sibling's tail — or the parent's text when it is first.
    Once the nodes are gone, every downstream text helper sees plain characters.
    """
    parents = {node.getparent(): None for node in root.iter(etree.Entity)}  # ordered set
    parents.pop(None, None)  # defensive: an entity cannot be the document root
    for parent in parents:
        _splice_entities(parent)


def _splice_entities(parent) -> None:
    # Each text or tail a run of entities merges into is written once:
    # appending entity by entity copies it again for every entity, which is
    # quadratic in a long run.
    target = None  # the sibling whose tail takes the run; None: the parent's text
    run: list[str] = []
    for child in list(parent):
        if child.tag is etree.Entity:
            run += (_replacement(child), child.tail or "")
            parent.remove(child)  # its tail goes with it
            continue
        _merge_run(parent, target, run)
        target, run = child, []
    _merge_run(parent, target, run)


def _merge_run(parent, target, run: list[str]) -> None:
    if not run:
        return
    if target is None:
        parent.text = (parent.text or "") + "".join(run)
    else:
        target.tail = (target.tail or "") + "".join(run)


def _build_hardened_parser() -> etree.XMLParser:
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        huge_tree=False,
        load_dtd=True,
        attribute_defaults=True,
    )
    parser.resolvers.add(_ConstantJatsDtdResolver())
    return parser


def _detect_prolog_codec(data: bytes) -> tuple[str, int, int]:
    """Return ``(codec, bom_bytes, char_width)`` for encoding-safe prolog splicing."""
    if data.startswith(codecs.BOM_UTF32_LE):
        return "utf-32-le", 4, 4
    if data.startswith(codecs.BOM_UTF32_BE):
        return "utf-32-be", 4, 4
    if data.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le", 2, 2
    if data.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be", 2, 2
    if data.startswith(codecs.BOM_UTF8):
        return "utf-8", 3, 1
    if data.startswith(b"<\x00\x00\x00"):
        return "utf-32-le", 0, 4
    if data.startswith(b"\x00\x00\x00<"):
        return "utf-32-be", 0, 4
    if data.startswith(b"<\x00"):
        return "utf-16-le", 0, 2
    if data.startswith(b"\x00<"):
        return "utf-16-be", 0, 2
    return "latin-1", 0, 1


def _with_synthetic_jats_doctype(data: bytes) -> bytes | None:
    """Insert a synthetic external DOCTYPE after ``<?xml ...?>`` when none is present.

    Used only on a failed parse with undeclared entities or namespace prefixes.
    Never edits element tags or documents that already carry a DOCTYPE.
    """
    codec, bom_len, width = _detect_prolog_codec(data)
    head_bytes = data[bom_len : bom_len + 8192 * width]
    head_text = head_bytes.decode(codec, errors="ignore")

    pos = 0
    insert_char_pos = 0
    root_name: str | None = None
    for _ in range(64):
        match = _PROLOG_SCAN_RE.match(head_text, pos)
        if match is None:
            return None
        if match["doctype"]:
            return None
        if match["decl"]:
            insert_char_pos = match.end()
        if match["root"]:
            root_name = match["root"]
            break
        pos = match.end()

    if not root_name or root_name.rsplit(":", 1)[-1] not in _JATS_NS_ROOT_SET:
        return None
    # Byte offset of the ASCII XML declaration end (or start right after BOM).
    insert_byte_pos = bom_len + len(head_text[:insert_char_pos].encode(codec))
    doctype = f'\n<!DOCTYPE {root_name} SYSTEM "urn:bibr:jats-ns">\n'.encode(codec)
    return data[:insert_byte_pos] + doctype + data[insert_byte_pos:]


def parse_xml(data: bytes, *, jats: bool = True):
    """Parse *data* with entity/network expansion off, then resolve named entities.

    Applies static DTD attribute defaults for standard JATS namespaces
    (``xlink``, ``mml``, ``ali``, ``xsi``) via an in-memory resolver so legacy
    NLM 2.3/3.0 documents with external DOCTYPEs — and DOCTYPE-less JATS files
    missing standard namespace declarations — parse without silently dropping
    attributes or reading external resources.
    """
    if not jats:
        # Container XML and ePub package metadata never need JATS DTD defaults.
        parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)
        root = etree.fromstring(data, parser=parser)
        resolve_entity_refs(root)
        return root
    parser = _build_hardened_parser()
    try:
        root = etree.fromstring(data, parser=parser)
    except etree.XMLSyntaxError:
        if not any(
            err.type_name in {"NS_ERR_UNDEFINED_NAMESPACE", "ERR_UNDECLARED_ENTITY"}
            for err in parser.error_log
        ):
            raise
        patched = _with_synthetic_jats_doctype(data)
        if patched is None:
            raise
        root = etree.fromstring(patched, parser=_build_hardened_parser())
    resolve_entity_refs(root)
    return root
