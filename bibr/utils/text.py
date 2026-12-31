import html.entities
import re
import unicodedata
from typing import NamedTuple
from urllib.parse import urlsplit

# Raw PDF/native extraction and OCR can occasionally emit C0 control bytes in
# readable text. Keep whitespace controls intact; strip the rest before text is
# used for lookup/classification.
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# C0/DEL controls that signal *corrupted* OCR output (the vllm-mlx --mllm NUL
# failure mode). Excludes whitespace controls and STX (\x02), which GLM-OCR
# emits deliberately as a line-end soft-hyphen marker (resolved contextually
# by consolidate_text._resolve_stx_marks).
OCR_CORRUPTION_CHAR_RE = re.compile(r"[\x00\x01\x03-\x08\x0b\x0c\x0e-\x1f\x7f]")

# A single stray control char happens in healthy text (broken ToUnicode CMaps
# leak lone C0 glyphs); two or more in one region means the OCR output itself
# is corrupt.
OCR_CORRUPTION_MIN_CHARS = 2


def ocr_corruption_count(text: str) -> int:
    """Number of control chars in *text* that indicate corrupted OCR output."""
    if not text:
        return 0
    return len(OCR_CORRUPTION_CHAR_RE.findall(text))


_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def strip_lone_surrogates(text: str) -> str:
    """Replace UTF-16 surrogate code points with U+FFFD.

    OCR backends can emit lone surrogates: valid Python ``str`` code points
    that have no UTF-8 encoding. Hugging Face fast tokenizers reject a batch
    containing one with ``TextEncodeInput``. Replacement preserves string
    length, so tokenizer offset mappings remain aligned.
    """
    if not text or text.isascii():
        return text
    if _SURROGATE_RE.search(text) is None:
        return text
    return _SURROGATE_RE.sub("\ufffd", text)


# Regex for detecting plain-text URLs (replaces spaCy's token.like_url).
# ``@`` is excluded so that email-like fragments (e.g. ``www.x.com@attacker``)
# don't match as a single URL.
# Lives here (leaf module) so both bibr.structure and bibr.input can use it
# without an import cycle; bibr.structure.xref_utils re-exports it.
# CJK/fullwidth closing brackets and sentence punctuation never belong inside
# a printed URL (e.g. Japanese reference "〈https://...〉．").
_CJK_URL_TRAILERS = "\u3001\u3002\u3009\u300b\u300d\u300f\u3011\u3015\uff01\uff09\uff0c\uff0e\uff1a\uff1b\uff1f\uff3d\uff5d"
_URL_CHAR = rf"[^\s<>\"'\],;@}}{_CJK_URL_TRAILERS}]"
# Wiley SICI DOIs carry a bounded ``<item::AID-code>`` segment (often followed
# by ``3.0.CO;2-X``) inside the URL path; bounded like DOI_CANDIDATE_RE so HTML
# tags like ``<sup>`` and prose semicolons never match.
_URL_SICI_BRACKET = (
    r"<[-._;()/A-Za-z0-9]{0,40}::[-._;()/:A-Za-z0-9]{0,60}>"
    r"(?:[0-9.]+(?:[^\W0-9]\w*)?;\d-[A-Za-z0-9])?"
)

_URI_ENTITY = re.compile(r"&(?:#[0-9]{1,8}|#[xX][0-9a-fA-F]{1,8}|[a-zA-Z][a-zA-Z0-9]{1,31});")


def unescape_uri(uri: str) -> str:
    """Decode complete entities only. Query parameters like '&copy=1' are literal."""
    if "&" not in uri or ";" not in uri:
        return uri

    def decode(match: re.Match[str]) -> str:
        token = match[0]
        if token[1] == "#":
            return html.unescape(token)
        return html.entities.html5.get(token[1:], token)

    return _URI_ENTITY.sub(decode, uri)


URL_RE = re.compile(
    rf"(?:https?://(?:{_URL_CHAR}|{_URL_SICI_BRACKET})+|www\.(?:{_URL_CHAR}|{_URL_SICI_BRACKET})+)",
    re.IGNORECASE,
)

# A bare domain with no path followed immediately by a glued capitalized prose
# word after a sentence period ("www.AnnFamMed.org.Copyright © 2024").
_GLUED_HOST_PROSE_RE = re.compile(
    r"^((?:https?://)?[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\."
    r"(?:com|org|net|edu|gov|int|info))\.[A-Z][a-z]{2,}$"
)

# PDF layout can join the DOI line to the journal's ISSN and copyright
# notice. Neither an ISSN alone nor a year-like suffix delimits a DOI.
_DOI_BEFORE_NOTICE = re.compile(
    r"^(https?://(?:dx\.)?doi\.org/10\.\d{4,9}/\S*?[\w)])(?=\s*\d{4}-\d{3}[\dX]/©)", re.I
)


def doi_before_notice(text: str) -> str | None:
    """Return a leading DOI URL only if an ISSN and copyright sign follow it."""
    match = _DOI_BEFORE_NOTICE.match(text) if "/©" in text else None
    return match[1] if match else None


# Zero-width / invisible formatting chars typesetters insert inside long URLs and DOIs
# to allow line wrapping (zero-width space/joiners, word joiner, BOM, soft hyphen).
_INVISIBLE_ID_CHARS = str.maketrans("", "", "\u200b\u200c\u200d\u2060\ufeff\u00ad")

# A citation number printed straight after a link's closing bracket
# ("http://ctdbase.org/)40", "…scbdd.com/).37,38") or in an opened bracket
# ("https://postgis.net/[37"): superscript and bracketed citations sit against
# the link with no space between them.
_URL_CITE_TAIL_RE = re.compile(r"(?:\)\.?|\[)\d{1,3}(?:[,\u2013-]\d{1,3})*$")


# Look-alikes of "~" that PDFs print in URLs ("…ucsd.edu/∼jmcauley/").
_URL_TILDES = str.maketrans({"\u223c": "~", "\u02dc": "~", "\uff5e": "~"})


def clean_extracted_url(url: str) -> str:
    """Trim trailing chars a regex over prose wrongly captures: sentence
    punctuation, an UNBALANCED trailing ')', and a citation number glued on
    after an unbalanced ')' or an unclosed '['. Keeps balanced DOI parens
    (e.g. '…S0140-6736(16)00427-X') and a trailing '/'. Also strips invisible
    zero-width wrap characters typesetters insert inside long URLs.

    A ')' that closes no '(' of the URL ends it wherever it stands: it closes
    the bracket the URL was printed in, and what follows is prose or a citation
    ("(https://…/datasets/v2/)(17)."). A tilde printed as a look-alike ("∼", the
    tilde operator; "˜"; the full-width "～") is read as "~"."""
    url = url.translate(_INVISIBLE_ID_CHARS).translate(_URL_TILDES)
    depth = 0
    for i, ch in enumerate(url):
        if ch == "(":
            depth += 1
        elif ch == ")":
            if not depth:
                url = url[: i + 1]  # the trailing ')' itself goes below
                break
            depth -= 1
    tail = _URL_CITE_TAIL_RE.search(url)
    if tail is not None:
        head = url[: tail.start()]
        if (
            tail.group(0)[0] == ")"
            and url.count(")") > url.count("(")
            or tail.group(0)[0] == "["
            and "]" not in url[tail.start() :]
        ):
            url = head
    opens, closes = url.count("("), url.count(")")
    end = len(url)
    while end:
        last = url[end - 1]
        if last in ".,;:!?" or last in _CJK_URL_TRAILERS:
            end -= 1
        elif last == ")" and closes > opens:
            closes -= 1
            end -= 1
        else:
            break
    cleaned = url[:end]
    glued_prose = _GLUED_HOST_PROSE_RE.match(cleaned)
    if glued_prose is not None:
        return glued_prose.group(1)
    return doi_before_notice(cleaned) or cleaned


# DOI URL prefixes to strip (order matters — longest first)
_DOI_URL_PREFIXES = (
    "https://www.doi.org/",
    "http://www.doi.org/",
    "https://doi.org./",
    "http://doi.org./",
    "https://dx.doi.org./",
    "http://dx.doi.org./",
    "https://doi.org/",
    "http://doi.org/",
    "https://dx.doi.org/",
    "http://dx.doi.org/",
    "ttps://doi.org/",
    "ttp://doi.org/",
    "ttps://dx.doi.org/",
    "ttp://dx.doi.org/",
    "://doi.org/",
    "://dx.doi.org/",
    "www.doi.org/",
    "doi.org/",
    "dx.doi.org/",
    "urn:doi:",
    "doi:",
)

# DOI body: the "10.<registrant>/" prefix that opens every DOI. Shared atom for
# the bare-DOI validator (here), OCR wrap-bridging (consolidate_text), and
# reference locators (segment_filter).
DOI_BODY = r"10\.\d{4,9}/"

# What a record or a publisher prints after a DOI. A number right before it is the end of
# the DOI, printed on a line of its own; before a name it is the number of the next
# reference. Where only one word is read, the first word of a longer label must end the
# text: "Google" is left of "Google Scholar", but "22. Google. (2020)" is an author.
AFTER_DOI = (
    r"(?:PM[Ii][Dd]|PMCID|PubMed|Epub|Cross[Rr]ef|Medline|MEDLINE|Scopus|CAS"
    r"|Google(?=\s+Scholar|\s*$)|View(?=\s+(?:in\s+)?Article|\s*$)|Web(?=\s+of\s+Science|\s*$)"
    r"|Full(?=\s+Text|\s*$)|Article(?=\s+(?:CAS|PubMed|Google)|\s*$)"
    r"|Last(?=\s+(?:accessed|visited|viewed|retrieved)|\s*$)"
    r"|Accessed|Retrieved|Available|Cited|Visited|Viewed)(?![A-Za-z])"
)
# The number of a list entry, up to the text on the same line. Of the numbers with a leading
# zero only two digits are one ("08. Silva"); "003" is the end of a DOI.
ENTRY_NUMBER = rf"(?:[1-9]\d{{0,2}}|0[1-9])[.,)]?[^\S\r\n]+(?!{AFTER_DOI})"

# A DOI as printed in running text, for the paper-DOI extractors
# (doi_identity, front_matter). The suffix class stops at whitespace and prose
# punctuation. Wiley's 1996–2004 SICI DOIs
# ("10.1002/(SICI)1097-4679(199901)55:1<1::AID-JCLP1>3.0.CO;2-K") also carry an
# angle-bracketed ``item::AID-code`` segment. Brackets are accepted only in that
# ``::`` shape, so an inline tag such as ``<sup>`` never becomes part of a DOI.
# Both parts are bounded and the first excludes ``:``, so a long unclosed
# ``<:::`` run (OCR separator lines) cannot make the match backtrack.
DOI_CANDIDATE_RE = re.compile(
    r"\b"
    + DOI_BODY
    + r"(?:[-._;()/:A-Za-z0-9]|<[-._;()/A-Za-z0-9]{0,40}::[-._;()/:A-Za-z0-9]{0,60}>)+",
    re.IGNORECASE,
)

# Typeset hyphens (U+2010 and kin) stop DOI_CANDIDATE_RE early, which cuts a DOI
# down to its first hyphen-free stretch; read them as ASCII hyphens, and drop
# soft hyphens.
DOI_HYPHENS = str.maketrans(
    {"\u00ad": None, **dict.fromkeys("\u2010\u2011\u2012\u2013\u2212\ufe63\uff0d", "-")}
)

# Bare DOI pattern: registrant body then a non-whitespace suffix that does not
# start with a lone leading dot (corrupted prefix like "10.3389/.2023.1140723")
# and does not end on a hyphen. A DOI printed across a line wrap breaks at one of its own
# hyphens ("10.1037/0033-" / "2909.115.1.102") and the leading fragment would
# otherwise validate — a suffix is a suffix. That costs twice over: the stub is
# exported as a DOI that resolves to nothing, and it suppresses the wrap rescue
# in ref_extractor, which is reached only when this returns None. Rejecting is
# safe and stripping is not: no DOI ends on a hyphen (0 of the 4787 distinct
# DOIs printed across the gold corpus), whereas "10.1037/0033" is a well-formed
# DOI that simply is not the one on the page.
_BARE_DOI_RE = re.compile(r"^" + DOI_BODY + r"(?!\.\d)[^\s]*[^\s-]$")

# Path segments that traverse out of a ``/works/{doi}`` URL if left in the path.
_DOI_TRAVERSAL_SEGMENTS = frozenset({"", ".", ".."})


def is_url_safe_doi(doi: str | None) -> bool:
    """True if *doi* can be interpolated into a ``/works/{doi}`` URL path safely.

    Guards the resolver (``clients/resolver.py``) and Crossref
    (``clients/crossref.py``) DOI-lookup paths against SSRF / path traversal: a
    DOI extracted from a malicious PDF bibliography such as ``10.1234/../jobs`` or
    ``../admin/search`` survives ``quote(doi, safe="/")`` (which preserves ``/``
    and ``.``) and httpx forwards ``..`` unnormalized, so it can escape
    ``/works/*`` and reach internal endpoints on the operator's resolver host.

    A DOI is safe only when it opens with the ``10.`` registrant prefix, contains
    a suffix slash, and has no ``.``/``..``/empty path segment. We deliberately
    anchor on ``10.`` rather than the stricter ``^10\\.\\d{4,9}/`` so
    short-registrant DOIs are not silently dropped from enrichment; the
    traversal-segment check is what actually closes the hole. Other unusual
    characters (spaces, ``#``, ``<``) are left to the caller's ``quote(...)`` to
    percent-encode — they cannot traverse and are not a URL-path escape.
    """
    if not doi or not isinstance(doi, str):
        return False
    if not doi.startswith("10.") or "/" not in doi:
        return False
    return not any(seg in _DOI_TRAVERSAL_SEGMENTS for seg in doi.split("/"))


# URL-like patterns that get concatenated onto DOIs by OCR (no whitespace between
# the DOI and the following URL on the page).  Truncate at the first match.
_DOI_EMBEDDED_URL_RE = re.compile(r"(https?://|www\.)", re.IGNORECASE)

# HighWire-hosted journals (PNAS, Genetics, J Neurosci, ...) link supplementary
# material as ``…/lookup/suppl/doi:10.1073/pnas.2501823122/-/DCSupplemental``
# (or ``/-/DC1``); the candidate regex reads the path tail as DOI suffix. No DOI
# has a ``/-/`` segment, so truncate there.
_DOI_SUPPLEMENT_PATH_RE = re.compile(r"/-/DC(?:Supplemental|\d+)\b.*$", re.IGNORECASE)

# A publisher link that carries a DOI often adds a query to it ("…/10.12968/bjca.2019.0072
# ?journalCode=bjca", "?via%3Dihub", "?download=true"); a DOI holds no "?name=", so the
# DOI ends before it.
_DOI_URL_QUERY_RE = re.compile(r"\?[A-Za-z_][\w.%-]*(?:=|%3D).*$", re.DOTALL)


def _strip_doi_trailing_junk(value: str) -> str:
    """Trim trailing prose punctuation while keeping balanced closing brackets
    (e.g. ``10.1000/foo(bar)`` stays intact, ``(10.1000/foo)`` loses ``)``, and
    stray unbalanced trailing quotes like ``10.1111/efp.12303\"`` lose ``\"``)."""
    pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
    end = len(value)
    while end > 0:
        last = value[end - 1]
        if last in ".,;:":
            end -= 1
        elif last == '"':
            if value.count('"', 0, end) % 2 == 1:
                end -= 1
            else:
                break
        elif last in pairs:
            opener = pairs[last]
            if value.count(last, 0, end) > value.count(opener, 0, end):
                end -= 1
            else:
                break
        else:
            break
    return value[:end]


def normalize_doi(doi: str | None) -> str | None:
    """Normalize a DOI string to its bare form (e.g. ``10.1016/j.foo.2024``).

    Strips URL prefixes (https://doi.org/..., doi:, etc., including nested
    resolver prefixes), trailing punctuation, embedded URL suffixes (from OCR
    concatenation), HighWire supplement paths (``/-/DCSupplemental``), a link's
    query (``?journalCode=…``), and validates the result looks like a real DOI
    (starts with ``10.NNNN/``).

    Returns None if the input is empty or not a valid DOI after cleanup.
    """
    if not doi or not isinstance(doi, str):
        return None

    cleaned = doi.translate(_INVISIBLE_ID_CHARS).strip().translate(DOI_HYPHENS)

    # Strip known URL/DOI prefixes iteratively (handles nested resolvers such as
    # "https://doi.org/https://doi.org/10.xxxx/..." or "doi: https://doi.org/...").
    while True:
        lower = cleaned.lower()
        stripped = False
        for prefix in _DOI_URL_PREFIXES:
            if lower.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()
                stripped = True
                break
        if not stripped:
            break

    # Strip trailing punctuation (balance-aware for closing brackets)
    cleaned = _strip_doi_trailing_junk(cleaned)

    # Strip embedded URL suffixes (OCR often concatenates the next URL on the page
    # directly onto the DOI, e.g. "10.1177/0956797618796480www.example.org/PS").
    # Search from after the first "/" to avoid matching the DOI prefix itself.
    slash_pos = cleaned.find("/")
    if slash_pos >= 0:
        suffix = cleaned[slash_pos + 1 :]
        m = _DOI_EMBEDDED_URL_RE.search(suffix)
        if m:
            cleaned = cleaned[: slash_pos + 1 + m.start()]

    # Only the last line can hold it (".*$" stops at a newline); trying the
    # pattern from every "/-/DC1" before a newline is quadratic.
    last_line = cleaned.rfind("\n", 0, len(cleaned) - 1) + 1
    cleaned = cleaned[:last_line] + _DOI_SUPPLEMENT_PATH_RE.sub("", cleaned[last_line:])

    cleaned = _DOI_URL_QUERY_RE.sub("", cleaned)

    # Strip trailing punctuation again (embedded URL removal may expose new junk)
    cleaned = _strip_doi_trailing_junk(cleaned)

    # Collapse repeated slashes (OCR artifact: "10.1037//0096..." → "10.1037/0096...").
    # Done after URL stripping so "https://" etc. aren't accidentally normalized first.
    cleaned = re.sub(r"/+", "/", cleaned)

    # Validate: must match bare DOI pattern
    if not _BARE_DOI_RE.match(cleaned):
        return None

    return cleaned


class TextLink(NamedTuple):
    """A link printed in running text: where it is and what it points to."""

    start: int
    end: int
    # The link target. A URL printed without a scheme gets "https://"; a DOI
    # printed bare ("doi:10.5281/zenodo.1234") becomes its doi.org URL.
    url: str
    # The printed form when it is not the target itself, else None.
    link_text: str | None


# A second URL printed straight after the first with no space between them
# ("…/CompartmentShiny):https://doi.org/10.5281/…"). A scheme after "/" or "="
# belongs to the first URL: an archived copy ("web.archive.org/web/2020/https://…")
# or a query value ("?url=https://…", ";origin=https://…").
_GLUED_URL_RE = re.compile(r"(?<![/=])https?://", re.IGNORECASE)
_DOUBLED_RESOLVER_RE = re.compile(
    r"^https?://(?:(?:dx|www)\.)?doi\.org/(?=https?://[\w-]+\.)", re.I
)


def strip_spurious_doi_resolver(url: str) -> str:
    """Undo a DOI resolver prepended to an absolute URL by a reference formatter.

    An embedded address on any other host may be intentional, for example
    an archived snapshot, a translation service or an institutional proxy.
    """
    return _DOUBLED_RESOLVER_RE.sub("", url)


# "host/path" printed without a scheme. What may not stand before it: a letter
# or digit (the match would start inside a word), "@" (an email address), "/"
# and "." (a file path or the rest of a longer host), the characters that join
# the parts of a URL, and the invisible characters (zero-width space and joiners,
# word joiner, BOM, soft hyphen) a typesetter puts inside a long URL to let it
# wrap. The path is required: a bare "name.tld" is as often a company, a file
# or two sentences with no space between them as it is a link.
_SCHEMELESS_URL_RE = re.compile(
    r"(?<![\w@/.:=~%+#&?\-\u200b\u200c\u200d\u2060\ufeff\u00ad])"
    r"((?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.){1,6}([a-z]{2,24}))"
    r"(/[^\s<>\"'\]},;@]*)",
    re.IGNORECASE,
)

# Hosts papers print without a scheme, whatever their top-level domain: DOI and
# short-link resolvers, and the repositories data and code are deposited in.
# A subdomain of one counts too ("gist.github.com", "www.osf.io").
_SCHEMELESS_KNOWN_HOSTS = (
    "arxiv.org",
    "aspredicted.org",
    "bit.ly",
    "biorender.com",
    "bitbucket.org",
    "doi.org",
    "figshare.com",
    "github.com",
    "gitlab.com",
    "hdl.handle.net",
    "huggingface.co",
    "openneuro.org",
    "osf.io",
    "psyarxiv.com",
    "researchbox.org",
    "zenodo.org",
)

# Top-level domains read as a link on any other host. Left out on purpose are
# those that are also a file extension, an English word or a statistic's name
# ("analysis.py/", "README.md/", "beta.se/", "is.it/", "train.dev/test"): a
# missed link is cheaper than a made-up one.
_SCHEMELESS_TLDS = frozenset(
    {
        "com",
        "org",
        "net",
        "edu",
        "gov",
        "mil",
        "int",
        "io",
        "info",
        "eu",
        "uk",
        "de",
        "fr",
        "nl",
        "ch",
        "ca",
        "au",
        "jp",
        "cn",
        "dk",
        "fi",
        "es",
        "pt",
        "br",
        "kr",
        "nz",
        "ie",
    }
)

# A DOI printed without the doi.org URL, with or without a "doi:" label. The
# characters that may not stand before it keep the match out of a longer number
# or name; "/" may, because funders print their DOI after their name
# ("MICIU/AEI/10.13039/501100011033"). The suffix class is DOI_CANDIDATE_RE's
# plus the typeset hyphens DOI_HYPHENS reads as "-".
_BARE_DOI_IN_TEXT_RE = re.compile(
    r"(?<![\w.\-])(?:doi\s?:\s?)?(" + DOI_BODY + r"[-._;()/:A-Za-z0-9‐‑‒–−﹣－]+)",
    re.IGNORECASE,
)

# A funder's DOI in the Open Funder Registry is its prefix and a number, nothing
# more. Funders print it inside a longer string cut up by slashes
# ("AEI/10.13039/501100011033/FEDER, UE"), so it ends where the digits do.
_FUNDER_DOI_RE = re.compile(r"10\.13039/\d+")


# A DOI a line wrap cut straight after its prefix ("MICIU/AEI/10.13039/" at a
# line end, "501100011033" on the next), which the joined text spaces apart.
_BARE_DOI_WRAPPED_RE = re.compile(
    r"(?<![\w.\-])(?:doi\s?:\s?)?(" + DOI_BODY + r")\s+([A-Za-z0-9][-._;()/:A-Za-z0-9]*)",
    re.IGNORECASE,
)
# The suffix that token must be: the rest of a DOI (``_WRAP_DOI_TOKEN_RE``) or an
# id of lower-case letters and digits ("xge0000123").
_WRAPPED_DOI_SUFFIX_RE = re.compile(r"(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{4,}")

# Known hosts read as a link with no path, where a paper names the place it
# deposited or registered something ("preregistered at aspredicted.org"). The
# DOI, handle and short-link resolvers are left out: on its own their name points
# to nothing. So is BioRender: "Created with BioRender.com" credits the program a
# figure was drawn with.
_BARE_KNOWN_HOSTS = tuple(
    host
    for host in _SCHEMELESS_KNOWN_HOSTS
    if host not in {"biorender.com", "bit.ly", "doi.org", "hdl.handle.net"}
)
_BARE_KNOWN_HOST_RE = re.compile(
    r"(?<![\w@/.:=~%+#&?\-])((?:www\.)?(?:"
    + "|".join(re.escape(host) for host in _BARE_KNOWN_HOSTS)
    + r"))(?![\w/@-])(?!\.\w)",
    re.IGNORECASE,
)

# A subdomain under a government or academic institution is usually a
# specific service. A two-label host by itself can just name the institution.
_BARE_INSTITUTION_HOST_RE = re.compile(
    r"(?<![\w@/.:=~%+#&?\-])((?:[a-z][a-z0-9-]{0,60}[a-z0-9]\.){2,5}"
    r"(?:gov|edu|(?:ac|edu|gov)\.[a-z]{2}))(?![\w/@-])(?!\.\w)",
    re.I,
)
_CJK_ACCESS_DATE_RE = re.compile(r"(?<=/)[(（](?:19|20)\d{2}\s*年")


def _is_known_schemeless_host(host: str) -> bool:
    """Whether *host* is one of ``_SCHEMELESS_KNOWN_HOSTS`` (or a subdomain)."""
    low = host.lower()
    return any(low == known or low.endswith("." + known) for known in _SCHEMELESS_KNOWN_HOSTS)


def _is_linkable_host(host: str, tld: str) -> bool:
    """Whether a scheme-less *host* is read as a link (see the two lists above)."""
    if _is_known_schemeless_host(host):
        return True
    if tld.lower() not in _SCHEMELESS_TLDS:
        return False
    # The name before the top-level domain must hold a letter: "1.2.com" is not a host.
    return any(ch.isalpha() for ch in host[: -len(tld) - 1])


# The rest of a host a line wrap cut after a dot: "https://www.omim." at a line
# end and "org/123" on the next, which the joined text spaces apart.
_HOST_WRAP_REST_RE = re.compile(
    r"\.\s+((?:[a-z0-9-]+\.)*([a-z]{2,6}))(?![\w-])(?!\.\w)(/[^\s<>\"'\]},;@]*)?"
)
# After a bare "www." the host may start with a capital ("www." / "R-project.org/").
_WWW_WRAP_REST_RE = re.compile(
    r"\.\s+((?:[A-Za-z0-9-]+\.)+([a-z]{2,6}))(?![\w-])(?!\.\w)(/[^\s<>\"'\]},;@]*)?"
)


def _host_wrap_rest(url: str, text: str, end: int) -> tuple[str, int] | None:
    """*url* completed by the rest of its host on the next line, and where it ends.

    Only a URL that is still a bare host (no path) is completed, by lower-case
    labels ending in a top-level domain:

    - when the host so far does not end in a top-level domain, the rest must end
      in a common one (``_SCHEMELESS_TLDS``), or in any if a path follows:
      "www.xenbase. org", "http://www.ncbi. nlm.nih.gov", "https://ustat." /
      "mur.gov.it/";
    - when it does, only a two-letter country code followed by a path completes
      it: "https://nc3rs.org." / "uk/", "https://nhm.gov." / "in/index4.php";
    - a bare "www." takes the next host whatever its case ("www." / "R-project.org/").

    "www.example.org. Then", "https://doi.org/10.1/x. org" and "see
    https://blog. Org was" are left as they are.
    """
    host = re.sub(r"^[a-z][a-z0-9+.-]*://", "", url, flags=re.IGNORECASE)
    if not host or "/" in host:
        return None
    if host.lower() == "www":
        # "www." alone is never a whole host: the next host-shaped token is its rest.
        m = _WWW_WRAP_REST_RE.match(text, end)
        if m is None:
            return None
    else:
        m = _HOST_WRAP_REST_RE.match(text, end)
        if m is None:
            return None
        ends_in_tld = host.rsplit(".", 1)[-1].lower() in _SCHEMELESS_TLDS
        has_path = bool(m.group(3))
        if ends_in_tld:
            if not (has_path and "." not in m.group(1) and len(m.group(1)) == 2):
                return None
        elif m.group(2) not in _SCHEMELESS_TLDS and not has_path:
            return None
    printed = f"{url}.{m.group(1)}{m.group(3) or ''}"
    joined = clean_extracted_url(printed)
    return joined, m.end() - (len(printed) - len(joined))


# The next printed token after a URL that a line wrap may have cut: a run of URL
# characters, up to the next space.
_WRAP_TOKEN_RE = re.compile(r"\s+([A-Za-z0-9][^\s<>\"'\]},;@]*)")
# A URL broken at a character it cannot end on: a hyphen, an underscore, or the
# "=", "?", "&" and "#" of a query or fragment, and the "+" that stands for a
# space in one ("https://whoequity-" / "heat-1.share.connect.posit.cloud/",
# "…/Ueber-" / "Uns/FER/FER_node.html", "…/Comprehensive+" / "File+And+Panel").
_WRAP_OPEN_ENDS = frozenset("-_=?&#~+")
# The next token carries the rest of a path, not a word of prose, when it holds
# a character prose words do not ("FER_node.html", "Uns/FER"), is a lower-case
# mix of letters and digits ("m3o0ecx", a short-link or repository id; "COVID-19"
# is a word), or is a number too long for a year or a count ("31234567").
_WRAP_PATH_TOKEN_RE = re.compile(
    r"[_/=?&#%~]|^(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{4,}$|^\d{7,}$"
)
# Prose that holds a path character: "and/or", "he/she", "n=200", "p=.03".
_WRAP_PROSE_AFTER_SLASH_RE = re.compile(
    r"[A-Za-z]{1,4}/[A-Za-z]{1,4}|[A-Za-z]{1,2}\s?=\s?[-.\d]+", re.IGNORECASE
)
# A section or item number that opens the next sentence: "2", "2.2", "3.1.4".
_WRAP_SECTION_NUMBER_RE = re.compile(r"\d{1,2}(?:\.\d{1,2}){0,2}\.?")
# A file name, or the extension cut from one: "ProbeGHQs1.Rnw", "FR382.pdf", "html".
_WRAP_FILE_TOKEN_RE = re.compile(
    r"(?:[\w.-]*\.)?(?:pdf|html?|php|aspx?|jsp|cgi|csv|tsv|txt|zip|gz|xlsx?|docx?|pptx?|json|xml|"
    r"rnw|rmd|r|py|ipynb|sav|dta|rds|rdata|mat)",
    re.IGNORECASE,
)
# An ORCID iD: "0000-0002-9311-0297".
_WRAP_ORCID_TOKEN_RE = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")
# The rest of a path cut after a dot: it starts with a digit and goes on with a
# "/" ("4." / "0/", the CC licence version), or is an id ("683911v1").
_WRAP_DOT_PATH_TOKEN_RE = re.compile(
    r"\d[^\s/]*/[^\s]*|(?=[a-z0-9]*[a-z])(?=[a-z0-9]*\d)[a-z0-9]{4,}"
)
# The token is the rest of a DOI: it starts with a digit and holds a "." or "/"
# ("2024.01.001", "1016/j.cell.2024.01.001") or is a long number ("31234"). A
# year after a DOI that ends a sentence ("…/j.cell. 2024 was") is not.
_WRAP_DOI_TOKEN_RE = re.compile(
    r"\d[-._;()/:A-Za-z0-9]*[./][-._;()/:A-Za-z0-9]*[A-Za-z0-9]|\d{5,}"
    r"|[a-z][a-z0-9]*\.[-._;()/:A-Za-z0-9]*\d"
)


# A URL's host so far, before any dot or path: one name ("https://whoe").
_HOST_SO_FAR_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")
# The rest of such a host: more of the name, a dot and a domain ending in a
# top-level domain, then the end or a path ("quity-heat-1.share.connect.posit.cloud/").
_HOST_REST_TOKEN_RE = re.compile(
    r"[A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}(?:[/:?#]\S*)?$"
)
# An OSF view-only link's key at the end of the URL.
_VIEW_ONLY_KEY_RE = re.compile(r"[?&]view_only=([0-9a-f]+)$")


# The shape every DOI of some repositories has, by prefix. A DOI that a line
# wrap cut inside a word ("10.5281/zeno" / "do.18464089") is well formed but not
# of its repository's shape; joined with the next token it is.
_KNOWN_DOI_SHAPES = {
    "10.5281": re.compile(r"zenodo\.\d+", re.IGNORECASE),
    "10.6084": re.compile(r"m9\.figshare\.(?:c\.)?\d+(?:\.v\d+)?", re.IGNORECASE),
    "10.5061": re.compile(r"dryad\.[a-z0-9]+", re.IGNORECASE),
    "10.17605": re.compile(r"osf\.io/[a-z0-9]{5}", re.IGNORECASE),
    "10.7910": re.compile(r"DVN/[A-Z0-9]{6,}", re.IGNORECASE),
    "10.17632": re.compile(r"[a-z0-9]{10}(?:\.\d+)?", re.IGNORECASE),
}

# Host-aware path continuation rules for wrapped repository/registry URLs whose
# identifiers are uppercase, all-letter, 5-6 digit, or camelCase slugs that the
# generic case-sensitive _WRAP_PATH_TOKEN_RE intentionally rejects to avoid
# swallowing prose like "COVID19", "Figure2", "2024", or "Results".
_CLINICALTRIALS_PATHS = frozenset(
    {
        "/study/",
        "/ct2/show/",
        "/ct2/show/study/",
        "/ct2/show/record/",
        "/ct2/show/results/",
    }
)
_NCT_TOKEN_RE = re.compile(r"^NCT\d{7,8}(?:[/?#][^\s]*)?$", re.IGNORECASE)
_OSF_PREPRINT_PATH_RE = re.compile(r"^/preprints/[a-z0-9_-]+/$")
_OSF_ID_SEG_RE = re.compile(r"^[A-Za-z0-9]{5}$")
# Common 5-letter English prose/academic words that must NEVER be mistaken for
# an all-letter 5-character OSF ID when prose follows "https://osf.io/ ".
_OSF_PROSE_BLOCKLIST = frozenset(
    {
        "about",
        "above",
        "added",
        "adult",
        "after",
        "again",
        "ahead",
        "along",
        "alpha",
        "among",
        "anova",
        "apart",
        "aside",
        "based",
        "bayes",
        "began",
        "begin",
        "begun",
        "being",
        "below",
        "bring",
        "broad",
        "built",
        "cases",
        "cause",
        "check",
        "child",
        "cited",
        "claim",
        "class",
        "clean",
        "clear",
        "click",
        "close",
        "coded",
        "codes",
        "could",
        "count",
        "cover",
        "covid",
        "cross",
        "curve",
        "daily",
        "dated",
        "delay",
        "delta",
        "depth",
        "draft",
        "drawn",
        "draws",
        "drive",
        "early",
        "eight",
        "email",
        "empty",
        "enter",
        "entry",
        "equal",
        "error",
        "event",
        "every",
        "exact",
        "exist",
        "extra",
        "false",
        "fewer",
        "field",
        "fifth",
        "fifty",
        "files",
        "final",
        "finds",
        "first",
        "fixed",
        "focus",
        "force",
        "forms",
        "forty",
        "found",
        "frame",
        "fresh",
        "front",
        "fully",
        "funds",
        "gamma",
        "given",
        "gives",
        "grant",
        "graph",
        "great",
        "group",
        "grown",
        "guide",
        "helps",
        "hence",
        "holds",
        "hours",
        "https",
        "human",
        "image",
        "imply",
        "index",
        "inner",
        "input",
        "issue",
        "items",
        "joint",
        "judge",
        "kappa",
        "keeps",
        "known",
        "label",
        "large",
        "later",
        "layer",
        "learn",
        "least",
        "leave",
        "level",
        "light",
        "limit",
        "lines",
        "links",
        "lists",
        "local",
        "logic",
        "looks",
        "lower",
        "major",
        "makes",
        "match",
        "maybe",
        "means",
        "meant",
        "media",
        "merge",
        "might",
        "minor",
        "mixed",
        "modal",
        "model",
        "month",
        "moral",
        "motor",
        "multi",
        "needs",
        "never",
        "newly",
        "ninth",
        "noise",
        "north",
        "noted",
        "notes",
        "novel",
        "offer",
        "often",
        "older",
        "omega",
        "orcid",
        "order",
        "other",
        "ought",
        "outer",
        "pages",
        "panel",
        "paper",
        "parts",
        "patch",
        "pause",
        "peace",
        "phase",
        "pilot",
        "place",
        "plain",
        "plans",
        "plots",
        "point",
        "power",
        "press",
        "price",
        "prime",
        "print",
        "prior",
        "proof",
        "prove",
        "query",
        "quick",
        "quite",
        "quote",
        "radio",
        "raise",
        "range",
        "rapid",
        "rated",
        "rates",
        "ratio",
        "reach",
        "react",
        "reads",
        "ready",
        "refer",
        "reply",
        "reset",
        "right",
        "round",
        "route",
        "rules",
        "rural",
        "saved",
        "scale",
        "scene",
        "scope",
        "score",
        "seems",
        "sense",
        "serve",
        "seven",
        "shall",
        "shape",
        "share",
        "sheet",
        "shift",
        "short",
        "shown",
        "shows",
        "sides",
        "sight",
        "sigma",
        "since",
        "sites",
        "sixty",
        "sizes",
        "skill",
        "sleep",
        "slide",
        "slope",
        "small",
        "sound",
        "south",
        "space",
        "speak",
        "speed",
        "spent",
        "split",
        "staff",
        "stage",
        "stand",
        "start",
        "state",
        "steps",
        "still",
        "stock",
        "store",
        "story",
        "study",
        "style",
        "suite",
        "table",
        "taken",
        "takes",
        "tenth",
        "terms",
        "tests",
        "their",
        "theme",
        "there",
        "these",
        "theta",
        "think",
        "third",
        "those",
        "three",
        "title",
        "today",
        "tools",
        "topic",
        "total",
        "trace",
        "track",
        "trade",
        "train",
        "trait",
        "treat",
        "trend",
        "trial",
        "truly",
        "trust",
        "truth",
        "twice",
        "types",
        "under",
        "union",
        "units",
        "unity",
        "until",
        "upper",
        "urban",
        "usage",
        "users",
        "using",
        "usual",
        "valid",
        "value",
        "video",
        "views",
        "visit",
        "vital",
        "voice",
        "weeks",
        "where",
        "which",
        "while",
        "white",
        "whole",
        "whose",
        "width",
        "women",
        "words",
        "works",
        "world",
        "worse",
        "worst",
        "worth",
        "would",
        "write",
        "wrong",
        "wrote",
        "years",
        "yield",
        "young",
    }
)
_ZENODO_RECORD_PATHS = frozenset({"/records/", "/record/"})
_ZENODO_ID_RE = re.compile(r"^\d{5,10}(?:[/?#][^\s]*)?$")
_GITHUB_ORG_PATH_RE = re.compile(r"^/[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?/$")
_GITHUB_REPO_SEG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_CAMEL_TRANSITION_RE = re.compile(r"[a-z][A-Z]")
_ACRONYM_WORD_RE = re.compile(r"^[A-Z]{2,}[a-z]{2,}")
_ARCHIVE_CAPTURE_PREFIX_RE = re.compile(
    r"^https?://web\.archive\.org/web/\d{4,14}(?:[a-z]{2}_)?/$", re.IGNORECASE
)


def _split_host_and_path(raw: str) -> tuple[str, str]:
    """Return lowercased host (without leading ``www.``) and path of *raw*."""
    candidate = raw if "://" in raw else "https://" + raw
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return "", ""
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host, parts.path or ""


def _host_aware_path_wrap(raw: str, piece: str) -> bool:
    """Host-specific continuation after ``/`` when *piece* matches the host's
    expected identifier or repository-slug shape (preserving original case)."""
    host, path = _split_host_and_path(raw)
    if not host or not path:
        return False
    path_lower = path.lower()

    if host == "clinicaltrials.gov":
        return path_lower in _CLINICALTRIALS_PATHS and _NCT_TOKEN_RE.fullmatch(piece) is not None

    if host == "osf.io":
        if path_lower != "/" and not _OSF_PREPRINT_PATH_RE.fullmatch(path_lower):
            return False
        seg = re.split(r"[/?#]", piece, maxsplit=1)[0]
        if not _OSF_ID_SEG_RE.fullmatch(seg):
            return False
        if seg.isdigit():
            return False
        # Reject TitleCase English words ("Where", "Study", "Table") and
        # any 5-letter English prose word in the blocklist.
        if seg.isalpha():
            if seg[0].isupper() and seg[1:].islower():
                return False
            if seg.lower() in _OSF_PROSE_BLOCKLIST:
                return False
            return seg.islower() or seg.isupper()
        # 5-char alnum mix (e.g. "4S8KV", "x7k2p"): reject TitleCase labels like "Fig2a".
        return seg.islower() or seg.isupper()

    if host == "zenodo.org":
        return path_lower in _ZENODO_RECORD_PATHS and _ZENODO_ID_RE.fullmatch(piece) is not None

    if host == "github.com":
        if not _GITHUB_ORG_PATH_RE.fullmatch(path):
            return False
        seg = re.split(r"[/?#]", piece, maxsplit=1)[0]
        if not _GITHUB_REPO_SEG_RE.fullmatch(seg):
            return False
        # Require strict repo-slug evidence (camelCase/PascalCase like "MyRepo",
        # acronym+word like "RStudio"/"RNAseq", or explicit ".git") so generic
        # prose ("Results", "COVID19", "Figure2", "2024") is never joined.
        return bool(
            _CAMEL_TRANSITION_RE.search(seg)
            or _ACRONYM_WORD_RE.search(seg)
            or seg.lower().endswith(".git")
        )

    return False


def _wraps_known_doi(doi: str, token: str) -> bool:
    """Whether *token* completes *doi* to the shape its repository's DOIs have."""
    prefix, _, suffix = doi.partition("/")
    shape = _KNOWN_DOI_SHAPES.get(prefix)
    return (
        shape is not None
        and shape.fullmatch(suffix) is None
        and shape.fullmatch(suffix + token) is not None
    )


def _doi_of_url(url: str) -> str | None:
    """The DOI a doi.org URL points to, or None for any other URL."""
    lower = url.lower()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
    ):
        if lower.startswith(prefix):
            return url[len(prefix) :]
    return None


def _wrap_joins(raw: str, token: str) -> bool:
    """Whether *token*, the next printed token, is the rest of the URL *raw*."""
    piece = clean_extracted_url(token)
    if not piece:
        return False
    if piece.lower().startswith(("http://", "https://", "www.")):
        # Two complete links are often adjacent. A redirected URL in a query
        # or a dated archive capture can legitimately embed a second scheme.
        return bool(
            ("?" in raw and raw.endswith("="))
            or re.fullmatch(r"https?://web\.archive\.org/web/\d{4,14}(?:[a-z]{2}_)?/", raw, re.I)
        )
    last = raw[-1]
    doi = _doi_of_url(raw)
    if doi is not None and normalize_doi(clean_extracted_url(doi)) is None:
        # A DOI with no suffix yet ("https://doi.org/10.23668/"): the next token
        # is its suffix, if the two make a well-formed DOI.
        return normalize_doi(clean_extracted_url(doi + token)) is not None
    if doi is not None and _wraps_known_doi(clean_extracted_url(doi), clean_extracted_url(token)):
        return True
    if last in _WRAP_OPEN_ENDS:
        return True
    if raw.lower().endswith("doi:"):
        # A DOI printed after a "doi:" inside a URL ("…/stash/dataset/doi:" /
        # "10.5061/dryad.jp5382v").
        return re.match(DOI_BODY, piece) is not None
    if "://" in raw and _HOST_SO_FAR_RE.fullmatch(raw[raw.index("://") + 3 :]):
        # A host cut before its first dot ("https://whoe" / "quity-heat-1.share.
        # connect.posit.cloud/", "https://o" / "sf.io/s28n7"): no host is a
        # single name, so the next token goes on with it if it holds the domain.
        return _HOST_REST_TOKEN_RE.match(piece) is not None
    key = _VIEW_ONLY_KEY_RE.search(raw)
    if key is not None and len(key.group(1)) < 32:
        # An OSF view-only key is 32 hex digits: a shorter one goes on in the
        # next token ("…?view_only=6a1f0c2b" / "9d…").
        rest = re.match(r"[0-9a-f]+", piece)
        return rest is not None and len(key.group(1)) + len(rest.group(0)) == 32
    host_end = raw.find("/", raw.find("://") + 3 if "://" in raw else 0)
    has_path = host_end != -1
    if last == "/":
        if raw.lower().endswith("orcid.org/"):
            return _WRAP_ORCID_TOKEN_RE.fullmatch(piece) is not None
        if "/licenses/" in raw.lower() and re.fullmatch(r"\d+(?:\.\d+)+/?", piece):
            return True  # a licence version: ".../licenses/by/" / "4.0/"
        if _WRAP_PROSE_AFTER_SLASH_RE.fullmatch(piece):
            return False  # "and/or", "n=200", "p=.03": the next words, not a path
        # Do not glue an adjacent schemeless URL ("https://example.org/ github.com/a/b")
        # unless *raw* is an archive capture prefix.
        if (
            not _ARCHIVE_CAPTURE_PREFIX_RE.fullmatch(raw)
            and (adj := _SCHEMELESS_URL_RE.fullmatch(piece))
            and _is_linkable_host(adj.group(1), adj.group(2))
        ):
            return False
        if _host_aware_path_wrap(raw, piece):
            return True
        return bool(_WRAP_PATH_TOKEN_RE.search(piece) or _WRAP_FILE_TOKEN_RE.fullmatch(piece))
    if last == "." and has_path and raw[-2:-1].isalnum():
        if piece[0].isupper() or _WRAP_SECTION_NUMBER_RE.fullmatch(piece):
            # The next sentence: "…/abc12. R was used", "…/xge0001234. 2.2 Participants".
            return False
        if doi is None and re.match(DOI_BODY, piece):
            # A DOI printed after a URL that ends a sentence is a link of its own.
            return False
        if doi is not None:
            prefix, _, suffix = clean_extracted_url(doi).partition("/")
            shape = _KNOWN_DOI_SHAPES.get(prefix)
            if shape is not None and shape.fullmatch(suffix):
                return False  # already a whole repository DOI
            return _WRAP_DOI_TOKEN_RE.fullmatch(piece) is not None and (
                normalize_doi(clean_extracted_url(doi + token)) is not None
            )
        return bool(
            _WRAP_DOT_PATH_TOKEN_RE.fullmatch(piece)
            or (_WRAP_FILE_TOKEN_RE.fullmatch(piece) and len(piece) >= 3)
        )
    return False


# A query key broken just before its equals sign. Outside a query a spaced
# equals sign is usually part of the prose or an equation.
_QUERY_KEY_RE = re.compile(r"[?&][\w.%~+-]+$")
_QUERY_VALUE_RE = re.compile(r"\s+(=[^\s<>\"'\]},;@]+)")
# Commas in a list of coordinates and semicolons introducing path parameters
# are part of the address. Elsewhere they still separate adjacent links.
_QUERY_NUMBERS_RE = re.compile(r"(?:,-?\d+(?:\.\d+)?){2,}(?!\w)")
_PATH_PARAMETER_RE = re.compile(r"(?:;[A-Za-z][\w.-]*=[^\s<>\"'\]},;@]+)+")
_SICI_END_RE = re.compile(r"\]\d+\.\d+\.CO;\d(?:-[A-Za-z0-9])?", re.I)


def _wrap_rest(raw: str, text: str, end: int) -> tuple[str, int] | None:
    """The printed URL *raw* (ending at *end* in *text*) joined with the rest of
    it on the next line, and where that rest ends; None when nothing follows.

    The PDF text layer and OCR join the lines of a paragraph with a space, so a
    URL the typesetter broke over two lines reads as two tokens. The next token
    is taken as the rest of the URL only when the break is plain from either side:

    - the URL ends on a character no URL ends on ("-", "_", "=", "?", "&", "#",
      "~");
    - the URL ends on "/" and the next token is a path piece, not the next word:
      it holds a URL-only character, is a lower-case id of letters and digits
      ("https://BioRender.com/" / "m3o0ecx"), a long number, a file name
      ("FR382.pdf"), or after orcid.org an ORCID iD;
    - the URL has a path, ends on "." and the next token goes on with the path
      ("…/by/4." / "0/"), is an id ("683911v1") or a file extension ("html");
      after a doi.org URL, it starts with a digit and makes the DOI longer and
      still well formed ("…/j.cell." / "2024.01.001");
    - an OSF view-only key shorter than its 32 hex digits takes the hex digits
      that make it whole;
    - a doi.org URL whose DOI is still incomplete ("https://doi.org/10." /
      "1016/j.cell.2024.01.001") takes the token that completes it.
    """
    if end >= len(text):
        return None
    if (
        text[end] == ";"
        and "/" in raw.partition("://")[-1]
        and (m := _PATH_PARAMETER_RE.match(text, end))
    ):
        return raw + m[0], m.end()
    if (
        text[end] == "]"
        and "[" in raw
        and _doi_of_url(raw) is not None
        and (m := _SICI_END_RE.match(text, end))
    ):
        return raw + m[0], m.end()
    if "?" in raw:
        if (
            text[end] == ","
            and re.search(r"=-?\d+(?:\.\d+)?$", raw)
            and (m := _QUERY_NUMBERS_RE.match(text, end))
        ):
            return raw + m[0], m.end()
        if _QUERY_KEY_RE.search(raw) and (m := _QUERY_VALUE_RE.match(text, end)):
            return raw + m[1], m.end()
    m = _WRAP_TOKEN_RE.match(text, end)
    if m is None or not _wrap_joins(raw, m.group(1)):
        return None
    return raw + m.group(1), m.end()


# Characters a typesetter puts inside a long URL to let it wrap, which print as
# nothing: zero-width space and joiners, word joiner, BOM and soft hyphen.
# Some publishers put them in the text layer and the link target alike
# ("https://b\u200bet\u200ba.u\u200bkdataservice.ac.uk/…").
_INVISIBLE_IN_URL = frozenset("\u200b\u200c\u200d\u2060\ufeff\u00ad")
_INVISIBLE_IN_URL_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
# A scheme the PDF text layer spaced apart ("h tt ps://", "htt ps:/ /"), read as
# the scheme it is. It needs a space inside it: an unbroken one is no repair.
_GAP = "[ \u200b\u200c\u200d\u2060\ufeff\u00ad]{0,3}"
_SPACED_SCHEME_RE = re.compile(
    rf"(?<![A-Za-z])h{_GAP}t{_GAP}t{_GAP}p(?:{_GAP}s)?{_GAP}:{_GAP}/{_GAP}/", re.IGNORECASE
)
# A wrap just after the scheme or "www." leaves the prefix with no token for
# URL_RE to consume. Require a host before joining across that gap.
_HOST_GAP_RE = re.compile(
    r"(?:https?://|(?<![\w@])www\.)(\s+)(?=(?:[\w-]+\.)+[a-z]{2,}(?![\w-]))",
    re.I,
)


def join_link_across_sentences(
    sentence: str, link: TextLink, next_sentence: str
) -> tuple[str, int] | None:
    """The URL of *link* joined with its rest at the start of the next sentence,
    and where that rest ends in *next_sentence*; None when it has none.

    A sentence splitter can end a sentence inside a URL a line wrap cut on a
    "." ("…https://doi.org/10.6084/m9.figshare." / "32196165 …"). The rest is
    taken by the rules of :func:`_wrap_rest`, and only for a URL printed with a
    scheme (``link.link_text`` is None) that ends *sentence*.
    """
    if link.link_text is not None:
        return None
    tail = _INVISIBLE_IN_URL_RE.sub("", sentence[link.start :].rstrip())
    if URL_RE.fullmatch(tail) is None or _GLUED_URL_RE.search(tail, 1) is not None:
        return None
    kept = [i for i, ch in enumerate(next_sentence) if ch not in _INVISIBLE_IN_URL]
    rest = " " + "".join(next_sentence[i] for i in kept)
    piece, end = tail, 0
    for _ in range(3):
        wrapped = _wrap_rest(piece, rest, end)
        if wrapped is None:
            break
        piece, end = wrapped
    if end:
        url = clean_extracted_url(piece)
        end -= len(piece) - len(url)
    else:
        # A host cut after a dot ("https://www." / "who.int/news-room/…").
        url = clean_extracted_url(tail)
        if not tail.endswith(".") or tail[: len(url) + 1] != url + ".":
            return None
        host = _host_wrap_rest(url, "." + rest, 0)
        if host is None:
            return None
        url, end = host[0], host[1] - 1  # offsets in *rest*, without the "."
    return url, kept[end - 2] + 1


def find_text_links(text: str, *, bare: bool = True) -> list[TextLink]:
    """Links printed in *text*, in reading order.

    Always found: a URL with a scheme or a leading "www." (``URL_RE``), trimmed by
    :func:`clean_extracted_url`. Two URLs printed with no space between them are
    two links.

    With *bare* (the default) also found, where no such URL already covers them:

    - a URL printed without a scheme ("osf.io/s6bjp", "github.com/org/repo"), on a
      host papers are known to print that way or under a common top-level domain,
      and only with a path, or a host papers name as the place they deposited
      something with no path ("aspredicted.org");
    - a DOI printed without one ("doi:10.6084/m9.figshare.1", "(DOI: 10.15154/z563)").

    Their ``url`` is the full target and ``link_text`` the printed form. Pass
    ``bare=False`` for text where a DOI is not a link the author put in the prose
    — a reference list, whose entries carry their DOI as a field of their own.

    Invisible characters (``_INVISIBLE_IN_URL``), and the spaces a PDF text layer
    put inside a scheme ("htt ps://"), are read past: a URL runs across them and
    its ``url`` leaves them out, while ``start`` and ``end`` are offsets in *text*
    as given.
    """
    dropped = {m.start() for m in _INVISIBLE_IN_URL_RE.finditer(text)}
    for gap in _HOST_GAP_RE.finditer(text):
        dropped.update(range(*gap.span(1)))
    for scheme in _SPACED_SCHEME_RE.finditer(text):
        dropped.update(
            i for i in range(scheme.start(), scheme.end()) if text[i] not in "httpsHTTPS:/"
        )
    if not dropped:
        return _find_links(text, bare)
    kept = [i for i in range(len(text)) if i not in dropped]
    visible = "".join(text[i] for i in kept)
    kept.append(len(text))
    return [
        TextLink(
            kept[link.start], kept[link.end - 1] + 1 if link.end else 0, link.url, link.link_text
        )
        for link in _find_links(visible, bare)
    ]


def _find_links(text: str, bare: bool) -> list[TextLink]:
    """:func:`find_text_links` on *text* with no invisible characters in it."""
    links: list[TextLink] = []
    raw_ends: set[int] = set()
    if "://" in text or ("." in text and ("w" in text or "W" in text) and "www." in text.lower()):
        for match in URL_RE.finditer(text):
            # A wrapped URL can consume a nested scheme (archive capture,
            # query value or path parameter) matched independently here.
            if links and match.start() < links[-1].end:
                continue
            raw = match.group(0)
            raw_ends.add(match.end())
            cuts = [m.start() for m in _GLUED_URL_RE.finditer(raw) if m.start() > 0]
            for lo, hi in zip([0, *cuts], [*cuts, len(raw)], strict=True):
                # Trim trailing prose delimiters the regex over-captures (sentence
                # punctuation, an unbalanced ')'); keeps balanced DOI parens.
                piece, piece_end = raw[lo:hi], match.start() + hi
                wrapped_any = False
                if hi == len(raw):
                    # A URL a line wrap cut: join the rest from the next line(s).
                    for _ in range(3):
                        wrapped = _wrap_rest(piece, text, piece_end)
                        if wrapped is None:
                            break
                        piece, piece_end = wrapped
                        raw_ends.add(piece_end)
                        wrapped_any = True
                # An access date can be glued to a footnote URL in CJK
                # typesetting: ".../tool/(2022 年 3 月)". Preserve the slash
                # and leave parenthesized years in paths and DOIs alone.
                if "(" in piece or "（" in piece:
                    offset = match.start() + lo
                    date = _CJK_ACCESS_DATE_RE.search(text, offset, piece_end + 5)
                    if date and date.start() < piece_end:
                        piece_end = date.start()
                        piece = text[offset:piece_end]
                url = clean_extracted_url(piece)
                if url:
                    start = match.start() + lo
                    end = piece_end - (len(piece.translate(_INVISIBLE_ID_CHARS)) - len(url))
                    rest = (
                        _host_wrap_rest(url, text, end)
                        if hi == len(raw) and not wrapped_any
                        else None
                    )
                    if rest is not None:
                        url, end = rest
                        raw_ends.add(end)
                    target = strip_spurious_doi_resolver(url)
                    links.append(TextLink(start, end, target, url if target != url else None))
    if not bare:
        return links

    def overlaps(start: int, end: int) -> bool:
        return any(start < link.end and link.start < end for link in links)

    schemed = len(links)
    has_dot_and_slash = "." in text and "/" in text
    if has_dot_and_slash:
        for match in _SCHEMELESS_URL_RE.finditer(text):
            start = match.start()
            if not _is_linkable_host(match.group(1), match.group(2)):
                continue
            # Straight after a URL that a line wrap cut short ("https://www.exam-
            # ple.com/data"), this is the rest of that URL and not a second link —
            # unless this token starts a known repository host following a complete
            # URL ("https://example.org/ github.com/org/MyRepo").
            if (
                start
                and text[start - 1].isspace()
                and start - 1 in raw_ends
                and not _is_known_schemeless_host(match.group(1))
            ):
                continue
            piece, piece_end = match.group(0), match.end()
            for _ in range(3):
                wrapped = _wrap_rest(piece, text, piece_end)
                if wrapped is None:
                    break
                piece, piece_end = wrapped
                raw_ends.add(piece_end)
            cleaned = clean_extracted_url(piece)
            end = piece_end - (len(piece) - len(cleaned))
            path = cleaned[len(match.group(1)) :]
            if not any(ch.isalnum() for ch in path) or overlaps(start, end):
                continue
            printed = text[start:end]
            links.append(TextLink(start, end, "https://" + cleaned, printed))

    if "." in text:
        for host_pattern in (_BARE_KNOWN_HOST_RE, _BARE_INSTITUTION_HOST_RE):
            for match in host_pattern.finditer(text):
                start, printed = match.start(), match.group(1)
                if overlaps(start, start + len(printed)):
                    continue
                links.append(
                    TextLink(start, start + len(printed), "https://" + printed.lower(), printed)
                )

    if has_dot_and_slash and "10." in text:
        for match in _BARE_DOI_WRAPPED_RE.finditer(text):
            start = match.start(1)
            suffix = clean_extracted_url(match.group(2))
            if not (
                _WRAP_DOI_TOKEN_RE.fullmatch(suffix) or _WRAPPED_DOI_SUFFIX_RE.fullmatch(suffix)
            ):
                continue
            if match.group(1) == "10.13039/":
                # A funder's DOI is its prefix and a number (see _FUNDER_DOI_RE).
                digits = re.match(r"\d+", suffix)
                if digits is None:
                    continue
                suffix = digits.group(0)
            doi = normalize_doi((match.group(1) + suffix).translate(DOI_HYPHENS))
            end = match.start(2) + len(suffix)
            if doi is None or overlaps(start, end):
                continue
            links.append(TextLink(start, end, "https://doi.org/" + doi, text[start:end]))

        for match in _BARE_DOI_IN_TEXT_RE.finditer(text):
            start = match.start(1)
            funder = _FUNDER_DOI_RE.match(match.group(1))
            if funder:
                printed = funder.group(0)
            else:
                # No DOI ends on "/": one printed there separates it from what follows.
                printed = clean_extracted_url(match.group(1).rstrip("/")).rstrip("/")
            doi = normalize_doi(printed.translate(DOI_HYPHENS))
            if doi is None or overlaps(start, start + len(printed)):
                continue
            links.append(TextLink(start, start + len(printed), "https://doi.org/" + doi, printed))

    if len(links) > schemed:
        links.sort(key=lambda link: link.start)
    return links


# Runs of any whitespace — spaces, tabs, newlines, CR, NBSP. ``\s`` (str mode)
# already matches the literal space and U+00A0, so this is exactly the
# ``[\s ]+`` / ``\s+`` patterns the call sites used to reimplement.
_WS_RUN_RE = re.compile(r"\s+")


_CLOSING_ET_AL_RE = re.compile(r"(?<!\w)et[\s.,\-\u2010\u2011]*al\s*[.:]?\s*$", re.IGNORECASE)


def without_et_al(authors: str | None) -> str:
    """The names in an author list, without the "et al." that closes a shortened one."""
    names = authors or ""
    closing = _CLOSING_ET_AL_RE.search(names)
    return names[: closing.start()].rstrip(" ,;&") if closing else names


def collapse_ws(text: str) -> str:
    """Collapse every run of whitespace to a single space and strip the ends.

    Shared home for the identical whitespace normalisation that xref/citation
    text storage and reference-row joining each used to reimplement (line
    wraps, NBSPs, and multiple spaces leak in via OCR region joining).
    """
    return _WS_RUN_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


class CollapsedLength:
    """``len(collapse_ws(text))`` of a text that grows at its end, in linear time.

    Collapsing all of it again after every addition is quadratic. The text is
    normalized a stretch at a time instead, cut before a starter NFC does not
    join to the character before it, so that the stretches normalize as the
    whole text does; a whitespace run across a cut counts once. Only the
    stretch after the last cut is redone.
    """

    # The open stretch is closed at this length even with no cut in it (a run
    # of combining marks, or of starters that compose), so an addition or a
    # length() redoes a bounded amount of text. That is exact unless what
    # follows composes with the stretch's end.
    _MAX_OPEN = 1024
    # The starters tried as a cut, from the last: more than any run of starters
    # NFC joins into one (Hangul LVT is three).
    _CUT_TRIES = 4

    def __init__(self) -> None:
        self.last = ""  # the last character added
        self._open = ""
        # The text before the open stretch, normalized and collapsed but not
        # stripped: its length, whether it starts with a space (None while it
        # is empty) and whether it ends with one.
        self._closed: tuple[int, bool | None, bool] = (0, None, False)

    def add(self, text: str) -> None:
        """Append *text*."""
        if not text:
            return
        self.last = text[-1]
        stretch = self._open + text
        # Cut before the last character of *text* that decomposes to a starter
        # (nothing after a starter reorders or composes across it) and does not
        # compose with the character before it.
        cut = len(stretch)
        floor = max(len(self._open), 1)
        for _ in range(self._CUT_TRIES):
            cut -= 1
            while cut >= floor and unicodedata.combining(
                unicodedata.normalize("NFD", stretch[cut])[0]
            ):
                cut -= 1
            if cut < floor:
                break
            head = unicodedata.normalize("NFC", stretch[:cut])
            before, starter = head[-1], stretch[cut]
            nfc_starter = unicodedata.normalize("NFC", starter)
            if unicodedata.normalize("NFC", before + starter) == before + nfc_starter:
                self._closed = _collapsed_after(self._closed, head)
                stretch = stretch[cut:]
                break
        if len(stretch) > self._MAX_OPEN:
            self._closed = _collapsed_after(self._closed, unicodedata.normalize("NFC", stretch))
            stretch = ""
        self._open = stretch

    def length(self, tail: str = "") -> int:
        """The collapsed length of the text added, followed by *tail*."""
        size, starts_space, ends_space = _collapsed_after(
            self._closed, unicodedata.normalize("NFC", self._open + tail)
        )
        return max(size - bool(starts_space) - ends_space, 0)


def _collapsed_after(
    closed: tuple[int, bool | None, bool], normalized: str
) -> tuple[int, bool | None, bool]:
    """*closed* (see :class:`CollapsedLength`) with *normalized* collapsed after it."""
    if not normalized:
        return closed
    size, starts_space, ends_space = closed
    done = _WS_RUN_RE.sub(" ", normalized)
    if starts_space is None:
        starts_space = done[0] == " "
    elif ends_space and done[0] == " ":
        size -= 1  # one whitespace run across the cut
    return size + len(done), starts_space, done[-1] == " "


def normalize_unicode(text: str) -> str:
    """Compose canonically equivalent text into Unicode NFC."""
    return unicodedata.normalize("NFC", text)


# Year-like token: a plausible publication year (1600-2099, optional
# disambiguation suffix), "n.d.", "in press", or "forthcoming". Shared by
# reference-entry detection (extractor) and short-segment filtering
# (segment_filter); byte-identical to the per-module regexes it replaces.
YEARISH_RE = re.compile(
    r"\b(?:1[6-9]|20)\d{2}[a-z]?\b|\(?\bn\.\s?d\.\)?|\bin press\b|\bforthcoming\b",
    re.IGNORECASE,
)


# Apostrophe variants: straight (U+0027), left-curly (U+2018), right-curly
# (U+2019). Built via chr() — mirroring citation_matcher._APOS — so an editor
# can't silently normalize the curly glyphs to a plain ASCII apostrophe.
_NAME_APOS = chr(0x27) + chr(0x2018) + chr(0x2019)
# Latin name characters for in-text author-year patterns: ASCII letters,
# Latin-1/Extended-A/B accented letters (À-ɏ == U+00C0–U+024F) and those of
# Latin Extended Additional (Ḁ-ỿ == U+1E00–U+1EFF: "Nguyễn", "Chromỳ"), the three
# apostrophe variants above, and the hyphen. A *superset* of the per-module
# classes it consolidates, so a surname matched in one detector is matched in
# every detector ("Müller", "O'Brien", "O'Brien").
NAME_CHAR_CLS = "[a-zA-ZÀ-ɏḀ-ỿ" + _NAME_APOS + r"\-]"


# In-text "in press" / "forthcoming" citation label, shared by the two in-text
# citation detectors (citation_linker, citation_matcher). The extractor's
# reference-FIELD vocabulary is intentionally richer ("advance online
# publication", "manuscript submitted", "epub ahead") and stays separate —
# those forms appear in printed bib entries, not in body-text citations.
IN_PRESS_LABEL = r"in\s+press|forthcoming"


def normalize_text(text: str) -> str:
    """
    Removes digits, periods, and extra whitespace, then converts to lowercase.
    Also collapses spaced-out letters (OCR artifact from tracking/kerning),
    e.g. "A B S T R A C T" -> "abstract".
    Example: "1. Introduction..." -> "introduction"
    """
    if not text:
        return ""
    # Standardize normalization logic in one place
    clean = CONTROL_CHAR_RE.sub("", text)
    clean = re.sub(r"[\d\.]+", "", clean)
    clean = clean.strip().lower()
    # Collapse spaced-out single characters: "a b s t r a c t" -> "abstract"
    # Matches when the text consists of single chars separated by spaces.
    tokens = clean.split()
    if len(tokens) > 1 and all(len(t) == 1 for t in tokens):
        clean = "".join(tokens)
    return clean
