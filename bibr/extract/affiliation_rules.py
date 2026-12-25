"""The parts of a printed affiliation string, with rules only.

An XL run hands the paper's affiliation strings to the LLM, which returns each one's
institution, department, city and country. A standard run makes no LLM call
(``AFFILIATION_RULES``): :func:`parse_affiliation` splits each string the way it is usually
printed, department first and country last
("Department of Psychology, Utrecht University, Utrecht, The Netherlands"):

* The string is cut at commas and semicolons outside brackets. An email address, a
  correspondence note and a journal's running head read into it come off first, and so do
  a role ("Assistant Professor") and a person ("Mario Zanon is with the ...").
* **Country** is the last segment, or the end of it ("Cambridge MA USA"), when it names a
  country (in English or the country's own language) or is a bracketed country at the end.
* Street addresses, post-office boxes, postcodes and state codes are dropped.
* **Institution** is the top-level organisation: the last segment that names a university,
  or without one the last that names a hospital, an academy, a company or the like. An
  "Institute of ..." or "Center for ..." is taken only when no other organisation is printed,
  a name without such a word ("Novo Nordisk") or one that ends like a unit ("World Bank
  Group") only when nothing else is left, a unit ("School of Nursing", "Radiology
  Department") never. A department and its university printed without a comma between them
  are split.
* **City** is the first place-like segment (a few capitalised words, no digits, no
  organisation word) after the university, or without one the last place-like segment. A
  region after the city ("Muncie, Indiana") is not the city, nor is a laboratory's acronym
  before it ("LPNC, Grenoble").
* **Department** is what is left before the institution, and the segments after it that are
  not places.

The rules only split what is printed: no country is inferred from a city or a region, and
no registry is consulted. A wrong institution is worse than none, so it stays None where the
string prints only a department or a place, leaves several names to choose from or runs its
names together.
"""

from __future__ import annotations

import re
from typing import TypedDict


class AffiliationParts(TypedDict):
    institution: str | None
    department: str | None
    city: str | None
    country: str | None


_COUNTRIES = frozenset(
    {"afghanistan", "albania", "algeria", "andorra", "angola", "antigua and barbuda", "argentina",
     "armenia", "australia", "austria", "azerbaijan", "bahamas", "bahrain", "bangladesh",
     "barbados", "belarus", "belgique", "belgium", "belgië", "belize", "benin", "bhutan",
     "bolivia", "bosnia and herzegovina", "botswana", "brasil", "brazil",
     "brunei", "brunei darussalam", "bulgaria", "burkina faso", "burundi", "cabo verde",
     "cambodia", "cameroon", "can", "canada", "cape verde", "central african republic", "chad",
     "chile", "china", "colombia", "comoros", "congo", "costa rica", "cote d'ivoire", "croatia",
     "cuba", "cyprus", "czech republic", "czechia", "côte d'ivoire", "danmark", "denmark",
     "deutschland", "djibouti", "dominica", "dominican republic", "dr congo", "drc", "east timor",
     "ecuador", "egypt", "el salvador", "england", "equatorial guinea", "eritrea", "españa",
     "estonia", "eswatini", "ethiopia", "faroe islands", "fiji", "finland", "france", "gabon",
     "gambia", "georgia", "germany", "ghana", "great britain", "greece", "greenland", "grenada",
     "guatemala", "guinea", "guinea-bissau", "guyana", "haiti", "honduras", "hong kong",
     "hong kong sar", "hungary", "iceland", "india", "indonesia", "iran", "iraq", "ireland",
     "israel", "italia", "italy", "ivory coast", "jamaica", "japan", "jordan", "kazakhstan",
     "kenya", "kiribati", "korea", "kosovo", "ksa", "kuwait", "kyrgyz republic", "kyrgyzstan",
     "la france", "lao pdr", "laos", "latvia", "lebanon", "lesotho", "liberia", "libya",
     "liechtenstein", "lithuania", "luxembourg", "macao", "macau", "macau sar", "macedonia",
     "madagascar", "malawi", "malaysia", "maldives", "mali", "malta", "marshall islands",
     "mauritania", "mauritius", "mexico", "micronesia", "moldova", "monaco", "mongolia",
     "montenegro", "morocco", "mozambique", "myanmar", "méxico", "namibia", "nauru", "nederland",
     "nepal", "netherlands", "new zealand", "nicaragua", "niger", "nigeria", "norge",
     "north korea", "north macedonia", "northern ireland", "norway", "nz", "oman", "p r china",
     "pakistan", "palau", "palestine", "panama", "papua new guinea", "paraguay",
     "people's republic of china", "peoples r china", "peru", "perú", "philippines", "poland",
     "polska", "portugal", "pr china", "prc", "puerto rico", "qatar", "republic of korea",
     "romania", "russia", "russian federation", "rwanda", "saint kitts and nevis", "saint lucia",
     "saint vincent and the grenadines", "samoa", "san marino", "saudi arabia", "schweiz",
     "scotland", "senegal", "serbia", "seychelles", "sierra leone", "singapore", "slovak republic",
     "slovakia", "slovenia", "solomon islands", "somalia", "south africa", "south korea",
     "south sudan", "spain", "sri lanka", "st kitts and nevis", "st vincent and the grenadines",
     "sudan", "suisse", "suomi", "suriname", "sverige", "sweden", "switzerland", "syria",
     "syrian arab republic", "são tomé and príncipe", "taiwan", "tajikistan", "tanzania",
     "thailand", "the netherlands", "the united states", "timor-leste", "togo", "tonga",
     "trinidad and tobago", "tunisia", "turkey", "turkiye", "turkmenistan", "tuvalu", "türkiye",
     "uae", "uganda", "uk", "ukraine", "united arab emirates", "united kingdom", "united states",
     "united states of america", "uruguay", "us", "usa", "uzbekistan", "vanuatu", "venezuela",
     "viet nam", "vietnam", "wales", "yemen", "zambia", "zimbabwe", "österreich"}
)  # fmt: skip
# States, provinces and territories printed after a city; never the city.
_REGIONS = frozenset(
    {"alabama", "alaska", "alberta", "arizona", "arkansas", "british columbia", "california",
     "colorado", "connecticut", "delaware", "district of columbia", "florida", "georgia",
     "hawaii", "idaho", "illinois", "indiana", "iowa", "jammu & kashmir", "jammu and kashmir",
     "kansas", "kentucky", "louisiana", "maine", "manitoba", "maryland", "massachusetts",
     "michigan", "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada",
     "new hampshire", "new jersey", "new mexico", "new south wales", "new york",
     "newfoundland & labrador", "newfoundland and labrador", "north carolina", "north dakota",
     "nova scotia", "ohio",
     "oklahoma", "ontario", "oregon", "pennsylvania", "quebec", "queensland", "québec",
     "rhode island", "saskatchewan", "south australia", "south carolina", "south dakota",
     "tasmania", "tennessee", "texas", "utah", "vermont", "victoria", "virginia", "washington",
     "west virginia", "western australia", "wisconsin", "wyoming",
     "act", "nsw", "qld", "tas", "vic"}
)  # fmt: skip

# Short country codes that are common lowercase words ("us", "can") or
# ambiguous unless printed in uppercase (e.g. "US", "UK", "CAN", "NZ", "UAE").
_UPPER_ONLY_COUNTRIES = frozenset({"us", "uk", "nz", "uae", "can"})
# Regions that also name major cities of the same name and may legitimately
# stand alone as a city ("New York", "Washington", "Quebec").
_CITY_STATES = frozenset({"new york", "washington", "district of columbia", "quebec", "québec"})
_NON_CITY_REGIONS = (_REGIONS - _CITY_STATES) | {"england", "northern ireland", "scotland", "wales"}
# "Kingdom of Saudi Arabia", "Islamic Republic of Iran", "the Philippines"
_STATE_OF = re.compile(r"(?:\w+ )?(?:Republic|Kingdom|State|Sultanate) of(?: the)?|the", re.I)

# Where "Georgia" closing an address is the country, not the US state.
_GEORGIAN_CITIES = frozenset({"tbilisi", "batumi", "kutaisi", "rustavi", "telavi", "zugdidi"})

_UNI = re.compile(
    r"\b(?:universit\w*|univ|universidad\w*|universidade|università|universita|université|"
    r"universite|universiteit|universitat|uniklinik\w*|hochschule|polytechnic|politecnico|"
    r"politécnica)\b|(?-i:\b(?:ETH|EPFL|MIT)\b)",
    re.I,
)
_ORG = re.compile(
    r"\b(?:college|institut\w*|instituto|istituto|hospital\w*|klinikum|academy|akademie|académie|"
    r"foundation|stiftung|ministry|council|agency|inc|ltd|llc|gmbh|corporation|company|clinic|"
    r"centre|center|centro|laborator\w*|school|schule|organi[sz]ation|society|trust|office|"
    r"conservator(?:y|i(?:um|o))|conservatoire|"
    r"bureau|museum|library|government|authority|association|service|services|network|"
    r"consortium|observatory)\b",
    re.I,
)
_DEPT = re.compile(
    r"\b(?:department\w*|dept\.?|division|faculty|facultad|faculdade|fakultät|facoltà|school|"
    r"college|institute\w*|institut\w*|instituto|center|centre|centro|laborator\w*|lab|unit|"
    r"program\w*|group|section|chair|lehrstuhl|klinik|dipartimento|departamento|département|"
    r"departement|vakgroep|graduate|research|cluster|branch|clinic|service|team|core|area|"
    r"cátedra|escuela|escola)\b",
    re.I,
)
_DEPT_PHRASE = re.compile(
    r"\b(?:Department|Dept\.?|Faculty|School|College|Division|Institute|Dipartimento|"
    r"Departamento|Facultad|Faculdade)\s+(?:of|de|di|for|für|d’|d')\b|\bFakultas\b"
)
_DEPT_AFTER_UNI = re.compile(r"\s(?:Department|Dept\.?|Faculty|Division)\s+(?:of|de|di|for|für)\b")
_GROUP_AT = re.compile(
    r"^.*?\b(?:at|in)\s+(?:the\s+)?(?=(?:Department|Dept\.?|Division|Faculty|School|Institute)\b)"
)
_ADDRESS = re.compile(
    r"\b(?:avenue|ave\.?|street|st\.|road|rd\.?|box|strasse|straße|str\.|blvd|boulevard|drive|"
    r"lane|way|platz|calle|rua|via|campus|building|floor|room|suite|po box|p\.o\.|cedex|bp|cp|cc|"
    r"postbus|postfach)\b|av\.|private bag",
    re.I,
)
_STATE = re.compile(r"^[A-Z]{2}$|^[A-Z]\.[A-Z]\.$")
_POSTAL = re.compile(
    r"^(?:[A-Z]{1,2}-?)?\d[\d\- ]{2,}\d$|^[A-Z]\d[A-Z] ?\d[A-Z]\d$|^\d{3,}$"
    r"|^[A-Z]{1,2}\d{1,2}[A-Z]? ?\d[A-Z]{2}$"
)
_POSTAL_IN = re.compile(
    r"(?:^|\s)\d{4}\s?[A-Z]{2}(?=\s|$)|(?:^|\s)(?:[A-Z]{1,2}-)?\d{4,6}(?:-\d{3,4})?(?=\s|$)"
    r"|\s+[A-Z]\d[A-Z] ?\d[A-Z]\d$|\s+[A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}$"
)
_EMAIL = re.compile(r"\S+@\S+")
_ROLE = re.compile(
    r"^(?:(?:assistant|associate|full|visiting|adjunct|emeritus|senior|junior|research|ug|pg|phd|"
    r"graduate|undergraduate|postgraduate|medical|doctoral|master'?s?)\s+)*(?:professor|lecturer|"
    r"students?|researcher|fellow|scholar|candidate|scientist|physician|resident|intern|"
    r"postdoc\w*|assistant)s?$",
    re.I,
)
_PERSON_PREFIX = re.compile(
    r"^(?:(?:[A-Z][\w.\-]+|and)\s+){1,7}(?:is|are)\s+(?:with|at)\s+(?:the\s+)?"
)
_NOT_AFFILIATION = re.compile(
    r"^(?:(?:corresponding author|e-?mail|phone|fax)\b|tel(?:ephone)?\s*[.:+(\d])", re.I
)
_PAREN_COUNTRY = re.compile(r"\s*\(([^()]+)\)\s*$")
_COMPANY_FORM = r"(?:Inc|Ltd|LLC|GmbH|Corp|Co|S\.A|B\.V|AG|plc|S\.L|SpA|S\.p\.A)\.?"
_COMPANY = re.compile(rf"(?!(?-i:CO)$){_COMPANY_FORM}", re.I)  # "Denver, CO" is Colorado
# Organisations printed without one of the words of _ORG.
_KNOWN_ORG = re.compile(
    r"\b(?:CAS|CHUV?|CNRS|CSIC|INSERM|Inserm|Inria|LMU|LSE|NHS|NIH|RIKEN|RWTH|UCL|UCLouvain|U?MC)\b"
    r"|\b(?:FU|HU|KU|TU|UC|UT|VU)\s[A-Z]|\bHealth ?(?:[Cc]are|Board|District|System)\b"
    r"|\b(?:Public Health (?:England|Scotland|Wales)|Cornell Medicine|Administration)\b"
    rf"|\b(?<!West )Bank\b|\s{_COMPANY_FORM}$"
    r"|(?i:(?:spital|sjukhus|sykehus|sygehus|krankenhaus|ziekenhuis|zentrum)\w*\b"
    r"|\b(?:hôpita\w+|ospedale|azienda|fundação|fundación|fondation|fondazione)\b)"
)
# A unit, never the institution itself: "School of Nursing", "Nuffield Department of Medicine",
# "Radiology Department". "Yale School of Medicine" is none: often no other name is printed.
_UNIT = re.compile(
    r"^(?:the\s+)?research\s+(?:group|unit)\b"
    r"|^(?:the\s+)?(?:(?:graduate|medical|business|law|nursing|dental|veterinary)\s+)*"
    r"(?:school|clinic|klinik|service|college(?!\s+of\s+(?:charleston|new\s+jersey|the\s+holy|"
    r"william|wooster)))\s+(?:of|for|für|de)\b"
    r"|^(?:the\s+)?(?:(?!states?\b|u\.?s\b)[\w’'.&\-]+\s+){0,3}(?:department\w*|dept\.?|"
    r"division|faculty|section|unit|chair|program(?:me)?|group|lab)\s+(?:of|for|in|at)\b"
    r"|^(?:department|dept\.?|facultad|faculdade|faculté|fakultät|fakultas|facoltà|lehrstuhl|"
    r"abteilung|dipartimento|departamento|département|núcleo|unidade|unidad|unité)\b"
    r"|\b(?:department|dept\.?|division|faculty|section|unit|group|program(?:me)?|branch|team|"
    r"(?<!national )lab)(?:\s*\([^()]*\))?$",
    re.I,
)
# "Institute of Psychology" is the institution only where no other organisation is printed.
_GENERIC = re.compile(
    r"^(?:the\s+)?(?:(?:state\s+)?key\s+)?(?:institut\w*|cent(?:er|re|ro)|zentrum|laborator\w*|"
    r"laboratoire|office)\s+(?:of|for|für|de|di)\b",
    re.I,
)
_LAB_NUMBER = re.compile(r"\b(?:UMR|UPR|UR|EA|CNRS|INSERM|Inserm)\b")  # "UMR 5022" is no postcode
# One word with two capitals: "LPNC" and "LaPsyDÉ" are laboratories printed before the city.
_ACRONYM = re.compile(r"(?=(?:[^A-ZÀ-Þ]*[A-ZÀ-Þ]){2})[^\W\d_]+")
_DISTRICT = re.compile(r"[A-Z][\w’'\-]+ District")  # a part of the city printed after it
_UC = re.compile(r"(?:The\s+)?University of California")
_LIST_END = re.compile(r"\s(?:and|&|e|y|et|und)\s")  # "Labour and Welfare" is no city
# A journal's running head read into the string: "... Psychological Science 2022, Vol. 33(9)".
_RUNNING_HEAD = re.compile(
    r"\s+(?:(?:Clinical|Current Directions in|Perspectives on)\s+)?Psychological Science\s+"
    r"(?:19|20)\d\d,?\s+Vol\..*$|\s*©.*$"
)
_CUT_TAIL = re.compile(
    r"[.;]?\s*\b(?:(?:correspondence|corresponding author|e-?mails?|phone|fax)\b|"
    r"tel(?:ephone)?\s*[.:+(\d]).*$",  # not "Fairfax", not "Tel Aviv"
    re.I,
)
# A note on the organisation beside it: "Charité, Corporate Member of Freie Universität Berlin".
_MEMBER_OF = re.compile(r"^(?:an?\s+)?(?:corporate\s+)?member\s+of\b", re.I)
_INDEPENDENT = re.compile(
    r"^(?:(?:independent|freelance)\s+(?:\w+\s+)?(?:researcher|scholar|scientist|consultant)s?|"
    r"(?:private|independent)\s+practice)$",
    re.I,
)
# A street, a building or a campus with an organisation word in it: "University Road",
# "Universitätsstraße 25", "Patterson Office Tower", "Campus Universitario de Rabanales".
_STREET = re.compile(
    r"^(?:\d[\w\-/]*\s+)?(?:[\w’'.\-]+\s+){1,3}(?:road|rd|street|st|avenue|ave|drive|lane|"
    r"boulevard|blvd|way|walk|square|parkway|plaza|building|bldg|block|tower)\.?"
    r"(?:\s+(?:north|south|east|west))?"
    r"(?:\s+\d[\w\-]*)?$"
    r"|^[\w\-]+(?:stra(?:ß|ss)e|str\.|straat|gatan|vägen|vej|weg|laan|allee|gasse|platz|plein|"
    r"singel|parken)(?:\s+\d[\w\-/]*)?$"
    r"|^(?:am|an der|im)\s+[\w\-]+\s+\d[\w\-]*$|^sec(?:tion|\.)?\s+\d+$"
    r"|^(?:campus|ciudad|cidade|cité|cittadella)\s+universit(?:[áa]ri|aire)"
    r"|^university\s+(?:park\s+)?campus\b(?!\s+bio)",
    re.I,
)
# One with no other word than these: "Av. Universidad 3004", "Viale dell'Università", "Jalan Hospital".
_STREET_WORD = (
    r"(?:alameda|av|avda|ave|avenida|avenue|avinguda|blvd|boulevard|calle|carrer|circle|domaine|"
    r"emb|hall|jalan|jl|largo|nab|per|piazza|piazzale|place|plaça|plaza|pr|praça|road|rua|rue|st|"
    r"station|str|strada|ul|via|viale)"
)
_NAMED_AFTER = r"(?:universi|hospital|h[ôo]pita|ospedal|politecnico|institutsk)\w*"
_NAMED_STREET = re.compile(
    rf"(?=.*\b{_NAMED_AFTER})(?=.*\b{_STREET_WORD}\b|.*universi\w+\W*\d|\d\w*\W+universi)"
    rf"(?:\b(?:{_STREET_WORD}|{_NAMED_AFTER}|t[ée]cnica|d[aeiou]|dell?|della|la|l|s|n|no|\d\w*)\b"
    r"[\s.’'/\-]*)+",
    re.I,
)
# Towns and districts that carry such a word: "The Pennsylvania State University, University Park, PA".
_COLLEGE_TOWN = re.compile(
    r"(?:university|college)\s+(?:park|station|city|heights|place|center|green)|state college|"
    r"(?:\w+\s+)?university\s+(?:city|town)(?:\s+of\s+\w+)?|(?:red|south) bank|council bluffs|"
    r"(?:dubai\s+)?healthcare city|l[’']hospitalet(?:\s+de\s+llobregat)?|observatory|"
    r"(?:newton|rockville) cent(?:re|er)|research triangle park|(?:\w+\s+)?(?:institutional area|corporate center)",
    re.I,
)
# Two names printed without a space: "Health Sciences CenterState University of Londrina".
_GLUED = re.compile(r"(\S+\s.*?[a-z]{3})([A-Z][a-z]{2}.*)")
_RUN_TOGETHER = re.compile(r"[a-z]{3}[A-Z][a-z]+[A-Z]")  # "University of SapienzaRomeItaly"
# What stays of "Department of Physics Example University" once its department is cut off.
_NAMELESS = re.compile(
    r"(?:the\s+)?university(?:\s+(?:of(?:\s+applied\s+sciences)?|hospitals?|college|"
    r"medical\s+cent(?:er|re)))?",
    re.I,
)
# Avoid splitting common institutional abbreviations ("Univ. Tokyo", "Dept. Biology").
_SENTENCE_STOP = re.compile(
    r"(?<!\bUniv)(?<!\bDept)(?<!\bInst)(?<!\bHosp)(?<!\bNatl)(?<!\bTech)(?<!\bColl)"
    r"(?<!\bAcad)(?<!\bProf)(?<!\bRes)(?<!\bMed)(?<!\bSci)(?<!\bDiv)(?<!\bFac)"
    r"(?<!\bLab)(?<!\bSch)(?<!\bCtr)(?<=[a-zà-ÿ]{3})\.\s+(?=[A-Z])"
)
_STATE_SUFFIX = re.compile(r"^(.*?)\s+[A-Z]{2}$")  # "Cambridge MA"
_STATE_IN_BRACKETS = re.compile(r"\s*\([A-Z]{2}\)$")  # "Rio de Janeiro (RJ)"
_REGION_WORD = re.compile(r"\b(?:region|province|county|prefecture)\b", re.I)  # "Region Uppsala"
_HOUSE_NUMBER = re.compile(r"^\d{1,4}\s+[A-Z]")
_LEADING_DIGIT = re.compile(r"^(?:[A-Z]{1,2}-)?\d")
# What joins a department to its university: "Faculty of Medicine of the University of Porto".
_JOINING = frozenset({"in", "at", "of", "the", "da", "de", "del", "dell'", "dell’", "della", "la"})
_IN_AT_BEFORE_UNI = re.compile(r"(?:\s(?:in|at)\s|[”\"]\s)((?:[A-Z][\w’'.\-]*\s+){0,4})$")


def parse_affiliation(text: str) -> AffiliationParts:
    """The institution, department, city and country printed in one affiliation string.

    A part the string does not print is None.
    """
    out: AffiliationParts = {"institution": None, "department": None, "city": None, "country": None}
    text = " ".join((text or "").split())
    text = _RUNNING_HEAD.sub("", _EMAIL.sub("", text).strip(" .,;"))
    text = _PERSON_PREFIX.sub("", _CUT_TAIL.sub("", text)).strip(" .,;")
    text = _SENTENCE_STOP.sub(", ", text)
    if _NOT_AFFILIATION.match(text):
        return out
    m = _PAREN_COUNTRY.search(text)
    if m and _is_country(m.group(1)):
        out["country"] = m.group(1).strip()
        text = text[: m.start()]
    segs = _merge_split_names(
        [
            x
            for x in _segments(text)
            if not (_ROLE.search(x.lstrip("*†‡§¶#‖⁎∗ \t")) and not _names_org(x))
            and not _MEMBER_OF.match(x)
        ]
    )
    if segs and "/" in segs[-1] and _is_country(segs[-1].rsplit("/", 1)[1]):
        segs = segs[:-1] + segs[-1].rsplit("/", 1)  # "06420 Ankara/Turkey"
    if not segs:
        return out
    if not out["country"]:
        segs = _take_country(segs, out)
    segs = _drop_addresses(segs)
    if not segs:
        return out
    m = _STATE_SUFFIX.match(segs[-1])
    if m and len(segs) >= 2 and _placeish(m.group(1)):
        segs[-1] = m.group(1)
    if len(segs) >= 2 and " - " in segs[-1] and _placeish(segs[-1].rsplit(" - ", 1)[1]):
        segs = segs[:-1] + segs[-1].rsplit(
            " - ", 1
        )  # "Université ... de Louvain - Louvain-la-Neuve"
    segs = [_STATE_IN_BRACKETS.sub("", x) for x in segs]
    universities = [
        i
        for i, x in enumerate(segs)
        if _UNI.search(x) and not (_COLLEGE_TOWN.fullmatch(x) or _NAMELESS.fullmatch(x))
    ]
    # "Faculty of Medicine and University Hospital Cologne" after "University of Cologne" is a unit.
    universities = [i for i in universities if not _UNIT.search(segs[i])] or [
        i for i in universities if _split_department(segs[i])
    ]
    idx: int | None
    if universities:
        # Anchored on the university: the places after it are the city, then regions. A
        # hospital or a school of the university is a unit where the university itself is printed.
        plain = [
            i for i in universities if not (_ORG.search(segs[i]) or _KNOWN_ORG.search(segs[i]))
        ]
        idx = (plain or universities)[-1]
        places = [x for x in segs[idx + 1 :] if _placeish(x) and x.lower() not in _NON_CITY_REGIONS]
        if places:
            out["city"] = ([x for x in places if not _ACRONYM.fullmatch(x)] or places)[0]
        before = segs[:idx]
        # "LMU Munich" after "LMU University Hospital" is no department.
        after = [
            x
            for x in segs[idx + 1 :]
            if not _placeish(x) and (_names_org(x) or _DEPT.search(x) or not _KNOWN_ORG.search(x))
        ]
    else:
        # No university: strip trailing state/province regions before picking the city.
        while len(segs) >= 2 and (
            segs[-1].lower() in _NON_CITY_REGIONS
            or (_REGION_WORD.search(segs[-1]) and _placeish(segs[-1]))
        ):
            segs = segs[:-1]
        while len(segs) >= 3 and segs[-1].lower() in _REGIONS and _placeish(segs[-2]):
            segs = segs[:-1]
        if len(segs) >= 2 and _placeish(segs[-1]) and segs[-1].lower() not in _NON_CITY_REGIONS:
            out["city"] = segs[-1]
            segs = segs[:-1]
        idx = _organisation(segs)
        cut = bool(out["country"]) or segs[0] != text
        if len(segs) == 1 and cut and not out["city"] and _placeish(segs[0]):
            idx = None  # "Zürich, Schweiz", "Boston, MA"
        elif idx is not None and segs[idx].startswith("and "):
            idx = None  # "National Heart, Lung, and Blood Institute"
        if idx is None:
            before, after = [x for x in segs if _UNIT.search(x)], []
        else:
            before, after = segs[:idx], [x for x in segs[idx + 1 :] if not _placeish(x)]
    institution = "" if idx is None else segs[idx]
    institution, inner = _split_department(institution) or (institution, "")
    if _NAMELESS.fullmatch(institution):
        institution = inner = ""  # nothing shows where the department ends and the name begins
    if not (_RUN_TOGETHER.search(institution) and _names_org(institution)):
        out["institution"] = institution or None
    units = [_GROUP_AT.sub("", x) for x in [*before, inner, *after] if x != institution]
    out["department"] = ", ".join(x for x in units if x) or None
    return out


def _organisation(segs: list[str]) -> int | None:
    """The segment that names the organisation in an address without a university, if one does."""
    rest = [
        i
        for i, x in enumerate(segs)
        if not (_UNIT.search(x) or _INDEPENDENT.match(x) or _COLLEGE_TOWN.fullmatch(x))
    ]
    named = [i for i in rest if _names_org(segs[i]) or _KNOWN_ORG.search(segs[i])]
    own = [i for i in named if not _GENERIC.match(segs[i])] or named
    if own:
        return own[-1]
    if len(segs) == 1 and _is_named_group(segs[0]):
        return 0
    # A name without such a word ("Novo Nordisk") only where it is all that is left.
    name = segs[rest[0]] if len(rest) == 1 else ""
    if name.islower() or _is_country(name) or not re.search(r"[^\W\d_]{2}", name):
        return None
    return rest[0]


def _is_named_group(seg: str) -> bool:
    """A name of its own that ends like a unit: "World Bank Group", "Pause Lab"."""
    words = seg.removeprefix("The ").split()
    name = words[:-1]
    return (
        bool(name)
        and words[-1] in ("Group", "Team", "Lab", "Program", "Programme")
        and name[0] not in ("Research", "Working", "Study", "Project")
        and all(x[0].isupper() or x in ("&", "and", "for", "of") for x in name)
    )


def _segments(text: str) -> list[str]:
    """``text`` cut at commas and semicolons outside brackets."""
    out: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch in ",;" and depth == 0:
            out.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    out.append("".join(current).strip())
    parts: list[str] = []
    for seg in out:
        m = _GLUED.fullmatch(seg)
        glued = m and (_DEPT.search(m[1]) or m[1].endswith("Health")) and _names_org(m[2])
        parts += m.groups() if m and glued else [seg]
    return [s for s in parts if s]


def _names_org(seg: str) -> bool:
    return bool(_UNI.search(seg) or _ORG.search(seg))


def _merge_split_names(segs: list[str]) -> list[str]:
    """Put back the commas in a name: "Pharmaceuticals, Inc.", "University of California, Davis",
    "Ministry of Health, Labour and Welfare"."""
    merged: list[str] = []
    for x in segs:
        last = merged[-1] if merged else ""
        listed = _LIST_END.search(x) and not (
            _names_org(x) or _KNOWN_ORG.search(x) or _is_country(x) or x.lower() in _REGIONS
        )
        if last and (
            _COMPANY.fullmatch(x)
            or (_UC.fullmatch(last) and _placeish(x))
            or (listed and not _DEPT.search(x) and _names_org(last) and not _UNI.search(last))
        ):
            merged[-1] = f"{last}, {x}"
        else:
            merged.append(x)
    return merged


def _is_country(seg: str) -> bool:
    # "Taiwan (Republic of China)" is Taiwan.
    cleaned = re.sub(r"\s*\([^()]*\)$", "", seg).replace(".", "").strip()
    low = cleaned.lower().replace("’", "'").replace(" & ", " and ")
    if low in _UPPER_ONLY_COUNTRIES:
        return cleaned.isupper()
    return low in _COUNTRIES


def _placeish(seg: str) -> bool:
    """A few capitalised words with no digit and no organisation word: a city or a region."""
    if _COLLEGE_TOWN.fullmatch(seg) or seg.lower() in _REGIONS or _is_country(seg):
        return True
    if re.search(r"\d", seg) or _LIST_END.search(seg):
        return False
    if _names_org(seg) or _KNOWN_ORG.search(seg) or _DEPT.search(seg) or _UNIT.search(seg):
        return False
    return 1 <= len(seg.split()) <= 4 and seg[:1].isupper()


def _take_country(segs: list[str], out: AffiliationParts) -> list[str]:
    """Move the country, the last segment or its last words ("London UK"), into ``out``.

    A state printed last ("Albuquerque, New Mexico", "Atlanta, Georgia") is no
    country: the address simply stops there. Georgia is the country only after
    one of its cities.
    """
    last = segs[-1]
    region = last.lower().strip(" .")
    if region in _REGIONS and not (
        region == "georgia" and len(segs) >= 2 and segs[-2].strip().lower() in _GEORGIAN_CITIES
    ):
        return segs
    if _is_country(last):
        out["country"] = last.strip(" .")
        return segs[:-1]
    words = last.split()
    for k in (4, 3, 2, 1):
        if len(words) > k and _is_country(" ".join(words[-k:])):
            rest = " ".join(words[:-k])
            if _STATE_OF.fullmatch(rest):
                out["country"] = last
                return segs[:-1]
            if not (_names_org(rest) or words[-k - 1].lower() in _JOINING):  # "Bank of Canada"
                out["country"] = " ".join(words[-k:])
                return [*segs[:-1], rest]
            break
    return segs


def _drop_addresses(segs: list[str]) -> list[str]:
    """Without streets, boxes, postcodes and state codes; "75000 Paris" keeps "Paris"."""
    kept: list[str] = []
    for i, seg in enumerate(segs):
        if _STATE.match(seg) or _POSTAL.match(seg):
            continue
        if (_STREET.match(seg) or _NAMED_STREET.fullmatch(seg)) and not _UNIT.search(seg):
            continue
        if _ADDRESS.search(seg) and not (_names_org(seg) or _UNIT.search(seg)):
            continue
        if (
            _DISTRICT.fullmatch(seg)
            and not _names_org(seg)  # "Hospital District"
            and any(char.isalpha() for char in "".join(segs[i + 1 :]))
        ):
            continue  # "Chengguan District, Lanzhou 730000"
        if re.search(r"\d", seg) and not (
            _names_org(seg) or _DEPT.search(seg) or _LAB_NUMBER.search(seg)
        ):
            if _HOUSE_NUMBER.match(seg) and any(_placeish(x) for x in segs[i + 1 :]):
                continue  # a house number and street, with the city still to come
            stripped = _POSTAL_IN.sub(" ", seg).strip()
            stripped = re.sub(r"\s+[A-Z]{2}$", "", stripped).strip()
            if not stripped or re.search(r"\d", stripped) or _STATE.match(stripped):
                continue
            after_city = kept and _placeish(kept[-1]) and len(kept) >= 2
            if not _LEADING_DIGIT.match(seg) and i == len(segs) - 1 and after_city:
                continue  # "Kanagawa 252-0373", "NSW 2560" after the city
            seg = stripped
        kept.append(seg)
    return kept


def _split_department(seg: str) -> tuple[str, str] | None:
    """A department and its university in one segment, as (institution, department).

    "Central China Normal University (CCNU) Department of Psychology",
    "Department of Psychiatry University Hospital (UZBrussel)",
    "College of Medicine in Taif University".
    """
    uni = _UNI.search(seg)
    if not uni:
        return None
    post = _DEPT_AFTER_UNI.search(seg[uni.end() :])
    if post:
        cut = uni.end() + post.start()
        return seg[:cut].strip(" -–,"), seg[cut:].strip(" -–,")
    if not _DEPT_PHRASE.match(seg) or uni.start() == 0:
        return None
    m = _IN_AT_BEFORE_UNI.search(seg[: uni.start()])
    cut = m.start(1) if m else uni.start()
    department = seg[:cut].strip(" -–,").split()
    while department[-1].lower() in _JOINING:
        department.pop()
    return seg[cut:].strip(" -–"), " ".join(department)
