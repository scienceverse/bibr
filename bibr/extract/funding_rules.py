"""Structured funders and award numbers from a printed funding statement, with rules only.

An XL run hands the funding statement to the LLM, which returns each funder and the award
numbers printed for it. A standard run makes no LLM call, so without this module its funding
statement stays a sentence and ``funding`` is empty. :func:`parse_funding_statement` reads the
same statement locally:

* **Funder names** are runs of capitalised words (with the connectors of organisation names:
  "of", "for", "de", "und", ...) that name an organisation (Foundation, Council, Ministry, ...),
  are an acronym (NSF, CONICET), stand behind "funded by" or later in a list that such words
  open, or carry a grant number in brackets right after them. A name ends before "Grant", "No."
  or a number, at a possessive, and at a comma unless topics follow ("Ministry of Health, Labour
  and Welfare"). Not funders are author names and initials, places, projects and studies, those
  who got the money, the place where somebody works, and words such as "Grant" or "Program" alone.
* **Award numbers** are what follows a cue ("grant no.", "Grant Number"), bracketed identifiers,
  two-part identifiers ("R01 MH075750"), and tokens shaped like an identifier anywhere. Years,
  ordinals, call identifiers ("FP7-PEOPLE-..."), citation keys, ZIP codes and telephone numbers
  are not.
* **Pairing**: an award goes to the funder right after it when only "from"/"by"/"of" stands
  between ("grant 123 from the NIH"), else to the nearest funder before it in the sentence, and
  there to the agency and not to the government that pays it ("the NRF grant funded by the Korean
  government (No. 1)"). A bracket behind a funder holds its own awards; one behind a programme
  goes to the organisation of the programme ("the Talents Program (1, 2) of the NRF"). A name,
  its acronym and its expansion are one funder.

Sentences that state no funding was received, that say the funders had no role, or that are
about ethics approval or conflicts of interest give nothing.

The rules return what is printed and nothing more: no funder registry lookup, no guessing a
funder for an unnamed grant. They are weaker than the LLM on long multi-agency statements, so
only standard mode (``FUNDING_RULES``) uses them.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from typing import NamedTuple

# --- statement-level filters -----------------------------------------------------------------

_LABEL = re.compile(
    r"^\s*(?:funding(?:\s+(?:information|statement|sources?))?|financial\s+(?:support|disclosure)|"
    r"sources?\s+of\s+funding|grant\s+support|acknowledg(?:e)?ments?)(?:\s*[:.\-–]\s*|\s+(?=(?-i:[A-Z])))",
    re.I,
)
# Wiley's list: "Funding information: Agency A, Grant/Award Numbers: 12, 34; Agency B".
_ITEMS = re.compile(r"\bFunding\s+information\b\s*[:.]?\s*(.+?)(?=\n\s*\n|$)", re.I | re.S)
_ITEM_AWARDS = re.compile(r"\s*,?\s*Grant(?:\s*/\s*Award)?\s+Numbers?\s*:\s*", re.I)
_ITEM_PROSE = re.compile(
    r"\b(?:was|were|is|are|has|have|by|this|these|we|our|authors?|received|supported|funded|none|no|not)\b",
    re.I,
)
# A sentence saying nothing was received ("This research received no external funding").
_NO_FUNDING = re.compile(
    r"\b(?:no|not|nor|without|neither)\b[^.]{0,80}?\b(?:fund(?:s|ing|ed)?|financial|grants?|sponsor(?:ship)?|"
    r"support)\b|\b(?:self[- ]|un)funded\b|\bpersonal (?:resources|funds)\b",
    re.I,
)
# ...unless it also says who did fund something.
_POSITIVE_FUNDING = re.compile(
    r"\b(?:supported|funded|financed|sponsored)\s+(?:in part\s+)?by\b|\bfunding from\b|\bgrants? from\b|"
    r"\bfunding (?:was )?provided by\b|\breceived (?:\w+\s+){0,3}(?:funding|support|grants?) from\b",
    re.I,
)
# A source with a name that these rules do not read as a funder: "by a Marie Curie fellowship",
# "a fellowship (CD-5678) from the Regió de Muntanya". Not "by a Junior Research Fellowship" or
# "a grant from the Foundation", which may be the funder named before.
_NAMED_SOURCE = re.compile(
    r"\bby an? (?!(?:PhD|Pre|Post|Doctoral|Graduate|Junior|Senior|Early|Career|Clinical|Research|National)\w*\b)"
    r"[A-Z][\w’'-]*[a-z](?: [\w’'-]+){1,6}? (?i:fellowship|scholarship|studentship|contract)\b|"
    r"\b(?i:fellowship|scholarship|studentship|contract|grant|award)s?(?: \([^()]*\))? from the "
    r"(?!(?:Foundation|Council|Fund|Trust|Agency|Ministry|Society|Academy|Commission|University)\b)[A-Z][a-z]"
)
_SKIP_SENTENCE = re.compile(
    r"\bethic|\bapprov(?:al|ed)\b|\bDeclaration of Helsinki\b|\bsolely the responsibility\b|\bofficial views?\b|"
    r"\bconflicts? of interest\b|\bcompeting interests?\b|\bviews?\b[^.]*\b(?:expressed|those of)\b|"
    r"\bnot necessarily\b|\bUnited States Government\b|\bheld (?:responsible|liable)\b|\bcan be contacted\b",
    re.I,
)
# Help, tools and addresses, in a sentence that says nothing of money or of a grant.
_OTHER_HELP = re.compile(
    r"\b(?:thank(?:s|ed|ful)?|grateful|gratitude|acknowledge[sd]?|appreciat\w+|indebted|used?|using|"
    r"contact(?:ed)?|assist(?:ed|ance|ing)?|help(?:ed|ing)?|provid(?:ed|ing)|approved|e-?mail|tel|"
    r"is|are|was|were|be|been|has|have|had|will|can|may)\b|@",
    re.I,
)
_FOOTNOTE = re.compile(r"\s*[a-z][A-Z]{2,}[\w-]*\s*:\s")  # "gHSI: Harbour Standards Institute."
_HAND = re.compile(
    r"\b(?:technical|administrative|statistical|editorial|logistic(?:al)?|clerical|secretarial|computational|"
    r"language|linguistic|writing|moral|emotional|staff|analytical|practical|clinical|laboratory|scientific|"
    r"microscopy|imaging|animal|bioinformatics?|library|it)"
    r"(?:\s+(?:and|or)\s+\w+)?\s+support\b",
    re.I,
)
_MONEY = re.compile(
    r"fund|support|financ|grant|award|sponsor|scholarship|fellowship|studentship|stipend|donat|\bgifts?\b|"
    r"endow|subsid|contract|\bpa(?:id|ys?)\b|\bcover(?:s|ed)\b|\bAPC\b|processing\s+(?:charge|fee)|bourse|\bbolsa|\bbeca\b|apoyo|apoio|förder|subven",
    re.I,
)
_FUNDING_WORD = re.compile(r"\b(?:supported|funded|funding|grant)\b", re.I)
_BOILERPLATE = re.compile(
    r"\b(?:funders?|sponsors?|funding (?:bodies|body|agenc(?:y|ies)|sources?))\b[^.]{0,40}\b(?:no|any)\s+"
    r"(?:role|involvement|influence)\b|\bdeclare[sd]?\b[^.]{0,60}\bfinancial support was received\b|"
    r"\bdisclosed receipt of the following\b",
    re.I,
)
# "funded by the Alpine Council (12); the funder had no role in the study": the clause is cut off.
_NO_ROLE = re.compile(
    r"\s*[;,]\s*(?:(?:and|but|however|while|although)\b,?\s*)?(?:(?:the|these|our|study)\s+)*"
    r"(?:funders?|sponsors?|funding\s+(?:bodies|body|agenc(?:y|ies)|sources?|organi[sz]ations?))\b[^.;]{0,60}?\b(?:no|any)\s+"
    r"(?:role|involvement|influence)\b.*$",
    re.I | re.S,
)
_FOLLOWING_FUNDED = re.compile(r"\b(?:supported|funded|funding from|grant)\b[^.]*\b[A-Z]{2,}")
# A line break inside an identifier: "CMS- CSST-2021-A01", "EP/ W035154/1".
_BROKEN_ID = re.compile(
    r"(?<=[A-Z0-9])-\s+(?=[A-Z0-9])|"
    r"(?<=\b[A-Z]{2})/\s+(?=[A-Z]?\d{5})|(?<=\d)/\s+(?=[A-Z]+\d*/|[A-Z]\b(?!\.))|(?<=/[A-Z])/\s+(?=[A-Z]+\d)|"
    r"(?:(?<=/UN\d)|(?<=/UN\d\d))\.\s+(?=[A-Z]+/)|(?<=\d)\s+(?=-MY\d\b)"
)
# The funder's own number in a registry: "(ROR identifier: 00x0ma614)".
_REGISTRY = re.compile(r"\s*[(\[]\s*(?:ROR\b|https?://ror\.org)[^()\[\]]*[)\]]", re.I)
_SENTENCE_END = re.compile(
    r"(?<!\bNo)(?<!\bno)(?<!\bNos)(?<!\bnos)(?<!\bU\.S)(?<!\bInc)(?<!\bDr)(?<!\bSt)(?<!\b[A-Z])\.\s+(?=[A-Z]|[a-z][A-Z]{2,}\w*:)"
    # "... to R.S. R.A. is funded by ...": initials end one sentence and open the next.
    r"|\.\s+(?=(?:[A-Z]\.-?\s?){2,3}\s*(?:is|was|were|has|received|acknowledges)\b)"
)

# --- funder names ------------------------------------------------------------------------------

# What a ministry or an institute is for. Only between these words is a comma part of a name:
# "Ministry of Education, Culture, Sports, Science and Technology", "National Heart, Lung, and
# Blood Institute".
_TOPIC_WORD = (
    r"(?:psychiatry|psychology|neurosciences?|oncology|immunology|genetics|nursing|dentistry|pharmacy|chemistry|"
    r"physics|biology|ecology|sociology|linguistics|philosophy|history|working|design|chain|services?|training|"
    r"clinical|basic|applied|translational|public|research|development|innovation|sciences?|technolog(?:y|ies)|"
    r"technological|scientific|education|culture|"
    r"cultural|sports?|health|labou?r|welfare|agricultur(?:e|al)|forest(?:ry|s)|fisher(?:y|ies)|food|rural|"
    r"environment(?:al)?|energy|industr(?:y|ial)|trade|commerce|econom(?:y|ic|ics)|finance|business|enterprise|"
    r"employment|social|famil(?:y|ies)|youth|women|seniors?|citizens|space|climate|nature|natural|water|resources|"
    r"infrastructure|transport|digital(?:isation|ization)?|information|communications?|ict|future|planning|"
    r"universities|higher|arts?|humanities|media|tourism|security|safety|nutrition|medicine|medical|heart|lung|blood|"
    r"allergy|infectious|diseases?|diabetes|digestive|kidney|disorders|stroke|mental|drugs?|abuse|ag(?:e)?ing|"
    r"disability|disabilities|independent|living|rehabilitation|engineering|mathematics|mathematical|physical|life|"
    r"biological|biotechnology|nuclear|consumer|protection|conservation|sustainab(?:le|ility)|mobility|regional|"
    r"affairs|justice|home|international|cooperation|strategy|statistics|land|livestock|marine|manufacturing|"
    r"connectivity|competitiveness|ciencias?|innovación|universidades|educación|deportes?|economía|industria|"
    r"competitividad|salud|"
    r"sanidad|servicios|sociales|igualdad|tecnología|investigación|desarrollo|ciências?|tecnologia|inovação|"
    r"educação|saúde|ensino|bildung|wissenschaft|forschung|kunst|kultur|technologie|raumfahrt|gesundheit|umwelt|"
    r"landwirtschaft|wirtschaft|energie|klimaschutz|frauen|jugend|senioren|familien?|(?:ländliche\s+)?entwicklung|"
    r"ernährung|verbraucherschutz|soziales|arbeit|digitalisierung|digitales|verkehr|klima|naturschutz|bau|heimat|"
    r"stadtentwicklung|wohnen|europa|medien|pflege|gleichstellung|forsten|justiz|inneres|finanzen)"
)
# These too, but too common in running text to belong to a name written in lower case.
_ANY_TOPIC = (
    rf"(?:{_TOPIC_WORD}|skills|knowledge|equality|integration|action|transformation|veterans|mines|mining|urban|"
    r"housing|population|data|computing|materials|veterinary|plants?|animals?|soil|oceans?|earth)"
)
_TOPIC = rf"{_ANY_TOPIC}(?:\s+{_ANY_TOPIC}){{0,2}}\b"
_TOPIC_BEFORE = re.compile(rf"\b{_TOPIC_WORD}$", re.I)
_TOPIC_FIRST = re.compile(rf"{_TOPIC_WORD}\b", re.I)
_TOPICS_AFTER = re.compile(
    rf"(?:,\s*{_TOPIC}){{0,12}},?\s+(?:and|&|y|e|und)\s+(?:the\s+)?{_TOPIC}", re.I
)
_COMPANY_TAIL = re.compile(
    r"\.?,?\s+(?:(?:Co|Corp|Inc|Ltd|LLC|Limited|GmbH|S\.?A|PLC|LP|AG|B\.?V)\b\.?,?\s*)+"
)
# Words that make a run of capitalised words an organisation.
_HEAD = re.compile(
    r"\b(?:foundation|foundations|council|councils|fund|funds|funding|agency|agencies|ministry|ministries|"
    r"institute|institutes|trust|society|academy|commission|office|department|administration|university|"
    r"organi[sz]ation|association|centre|center|centers|centres|\w*stiftung|fundação|fundación|"
    r"fundacion|fondation|fondo|fonds|consejo|conselho|conseil|deanship|government|bank|federation|charity|"
    r"alliance|board|authority|laboratory|laboratories|hospital|college|school|corporation|company|inc|ltd|"
    r"gmbh|\w*stiftelsen?|\w+rådet|\w*stichting|\w+fonds|\w*fonden|endowment|secretariat|directorate|kakenhi|"
    r"union|consorti(?:um|a)|(?:public|exchange|health|research|forest|park|geological)\s+(?:service|survey)|"
    r"presidency|"
    r"fondazione|associa(?:zione|ção)|asociación|consiglio|regione|région|ligue|comunidad|xunta|consejería|"
    r"organisatie|"
    r"centrum|\w*gesellschaft|\w+gemeinschaft|\w*austauschdienst|krebshilfe|\w+fond|\w*forskningsråd(?:et)?|"
    r"coordenação|coordenacao|coordination|ministerio|ministério|ministère|ministero|\w*ministerium|secretaría|"
    r"secretaria|universi(?:dade?|tat|tät|tà|té|tas|teit|tetet?)|institut[eo]?|istituto|instituut|services\s+county|académie|academia|"
    r"akademie|generalitat|gobierno|governo|junta|agencia|agência|agence|agenzia|société|sociedade?|kementerian)\b",
    re.I,
)
# A programme has funders and is named as one: "Young Talents Program", "111 Project". It counts
# in a list of funders or in front of its number, and not behind "through the" or "under the".
_PROGRAMME = re.compile(
    r"\b(?:program(?:me)?s?|programm|programa|projects?|plans?|schemes?|initiatives?)\b", re.I
)
_WITHIN = re.compile(
    r"\b(?:through|under|via|within|for|part\s+of|in\s+the\s+frame(?:work)?\s+of)\s+(?:the\s+|an?\s+|its\s+|"
    r"their\s+)?$",
    re.I,
)
_GRANT_IN_AID = re.compile(r"\bGrants?-in-Aid\s+for\s+(?:the\s+)?$", re.I)
_DANGLING = re.compile(rf"{_HEAD.pattern}(?:\s+{_TOPIC_WORD})+$", re.I)
# Lower-case words that may sit inside an organisation's name.
_CONNECT = frozenset(
    {"of", "for", "and", "the", "de", "la", "del", "des", "du", "da", "do", "di", "der", "für", "y", "e", "et",
     "&", "och", "og", "in", "on", "à", "zur", "pour", "en", "em", "und", "voor", "van", "von", "para", "per",
     "della", "delle", "dello", "dei", "degli", "sul", "contre", "le", "les", "los", "las", "el", "al",
     "dos", "das", "för", "ve", "bin", "bint", "ibn"}
)  # fmt: skip
# A funder name ends before these: "NSF Grant 1931962", "Dutch Research Council Vici Grant ...",
# but not in "Research Grants Council", "Czech Grant Agency".
_NAME_STOP = re.compile(
    r"^(?:grants?(?:-in-aids?)?|awards?|no\.?|nos\.?|nº|numbers?|contract|vici|vidi|veni|pi|ref\.?|k-award|tier)$",
    re.I,
)
# ... and before these, unless the funder itself comes behind them: "China Postdoctoral Science
# Foundation", "China Scholarship Council", but "ERC Advanced Grant", "NIHR Doctoral Fellowship".
_LEVEL_WORD = (
    r"(?:fellowships?|scholarships?|studentships?|senior|junior|investigators?|fellows?|professors?|"
    r"(?:post|pre)?-?doctoral|doctorate|(?:post|under)?-?graduate|phd|ph\.d|consolidator|starting|advanced|"
    r"career|synergy|start-up|seed|exploratory)"
)
_LEVEL = re.compile(rf"^{_LEVEL_WORD}$", re.I)
_GRANT_BODY = re.compile(
    r"\s+(?:agency|council|commission|committee|foundation|office|authority)\b", re.I
)
# What a grant is called between the funder and "Grant": "Science Foundation Research Activity Grant".
_KIND_WORD = (
    r"(?:research|activity|internal|international|project|career|development|collaborative|institutional|pilot|"
    r"travel|innovation|new|young|early|independent|training|team|program(?:me)?|standard|general|discovery|"
    r"operating|individual|strategic|impact|clinical|cancer|center|support|core|clinician|scientists?|future|"
    r"leaders?|first|excellence|merit|faculty|insight|linkage|groups?|talents?|outstanding|distinguished|mentored|"
    r"regular|iniciación)"
)
_GRANT_KIND = re.compile(rf"(?:\s+{_KIND_WORD})+$", re.I)
# Phrases that are never a funder on their own.
_NOT_FUNDER = frozenset(
    {"funding", "financial", "support", "grant", "grants", "number", "no", "the", "this", "we", "our", "they",
     "he", "she", "it", "bundestag", "german bundestag", "authors", "author", "study", "research", "work",
     "project", "open", "access", "part", "acknowledgments", "acknowledgements", "acknowledgment", "acknowledgement", "contract", "award", "awards",
     "fellowship", "program", "programme", "proposal", "dr", "prof", "professor", "mr", "ms", "mrs", "thanks",
     "thank", "conflicts", "conflict", "competing", "interest", "interests", "data", "ethics", "financing", "code",
     "open access", "foundation trust", "agreement", "nos", "pi", "phd", "md", "msc", "ref", "grant-in-aid",
     "id", "ga", "core", "covid-19", "hiv", "na", "center of excellence", "centre of excellence",
     "centers of excellence", "centres of excellence", "cluster of excellence", "clusters of excellence",
     "excellence strategy", "excellence initiative"}
)  # fmt: skip
# Words a name never starts with.
_START_SKIP = frozenset(
    {"the", "this", "these", "that", "we", "our", "they", "he", "she", "his", "her", "it", "its", "funding",
     "financial", "part", "in", "a", "an", "all", "both", "each", "no", "nos", "and", "or", "also", "however",
     "data", "development", "collection", "preparation", "acknowledgments", "acknowledgements", "support",
     "partner", "neither", "name"}
)  # fmt: skip
_PLACES = frozenset(
    {"argentina", "mexico", "jordan", "china", "japan", "brazil", "germany", "france", "spain", "italy", "canada",
     "usa", "uk", "india", "korea", "norway", "sweden", "finland", "denmark", "netherlands", "the netherlands",
     "switzerland", "austria", "belgium", "poland", "portugal", "greece", "chile", "colombia", "peru",
     "australia", "new zealand", "ireland", "scotland", "england", "wales", "europe", "united states",
     "united kingdom", "russia", "turkey", "iran", "israel", "egypt", "south africa", "nigeria", "kenya", "taiwan",
     "singapore", "malaysia", "indonesia", "thailand", "vietnam", "estonia", "latvia", "lithuania",
     "czech republic", "hungary", "romania", "croatia", "serbia", "slovenia", "slovakia", "bulgaria", "ukraine",
     "pakistan", "bangladesh", "saudi arabia", "kingdom of saudi arabia", "qatar", "uae", "united arab emirates",
     "republic of korea", "south korea", "hong kong", "people’s republic of china", "people's republic of china",
     "p.r. china", "pr china", "united states of america", "northern ireland", "princeton"}
)  # fmt: skip
# Never a funder alone: money, countries and the letters of an address.
_NOT_ACRONYM = frozenset(
    {"CTSA", "CTSI", "SPP", "SFB", "TRR", "CRC", "GRK", "RTG", "EXC", "US", "USA", "UK", "USD", "EUR", "GBP",
     "BRL", "AUD", "CAD", "CNY", "RMB", "JPY", "CHF", "SEK", "INR",
     "MD", "PHD", "MSC", "BSC", "MBA", "MPH", "APC", "CC-BY", "PI", "PIS", "ORCID", "ROR", "DOI", "PROSPERO", "OSF", "PR", "CI",
     "ID", "CUP", "CIG", "IG", "DNA", "RNA", "HIV", "AIDS", "COVID", "MRI", "PET", "PCR", "EEG", "AI", "IT", "VR",
     "TCM", "ICU", "GPU", "CPU", "HPC", "GWAS", "OA", "WA", "TX", "CA", "NY", "MA", "PA", "NC", "NJ", "CT",
     "IL", "OH", "MN", "WI", "VA", "GA", "FL", "CO", "DC"}
)  # fmt: skip
# Not a name without the next word: "UMC Utrecht", "ETH Zurich", "NHS Lothian".
_NEEDS_TOWN = frozenset({"UMC", "ETH", "CHU", "NHS", "CSL"})
# Two words that are a town behind a university: "University of California, San Francisco".
_TOWN = re.compile(
    r"(?:San|Santa|São|Los|Las|New|Saint|St\.?|Fort|Chapel|Ann|College|Hong|Tel|East|West|North|South|Buenos|Rio de|"
    r"Cape|Salt Lake|Minas|British|Rhode|Baton|Kuala|Addis|Costa|Sri)\s+[A-Z][\w’'-]+"
)
# One-word funders that are neither an acronym nor an organisation word.
_KNOWN_SINGLE = frozenset(
    {"Wellcome", "Inria", "Novartis", "Pfizer", "Google", "Amazon", "Microsoft", "Meta", "IBM", "Intel",
     "Nvidia", "NVIDIA", "Erasmus", "Leverhulme", "Nuffield", "Carlsberg", "Volkswagen", "Mitacs",
     "Fulbright", "Rockefeller", "Gates", "Templeton", "Innosuisse", "Formas", "Forte", "Vinnova", "Inserm",
     "Ikerbasque", "Fondecyt", "Conacyt", "NordForsk", "Movember", "AstraZeneca", "Roche", "Bayer", "Sanofi", "Merck",
     "Janssen", "Autistica", "Philips", "Siemens", "Samsung", "Medtronic", "Abbott", "AbbVie", "Amgen",
     "Biogen", "Genentech", "Gilead", "Takeda"}
)  # fmt: skip
# Lower-case words an acronym funder may be followed by ("NSF grant", "ERC research grant"); any
# other ("HPC resources") says the acronym names a thing, not a funder.
_ACRONYM_FOLLOWERS = frozenset(
    {"grant", "grants", "award", "awards", "project", "projects", "and", "or", "under", "through", "via", "for",
     "to", "in", "research", "funding", "fellowship", "program", "programme", "as", "with", "is", "which"}
)  # fmt: skip
# ... unless the work was paid through a numbered project of the funder: "supported through the
# USDA-ARS center project 6026-10700-001-000D", "supported by GSK study identifier: [218585]".
_PAID_THROUGH = re.compile(
    r"\b(?:supported|funded|financed|sponsored)\s+(?:by|through|via)\s+(?:the\s+|an?\s+)?$", re.I
)
_NUMBERED_PROJECT = re.compile(
    r"(?:\s+[a-z]+){0,2}\s+(?:project|study|grant|award|contract|agreement)"
    r"(?:\s+(?:identifier|number|no\.?|id|code))?\s*:?\s*[(\[]?"
    r"(?!NCT|ISRCTN|ACTRN|ChiCTR|DRKS)(?=[\w./-]*\d{3})"  # not the registration of a trial
)
# Acronyms that are a funder also in "the NSFC project" and in "an NIH grant from the NIA".
_WELL_KNOWN = frozenset(
    {"NSF", "NIH", "NSFC", "NNSFC", "DFG", "ERC", "EU", "ANR", "EPSRC", "BBSRC", "MRC", "ESRC", "NERC", "STFC",
     "AHRC", "UKRI", "NIHR", "NWO", "ZonMw", "ZONMW", "FWF", "FWO", "FNRS", "SNSF", "SNF", "JSPS", "JST", "AMED",
     "NRF", "ARC", "NHMRC", "CIHR", "NSERC", "SSHRC", "CNPQ", "CAPES", "FAPESP", "FAPERJ", "FAPEMIG", "FCT", "RFBR",
     "RSF", "NKFIH", "NKFI", "OTKA", "GACR", "TACR", "DAAD", "BMBF", "BMFTR", "BMWK", "BMG", "COST", "NCN", "DOE",
     "DARPA", "ONR", "AFOSR", "ARO", "USDA", "NASA", "NOAA", "EPA", "CDC", "VA", "PCORI", "NCI", "NIA", "NHLBI",
     "NIMH", "NINDS", "NIDDK", "NIAID", "NICHD", "NIGMS", "NIAMS", "NEI", "NIDA", "NIAAA", "NCATS", "NSTC", "MOST",
     "ICMR", "DST", "DBT", "SERB", "ANRF", "CSIR", "UGC", "CONICET", "CONACYT", "ANID", "FONDECYT", "AEI", "ISCIII"}
)  # fmt: skip
_OTHER_AGENCY = _WELL_KNOWN - {"NIHR"}  # "NIHR 204000" is the whole number
# Behind these stands what was paid for: "the projects GRIPBOT (1) and HARBOURCELL (2)".
_PROJECT_BEHIND = re.compile(
    r"\b(?:projects?|stud(?:y|ies)|trials?)\s+(?:(?:en)?titled\s+|called\s+|named\s+)?[“\"„‘']?$",
    re.I,
)
_FUNDING_BODY = re.compile(
    r"\b(?:foundation|council|ministry|fund|agency|trust|commission|department|society|academy)\b",
    re.I,
)
# "through the GRIPBOT project", "(the GRIPBOT project)"
_THE_PROJECT = re.compile(r"(?:\b(?:through|under|within|of|in|for|as)\s+|\()\s*the\s+$", re.I)
_PROJECT_AHEAD = re.compile(r"\s+(?:projects?|study|trial|consortium|cohort)\b", re.I)
_LONGEST_NAME = 40  # words
_LONGEST_GAP = 400  # characters between two funders of one list
_LONGEST_REACH = 1000  # characters from a funder to an award in the bracket behind it
# A capitalised or all-caps word, inner hyphens, dots, apostrophes and ampersands allowed (U.S., R&D).
_CAPWORD = re.compile(
    r"(?:(?:von|van|de|e|i)?-?(?:[a-z]{1,5}[’'])?[^\W\d_a-zß-öø-ÿ][\w’'.&*-]*|\d+(?:st|nd|rd|th)\b)"
)
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)")
_FIXED_NAME = re.compile(
    r"Research\s+to\s+Prevent\s+Blindness|Stand\s+Up\s+[Tt]o\s+Cancer|March\s+of\s+Dimes|Autism\s+Speaks|"
    r"VA(?=\s+Merit\b)"
)
_ARTICLE = re.compile(r"[ld][’'](?=[A-ZÀ-Þ][a-zà-ÿ]{3})")  # "l’Agence"
_NUMBERED_PROGRAMME = re.compile(
    r"(?:111|211|863|973|985)\s+(?:Project|Program(?:me)?|Plan)\b|STI\s?2030\s?[–-]?\s?Major\s+Projects?\b"
)
_ID_BEHIND = re.compile(r"/\s?[A-Z]?\d{4}")
# Names printed in small letters: "National natural science foundation of China", "Major scientific
# and technological research projects of Shaowu City".
_SMALL_HEAD = re.compile(
    r"foundation|council|ministry|institute|agency|society|academy|commission|fund|"
    r"program(?:me)?s?|projects?|plan"
)
_SMALL_WORD = re.compile(
    rf"{_SMALL_HEAD.pattern}|{_TOPIC_WORD}|natural|national|provincial|municipal|key|major|"
    r"special|young|talents?|support|basic|applied|clinical|public|general|joint|teams?|graduate|tutors?|teachers?|"
    r"teaching|doctors?|scholars?|disciplines?|construction|reform|innovative|leading|platforms?|college|industry|"
    r"city|province"
)
_WORD = re.compile(r"[\w’'.&+*-]+|[()\[\]]")
_ACRONYM = re.compile(
    r"^(?=\w*[A-ZÀ-ÖØ-ÞİŞĞ]\*?\w*[A-ZÀ-ÖØ-ÞİŞĞ])[A-ZÀ-ÖØ-ÞİŞĞ][A-Za-zÀ-ÿİŞĞ&*-]{1,9}$"
)  # NSF, ANPCyT, CONICET, TÜBİTAK, A*STAR
_POSSESSIVE = re.compile(r"[’']s$")
_OF_AUTHOR = re.compile(r"(?:[A-Z]\.-?){1,4}[’']s")  # "A.R.’s Alpine University Start-up Fund"
_EXPANSION = re.compile(r"\s*\(([A-Z][^()]{6,90})\)")  # "MRC (Medical Research Council)"
_ACRONYM_AFTER = re.compile(r"\s*\(([A-Z][A-Za-z&.\-]{1,12})\)")  # "Medical Research Council (MRC)"
# "DAAD (German Academic Exchange Service, Project ID: 57000000)"
_EXPANSION_AND_ID = re.compile(
    r"\s*\(([A-Z][^(),;\d]{6,90}?)(?=\s*[,;]\s*(?:(?:grant|project|award|contract|no|nos|id)\b|[\w/-]*\d))",
    re.I,
)
# A second name and its acronym: "(Deutsche Forschungsgemeinschaft, DFG)".
_ACRONYM_CLOSES = re.compile(r"\s*\(([^()\d;]{6,120}),\s*([A-Z][A-Za-z&.\-]{1,12})\)")
# Acronyms of a name in another language: "Federal Ministry of Research, Technology and Space (BMFTR)".
_FOREIGN_ACRONYM = re.compile(
    r"BM[A-Z]{2,4}|VINNOVA|CONAH?CYT|(?:COL|MIN)CIENCIAS|SENES?A?CYT|FEDER|NKFIH?A?|HKDIR|INNOVIRIS|FONDECYT",
    re.I,
)
# An acronym that opens a bracket holding more: "(DFG, German Research Foundation)", "(NWO; grant 452-17-002)".
_ACRONYM_LEADS = re.compile(r"\s*\(([A-Z][A-Za-z&.\-]{1,12})\s*[,;]\s*([^()]{1,90})\)")
# A French name goes on in small letters: "Fonds de recherche du Québec", "Agence nationale de la recherche".
_FRENCH_HEAD = re.compile(
    r"(?:Agence|Fonds|Fondation|Centre|Institut|Ministère|Conseil|Société|Association|Ligue|Région|Université|"
    r"Programme|Direction|Réseau|Académie|Assistance)\b"
)
_FRENCH_WORD = re.compile(
    r"(?:[dl][’'])?(?:recherches?|nationale?s?|régionale?|scientifiques?|médicale?s?|supérieure?|enseignement|santé|"
    r"cancer|suisse|français(?:e|es)?|européen(?:ne)?|publique|innovation|développement|sciences?|technologies?|"
    r"culture|société|éducation|hospitali(?:er|ère)|universitaire|clinique|génétique|agronomique|environnement|"
    r"travail|québécois(?:e|es)?)"
)
# A quotation mark is never inside a name, only around its first words: "the “la Caixa” Foundation".
_QUOTE = re.compile(r"[“”„\"‘]")
_CLOSING_QUOTE = re.compile(r"[”\"’]\s+")
# A framework programme of the EU: "European Union Horizon 2020".
_FRAMEWORK = re.compile(r"(?:Horizon|H2020|FP7|Seventh|Framework|A\s+way\s+of\s+making)\b")
# A university that is known by its town.
_CAMPUS = re.compile(
    r"(?:University\s+of\s+(?:California|Maryland|Nevada|Wisconsin|Tennessee|Illinois|Massachusetts|Missouri|"
    r"Hawai[’'ʻ]?i|North\s+Carolina|Texas|Colorado|Michigan|Nebraska|Minnesota|Alaska|Arkansas)|California\s+State\s+University)"
    r"(?:,\s*|\s*[–-]\s*|\s+)(?:Los\s+Angeles|San\s+(?:Francisco|Diego|Antonio|Bernardino|Marcos)|"
    r"Santa\s+(?:Barbara|Cruz)|Berkeley|Davis|Irvine|Riverside|Merced|Baltimore(?:\s+County)?|College\s+Park|Reno|"
    r"Las\s+Vegas|Madison|Milwaukee|Knoxville|Chicago|Urbana[–-]Champaign|Amherst|Boston|Lowell|Columbia|"
    r"St\.?\s+Louis|Kansas\s+City|M[aā]noa|Chapel\s+Hill|Charlotte|Greensboro|Austin|Dallas|Arlington|El\s+Paso|Boulder|Denver|"
    r"Ann\s+Arbor|Dearborn|Lincoln|Omaha|Twin\s+Cities|Fairbanks|Anchorage|Fayetteville|Long\s+Beach|Northridge|"
    r"Fullerton|Sacramento)\b|"
    r"University\s+of\s+[A-Z]\w+(?:\s+[A-Z]\w+)?\s+at\s+[A-Z][\w–-]+(?:\s+(?:Hill|Arbor|Forks|Rouge|City|County))?"
)
_OF_THE = re.compile(r"\s+(?:of|from|by)\s+the\s+")
_OWN_PROGRAMME = re.compile(r"\s+(?:\d{4}\s+)?")  # "TÜBİTAK 1001 Scientific Projects Program"
_NUMBER_SIGN = re.compile(r"[Nn]\s?[°º]")
# "People's" goes on inside a name, whatever stands before: "Peking University People's Hospital".
_OF_PEOPLE = re.compile(r"(?:People|Children|Women|Men|Alzheimer|Parkinson|Crohn|Huntington)[’']s")
# The EU named as the owner of a programme ("... Council under the European Union's Horizon 2020
# programme"), not as a funder of its own.
_PROGRAMME_OWNER = re.compile(r"[’']s\s+(?:Horizon|Seventh|FP7|H2020|Framework)\b")
_TERRITORY = re.compile(
    r"\s*(?:[A-Z][\w’'-]+\s+){1,3}(?:City|Province|County|Municipality|Prefecture)\s*"
)
_COMPANY_WORD = re.compile(r"\s*(?:Co|Company|Sons)\b")
_ACRONYM_PAIR = re.compile(r"(\S+)\s+(?:and|&)\s+(\S+)")
_JOIN = re.compile(
    r"\s+(?:and|&)\s+(?:the|The)\s+|\s+(?:(?:and|&)|(?:y|e|et|und)(?:\s+(?:la|el|le|a|o|die|das|den|dem|"
    r"der))?)\s+(?=[A-Z])"
)
_RUSSIA = re.compile(r"\s+of\s+the\s+Russian\s+Federation\b")
_BEFORE_NAME = r"(?:the\s+|an?\s+)?(?:20\d\d\s+)?[“\"]?$"
# "by a Research Productivity Grant" names the grant, "by a Wellcome Trust grant" the funder: only an
# organisation counts there.
_ONE_GRANT = re.compile(r"\ban?\s+[“\"]?$", re.I)
_STRONG_CUE = re.compile(
    r"\b(?:supported|funded|financed|sponsored|supplied|provided|paid|covered)"
    r"(?:(?:,?\s+(?:in\s+part|partly|partially|financially|jointly|also|mainly|entirely))+,?)?"
    r"\s+(?:by|through|via)\s+"
    rf"{_BEFORE_NAME}|\b(?:funded|financed)\s+with\s+{_BEFORE_NAME}|"
    r"\b(?:funding|funds|support|grants?|donations?|awards?|fellowships?|scholarships?|gifts?)\s+"
    rf"(?:\([^()]*\)\s*)?(?:from|by)\s+{_BEFORE_NAME}|\bcontract\s+with\s+{_BEFORE_NAME}",
    re.I,
)
# The funder in front of what it did: "Alberta Innovates funded this project".
_PAYS = re.compile(
    r"\s*(?:\([^()]*\)\s*)?(?:(?:also|partly|partially|kindly|generously|jointly)\s+)?"
    r"(?:(?:funded|financed|sponsored)\s+(?!by\b)|supported\s+(?:this|the|our)\s+(?:study|work|research|project|"
    r"trial)\b|"
    r"provided\s+(?:\w+\s+){0,2}(?:funding|support|grants?)\b|"
    r"for\s+(?:(?:the|their|its|\w+ly)\s+)*(?:funding|financing|sponsoring|financial\s+support)\b)"
)
# Behind these a name is no funder: a place of work, who got the money, who did the work.
_NO_FUNDER_BEHIND = re.compile(
    r"\b(?:(?:writing|editorial|technical|statistical|administrative)\s+(?:\w+\s+){0,3}(?:support|assistance|help)\s+"
    r"(?:was|were)\s+provided\s+by|(?:awarded|granted|given|made|paid|allotted|provided|allocated|grants?|funding|contribution|donations?|"
    r"gifts?)\s+to|between|"
    r"(?:conducted|performed|carried\s+out|developed|operated|coordinated|led|managed|prepared|approved|hosted)\s+by|"
    r"(?:members?|fellows?|professors?|employees?|staff|students?|directors?)\s+(?:of|at)|"
    r"(?:subsidiary|affiliate|division|branch)\s+of|(?:partnership|collaboration)\s+(?:between|of|with)|"
    r"\S*\d{3}\S*\s+to)\s+(?:the\s+)?$",
    re.I,
)
_AT = re.compile(r"\bat\s+(?:the\s+)?$", re.I)
_WORKPLACE = re.compile(
    r"\b(?:universi\w*|college|school|hospital|cent(?:er|re)|institute|laborator\w*|department|faculty|clinic|UC|"
    r"NHS)\b",
    re.I,
)
# ... and an acronym is none behind these: "(grant 12 to SQX)", "patients with CF", "project APEX".
_NO_ACRONYM_BEHIND = re.compile(
    r"\bto\s+$|\b(?:with|in|on|into|about)\s+(?:the\s+)?$|\bsupport\s+(?:for|of)\s+(?:the\s+)?$|"
    r"\b(?-i:[A-Z]{2,}[\w-]*)\s+for\s+$|\d[/-][\w/-]*\d[\w/-]*\s+$|"
    r"\b(?:grant|award|project|study|trial|agreement|acronym)\s*[“\"(:]*\s*$",
    re.I,
)
# An acronym that was paid, or paid for: "The AACES study was supported by", "TA-S is supported by",
# "SK, AJ, and SS acknowledge".
_WAS_PAID = re.compile(
    r"(?:/[\w-]+)?\s+(?:(?:project|study|trial|cohort|program(?:me)?|consortium)\s+)?(?:is|was|are|were|has|have)\s+"
    r"(?:been\s+)?(?:partly\s+|partially\s+|also\s+)?(?:supported|funded|financed|conducted|received|"
    r"a\s+recipient)\b|"
    r"(?:,?\s+(?:and\s+)?[A-Z]{2,4})+\s+(?:acknowledge|thank|were|are|received)\b"
)
# Whoever was paid: "The Harbour Institute is funded by", "the University of Alpine received funding".
_WAS_FUNDED = re.compile(
    r"\s*(?:\([^()]*\)\s*)?(?:(?:project|study|trial|cohort|program(?:me)?|consortium)\s+)?"
    r"(?:(?:is|was|are|were|has\s+been|have\s+been)\s+(?:\w+ly\s+|also\s+|in\s+part\s+|\(in part\)\s+)*"
    r"(?:supported|funded|financed)|(?:(?:has|have)\s+)?receive[ds]?\s+(?:\w+\s+){0,3}(?:funding|support|grants?|"
    r"funds))\b"
)
# "Ada Reed, Harbour University, Alpina, is supported by", "Ada Reed (Harbour University) was funded by"
_WORKS_THERE = re.compile(
    r"(?:,\s*[A-Z][\w .’'-]{1,40}){0,3}[,)]\s*(?:is|was|are|were|has\s+been|have\s+been)\s+(?:\w+ly\s+|also\s+)?"
    r"(?:supported|funded|financed)\b"
)
# What stands between two funders of one list: the awards, people and places of the first, then a
# comma, a semicolon or "and".
_IN_BRACKETS = re.compile(r"[(\[][^()\[\]]{0,240}[)\]]")
_LIST_GAP_WORD = re.compile(
    r"(?:(?:and|&|as|well|the|by|from|decisions?|a|an|also|under|to|for|of|no|nos|grants?|awards?|numbers?|projects?|contracts?|"
    r"codes?|ids?|agreements?|ref|reference|funding|research|both|in|part|partly|partially|respectively|additionally)"
    r"[.:]?|\S*\d\S*|(?:[A-Z]\.?-?){1,4}|[–—:-])",
    re.I,
)
_LIST_SEPARATOR = re.compile(
    r"(?:[,;]|\band\b|&|\bas well as\b)[\s,]*(?:and\s+)?(?:also\s+)?(?:in part\s+|partly\s+|partially\s+)?"
    r"(?:by\s+|from\s+)?(?:the\s+|an?\s+)?$",
    re.I,
)
_PERSON_CUE = re.compile(r"\b(?:to|awarded to|Dr\.?|Prof\.?)\s*$")
_NUMBER_CUE = re.compile(r"\b(?:numbers?|nos?\.?|codes?|ref\.?|reference|id)\s*:?\s*$|#\s*$", re.I)
# "Innovate UK", "Genome Canada", "Cancer Australia".
_NATIONAL = re.compile(
    r"(?!(?:North|South|East|West|Northern|Southern|Eastern|Western|Great|Greater|New|Central|University|Horizon)\b)"
    r"[A-Z][\w-]+(?:\s+(?:and\s+)?[A-Z][\w-]+){0,3}\s+(?:UK|Canada|Ireland|Australia|Wales|Scotland|England|"
    r"Finland|Norway|Sweden|Denmark|Switzerland|Singapore|Europe|New Zealand|Québec|Quebec|Alberta|Manitoba|"
    r"Saskatchewan|Ontario|BC|Nova Scotia|Flanders|Wallonia|Queensland|France)|(?:Alberta|Prince Edward Island) Innovates"
)
_NAME_ENDS = re.compile(r"\s*(?:[,;.()\[”\"]|(?:and|through|via|under)\b|$)")
# After a name that only its place in the list makes a funder. More words would make it a title:
# "the Research on Models for Rice Growth".
_LISTED_ENDS = re.compile(
    r"\s*(?:[,;.()\[”\"]|(?:and|as well as|under|through|via|on|to|grants?|awards?|contracts?|projects?|nos?|"
    r"numbers?)\b|$)",
    re.I,
)
# The money of a programme comes from the one named behind it: "the Researchers Program through
# Seoul National University", "the Young Scientists Program by CACM".
_PAID_BY = re.compile(
    r"\s*(?:\([^()]*\)\s*)?,?\s*(?:through|via|by|funded|administered|managed|run)\s+(?:by\s+)?(?:the\s+)?(?=[A-Z])"
)
# "The Institute of Things is a centre of excellence funded by ...": a subject, not a funder.
_DESCRIBED = re.compile(
    r"[”\"]?\s+(?:is|was|are|were)\s+(?:an?|one|part)\s+(?!funder|sponsor|funding)"
)
# A bracket behind one of these holds what was paid for: "Alpine Council (CoBot 2.0)".
_BRACKET_BEHIND = re.compile(
    r"(?:[A-Z][\w’'-]*|program(?:me)?|government|(?<!\S)[\w/-]*\d{3}[\w/-]*)[”\"’]?\s*$"
)
# "an NSF grant", but not "able to fund a MSW".
_GRANT_NEAR = re.compile(
    r"(?:\s+[\w&/-]+){0,4}?\s+(?:grants?|awards?|fellowships?|scholarships?|studentships?|contracts?|projects?|"
    r"funding|stipends?|bursar(?:y|ies)|prizes?)\b",
    re.I,
)
# "Ramón y Cajal fellowships from the Spanish Ministry of Science": the name of a grant.
_GRANT_FROM = re.compile(
    r"\s+(?:grants?|awards?|fellowships?|scholarships?|contracts?)\s+"
    r"(?:\([^()]*\)\s*)?(?:(?:to|for|in)\s+(?:[\w.-]+\s+){1,3}?)?(?:\([^()]*\)\s*)?"
    r"(?:funded\s+by|from|by)\s+(?:the\s+)?(?-i:[A-Z])",
    re.I,
)
# A named fellowship stands for whoever pays it, when nobody else is named.
_TITLE = re.compile(
    r"\s+(?:Fellowship|Scholarship|Studentship|Professorship|Award|Prize)\b(?!\s+(?:from|by)\b)"
)
_LEVEL_OR_KIND = rf"(?>(?:{_LEVEL_WORD}|{_KIND_WORD})\b)"  # "career" is both
_GRANT_WORDS = re.compile(rf"{_LEVEL_OR_KIND}(?:\s+{_LEVEL_OR_KIND})*", re.I)
_IN_TITLE = re.compile(r"\b(?:on|under|based|with|using|between|by|about|from|through|its|their)\b")
_NEW_GRANT = re.compile(
    r"\b(?:by|from)\b|\ban?\s+$"
)  # "to Ada Reed, and by the ...", "and a ... grant"
# "from the Alpine Ministry to the Harbour Hospital", "to the Department of X at the University of Y"
_HANDED_ON = re.compile(r"\s*(?:\([^()]*\)\s*)?to\s+(?:the\s+)?")
_SAME_PLACE = re.compile(r"\s+(?:at|of|in)\s+(?:the\s+)?")
_ABBREVIATES = re.compile(r"[a-zß-ÿ]\s*\($")
# Behind a town: a country or a state.
_ADDRESS_GOES_ON = re.compile(
    rf",\s+(?:[A-Z]{{2}}\b|(?i:{'|'.join(re.escape(place) for place in sorted(_PLACES))})\b)"
)
# One word that says itself that it is a foundation: "Krebsstiftung", "Spierfonds".
_ONE_WORD = re.compile(
    r"[\w-]*(?:stiftung|stichting|fonds|fonden|säätiö|krebshilfe)|\w{3,}(?:rådet|fondet|stiftelsen|gemeinschaft)",
    re.I,
)
_PERSON = re.compile(r"[A-Z][\w’'\-]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][\w’'\-]+){1,2}")
_INITIALS = re.compile(r"(?:[A-Z]\.?){2,4}")
_INITIALS_SUBJECT = re.compile(r"\s+(?:was|is|were|are|has|have|acknowledges?|received|thanks?)\b")
_BARE_GRANT = re.compile(r"(?:Grant|Grants|Award|Awards|Project|Contract)(?:\s+\w+)?")
_ID_IN_BRACKETS = re.compile(
    r"(?:\s+for\s+[A-Z][\w-]+)?\s*[,]?\s*[(\[]\s*((?:grant|project|award)?\s*(?:no\.?|nos\.?|numbers?|"
    r"n[o°º◦]\.?)?\s*[:.]?\s*)?"
    r"([^()\[\]]{2,60})[)\]]",
    re.I,
)
_YEARS = re.compile(r"(?:19|20)\d\d(?:\s*[-–]\s*(?:19|20)\d\d)?")

# "U.S. Department of Health" and "Department of Health" are one funder.
_COUNTRY_FIRST = re.compile(r"^(?:U\.?S\.?A?\.?|U\.?K\.?|United\s+(?:States|Kingdom))\s+(?=\S+\s)")
_KAKENHI = re.compile(r"\s+KAKENHI\b.*$")

# --- award numbers -----------------------------------------------------------------------------

_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9]*(?:[-–‐/._\\][A-Za-z0-9]+)*(?:(?<=\d):\d{1,2}(?!\d))?"
_ID_TOKEN_RE = re.compile(_ID_PATTERN)
_ID_CUE = re.compile(
    r"\b(?:grants?|awards?|projects?|contracts?|agreements?|proposals?|fellowships?|ref(?:erence)?s?|codes?)?"
    r"\s*(?:nos?\.|nos?\b|n[ro]\b\.?|n[°º◦]\.?|numbers?|#|id|ids)\s*[:.]?\s*|"
    r"\b(?P<weak>grants?|awards?|projects?|contracts?|agreements?)\s*[:#]?\s*(?=[A-Z0-9])",
    re.I,
)
_CUED_ID = re.compile(r"\s*(" + _ID_PATTERN + r"(?:\s(?=[A-Z0-9]{1,4}\s?\d)" + _ID_PATTERN + r")?)")
_ID_LIST_SEP = re.compile(r"\s*(?:,\s*(?:and\s+)?|and\s+|&\s*|/\s*(?=[A-Z]{2,}\d))(?:by\s+)?")
_BRACKETED = re.compile(r"[(\[]([^()\[\]]{2,120})[)\]]")
_GRANT_BEFORE = re.compile(r"\b(?:grants?|awards?|program(?:me)?)\s*$", re.I)
_SHORT_CODE = re.compile(r"[A-Z]{2,}[-/ ]?\d{2,}")  # "ZZYJ-12", not "PQ-2"
# A grant that is registered with a DOI: of the FWF, the FCT, the Wellcome Trust, the EU ...
_GRANT_DOI = re.compile(
    r"\b10\.(?:3030|35802|37807|46936|52926|54224|54499|55776|61686|69777)/[\w./()-]{0,60}\w"
)
# With brackets of its own: "09/921(0234)/2019-EMR-I" in India, "ZK[2022]-Yiban-123" in China.
_BRACKET_ID = re.compile(
    r"(?<![\w/])\d{1,3}[A-Z]{0,3}(?:/\d{1,4})?\s?\(\d{2,5}\)/[\w/.-]{0,40}\w|"
    r"(?<![\w-])(?:[A-Z][A-Za-z-]{0,20}\s){0,3}(?:[A-Z][A-Za-z-]{0,20})?"
    r"[\[〔]20[0-3]\d[\]〕]\s?-?(?:No\.?\s?)?(?:[A-Za-z][A-Za-z-]{0,20}\s?)?-?\d{1,6}(?:-\d{1,4})?\b"
)
_BRACKET_TAIL = re.compile(r"\s+(?:to|awarded|for|from)\s.*$")  # "[grant number P12-1017 to MJO]"
_BRACKET_PART = re.compile(r"(?:(?!\s+and\s+)[^,;&])+")
_TWO_PART_ID = re.compile(
    r"\b(?:\d?[A-Z]\d{2}|[A-Z]{2,4})\s(?=[A-Z]{0,3}\d{4,}(?:[-/][\w]+)*\b)([A-Z]{0,3}\d{4,}(?:[-/][\w]+)*)"
)
_TWO_PART_END = re.compile(r"\s*[)\];,.]|\s*$")
_LOOSE_ID = re.compile(r"(?<![\w/\\-])" + _ID_PATTERN)
_URL_BEFORE = re.compile(r"https?://\S*$")
_ID_PREFIX = re.compile(
    r"^(?:grants?|awards?|ref(?:erence)?|no\.?|nos\.?|number)\s*[:.#]?\s*", re.I
)
_ID_LABEL = re.compile(
    r"^(?:[\w.\-]+\s*:\s*)+(?=\S*\d)"
)  # "RaReMem: 101043804", "PI: Fazeli: K99..."
_PART_NUMBER = re.compile(r"\d:\d{1,2}$")  # "P17-0559:1"
_YEAR = re.compile(r"^(?:19|20)(\d\d)(?:\s*[-–/]\s*(?:(?:19|20)\d\d|(\d\d)))?$")
_ID_TAIL = re.compile(r"/[a-z]+$")  # "2020-67021-32855/project accession no. ..."
# Numbers of other things: the funder in Crossref's registry, a language model, a web address.
_NO_AWARD = re.compile(
    r"^(?:NCT|ISRCTN|ACTRN|ChiCTR|DRKS|CRD|UMIN|jRCT|NTR|CTRI|PACTR|RBR)[\w/-]*\d{4}|^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$|"
    r"^20\d\d-\d{6}-\d\d$|\b(?:10\.)?13039\b|^(?:gpt|claude|gemini|llama)\b|^SCR_|^RRID|^M\dC\d\b|^STI\s?2030|\.(?:com|org|net|edu|cn|gov)$",
    re.I,
)
_CONTACT_BEFORE = re.compile(
    r"(?:@|\+|\b(?:tel|phone|fax|ph|mobile|section)\b[.:]?\s*\+?)[\d\s()-]*$", re.I
)
_ZIP_CODE = re.compile(
    r"(?:(?<=\b[A-Z]{2}\s)|(?<=\bD\.C\.\s))\d{5}(?:-\d{4})?\b(?!-)"
)  # "Fort Detrick MD 21702-5014"
_FINANCE_CODE = re.compile(r"\b(?:Financ(?:e|ial|ing)|Funding)\s+Code\s*[:–-]?\s*(\d{3})\b", re.I)
_CITATION_KEY = re.compile(r"[A-Z][a-z]{2,}\d{2}[a-z]?")
_CALL_ID = re.compile(r"(?:FP7|H2020|HORIZON)-", re.I)
_NOT_ID = frozenset(
    {"COVID-19", "SARS-CoV-2", "FP7", "H2020", "2020", "E3SM", "CO2", "R&D", "B2", "3D", "4TY"}
)

# --- pairing -------------------------------------------------------------------------------------

# Between an award and the funder after it: "grant 123 from the NIH", "(...) awarded by the ...".
# With a comma alone the list goes on: "by the KBRI (25-BR-05), by the KHIDI".
_FORWARD_GAP = re.compile(
    r"\s*[\])]?\s*(?:,?\s*(?:awarded|provided|funded|granted)\s+)?(?:from|by|of)\s+(?:the\s+)?",
    re.I,
)

# From the end of a funder's name to a number in the bracket behind it.
_IN_ITS_BRACKET = re.compile(
    r"\s*(?:(?:grants?|awards?|projects?|program(?:me)?s?|fellowships?|scholarships?|contracts?)\s*)?"
    r"[(\[][^()\[\]]{0,400}"
)
_IN_ITS_PROGRAMME = re.compile(
    r"\s*(?:\([^()]*\)\s*)?,?\s*(?:through|under|via|within)\s+(?:the|its|an?)\s+[^()\[\],;]{3,120}[(\[][^()\[\]]{0,400}"
)
_CLOSES = re.compile(r"[^()\[\]]{0,300}[)\]]")
_NEW_SOURCE = re.compile(r"\band\b|;|\b(?:supported|funded|financed)\s+by\b", re.I)
_PAYER = re.compile(
    r"\s*,?\s*(?:which\s+(?:is|was)\s+)?(?:funded|financed|supported|sponsored)\s+by\s+(?:the\s+)?",
    re.I,
)
# Between an agency and the one that pays it: "the NRF grant funded by the Korean government (No. 1)",
# or the one it is a part of: "the National Institute on Aging at the National Institutes of Health".
# The award is the agency's.
_OPENS = re.compile(r"\s*\(\s*(?:the\s+)?")
_PAID_FROM = re.compile(
    r"\s*,?\s*(?:(?:grants?|programs?|projects?)\s*,?\s*)?(?:which\s+(?:is|was)\s+)?"
    r"(?:funded|financed|supported)\s+by\s+(?:the\s+)?",
    re.I,
)
_GRANT_WORD = re.compile(r"\b(?:grants?|programs?|projects?)\b", re.I)
_MINISTRY = re.compile(r"\b(?:government|ministry|MSIT|MSIP|MOE|MEST)\b", re.I)
_PART_OF = re.compile(r"\s*(?:\([^()]*\)\s*)?,?\s*(?:at|of|within|part\s+of)\s+(?:the\s+)?", re.I)
# "the Alpine Foundation through the Harbour Leaders Fund (No. 1)"
_THROUGH = re.compile(r"\s*(?:\([^()]*\)\s*)?,?\s*through\s+(?:the|its|their)\s+", re.I)
_SCHEME = re.compile(r"\b(?:Funds?|Program(?:me)?|Scheme|Initiative)\b")
_PARENT = re.compile(r"National\s+Institutes\s+of\s+Health\b.*|NIH", re.S)

Span = tuple[int, int, str]


def parse_funding_statement(
    statement: str, authors: Sequence[tuple[str, str]] = ()
) -> list[tuple[str, list[str]]]:
    """The funders a funding statement names, each with the award numbers printed for it.

    ``authors`` are the paper's ``(given, family)`` names: their initials and family names are
    not read as funders ("CP was funded by ...", "awarded to Amit Bernstein"). Funders come in
    order of first mention; a funder named twice appears once with the awards of both mentions.
    """
    text = re.sub(r"[^\S\n]+", " ", statement or "")
    text = re.sub(r"\n\s+", lambda m: "\n\n" if "\n" in m.group()[1:] else "\n", text)
    text = _REGISTRY.sub("", text)
    text = _BROKEN_ID.sub(lambda m: m.group().strip(), text)
    initials = _author_initials(authors)
    families = {f.strip() for _, f in authors if f and len(f.strip()) >= 3}
    found = _Found()
    items, text = _listed_items(text)
    for name, ids in items:
        found.add(name, ids)
    text = _LABEL.sub("", text, count=1)
    for start, end in _sentences(text):
        sentence = text[start:end]
        if _SKIP_SENTENCE.search(sentence) and not _FUNDING_WORD.search(sentence):
            continue
        if _FOOTNOTE.match(sentence):
            continue
        sentence = _NO_ROLE.sub("", sentence)
        if _BOILERPLATE.search(sentence):
            # "The authors disclosed receipt of the following financial support ...: X was ..."
            if "following" in sentence and ":" in sentence:
                sentence = sentence.split(":", 1)[1]
            elif not (
                "following" in sentence and _FOLLOWING_FUNDED.search(sentence.split(":", 1)[-1])
            ):
                continue
        funders = _funder_spans(sentence, initials, families)
        if _only_help(sentence, funders):
            continue
        awards = _award_spans(sentence)
        if _NO_FUNDING.search(sentence) and not awards and not _POSITIVE_FUNDING.search(sentence):
            continue
        funders = [f for f in funders if not _inside(f, awards)]
        starts = [f[0] for f in funders]
        receivers = _receivers(sentence, funders)
        assigned: dict[int, list[str]] = {k: [] for k in range(len(funders))}
        other_source = bool(awards) and _NAMED_SOURCE.search(sentence)
        for award in awards:
            target = _award_target(sentence, award, funders, starts)
            if target is not None:
                assigned[receivers[target]].append(award[2])
            elif found.rows and not other_source:
                # an award in a sentence of its own goes to the last funder named, unless
                # the sentence names another one that these rules do not know
                found.add(found.rows[-1][0], [award[2]])
        for k, (_, _, name) in enumerate(funders):
            found.add(name, assigned[k])
    return found.rows


class _Found:
    """The funders in order of first mention, each once, with the awards of all its mentions."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, list[str]]] = []
        self._index: dict[str, int] = {}
        self._initials: dict[str, int] = {}  # of the names that are printed without their acronym
        self._acronyms: dict[str, int] = {}  # names that are nothing but an acronym

    def add(self, name: str, ids: Sequence[str]) -> None:
        keys = _name_keys(name)
        if not keys:
            return
        owner = _KAKENHI.sub("", name)
        if owner != name:  # the scheme of the JSPS
            keys = [*_name_keys(owner), *keys]
        row = next((self._index[key] for key in keys if key in self._index), None)
        short = _one_acronym(owner)
        initials = "".join(w[0] for w in name.split() if w[0].isupper()) if "(" not in name else ""
        if row is None:
            row = self._initials.get(keys[0]) if short else self._acronyms.get(initials.lower())
        if row is None:
            row = len(self.rows)
            self.rows.append((name, []))
            if short:
                self._acronyms.setdefault(keys[0], row)
            elif len(initials) >= 3:
                self._initials.setdefault(initials.lower(), row)
        for key in keys:
            self._index.setdefault(key, row)
        known, awards = self.rows[row]
        if _one_acronym(_KAKENHI.sub("", known)) and not short:
            self.rows[row] = (name, awards)  # the full name says more than "MRC"
        awards.extend(x for x in dict.fromkeys(ids) if x not in awards)


def _listed_items(text: str) -> tuple[list[tuple[str, list[str]]], str]:
    """The funders of Wiley's list, and the text behind it.

    "Funding information: Agency A, Grant/Award Numbers: 12, 34; Agency B". What stands before
    the label (an address) belongs to something else.
    """
    m = _ITEMS.search(text)
    if not m or _ITEM_PROSE.search(m.group(1)):
        return [], text
    out: list[tuple[str, list[str]]] = []
    for item in m.group(1).split(";"):
        name, *numbers = _ITEM_AWARDS.split(" ".join(item.split()), maxsplit=1)
        name = re.sub(r"^the\s+|\s+(?:of|for|and|the|de)$", "", name.strip(" ,."), flags=re.I)
        half = len(name) // 2 - 1
        if name[:half] == name[half + 2 :] and name[half : half + 2] == ", ":
            name = name[:half]  # printed twice
        if _CAPWORD.match(name) and len(name.split()) <= 20:
            ids = [x.strip(" .") for x in re.split(r",|\band\b", ",".join(numbers))]
            out.append((name, [x for x in ids if _id_shape(x.replace(" ", ""), True)]))
    return (out, text[m.end() :]) if out else ([], text)


def _only_help(sentence: str, funders: list[Span]) -> bool:
    """Whether the sentence thanks for help, or gives an address, and says nothing of money."""
    if not _OTHER_HELP.search(sentence) or _MONEY.search(_HAND.sub("", sentence)):
        return False
    return not any(_followed_by_id(sentence, end) for _, end, _ in funders)


def _sentences(text: str) -> list[tuple[int, int]]:
    bounds, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        bounds.append((start, m.start() + 1))
        start = m.end()
    bounds.append((start, len(text)))
    return bounds


def _author_initials(authors: Sequence[tuple[str, str]]) -> set[str]:
    """Each author's initials, with and without the middle names: "CP", "JGB", "JB"."""
    out: set[str] = set()
    for given, family in authors:
        given_words = [w for w in re.split(r"[\s.\-]+", given or "") if w]
        family_words = [w for w in re.split(r"[\s\-]+", family or "") if w]
        if not family_words:
            continue
        g = "".join(w[0] for w in given_words).upper()
        f = "".join(w[0] for w in family_words).upper()
        out |= {g + f, g + f[:1], g[:1] + f, g[:1] + f[:1]}
    return {x for x in out if len(x) >= 2}


def _has_digit(word: str) -> bool:
    return any(c.isdigit() for c in word) and not _ORDINAL.fullmatch(word)


def _organisation_ahead(toks: Sequence[tuple[str, int, int]], i: int) -> bool:
    """Whether the capitalised words from token ``i`` on come to an organisation or a programme."""
    for word, _, _ in toks[i : i + 6]:
        if _HEAD.fullmatch(word) or _PROGRAMME.fullmatch(word):
            return True
        if _NAME_STOP.match(word) or not (_CAPWORD.match(word) or word.lower() in _CONNECT):
            return False
    return False


def _named_already(name: str) -> bool:
    """Whether ``name`` holds an organisation or an acronym, so that a new name may begin behind it."""
    return bool(_HEAD.search(name)) or any(_one_acronym(w) for w in name.split())


def _with_commas(text: str, start: int, end: int) -> int | None:
    """Where the list of topics in the name ``text[start:end]`` ends, when it goes on with commas.

    "National Heart" goes on to "National Heart, Lung, and Blood", because an organisation
    follows, and "Ministry of Health" to "Ministry of Health, Labour and Welfare", because the
    organisation came first and no other name begins.
    """
    name = text[start:end]
    more = _TOPICS_AFTER.match(text, end) if _TOPIC_BEFORE.search(name) else None
    if not more:
        return None
    follows = re.match(r"(?:\s+[A-Z][\w-]*){1,3}", text[more.end() :])
    if not follows:
        return more.end() if _HEAD.search(name) else None
    after = follows.group().strip()
    if _HEAD.search(name) and not re.search(r"\bNational\s+\w+$", name):
        # "Ministry of Science, Research and the Arts Baden-Württemberg"
        first = after.split()[0]
        other = _HEAD.search(after) or _PROGRAMME.search(after)
        return None if other or _NAME_STOP.match(first) or _LEVEL.match(first) else more.end()
    if _HEAD.search(after) or after.lower() in _PLACES or _one_acronym(after):
        return more.end()
    return None


_Token = tuple[str, int, int]


def _may_begin(text: str, toks: Sequence[_Token], i: int) -> bool:
    """Whether a name can begin with token ``i``."""
    word, start, end = toks[i]
    if _NUMBERED_PROGRAMME.match(text, start) or text.startswith(("All of Us ", "la Caixa"), start):
        return True  # "111 Project"
    if _PROGRAMME.fullmatch(word) and _OF_THE.match(text, end):
        return False  # "Program of the Ministry of Science"
    return bool(
        _CAPWORD.match(word)
        and not _has_digit(word)
        and not re.search(r"\d[\w/-]*/$", text[max(0, start - 16) : start])  # "2023-24/EMR-II"
        and word.lower().strip(".") not in _START_SKIP
        and not _OF_AUTHOR.fullmatch(word)
        and not (_NAME_STOP.match(word) and not _GRANT_BODY.match(text, end))
        and not (_LEVEL.match(word) and not _organisation_ahead(toks, i + 1))
    )


def _name_extent(text: str, toks: Sequence[_Token], i: int) -> tuple[int, bool]:
    """The last token of the name that begins with token ``i``, and whether a grant word ends it."""
    start = toks[i][1]
    j = last = i
    while j + 1 < min(len(toks), i + _LONGEST_NAME):
        word, end = toks[j][0], toks[j][2]
        nxt, after = toks[j + 1][0], toks[j + 1][2]
        gap = text[end : toks[j + 1][1]]
        if "," in gap and j == last and (reach := _with_commas(text, start, end)):
            while j + 1 < len(toks) and toks[j + 1][1] < reach:
                j += 1
            last = j
            continue
        if any(c in gap for c in ",;:\n") or _has_digit(nxt) or _ID_BEHIND.match(text, after):
            break
        if _QUOTE.search(gap) and not (_CLOSING_QUOTE.fullmatch(gap) and _HEAD.fullmatch(nxt)):
            break
        if _NUMBER_SIGN.match(text, toks[j + 1][1]):
            return last, True  # "FONDECYT Regular N° 1200000"
        if "/" in gap and nxt[0].islower():
            break
        named = _named_already(text[start:end])
        if _POSSESSIVE.search(word):
            # "European Union's Horizon 2020" ends here, "King's College London" goes on, and in
            # "King's College London and King's College Hospital" the second name begins.
            ahead = _organisation_ahead(toks, j + 1)
            if named and j - 2 >= i and toks[j - 1][0] in {"and", "&"} and _HEAD.fullmatch(nxt):
                last = j - 2
            place = _POSSESSIVE.sub("", word).lower() in _PLACES
            if not _OF_PEOPLE.fullmatch(word) and (named or place or not ahead):
                break
        if named and _FRAMEWORK.match(text, toks[j + 1][1]):
            break
        if _NAME_STOP.match(nxt) and not _GRANT_BODY.match(text, after):
            return last, True
        if (
            _LEVEL.match(nxt)
            and (named or not _SMALL_WORD.fullmatch(nxt))
            and word not in {"for", "of"}
            and (named or not _organisation_ahead(toks, j + 2))
        ):
            return last, True
        if _CAPWORD.match(nxt) or nxt == "government":
            j = last = j + 1
        elif nxt in {"for", "in", "on"} and _one_acronym(text[start:end]):
            break  # "ANRF for NPDF"
        elif nxt == "at" and _CAMPUS.match(
            text, max(start, text.rfind("University of", start, end))
        ):
            j += 1  # "University of Alpine at Harbour"
        elif nxt in _CONNECT or (nxt == "to" and word == "Support"):
            j += 1
        elif _FRENCH_WORD.fullmatch(nxt) and _FRENCH_HEAD.match(text, start):
            j = last = j + 1
        elif nxt in {"a", "o"} and word in {"para", "e"}:
            j += 1  # "Fundação para a Ciência e a Tecnologia"
        elif _SMALL_WORD.fullmatch(nxt) and not named:
            j += 1  # "National natural science foundation of China"
            last = j if _SMALL_HEAD.fullmatch(nxt) else last
        else:
            break
    return last, False


def _candidate_names(text: str) -> list[Span]:
    """Runs of capitalised words joined by name connectors, with an acronym or expansion after."""
    words = ((m.group().rstrip("."), m.start()) for m in _WORD.finditer(text))
    words = ((w[2:], start + 2) if _ARTICLE.match(w) else (w, start) for w, start in words)
    # A hyphen between spaces is a dash: "Pessoal de Nível Superior - Brasil (CAPES)".
    toks = [(word, start, start + len(word)) for word, start in words if word.strip("-+*’'")]
    spans: list[Span] = []
    i = 0
    while i < len(toks):
        if not _may_begin(text, toks, i):
            i += 1
            continue
        start = toks[i][1]
        if fixed := _FIXED_NAME.match(text, start):
            spans.append((start, fixed.end(), fixed.group()))
            while i < len(toks) and toks[i][1] < fixed.end():
                i += 1
            continue
        last, stopped = _name_extent(text, toks, i)
        end = toks[last][2] - (2 if _POSSESSIVE.search(toks[last][0]) else 0)
        if company := _COMPANY_TAIL.match(text, end):
            end += len(company.group().rstrip(" ,"))
        if (campus := _CAMPUS.match(text, start)) and campus.end() > end:
            end = campus.end()
        if start and _QUOTE.match(text, start - 1):
            if text[start - 1] == "‘" and text[end - 1] == "’":
                end -= 1
            elif _CLOSING_QUOTE.search(text, start, end):
                start -= 1
        if stopped and (kind := _GRANT_KIND.search(text, start, end)):
            # "Wellcome Trust Clinical Research Fellowship"
            owner = text[start : kind.start()].split()[-1]
            if _HEAD.search(owner) or _one_acronym(owner) or owner in _KNOWN_SINGLE | _WELL_KNOWN:
                end = kind.start()
        name = text[start:end].strip(" .")
        owner, _, scheme = name.partition(" ")
        if (
            sum(c.isupper() for c in owner) > 2
            and _one_acronym(owner)
            and owner not in _NEEDS_TOWN
            and scheme[:1].isupper()  # not "NSF and NIH"
            and " " in scheme
            and not _HEAD.search(scheme)
            and (stopped or _PROGRAMME.search(scheme))
        ):
            name, end = owner, start + len(owner)  # "DFG Emmy Noether Research Group grant"
        expansion = _ACRONYM_CLOSES.match(text, end) or _EXPANSION.match(text, end)
        if (
            expansion
            and _HEAD.search(expansion.group(1))
            and not re.search(r"\d", expansion.group(1))
            and "government" not in name
            and (
                _ACRONYM.match(name.replace(".", ""))
                or expansion.re is _ACRONYM_CLOSES
                or (_HEAD.search(name) and _all_name(expansion.group(1)))
            )
        ):
            end = expansion.end()
        else:
            acronym = _ACRONYM_AFTER.match(text, end)
            leads = _ACRONYM_LEADS.match(text, end)
            spelled = _EXPANSION_AND_ID.match(text, end) if _one_acronym(name) else None
            if spelled and _HEAD.search(spelled.group(1)) and _all_name(spelled.group(1)):
                spans.append((start, spelled.end(1), f"{name} ({spelled.group(1)})"))
                i = last + 1
                while i < len(toks) and toks[i][1] < spelled.end(1):
                    i += 1
                continue
            if leads and not _abbreviates(leads.group(1), name):
                leads = None  # a project: "European Union (GRIPBOT, 101000000)"
            if acronym and _ACRONYM.match(acronym.group(1).replace(".", "")):
                end = acronym.end()
            elif leads and _ACRONYM.match(leads.group(1).replace(".", "")):
                if _all_name(leads.group(2)):
                    # A second name of the funder ("DFG, German Research Foundation"): all of it.
                    end = leads.end()
                else:
                    # An award or a note after the acronym: the funder is "Name (Acronym)",
                    # and what follows is left for the identifiers.
                    spans.append((start, leads.end(1), f"{name} ({leads.group(1)})"))
                    i = last + 1
                    while i < len(toks) and toks[i][1] < leads.end(1):
                        i += 1
                    continue
        spans.append((start, end, text[start:end].strip() if end > start else name))
        i = last + 1
        while i < len(toks) and toks[i][1] < end:
            i += 1
    return spans


def _abbreviates(acronym: str, name: str) -> bool:
    """Whether ``acronym`` can stand for ``name``: a long one needs letters of the name, in order."""
    words = name.split()
    if len(words) > 1 and _one_acronym(words[-1]):
        return False  # "German Research Foundation DFG"
    letters = iter(name.lower())
    return (
        len(acronym) < 5
        or bool(_FOREIGN_ACRONYM.fullmatch(acronym))
        or all(c in letters for c in acronym.lower() if c.isalpha())
    )


def _one_acronym(name: str) -> bool:
    """Whether ``name`` is an acronym alone: "NSF", "NCI/NIH"."""
    parts = re.split(r"[/–]", _POSSESSIVE.sub("", name.strip(" .")))
    return all(_ACRONYM.match(p) and p.upper() not in _NOT_ACRONYM for p in parts)


def _all_name(text: str) -> bool:
    """Whether every word of ``text`` can stand in one name."""
    words = text.split()
    return not re.search(r"[\d,;]", text) and all(
        _CAPWORD.match(w) or w.lower() in _CONNECT or w in {"a", "o"} for w in words
    )


def _names_one(name: str) -> bool:
    """Whether several words name an organisation or a programme."""
    return " " in name.strip() and bool(_HEAD.search(name) or _PROGRAMME.search(name))


def _split_at_dashes(text: str, spans: list[Span]) -> Iterator[Span]:
    """Split "Department of Science and Technology—Science Education Institute"."""
    for start, end, name in spans:
        dash = text.find("—", start, end)
        if dash > 0 and _HEAD.search(text[start:dash]) and _HEAD.search(text[dash + 1 : end]):
            yield start, dash, text[start:dash].strip()
            yield dash + 1, end, text[dash + 1 : end].strip()
        else:
            yield start, end, name


def _split_joined(text: str, spans: list[Span]) -> list[Span]:
    """Split "X and the Y", and "X and Y" when both sides name an organisation."""
    out: list[Span] = []
    for start, end, name in _split_at_dashes(text, spans):
        cut = start
        # Not in brackets, not in "Heart, Lung, and Blood", not between a name and its translation.
        joins = [
            m
            for m in _JOIN.finditer(text, start, end)
            if " / " not in name
            and text[m.start() - 1] != ","
            and text.count("(", start, m.start()) == text.count(")", start, m.start())
        ]
        for k, m in enumerate(joins):
            left = text[cut : m.start()]
            right = text[m.end() : joins[k + 1].start() if k + 1 < len(joins) else end]
            right = _RUSSIA.sub("", _IN_BRACKETS.sub("", right))
            topics = _TOPIC_BEFORE.search(left) or _TOPIC_FIRST.match(right)
            # "Ministry of Science and the Arts"
            own_topics = topics and not _names_one(_RUSSIA.sub("", text[m.end() : end]))
            if (
                ("the" in m.group().lower() and not own_topics)
                or (
                    _HEAD.search(left)
                    and _HEAD.search(right)
                    and len(right.split()) > 1
                    and not _DANGLING.search(
                        left
                    )  # "... University Clinical and Basic Science Fund"
                )
                or (_names_one(left) and _names_one(right) and not topics)
                or (_HEAD.search(left) and _TERRITORY.fullmatch(right))
                or ((_one_acronym(left) or _NATIONAL.fullmatch(left)) and " " in right.strip())
                or (_HEAD.search(left) and _one_acronym(right) and not topics)
                or (left.strip() in _KNOWN_SINGLE and not _COMPANY_WORD.match(right))
                or (_HEAD.search(left) and right.strip() in _KNOWN_SINGLE)
                or (_HEAD.search(left) and _NATIONAL.fullmatch(right.strip()))
                or (_ONE_WORD.fullmatch(left.strip()) and _ONE_WORD.fullmatch(right.strip()))
            ):
                out.append((cut, m.start(), left.strip(" .")))
                cut = m.end()
        # A name closed by its acronym ("Name (NWO", the bracket going on) keeps its own spelling.
        tail = (
            name
            if cut == start and name.endswith(")") and not text[start:end].endswith(")")
            else None
        )
        last = tail or text[cut:end].strip(" .")
        out.append((cut, end, last + ")" if last.count("(") > last.count(")") else last))
    return out


def _funder_spans(text: str, initials: set[str], families: set[str]) -> list[Span]:
    out: list[Span] = []
    end_before = (
        0  # of the last name that stands outside the brackets of a funder, or of the last funder
    )
    listed = False  # it stands in a list that a cue opened ("supported by A, B and C")
    company = False  # it is one word and no acronym: "Pfizer, Novartis and Bayer"
    refused = False  # it stands behind "awarded to", which also holds for the next of its list
    for start, end, name in _split_joined(text, _candidate_names(text)):
        before = text[max(0, start - 200) : start]
        gap = text[end_before:start] if start - end_before <= _LONGEST_GAP else ""
        cued = bool(_STRONG_CUE.search(before))
        goes_on = cued or (listed and _goes_on(gap))
        own_grant = bool(_ONE_GRANT.search(before))
        place = _Place(
            text,
            start,
            end,
            cued=cued and not own_grant,
            listed=goes_on and not own_grant,
            after_company=company,
            bracketed=_behind_a_name(text, start),
        )
        refuse = (
            bool(_NO_FUNDER_BEHIND.search(place.before))
            or _names_a_project(name, place)
            or (bool(out) and end_before == out[-1][1] and bool(_HANDED_ON.fullmatch(gap)))
            or (
                refused
                and not cued
                and bool(_goes_on(gap) or _SAME_PLACE.fullmatch(gap))
                and not _NEW_GRANT.search(gap)
                and not (_HEAD.search(name) and _followed_by_id(text, end))
            )
        )
        known = not refuse and _is_funder(name, place, initials, families)
        title = _TITLE.match(text, end) if place.cued and not known else None
        if title and not (_GRANT_WORDS.fullmatch(name) or _GRANT_FROM.match(text, end)):
            known, end = True, title.end()  # "funded by the Beighton Fellowship"
            name = text[start:end]
        if out and end_before == out[-1][1] and _OWN_PROGRAMME.fullmatch(gap):
            # "National Science Foundation Graduate Research Fellowship Program"
            known = known and not (gap.isspace() or _PROGRAMME.search(name))
        if not known and (gap.rfind("(") > gap.rfind(")") or _is_recipient(name, before)):
            continue  # "(NO. 2024 to MF)", "to MF (2024)": the list goes on behind it
        end_before, refused = end, refuse
        listed = goes_on and (known or not _PERSON.fullmatch(name))
        company = known and " " not in name and not _one_acronym(name)
        if not known:
            continue
        pair = _ACRONYM_PAIR.fullmatch(name)
        if pair and _ACRONYM.match(pair.group(1)) and _ACRONYM.match(pair.group(2)):
            # "NSF and NIH" is two funders
            out.append((start, start + pair.end(1), pair.group(1)))
            out.append((start + pair.start(2), start + pair.end(2), pair.group(2)))
        else:
            out.append((start, end, name))
    return out


def _names_a_project(name: str, at: _Place) -> bool:
    """Whether ``name`` is what the money was for: "the project GRIPBOT", "the GRIPBOT project"."""
    if _PROJECT_BEHIND.search(at.before):
        return name not in _WELL_KNOWN and not _FUNDING_BODY.search(name)
    return bool(
        _one_acronym(name)
        and name not in _WELL_KNOWN
        and _THE_PROJECT.search(at.before)
        and _PROJECT_AHEAD.match(at.text, at.end)
    )


def _is_recipient(name: str, before: str) -> bool:
    """Whether ``name`` is the initials of those who got the grant: "to MF and KL"."""
    people = re.split(r"\s*(?:,|&|/|\band\b)\s*", name)
    return before.endswith("to ") and all(_INITIALS.fullmatch(x) for x in people)


def _behind_a_name(text: str, start: int) -> bool:
    """Whether ``start`` lies in a bracket that opened right behind a name."""
    since = max(0, start - _LONGEST_GAP)
    opened = max(text.rfind("(", since, start), text.rfind("[", since, start))
    closed = max(text.rfind(")", since, start), text.rfind("]", since, start))
    return opened > closed and bool(_BRACKET_BEHIND.search(text[max(0, opened - 40) : opened]))


def _goes_on(gap: str) -> bool:
    """Whether a list of funders goes on over ``gap``, which may hold the awards of the last one."""
    rest = _QUOTE.sub(" ", _IN_BRACKETS.sub(" ", gap))
    if len(rest) > 160 or not _LIST_SEPARATOR.search(rest):
        return False
    return all(_LIST_GAP_WORD.fullmatch(word) for word in re.split(r"[\s,;]+", rest) if word)


class _Place(NamedTuple):
    """Where a name stands in its sentence."""

    text: str
    start: int
    end: int
    cued: bool  # right behind "supported by"
    listed: bool  # there, or later in the same list
    after_company: bool
    bracketed: bool  # in a bracket behind a name: "Alpine Council (CoBot 2.0; GripBot, 101)"

    @property
    def before(self) -> str:
        return self.text[max(0, self.start - 60) : self.start]


def _is_funder(name: str, at: _Place, initials: set[str], families: set[str]) -> bool:
    """Whether the capitalised words ``name`` are a funder where they stand."""
    bare = re.sub(r"\s*\([^)]*\)$", "", name).strip()
    words = bare.split()
    low = bare.lower().strip(".")
    if not words or low in _PLACES or low in _NOT_FUNDER or _BARE_GRANT.fullmatch(bare):
        return False
    if _DESCRIBED.match(at.text, at.end) or _WAS_FUNDED.match(at.text, at.end):
        return False
    if (fixed := _FIXED_NAME.match(at.text, at.start)) and fixed.end() == at.end:
        return True
    if not (at.cued or at.listed) and _WORKS_THERE.match(at.text, at.end):
        return False
    if _AT.search(at.before) and (len(words) == 1 or _WORKPLACE.search(bare)):
        return False  # "... at the University of X"
    if _PROGRAMME_OWNER.match(at.text, at.end) and re.search(r"\bunder\s+the\s+$", at.before):
        return False  # "... under the European Union's Horizon 2020 programme"
    if _FRAMEWORK.match(bare) and re.search(r"[’']s\s+$", at.before):
        return False  # "... the European Union's Horizon Europe programme"
    organisation = bool(_HEAD.search(bare) or _NATIONAL.fullmatch(bare))
    acronym = any(_one_acronym(x) for x in bare.replace(".", " ").split())
    in_list = at.cued or (at.listed and not (at.bracketed and bare not in _WELL_KNOWN))
    if not organisation and (
        (at.bracketed and not in_list)
        or _is_person(bare, at, initials, families)
        or (len(words) > 1 and not acronym and _GRANT_FROM.match(at.text, at.end))
        or (_QUOTE.search(at.before[-1:]) and _QUOTE.match(at.text, at.end))
    ):
        return False
    if _QUOTE.search(at.before[-1:]) and not (at.cued or at.listed or "”" in name):
        return False  # the title of a project
    if _in_a_title(name, at):
        return False
    if _TERRITORY.fullmatch(name) and re.search(r"\w,\s+$", at.before):
        return False  # "the Joint Funds for Innovation, Alpine Province"
    if len(words) == 1 and bare not in _WELL_KNOWN and _GRANT_FROM.match(at.text, at.end):
        return False  # "a GRIPBOT grant from the Alpine Academy"
    if len(words) == 1:
        return _is_short_funder(words[0].strip("."), at, initials)
    numbered = _followed_by_id(at.text, at.end)
    if _SMALL_HEAD.search(bare) and not (at.cued or at.listed or numbered):
        return False
    if organisation or _PAYS.match(at.text, at.end):
        return True
    programme = bool(_PROGRAMME.search(bare))
    if _GRANT_IN_AID.search(at.before) or (not at.cued and _WITHIN.search(at.before)):
        return False  # "the NSF through its Young Talents Program"
    if programme and _PAID_BY.match(at.text, at.end):
        return False
    return (
        acronym
        or (at.cued and (programme or len(words) <= 5))
        or (numbered and len(words) <= 16)
        or (at.listed and len(words) <= 16 and _stands_in_list(name, at, programme=programme))
    )


def _in_a_title(name: str, at: _Place) -> bool:
    """Whether ``name`` is a part of a title in quotation marks: "“Study of Schools and Society under ...”"."""
    since = max(0, at.start - 300)
    opened = at.text.rfind("“", since, at.start)
    if opened <= at.text.rfind("”", since, at.start):
        return False
    closes = at.text.find("”", at.end)
    title = at.text[opened + 1 : closes if closes > 0 else len(at.text)].strip()
    return len(title) > 50 and title != name and bool(_IN_TITLE.search(title))


def _is_person(name: str, at: _Place, initials: set[str], families: set[str]) -> bool:
    """An author, a name after "awarded to", or the subject of "Ada Reed was supported"."""
    paid = _INITIALS_SUBJECT.match(at.text, at.end) or _PERSON_CUE.search(at.before)
    if _PERSON.fullmatch(name) and paid:
        return True
    if any(re.search(rf"\b{re.escape(family)}\b", name) for family in families):
        return True
    parts = [x.strip() for x in re.split(r"\s+(?:and|&)\s+|\s*,\s*", name) if x]
    return (
        len(parts) > 1
        and all(_INITIALS.fullmatch(x) for x in parts)
        and (bool(paid) or any(x.replace(".", "").upper() in initials for x in parts))
    )  # "JH and NM", not "NSF and NIH"


def _is_short_funder(word: str, at: _Place, initials: set[str]) -> bool:
    """Whether one word is a funder: an acronym, a company behind "funded by", a known name."""
    parts = re.split(r"[/–]", word)
    if not _HEAD.search(word) and any(x.upper() in initials for x in parts):
        return False
    if word.upper() in _NOT_ACRONYM or re.fullmatch(r"[IVX]+", word):
        return False
    if _HEAD.fullmatch(word) and not (word.isupper() or _ONE_WORD.fullmatch(word)):
        return False  # "from the Foundation"
    if _ONE_GRANT.search(at.before) and not _GRANT_NEAR.match(at.text, at.end):
        return False
    pays = _PAYS.match(at.text, at.end)
    if at.cued or pays or (at.listed and at.after_company):
        town = not at.cued and _ADDRESS_GOES_ON.match(at.text, at.end)
        if len(word) > 3 and not town and (pays or _NAME_ENDS.match(at.text, at.end)):
            return True  # "funded by Medtronic."
    elif _NO_ACRONYM_BEHIND.search(at.before) and not at.cued:
        return False
    if _WAS_PAID.match(at.text, at.end) or _NUMBER_CUE.search(at.before):
        return False  # "CP was funded by ...", "grant number UKRI REF EP/X023508/1"
    if word in _KNOWN_SINGLE or (_ONE_WORD.fullmatch(word) and not (at.bracketed and not at.cued)):
        return True  # but not "Swedish Research Council (Vetenskapsrådet, 2020-01000)"
    if not all(_ACRONYM.match(x) for x in parts):
        return False
    if _ABBREVIATES.search(at.before) and at.text[at.end : at.end + 1] == ")":
        return False  # "the article processing fee (APF)"
    follow = re.match(r"\s+([a-z]+)", at.text[at.end :])
    if not follow or follow.group(1) in _ACRONYM_FOLLOWERS:
        return True  # but not "HPC resources"
    return bool(_PAID_THROUGH.search(at.before) and _NUMBERED_PROJECT.match(at.text, at.end))


def _stands_in_list(name: str, at: _Place, *, programme: bool) -> bool:
    """Whether a list of funders goes on, or ends, behind ``name``, and it is no town."""
    if not _LISTED_ENDS.match(at.text, at.end) or _ORDINAL.match(name):
        return False
    if programme or name.endswith(")"):
        return True
    return not _TOWN.fullmatch(name) and not _ADDRESS_GOES_ON.match(at.text, at.end)


def _followed_by_id(text: str, end: int) -> bool:
    """A name directly followed by its grant number: "... of Fujian Province (No. 2018J05042)"."""
    m = _ID_IN_BRACKETS.match(text, end)
    return bool(m and re.search(r"\d", m.group(2)) and not _YEARS.fullmatch(m.group(2).strip()))


def _is_year(token: str) -> bool:
    """A year or two: "2020", "2020-2024", "2020/21", but not the number "2015-12"."""
    m = _YEAR.match(token)
    return m is not None and (m.group(2) is None or m.group(2) > m.group(1))


def _id_shape(token: str, cued: bool) -> bool:
    """Whether ``token`` looks like an award number; a cue ("grant no.") lowers the bar."""
    t = token.strip(".,;:()[]")
    if not t or t in _NOT_ID or t.upper() in _NOT_ID:
        return False
    digits = sum(c.isdigit() for c in t)
    if not digits or _is_year(t) or re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?", t):
        return False
    if _CITATION_KEY.fullmatch(t) or _CALL_ID.match(t) or _NO_AWARD.search(t):
        return False
    if cued:
        return len(t) >= 3
    if t.isdigit():
        return len(t) >= 5
    return len(t) >= 6 and digits >= 3


def _award_spans(text: str) -> list[Span]:
    out: list[Span] = []
    taken = [False] * (len(text) + 1)

    def add(start: int, end: int) -> None:
        value = _ID_PREFIX.sub("", text[start:end].strip(" .,;:-–#"))
        if not _PART_NUMBER.search(value):
            value = _ID_LABEL.sub("", value).strip(" .,;:")
        value = _ID_TAIL.sub("", value)
        if not value or any(taken[start:end]):
            return
        taken[start:end] = [True] * (end - start)
        out.append((start, end, value))

    for m in _FINANCE_CODE.finditer(text):  # of CAPES
        add(m.start(1), m.end(1))
    for pattern in (_GRANT_DOI, _BRACKET_ID):
        for m in pattern.finditer(text):
            add(m.start(), m.end())
    # 1) after a cue: "grant no. X", "Grant Number 15K08321", "grant numbers 17 K13947, 26780385"
    for m in _ID_CUE.finditer(text):
        pos = m.end()
        while (seg := _CUED_ID.match(text, pos)) is not None:
            token = seg.group(1)
            if token.split()[0] in _OTHER_AGENCY:
                break  # "NSF 1931962, ONR N00014-19-1-2244": the next funder
            if not _id_shape(token.replace(" ", ""), True) or token.isalpha():
                break
            if re.match(r"[a-z]+\s", token):
                break  # "grants in 2025"
            if m["weak"] and sum(c.isdigit() for c in token) < 3:
                break  # "Project B2", "project AIMS-2-TRIALS"
            add(seg.start(1), seg.end(1))
            sep = _ID_LIST_SEP.match(text, seg.end())
            if sep is None:
                break
            pos = sep.end()
    # 2) bracketed: "(PIP 0662)", "(31472207)", "(No. CFH-2020-2-40911)", "[2016-0-005630031001, ...]"
    for m in _BRACKETED.finditer(text):
        behind_grant = bool(_GRANT_BEFORE.search(text[max(0, m.start() - 16) : m.start()]))
        inner = _BRACKET_TAIL.sub("", m.group(1))
        for part in _BRACKET_PART.finditer(inner):
            raw = re.sub(r"^\s*(?:and\s+)?", "", part.group())
            offset = part.end() - len(raw)
            cue = _ID_CUE.match(raw)
            stripped = _ID_CUE.sub("", raw, count=1) if cue else raw
            candidate = stripped.strip()
            if not candidate or "http" in candidate or "www" in candidate:
                continue
            base = m.start(1) + offset + raw.find(candidate)
            words = candidate.split()
            if len(words) > 3 or any(re.fullmatch(r"[A-Z]?[a-z]{2,}", w) for w in words):
                # prose in the brackets: keep only identifier-looking tokens
                for t in _ID_TOKEN_RE.finditer(candidate):
                    if _id_shape(t.group(), False):
                        add(base + t.start(), base + t.end())
                continue
            if (
                _id_shape(candidate.replace(" ", ""), True)
                and not re.fullmatch(r"[A-Z][a-z]+", candidate)
                and not (len(words) == 2 and not re.search(r"\d", words[1]))
                and (
                    (cue and not cue["weak"])
                    or behind_grant
                    or _SHORT_CODE.fullmatch(candidate)
                    or sum(c.isdigit() for c in candidate) >= 3
                )
            ):
                add(base, base + len(candidate))
    # 3) two-part identifiers: NIH activity code + serial ("R01 MH075750"), "GRK 2185/2"
    for t in _TWO_PART_ID.finditer(text):
        if t.group().split()[0] in _OTHER_AGENCY:
            continue
        if re.fullmatch(r"[A-Z]{2,4}", t.group().split()[0]) and not _TWO_PART_END.match(
            text, t.end()
        ):
            continue
        if not _ZIP_CODE.search(text, t.start(), t.end()):
            add(t.start(), t.end())
    # 4) identifier-shaped tokens anywhere, outside URLs
    for t in _LOOSE_ID.finditer(text):
        before = text[max(0, t.start() - 80) : t.start()]
        if (
            _id_shape(t.group(), False)
            and not _URL_BEFORE.search(before)
            and not _CONTACT_BEFORE.search(before)
            and not _ZIP_CODE.match(text, t.start())
            and text[t.end() : t.end() + 1] != "@"
        ):
            add(t.start(), t.end())
    out.sort()
    return out


def _inside(span: Span, others: list[Span]) -> bool:
    """Whether ``span`` lies in one of ``others``, which are in order and do not overlap."""
    k = bisect_right(others, span[0], key=lambda other: other[0]) - 1
    return k >= 0 and span[1] <= others[k][1]


def _receivers(sentence: str, funders: list[Span]) -> list[int]:
    """For each funder the one whose award it is when a number stands behind both."""
    out: list[int] = []
    explained = False  # in a bracket behind a name: "the Korean government (Ministry of Education)"
    for k, (start, _, name) in enumerate(funders):
        gap = sentence[funders[k - 1][1] : start] if k else ""
        paid = (
            (_PAID_FROM.fullmatch(gap) and (_GRANT_WORD.search(gap) or _MINISTRY.search(name)))
            or (_PARENT.fullmatch(name) and _PART_OF.fullmatch(gap))
            or (_SCHEME.search(name) and _THROUGH.fullmatch(gap))
        )
        explained = bool(_OPENS.fullmatch(gap)) or (explained and ")" not in gap)
        out.append(out[-1] if paid or explained else k)
    return out


def _award_target(sentence: str, award: Span, funders: list[Span], starts: list[int]) -> int | None:
    """Index of the funder ``award`` belongs to, or None when the sentence names none.

    ``starts`` are the places where the funders begin.
    """
    after = bisect_left(starts, award[1])
    last = after - 1
    near = last >= 0 and award[0] - funders[last][1] <= _LONGEST_REACH
    behind = sentence[funders[last][1] : award[0]] if near else ""
    closes = _CLOSES.match(sentence, award[1]) if after < len(funders) else None
    payer = sentence[closes.end() : starts[after]] if closes else ""
    if _IN_ITS_BRACKET.fullmatch(behind):
        # "the Talents Program (1, 2) of the Alpine Council" gives all to the council
        programme = not _HEAD.search(funders[last][2])
        return after if programme and closes and _FORWARD_GAP.fullmatch(payer) else last
    if _IN_ITS_PROGRAMME.fullmatch(behind):
        return last
    if closes and _PAYER.fullmatch(payer) and _NEW_SOURCE.search(_IN_BRACKETS.sub("", behind)):
        return (
            after  # "Harbour University and the Talents Program (1) funded by the Alpine Ministry"
        )
    if after < len(funders):
        gap = sentence[award[1] : starts[after]]
        if len(gap) <= 80 and len(gap.split()) <= 4 and _FORWARD_GAP.fullmatch(gap):
            return after
    before = after - 1
    while before >= 0 and funders[before][1] > award[0]:
        before -= 1
    if before >= 0:
        return before
    return after if after < len(funders) else None


def _name_keys(name: str) -> list[str]:
    """Spellings one funder goes by: its name, without the brackets, and what the brackets hold.

    In this order, so that a name whose spellings belong to two funders always joins the same one.
    """

    def norm(x: str) -> str:
        return re.sub(r"[^a-z0-9]", "", x.lower())

    name = _COUNTRY_FIRST.sub("", name)
    keys = [norm(name), norm(re.sub(r"\s*\([^)]*\)", "", name))]
    if dashed := re.fullmatch(
        r"(.*\w)\s*[–—]\s*(\S+)", name
    ):  # "Fonds de la Recherche Scientifique – FNRS"
        keys += [norm(part) for part in dashed.groups() if " " in part or _ACRONYM.match(part)]
    for inner in re.findall(r"\(([^)]*)\)", name):
        for part in [inner, *re.split(r"\s*[,;]\s*", inner)]:
            if _ACRONYM.match(part.replace(".", "").replace("-", "")) or len(part.split()) > 1:
                keys.append(norm(part))
    return [k for k in dict.fromkeys(keys) if len(k) >= 2]
