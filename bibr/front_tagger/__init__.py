"""Front-matter tagger: label printed first-page words instead of generating them.

A multilingual encoder + CRF tags every word of the first pages' OCR regions
(title, names, affiliations, abstract, keywords, the paper's own journal
line, page furniture). :mod:`.assemble` turns the tags into the same response
objects the front-matter LLM calls return, so everything downstream (grounding,
field decisions, validation) runs unchanged. Standard mode has only the tagger.
Where the LLM runs on this machine, it is called when the tagger is unsure
(``ML_FRONT_TAGGER_MODE``, :func:`bibr.run_mode.front_tagger_mode`).
"""
