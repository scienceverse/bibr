"""Front-matter tagger: label printed first-page words instead of generating them.

A multilingual encoder + CRF tags every word of the first pages' OCR regions
(title, names, affiliations, abstract, keywords, the paper's own journal
line, page furniture). :mod:`.assemble` turns the tags into the same response
objects the front-matter LLM calls return, so everything downstream (grounding,
field decisions, validation) runs unchanged. Standard mode has only the tagger.
One of bibr's own LLMs is asked for what the tagger misses
(``ML_FRONT_TAGGER_MODE``, :func:`bibr.run_mode.front_tagger_mode`).
"""
