# bibr-native

Optional compiled Cython accelerators for [bibr](https://bibr.org).

`bibr` works without this package and produces bit-identical results on the
pure-Python and NumPy paths. Installing `bibr-native` accelerates five hot CPU
loops:

- `_bibr_pdfium`: bulk PDFium character box and font-object identity reads
- `_bibr_resize`: float32 separable bicubic resize + normalization for layout
- `_bibr_crf`: nogil float32 Viterbi decoder for front-matter and reference CRFs
- `_bibr_gbm`: nogil float64 tree walker for compact `bibr-gbm/1` models
- `_bibr_tokenizer`: nogil Unigram Viterbi and BPE merge kernels over mmap CSR tables

## Runtime control

- Set `BIBR_NATIVE=0` to disable all native accelerators at startup.
- Run `bibr doctor` to inspect which accelerators are active.

## License

AGPL-3.0-or-later. See [LICENSE.md](LICENSE.md).
