"""Bit-exact nogil Unigram Viterbi and BPE merge kernels over mmap CSR tables.

Accepts the read-only typed ``memoryview`` slices exposed by
:mod:`bibr.utils.compact_tokenizer` directly (zero copy) and produces
bit-identical token IDs and character spans to the pure-Python fallback.
"""

import cython
from cpython.unicode cimport PyUnicode_DATA, PyUnicode_GET_LENGTH, PyUnicode_KIND, PyUnicode_READ
from libc.math cimport INFINITY
from libc.stdint cimport int32_t, uint32_t
from libc.stdlib cimport free, malloc, realloc

API_VERSION = 1


cdef inline int32_t _csr_find_u32(
    const uint32_t* arr,
    uint32_t lo,
    uint32_t hi,
    uint32_t target,
) noexcept nogil:
    """Binary search sorted ``arr[lo:hi]`` for ``target``; returns index or -1."""
    cdef uint32_t deg = hi - lo
    cdef uint32_t k, mid, v
    if deg == 0:
        return -1
    if deg == 1:
        return <int32_t>lo if arr[lo] == target else -1
    if deg <= 8:
        for k in range(lo, hi):
            v = arr[k]
            if v == target:
                return <int32_t>k
            if v > target:
                return -1
        return -1
    while lo < hi:
        mid = lo + ((hi - lo) >> 1)
        v = arr[mid]
        if v < target:
            lo = mid + 1
        elif v > target:
            hi = mid
        else:
            return <int32_t>mid
    return -1


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def unigram_viterbi_word(
    str word,
    const uint32_t[::1] row_ptr,
    const uint32_t[::1] edge_ch,
    const uint32_t[::1] edge_to,
    const int32_t[::1] node_tid,
    const float[::1] scores,
    const int32_t[::1] root_bmp,
    int n_internal,
    int unk_id,
    double unk_score,
):
    """Run exact float64 SentencePiece Unigram Viterbi over a single word."""
    cdef Py_ssize_t n = PyUnicode_GET_LENGTH(word)
    if n == 0:
        return (), ()
    if (
        n_internal < 0
        or row_ptr.shape[0] < n_internal + 1
        or root_bmp.shape[0] < 65536
        or edge_ch.shape[0] != edge_to.shape[0]
    ):
        raise ValueError("Invalid Unigram CSR buffer dimensions")

    cdef Py_ssize_t n_nodes = node_tid.shape[0]
    cdef Py_ssize_t n_scores = scores.shape[0]
    cdef Py_ssize_t n_edges = edge_ch.shape[0]
    cdef uint32_t r0 = row_ptr[0] if n_internal > 0 else 0
    cdef uint32_t r1 = row_ptr[1] if n_internal > 0 else 0
    if r0 > r1 or <Py_ssize_t>r1 > n_edges:
        raise ValueError("Corrupt Unigram root CSR bounds")

    cdef int kind = PyUnicode_KIND(word)
    cdef void* udata = PyUnicode_DATA(word)
    cdef uint32_t* ords = <uint32_t*>malloc(<size_t>n * sizeof(uint32_t))
    cdef double* best_score = <double*>malloc(<size_t>(n + 1) * sizeof(double))
    cdef int32_t* best_prev = <int32_t*>malloc(<size_t>(n + 1) * sizeof(int32_t))
    cdef int32_t* best_tid = <int32_t*>malloc(<size_t>(n + 1) * sizeof(int32_t))
    cdef int32_t* out_ids = <int32_t*>malloc(<size_t>n * sizeof(int32_t))
    cdef int32_t* out_lens = <int32_t*>malloc(<size_t>n * sizeof(int32_t))

    if (
        ords == NULL
        or best_score == NULL
        or best_prev == NULL
        or best_tid == NULL
        or out_ids == NULL
        or out_lens == NULL
    ):
        free(ords)
        free(best_score)
        free(best_prev)
        free(best_tid)
        free(out_ids)
        free(out_lens)
        raise MemoryError()

    cdef Py_ssize_t i, j
    for i in range(n):
        ords[i] = <uint32_t>PyUnicode_READ(kind, udata, i)

    cdef const uint32_t* p_row_ptr = &row_ptr[0]
    cdef const uint32_t* p_edge_ch = &edge_ch[0] if n_edges > 0 else NULL
    cdef const uint32_t* p_edge_to = &edge_to[0] if n_edges > 0 else NULL
    cdef const int32_t* p_node_tid = &node_tid[0] if n_nodes > 0 else NULL
    cdef const float* p_scores = &scores[0] if n_scores > 0 else NULL
    cdef const int32_t* p_root_bmp = &root_bmp[0]
    cdef double base_sc, sc
    cdef uint32_t o0, oj, lo, hi
    cdef int32_t node, idx, tid, cur, prev
    cdef int has_single
    cdef Py_ssize_t n_out = 0
    cdef int bad_table = 0

    try:
        with nogil:
            best_score[0] = 0.0
            best_prev[0] = 0
            best_tid[0] = 0
            for i in range(1, n + 1):
                best_score[i] = -INFINITY
                best_prev[i] = 0
                best_tid[i] = 0

            for i in range(n):
                base_sc = best_score[i]
                if base_sc == -INFINITY:
                    continue
                o0 = ords[i]
                if o0 < 65536:
                    node = p_root_bmp[o0]
                elif p_edge_ch != NULL:
                    idx = _csr_find_u32(p_edge_ch, r0, r1, o0)
                    node = <int32_t>p_edge_to[idx] if idx >= 0 else -1
                else:
                    node = -1

                has_single = 0
                if node >= 0:
                    j = i + 1
                    while True:
                        if node < 0 or node >= n_nodes:
                            bad_table = 1
                            break
                        tid = p_node_tid[node]
                        if tid >= 0:
                            if tid >= n_scores:
                                bad_table = 1
                                break
                            if j == i + 1:
                                has_single = 1
                            sc = base_sc + <double>p_scores[tid]
                            if sc > best_score[j]:
                                best_score[j] = sc
                                best_prev[j] = <int32_t>i
                                best_tid[j] = tid
                        if j >= n or node >= n_internal or p_edge_ch == NULL:
                            break
                        lo = p_row_ptr[node]
                        hi = p_row_ptr[node + 1]
                        if lo > hi or <Py_ssize_t>hi > n_edges:
                            bad_table = 1
                            break
                        oj = ords[j]
                        idx = _csr_find_u32(p_edge_ch, lo, hi, oj)
                        if idx < 0:
                            break
                        node = <int32_t>p_edge_to[idx]
                        j += 1
                    if bad_table:
                        break

                if not has_single:
                    sc = base_sc + unk_score
                    if sc > best_score[i + 1]:
                        best_score[i + 1] = sc
                        best_prev[i + 1] = <int32_t>i
                        best_tid[i + 1] = unk_id

            if not bad_table:
                cur = <int32_t>n
                while cur > 0:
                    prev = best_prev[cur]
                    tid = best_tid[cur]
                    if tid == unk_id and n_out > 0 and out_ids[n_out - 1] == unk_id:
                        out_lens[n_out - 1] += cur - prev
                    else:
                        out_ids[n_out] = tid
                        out_lens[n_out] = cur - prev
                        n_out += 1
                    cur = prev

        if bad_table:
            raise ValueError("Corrupt Unigram CSR index")

        tids_tuple = tuple(out_ids[n_out - 1 - i] for i in range(n_out))
        lens_tuple = tuple(out_lens[n_out - 1 - i] for i in range(n_out))
        return tids_tuple, lens_tuple
    finally:
        free(ords)
        free(best_score)
        free(best_prev)
        free(best_tid)
        free(out_ids)
        free(out_lens)


cdef struct _MergeEntry:
    uint32_t rank
    int32_t li
    int32_t ri
    int32_t merged_id


cdef inline bint _entry_less(_MergeEntry a, _MergeEntry b) noexcept nogil:
    return a.rank < b.rank or (a.rank == b.rank and a.li < b.li)


cdef inline int _heap_push(
    _MergeEntry** heap_ptr,
    Py_ssize_t* size_ptr,
    Py_ssize_t* cap_ptr,
    _MergeEntry item,
) noexcept nogil:
    cdef Py_ssize_t sz = size_ptr[0]
    cdef Py_ssize_t cap = cap_ptr[0]
    cdef _MergeEntry* new_buf
    cdef Py_ssize_t pos, parent
    cdef _MergeEntry* h
    if sz >= cap:
        cap = cap * 2 if cap > 0 else 64
        new_buf = <_MergeEntry*>realloc(heap_ptr[0], <size_t>cap * sizeof(_MergeEntry))
        if new_buf == NULL:
            return 0
        heap_ptr[0] = new_buf
        cap_ptr[0] = cap
    h = heap_ptr[0]
    pos = sz
    size_ptr[0] = sz + 1
    while pos > 0:
        parent = (pos - 1) >> 1
        if _entry_less(item, h[parent]):
            h[pos] = h[parent]
            pos = parent
        else:
            break
    h[pos] = item
    return 1


cdef inline _MergeEntry _heap_pop(_MergeEntry* h, Py_ssize_t* size_ptr) noexcept nogil:
    cdef Py_ssize_t sz = size_ptr[0] - 1
    cdef _MergeEntry top = h[0]
    cdef _MergeEntry last = h[sz]
    cdef Py_ssize_t pos = 0
    cdef Py_ssize_t left, right, smallest
    size_ptr[0] = sz
    if sz > 0:
        while True:
            left = (pos << 1) + 1
            if left >= sz:
                break
            right = left + 1
            smallest = left
            if right < sz and _entry_less(h[right], h[left]):
                smallest = right
            if _entry_less(h[smallest], last):
                h[pos] = h[smallest]
                pos = smallest
            else:
                break
        h[pos] = last
    return top


cdef inline int32_t _lookup_merge_idx(
    int32_t left_id,
    int32_t right_id,
    const uint32_t* mrp,
    const uint32_t* mr,
    Py_ssize_t n_vocab,
    Py_ssize_t n_merges,
) noexcept nogil:
    if left_id < 0 or left_id >= n_vocab or right_id < 0 or mr == NULL:
        return -1
    cdef uint32_t lo = mrp[left_id]
    cdef uint32_t hi = mrp[left_id + 1]
    if lo > hi or <Py_ssize_t>hi > n_merges:
        return -1
    return _csr_find_u32(mr, lo, hi, <uint32_t>right_id)


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def bpe_merge_word(
    list syms_in,
    list starts_in,
    list ends_in,
    const uint32_t[::1] merge_row_ptr,
    const uint32_t[::1] merge_right,
    const uint32_t[::1] merge_rank,
    const uint32_t[::1] merge_out,
):
    """Run exact O(L log L) BPE merge priority queue over initial symbols."""
    cdef Py_ssize_t m = len(syms_in)
    if m == 0:
        return (), ()
    if m != len(starts_in) or m != len(ends_in):
        raise ValueError("Mismatched BPE symbol/span lengths")
    if m == 1:
        return (syms_in[0],), ((starts_in[0], ends_in[0]),)

    cdef Py_ssize_t n_vocab = merge_row_ptr.shape[0] - 1
    cdef Py_ssize_t n_merges = merge_right.shape[0]
    if n_vocab < 0 or merge_rank.shape[0] != n_merges or merge_out.shape[0] != n_merges:
        raise ValueError("Invalid BPE CSR merge dimensions")

    cdef int32_t* syms = <int32_t*>malloc(<size_t>m * sizeof(int32_t))
    cdef int32_t* starts = <int32_t*>malloc(<size_t>m * sizeof(int32_t))
    cdef int32_t* ends = <int32_t*>malloc(<size_t>m * sizeof(int32_t))
    cdef int32_t* prev = <int32_t*>malloc(<size_t>m * sizeof(int32_t))
    cdef int32_t* nxt = <int32_t*>malloc(<size_t>m * sizeof(int32_t))
    cdef unsigned char* alive = <unsigned char*>malloc(<size_t>m)
    cdef Py_ssize_t heap_cap = m * 2 if m > 16 else 32
    cdef Py_ssize_t heap_sz = 0
    cdef _MergeEntry* heap = <_MergeEntry*>malloc(<size_t>heap_cap * sizeof(_MergeEntry))

    if (
        syms == NULL
        or starts == NULL
        or ends == NULL
        or prev == NULL
        or nxt == NULL
        or alive == NULL
        or heap == NULL
    ):
        free(syms)
        free(starts)
        free(ends)
        free(prev)
        free(nxt)
        free(alive)
        free(heap)
        raise MemoryError()

    cdef Py_ssize_t i
    cdef const uint32_t* p_mrp = &merge_row_ptr[0]
    cdef const uint32_t* p_mr = &merge_right[0] if n_merges > 0 else NULL
    cdef const uint32_t* p_mrk = &merge_rank[0] if n_merges > 0 else NULL
    cdef const uint32_t* p_mo = &merge_out[0] if n_merges > 0 else NULL
    cdef int32_t hit, li, ri, nri, pli
    cdef _MergeEntry top, cand
    cdef int oom = 0

    try:
        for i in range(m):
            syms[i] = <int32_t>syms_in[i]
            starts[i] = <int32_t>starts_in[i]
            ends[i] = <int32_t>ends_in[i]
            prev[i] = <int32_t>(i - 1)
            nxt[i] = <int32_t>(i + 1) if i + 1 < m else -1
            alive[i] = 1

        with nogil:
            for i in range(m - 1):
                hit = _lookup_merge_idx(syms[i], syms[i + 1], p_mrp, p_mr, n_vocab, n_merges)
                if hit >= 0:
                    cand.rank = p_mrk[hit]
                    cand.li = <int32_t>i
                    cand.ri = <int32_t>(i + 1)
                    cand.merged_id = <int32_t>p_mo[hit]
                    if not _heap_push(&heap, &heap_sz, &heap_cap, cand):
                        oom = 1
                        break

            while heap_sz > 0 and not oom:
                top = _heap_pop(heap, &heap_sz)
                li = top.li
                ri = top.ri
                if not alive[li] or not alive[ri] or nxt[li] != ri:
                    continue
                hit = _lookup_merge_idx(syms[li], syms[ri], p_mrp, p_mr, n_vocab, n_merges)
                if hit < 0 or p_mrk[hit] != top.rank:
                    continue
                syms[li] = top.merged_id
                ends[li] = ends[ri]
                alive[ri] = 0
                nri = nxt[ri]
                nxt[li] = nri
                if nri != -1:
                    prev[nri] = li
                    hit = _lookup_merge_idx(syms[li], syms[nri], p_mrp, p_mr, n_vocab, n_merges)
                    if hit >= 0:
                        cand.rank = p_mrk[hit]
                        cand.li = li
                        cand.ri = nri
                        cand.merged_id = <int32_t>p_mo[hit]
                        if not _heap_push(&heap, &heap_sz, &heap_cap, cand):
                            oom = 1
                            break
                pli = prev[li]
                if pli != -1:
                    hit = _lookup_merge_idx(syms[pli], syms[li], p_mrp, p_mr, n_vocab, n_merges)
                    if hit >= 0:
                        cand.rank = p_mrk[hit]
                        cand.li = pli
                        cand.ri = li
                        cand.merged_id = <int32_t>p_mo[hit]
                        if not _heap_push(&heap, &heap_sz, &heap_cap, cand):
                            oom = 1
                            break

        if oom:
            raise MemoryError()

        out_ids_list = []
        out_spans_list = []
        li = 0
        while li != -1:
            out_ids_list.append(syms[li])
            out_spans_list.append((starts[li], ends[li]))
            li = nxt[li]
        return tuple(out_ids_list), tuple(out_spans_list)
    finally:
        free(syms)
        free(starts)
        free(ends)
        free(prev)
        free(nxt)
        free(alive)
        free(heap)
