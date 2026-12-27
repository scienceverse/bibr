"""Float32 Viterbi decoder for prefix masks. No Python work in the recurrence."""

import cython
import numpy as np
from libc.math cimport isnan

API_VERSION = 1


@cython.boundscheck(False)
@cython.wraparound(False)
def decode(const float[:, :, ::1] emissions, const Py_ssize_t[::1] lengths,
           const float[::1] start, const float[::1] end, const float[:, ::1] trans):
    cdef Py_ssize_t batch = emissions.shape[0], width = emissions.shape[1], tags = emissions.shape[2]
    cdef Py_ssize_t row, i, j, prev, last, n
    cdef float candidate, best
    if (tags == 0 or lengths.shape[0] != batch or start.shape[0] != tags
            or end.shape[0] != tags or trans.shape[0] != tags or trans.shape[1] != tags):
        raise ValueError("Invalid CRF dimensions")
    # Keep one history per call, reusing it for every row of the batch.
    cdef Py_ssize_t[:, ::1] history = np.empty((width, tags), dtype=np.intp)
    cdef float[::1] scores = np.empty(tags, dtype=np.float32)
    cdef float[::1] maxima = np.empty(tags, dtype=np.float32)
    cdef Py_ssize_t[::1] path = np.empty(width, dtype=np.intp)
    result = []
    for row in range(batch):
        n = lengths[row]
        if n < 0 or n > width:
            raise ValueError("Invalid CRF sequence length")
        if n == 0:
            result.append([])
            continue
        with nogil:
            for j in range(tags):
                scores[j] = start[j] + emissions[row, 0, j]
            for i in range(1, n):
                for j in range(tags):
                    maxima[j] = scores[0] + trans[0, j]
                    history[i, j] = 0
                # Preserve numpy.argmax's first maximum (including first NaN).
                # Add the emission only after comparing predecessor scores.
                for prev in range(1, tags):
                    for j in range(tags):
                        candidate = scores[prev] + trans[prev, j]
                        if candidate > maxima[j] or (isnan(candidate) and not isnan(maxima[j])):
                            maxima[j] = candidate
                            history[i, j] = prev
                for j in range(tags):
                    scores[j] = maxima[j] + emissions[row, i, j]
            last = 0
            best = scores[0] + end[0]
            for j in range(1, tags):
                candidate = scores[j] + end[j]
                if candidate > best or (isnan(candidate) and not isnan(best)):
                    best = candidate
                    last = j
            path[n - 1] = last
            for i in range(n - 1, 0, -1):
                last = history[i, last]
                path[i - 1] = last
        result.append([path[i] for i in range(n)])
    return result
