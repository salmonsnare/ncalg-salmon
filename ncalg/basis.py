"""PBW and normal-word basis enumeration up to a degree bound."""

from __future__ import annotations

from ncalg.growth import hilbert_series


def enumerate_basis(algebra, maxlen):
    """List irreducible words by degree up to ``maxlen``.

    The returned object records the bound. It is a complete basis only when
    the algebra is known to be finite-dimensional and every basis word has
    degree at most ``maxlen``. Infinite-dimensional algebras are truncated.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Confluent quotient.
    maxlen : int
        Degree bound.

    Returns
    -------
    dict
        ``words_by_degree``, ``dimensions``, ``bound``, and ``complete``.
    """
    words = algebra.normal_words(maxlen)
    grouped = {degree: [] for degree in range(maxlen + 1)}
    for text in words:
        grouped[len(text)].append(text)
    dimensions = [len(grouped[degree]) for degree in range(maxlen + 1)]
    finite = len(algebra.normal_words(maxlen + 1)) == len(words)
    return {
        "words_by_degree": grouped,
        "dimensions": dimensions,
        "bound": maxlen,
        "complete": finite,
        "hilbert_series": hilbert_series(algebra, maxlen),
    }
