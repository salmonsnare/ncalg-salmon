"""Rewriting in a free algebra and Bergman's diamond lemma.

A rule replaces one word by a polynomial. Overlaps and inclusions are the
ambiguities. When every ambiguity resolves, the irreducible words are a basis
of the quotient: PBW for the Heisenberg enveloping algebra, and normal order
for the Weyl algebra.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product

import sympy as sp

from ncalg.poly import (
    NCPoly,
    _add_coeff,
    _as_coeff,
    _is_zero,
    _mul_coeff,
    add,
    reverse,
    scale,
    word,
)


class _AhoCorasick:
    """Aho–Corasick automaton over rewriting left-hand sides."""

    def __init__(self, patterns):
        self.patterns = list(patterns)
        self.index = {pattern: i for i, pattern in enumerate(self.patterns)}
        self.next = [{}]
        self.fail = [0]
        self.output = [[]]
        for pattern in self.patterns:
            state = 0
            for ch in pattern:
                nxt = self.next[state].get(ch)
                if nxt is None:
                    nxt = len(self.next)
                    self.next[state][ch] = nxt
                    self.next.append({})
                    self.fail.append(0)
                    self.output.append([])
                state = nxt
            self.output[state].append(pattern)
        from collections import deque

        queue = deque()
        for ch, nxt in self.next[0].items():
            queue.append(nxt)
        while queue:
            state = queue.popleft()
            for ch, nxt in self.next[state].items():
                queue.append(nxt)
                fallback = self.fail[state]
                while fallback and ch not in self.next[fallback]:
                    fallback = self.fail[fallback]
                self.fail[nxt] = self.next[fallback].get(ch, 0)
                if self.fail[nxt] == nxt:
                    self.fail[nxt] = 0
                self.output[nxt] = self.output[nxt] + self.output[self.fail[nxt]]

    def first_match(self, text):
        state = 0
        best = None
        for i, ch in enumerate(text):
            while state and ch not in self.next[state]:
                state = self.fail[state]
            state = self.next[state].get(ch, 0)
            for pattern in self.output[state]:
                start = i - len(pattern) + 1
                rank = self.index[pattern]
                candidate = (start, rank, pattern)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            return None
        return best[0], best[2]


def build_matcher(rules):
    """Compile an Aho–Corasick matcher for rewriting rules.

    Parameters
    ----------
    rules : dict
        Mapping of left-hand side words to right-hand sides.

    Returns
    -------
    _AhoCorasick
        Automaton whose :meth:`first_match` returns the same leftmost
        match as the historical scan, including insertion-order ties.
    """
    return _AhoCorasick(list(rules))


def _as_rules(rules):
    out = {}
    for lhs, rhs in rules.items():
        terms = rhs.terms if isinstance(rhs, NCPoly) else rhs
        converted = {}
        for w, c in terms.items():
            coeff = _as_coeff(c)
            if not _is_zero(coeff):
                converted[w] = coeff
        out[lhs] = converted
    return out


def _dict_add(left, right, coeff=1):
    acc = dict(left)
    coeff = _as_coeff(coeff)
    for w, a in right.items():
        total = _add_coeff(acc.get(w, Fraction(0)), _mul_coeff(coeff, _as_coeff(a)))
        if _is_zero(total):
            acc.pop(w, None)
        else:
            acc[w] = total
    return acc


def _dict_mul(left, right):
    acc = {}
    for w1, a in left.items():
        for w2, b in right.items():
            w = w1 + w2
            product = _mul_coeff(_as_coeff(a), _as_coeff(b))
            total = _add_coeff(acc.get(w, Fraction(0)), product)
            if _is_zero(total):
                acc.pop(w, None)
            else:
                acc[w] = total
    return acc


def _as_matrix_entry(value):
    """Convert a nullspace matrix entry to ``Fraction``, or raise ``TypeError``."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, sp.Rational):
        return Fraction(int(value.p), int(value.q))
    if isinstance(value, sp.Basic):
        expanded = sp.expand(value)
        if expanded.is_Rational:
            return Fraction(int(expanded.p), int(expanded.q))
        raise TypeError(
            "solve_nullspace requires rational matrix entries; "
            f"got symbolic value {value!r}. Specialize symbolic coefficients first."
        )
    try:
        return Fraction(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "solve_nullspace requires rational matrix entries; "
            f"got {type(value).__name__}: {value!r}"
        ) from exc


class Rewriter:
    """Term rewriting system on noncommutative polynomials.

    Rules are applied at the first matching factor, and the result is reduced
    recursively. Fully reduced words are cached. Rule coefficients may be
    rational or symbolic; see :class:`~ncalg.poly.NCPoly`.

    Parameters
    ----------
    rules : dict of str to NCPoly or dict
        Each key is a word to be replaced. The value is the polynomial it
        rewrites to. Coefficients follow the same convention as
        :class:`~ncalg.poly.NCPoly`. Words on the right are expected to be
        smaller than the left-hand side in the monomial order of that
        algebra, so reduction terminates.

    Examples
    --------
    >>> from ncalg import Rewriter, word, format_poly
    >>> R = Rewriter({"dx": {"xd": 1, "": 1}})
    >>> format_poly(R.reduce(word("dx")))
    '1*1 + 1*xd'
    """

    def __init__(self, rules, matcher="scan"):
        if matcher not in {"scan", "aho-corasick"}:
            raise ValueError("matcher must be 'scan' or 'aho-corasick'")
        self.rules = _as_rules(rules)
        self.matcher = matcher
        self.cache = {}
        self._automaton = build_matcher(self.rules) if matcher == "aho-corasick" else None

    def _first_match(self, text):
        """Return ``(position, lhs)`` of the leftmost match, or ``None``.

        Among rules that match at the leftmost position, the first rule in
        insertion order wins, matching the historical scan.
        """
        if self.matcher == "aho-corasick":
            return self._automaton.first_match(text)
        for i in range(len(text)):
            for lhs in self.rules:
                if text.startswith(lhs, i):
                    return i, lhs
        return None

    def reduce_word(self, text):
        """Fully reduce one word.

        Parameters
        ----------
        text : str
            Word, possibly empty.

        Returns
        -------
        dict of str to coefficient
            Reduced polynomial. Rational coefficients are ``Fraction``.
            Cached.
        """
        if text in self.cache:
            return self.cache[text]
        matched = self._first_match(text)
        if matched is not None:
            i, lhs = matched
            rhs = self.rules[lhs]
            pre, suf = text[:i], text[i + len(lhs) :]
            out = {}
            for rw, c in rhs.items():
                out = _dict_add(out, self.reduce_word(pre + rw + suf), c)
            self.cache[text] = out
            return out
        res = {text: Fraction(1)}
        self.cache[text] = res
        return res

    def reduce(self, poly):
        """Fully reduce a polynomial.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial in the free algebra.

        Returns
        -------
        NCPoly
            Its image in the quotient, written as an irreducible polynomial.
        """
        terms = poly.terms if isinstance(poly, NCPoly) else poly
        out = {}
        for w, c in terms.items():
            out = _dict_add(out, self.reduce_word(w), c)
        return NCPoly(out)

    def is_normal(self, text):
        """Return whether ``text`` contains no left-hand side as a factor.

        Parameters
        ----------
        text : str
            Word.

        Returns
        -------
        bool
        """
        return all(lhs not in text for lhs in self.rules)

    def ambiguities(self):
        """List overlap and inclusion ambiguities.

        An overlap is a word in which a suffix of one left-hand side is a
        prefix of another. An inclusion is a left-hand side that contains a
        different left-hand side as a contiguous factor. Self-overlaps are
        included.

        Returns
        -------
        list of tuple
            Each item is ``(kind, left_rule, right_rule, word, prefix, suffix)``.
            ``kind`` is ``"overlap"`` or ``"inclusion"``.
        """
        found = []
        keys = list(self.rules)
        for left in keys:
            for right in keys:
                for k in range(1, min(len(left), len(right))):
                    if left.endswith(right[:k]):
                        found.append(
                            (
                                "overlap",
                                left,
                                right,
                                left + right[k:],
                                left[: len(left) - k],
                                right[k:],
                            )
                        )
                if left != right and right in left:
                    found.append(("inclusion", left, right, left, "", ""))
        return found

    def check_confluence(self):
        """Test whether every ambiguity resolves.

        For each ambiguity the two one-step reductions are fully reduced and
        compared. Resolution of every ambiguity is the diamond-lemma
        hypothesis. Together with a compatible monomial order it gives unique
        normal forms.

        Returns
        -------
        ok : bool
            True when every ambiguity resolves.
        failures : list of tuple
            Unresolved ambiguities as
            ``(kind, left_rule, right_rule, word, left_normal_form, right_normal_form)``.
        count : int
            Number of ambiguities examined.
        """
        bad = []
        count = 0
        for kind, left, right, text, _pre, _suf in self.ambiguities():
            count += 1
            if kind == "overlap":
                suffix = text[len(left) :]
                prefix = text[: len(text) - len(right)]
                left_poly = _dict_mul(self.rules[left], {suffix: Fraction(1)})
                right_poly = _dict_mul({prefix: Fraction(1)}, self.rules[right])
            else:
                i = left.find(right)
                left_poly = self.rules[left]
                right_poly = _dict_mul(
                    _dict_mul({left[:i]: Fraction(1)}, self.rules[right]),
                    {left[i + len(right) :]: Fraction(1)},
                )
            left_n = self.reduce(left_poly)
            right_n = self.reduce(right_poly)
            if add(left_n, right_n, -1):
                bad.append((kind, left, right, text, left_n, right_n))
        return (not bad), bad, count

    def complete(self, alphabet, order=None, **kw):
        """Complete this system. See :func:`complete`.

        Parameters
        ----------
        alphabet : str
            Generators, one character each.
        order : MonomialOrder, optional
            Admissible monomial order. Default is :func:`deglex` of
            ``alphabet``.
        **kw
            Limits passed to :func:`complete`, such as ``max_rules`` and
            ``max_iterations``.

        Returns
        -------
        CompletionResult
        """
        return complete(self.rules, alphabet, order=order, **kw)

    def normal_words(self, alphabet, maxlen):
        """List irreducible words of length at most ``maxlen``.

        Parameters
        ----------
        alphabet : str
            Generators, one character each.
        maxlen : int
            Maximum length, inclusive. Length 0 (the unit) is included.

        Returns
        -------
        list of str
            Words in order of increasing length, then lexicographic order.
        """
        found = []
        for length in range(maxlen + 1):
            for letters in product(alphabet, repeat=length):
                text = "".join(letters)
                if self.is_normal(text):
                    found.append(text)
        return found


class QuotientAlgebra:
    """Free algebra modulo a rewriting system.

    Parameters
    ----------
    rewriter : Rewriter
        Rewriting system presenting the quotient.
    alphabet : str
        Generators, one character each.
    name : str, optional
        Short name. Default is the empty string.

    Examples
    --------
    >>> from ncalg import weyl_a1, word, format_poly
    >>> A = weyl_a1()
    >>> format_poly(A.reduce(word("dx")))
    '1*1 + 1*xd'
    """

    def __init__(self, rewriter, alphabet, name="", display_alphabet=None):
        self.rewriter = rewriter
        self.alphabet = alphabet
        self.name = name
        self.display_alphabet = display_alphabet

    def reduce(self, poly):
        """Reduce ``poly`` to its normal form in this quotient.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial in the free algebra on :attr:`alphabet`.

        Returns
        -------
        NCPoly
        """
        reduced = self.rewriter.reduce(poly)
        if self.display_alphabet is not None:
            reduced.alphabet = self.display_alphabet
        elif isinstance(poly, NCPoly) and poly.alphabet is not None:
            reduced.alphabet = poly.alphabet
        return reduced

    def normal_words(self, maxlen, alphabet=None):
        """Irreducible words of length at most ``maxlen``.

        Parameters
        ----------
        maxlen : int
            Maximum length.
        alphabet : str, optional
            Alphabet to enumerate. Default is this algebra's generators.

        Returns
        -------
        list of str
        """
        return self.rewriter.normal_words(alphabet or self.alphabet, maxlen)

    def ambiguities(self):
        """Return the rewriting ambiguities. See :meth:`Rewriter.ambiguities`.

        Returns
        -------
        list of tuple
        """
        return self.rewriter.ambiguities()

    def check_confluence(self):
        """Return the diamond-lemma report. See :meth:`Rewriter.check_confluence`.

        Returns
        -------
        ok : bool
        failures : list
        count : int
        """
        return self.rewriter.check_confluence()

    def commutator(self, left, right):
        """Reduced commutator.

        Parameters
        ----------
        left, right : NCPoly or dict
            Polynomials.

        Returns
        -------
        NCPoly
        """
        from ncalg.poly import comm

        return self.reduce(comm(left, right))


def opposite(algebra):
    """Opposite quotient: reverse every rewriting rule.

    If ``lhs -> rhs`` is a rule of ``algebra``, the opposite system has the
    rule ``reverse(lhs) -> reverse(rhs)``. Reduction of ``reverse(p)`` in the
    opposite algebra matches the reverse of the reduction of ``p``, after
    writing both sides in the opposite normal order.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient whose rules are reversed.

    Returns
    -------
    QuotientAlgebra
        Opposite algebra on the same generators.

    Examples
    --------
    >>> from ncalg import opposite, reverse, weyl_a1, word
    >>> A = weyl_a1()
    >>> Aop = opposite(A)
    >>> Aop.reduce(reverse(word("dx"))) == reverse(A.reduce(word("dx")))
    True
    """
    rules = {}
    for lhs, rhs in algebra.rewriter.rules.items():
        rules[lhs[::-1]] = reverse(rhs).terms
    name = f"{algebra.name}^op" if algebra.name else "opposite"
    return QuotientAlgebra(Rewriter(rules), algebra.alphabet, name)


class MonomialOrder:
    """A well-order on words compatible with concatenation.

    Comparison is by a key tuple. The order is a monomial order when the key
    is additive on concatenation of the weight part and the empty word is
    strictly smallest among words.

    Parameters
    ----------
    alphabet : str
        Generators, one character each. The position in this string is the
        lexicographic rank, with later letters larger.
    weights : dict of str to int, optional
        Positive weight of each letter. When omitted, every letter has
        weight 1, which is degree-lexicographic order.
    """

    def __init__(self, alphabet, weights=None, kind="deglex", blocks=None, eliminated=None):
        self.alphabet = alphabet
        self.rank = {ch: i for i, ch in enumerate(alphabet)}
        self.kind = kind
        self.blocks = blocks
        self.eliminated = set(eliminated or ())
        if weights is None:
            self.weights = {ch: 1 for ch in alphabet}
        else:
            self.weights = {ch: int(weights.get(ch, 1)) for ch in alphabet}
            for ch, weight in self.weights.items():
                if weight <= 0:
                    raise ValueError(
                        f"monomial-order weights must be positive; "
                        f"got {weight} for {ch!r}"
                    )
        if kind not in {"deglex", "lex", "elim", "block"}:
            raise ValueError(f"unknown monomial-order kind {kind!r}")

    def weight(self, text):
        """Weighted length of ``text``.

        Parameters
        ----------
        text : str
            Word.

        Returns
        -------
        int
        """
        unknown = len(self.alphabet) + 1
        return sum(self.weights.get(ch, unknown) for ch in text)

    def key(self, text):
        """Sort key of a word: weighted length, then letter ranks.

        Parameters
        ----------
        text : str
            Word.

        Returns
        -------
        tuple
        """
        unknown = len(self.alphabet)
        ranks = tuple(self.rank.get(ch, unknown) for ch in text)
        if self.kind == "lex":
            # Acceptance ranking for ``lex("xy")``: length, then alphabet.
            # The empty word is strictly smallest.
            return (len(text), ranks)
        if self.kind == "elim":
            eliminated_count = sum(1 for ch in text if ch in self.eliminated)
            return (eliminated_count, self.weight(text), ranks)
        if self.kind == "block":
            block_index = {ch: i for i, block in enumerate(self.blocks or ()) for ch in block}
            block_weights = tuple(
                sum(1 for ch in text if block_index.get(ch, -1) == i)
                for i in range(len(self.blocks or ()))
            )
            # Later blocks are larger: compare block counts from the last block.
            return (tuple(reversed(block_weights)), len(text), ranks)
        return (self.weight(text), ranks)

    def is_admissible(self, maxlen=4) -> bool:
        """Return whether the order is admissible on words up to ``maxlen``.

        The empty word must be strictly smallest, and ``u < v`` must imply
        ``a u b < a v b`` for concatenations that stay within ``maxlen``.
        """
        from itertools import product

        alphabet = self.alphabet
        words = [""]
        for length in range(1, maxlen + 1):
            words.extend("".join(item) for item in product(alphabet, repeat=length))
        if any(self.compare(item, "") <= 0 for item in words if item):
            return False
        short = [item for item in words if len(item) <= max(0, maxlen - 1)]
        for left in words:
            for right in words:
                if self.compare(left, right) >= 0:
                    continue
                for pre in short:
                    for suf in short:
                        if len(pre) + max(len(left), len(right)) + len(suf) > maxlen:
                            continue
                        if self.compare(pre + left + suf, pre + right + suf) >= 0:
                            return False
        return True

    def compare(self, left, right):
        """Compare two words.

        Parameters
        ----------
        left, right : str
            Words.

        Returns
        -------
        int
            ``-1`` if ``left < right``, ``0`` if equal, ``1`` if ``left > right``.
        """
        lk, rk = self.key(left), self.key(right)
        if lk < rk:
            return -1
        if lk > rk:
            return 1
        return 0

    def leading_word(self, poly):
        """Largest word in the support of ``poly``.

        Parameters
        ----------
        poly : NCPoly or dict
            Nonzero polynomial.

        Returns
        -------
        str

        Raises
        ------
        ValueError
            If ``poly`` is zero.
        """
        terms = poly.terms if isinstance(poly, NCPoly) else poly
        if not terms:
            raise ValueError("the zero polynomial has no leading word")
        return max(terms, key=self.key)


def deglex(alphabet):
    """Degree-lexicographic order: length first, then alphabet position.

    Parameters
    ----------
    alphabet : str
        Generators, one character each. Later letters are larger.

    Returns
    -------
    MonomialOrder
    """
    return MonomialOrder(alphabet)


def lex(alphabet):
    """Length-then-lexicographic order.

    On a finite alphabet the empty word is smallest. The ranking of
    ``lex("xy")`` is ``x < y < xx < xy < yx < yy``. Pure lexicographic
    comparison without a length component is not a well-order on words of
    unbounded length in the same way; this implementation uses length first
    so that the order is admissible.

    Parameters
    ----------
    alphabet : str
        Generators, one character each. Later letters are larger.

    Returns
    -------
    MonomialOrder
    """
    order = MonomialOrder(alphabet, kind="lex")
    if not order.is_admissible():
        raise ValueError("lex order is not admissible")
    return order


def elim(alphabet, eliminated):
    """Elimination order: words containing an eliminated letter are larger.

    Inside the non-eliminated letters, and inside words that contain an
    eliminated letter, comparison is degree-lexicographic.

    Parameters
    ----------
    alphabet : str
        Generators, one character each.
    eliminated : str or sequence of str
        Letters to eliminate.

    Returns
    -------
    MonomialOrder
    """
    eliminated = list(eliminated)
    missing = [ch for ch in eliminated if ch not in alphabet]
    if missing:
        raise ValueError(f"eliminated letters not in alphabet: {missing!r}")
    order = MonomialOrder(alphabet, kind="elim", eliminated=eliminated)
    if not order.is_admissible():
        raise ValueError("elimination order is not admissible")
    return order


def block_order(blocks, inner="deglex"):
    """Block order on a concatenation of disjoint alphabets.

    Later blocks are larger. Inside a block the comparison is
    degree-lexicographic when ``inner`` is ``"deglex"``.

    Parameters
    ----------
    blocks : sequence of str
        Disjoint alphabets whose concatenation is the full alphabet.
    inner : str, optional
        Inner order. Only ``"deglex"`` is implemented.

    Returns
    -------
    MonomialOrder
    """
    if inner != "deglex":
        raise ValueError("block_order currently supports inner='deglex' only")
    alphabet = "".join(blocks)
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("block alphabets must be disjoint")
    order = MonomialOrder(alphabet, kind="block", blocks=tuple(blocks))
    if not order.is_admissible():
        raise ValueError("block order is not admissible")
    return order


def require_admissible(order):
    """Raise ``ValueError`` when ``order`` is not admissible.

    Parameters
    ----------
    order : MonomialOrder
        Order to check.
    """
    if not order.is_admissible():
        raise ValueError("monomial order is not admissible")
    return order


def weighted_deglex(alphabet, weights):
    """Weighted degree, then lexicographic order by alphabet position.

    Parameters
    ----------
    alphabet : str
        Generators, one character each.
    weights : dict of str to int
        Positive weight of each letter. Missing letters have weight 1.

    Returns
    -------
    MonomialOrder
    """
    return MonomialOrder(alphabet, weights)


class CompletionResult:
    """Result of Knuth–Bendix completion.

    Parameters
    ----------
    rewriter : Rewriter
        Interreduced rewriting system.
    order : MonomialOrder
        Order used to orient rules.
    added : list of tuple
        New rules ``(lhs, rhs)`` present at the end and absent from the input.
    iterations : int
        Number of completion loops performed.
    status : str
        ``"confluent"`` when every ambiguity resolves, otherwise ``"limit"``.
    """

    def __init__(self, rewriter, order, added, iterations, status):
        self.rewriter = rewriter
        self.order = order
        self.added = added
        self.iterations = iterations
        self.status = status

    def __repr__(self):
        return (
            f"CompletionResult(status={self.status!r}, "
            f"iterations={self.iterations}, added={len(self.added)})"
        )


def _require_rational_rules(rules):
    converted = {}
    for lhs, rhs in rules.items():
        terms = rhs.terms if isinstance(rhs, NCPoly) else rhs
        converted_rhs = {}
        for text, coeff in terms.items():
            value = _as_coeff(coeff)
            if isinstance(value, Fraction):
                if value:
                    converted_rhs[text] = value
                continue
            if isinstance(value, sp.Basic) and value.is_Rational:
                rational = Fraction(int(value.p), int(value.q))
                if rational:
                    converted_rhs[text] = rational
                continue
            raise TypeError(
                "completion requires rational coefficients; "
                f"got symbolic value {coeff!r}. Specialize parameters first."
            )
        converted[lhs] = converted_rhs
    return converted


def _rule_polynomial(lhs, rhs):
    return add(word(lhs), NCPoly(rhs), -1)


def _orient_relation(poly, order):
    """Orient ``poly = 0`` as a monic rule, or return ``None`` if ``poly`` is 0."""
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    if not terms:
        return None
    leading_word = order.leading_word(terms)
    leading_coeff = terms[leading_word]
    if not isinstance(leading_coeff, Fraction):
        leading_coeff = _as_coeff(leading_coeff)
    if not isinstance(leading_coeff, Fraction):
        raise TypeError(
            "completion requires rational coefficients; "
            f"got symbolic leading coefficient {leading_coeff!r}"
        )
    if leading_coeff == 0:
        return None
    inverse = Fraction(1) / leading_coeff
    monic = scale(terms, inverse)
    rhs = add(word(leading_word), monic, -1)
    return leading_word, rhs.terms


def _lhs_reducible_by_other(lhs, rules):
    for other in rules:
        if other != lhs and other in lhs:
            return True
    return False


def _interreduce(rules, order):
    """Drop redundant left-hand sides and reduce right-hand sides."""
    current = {lhs: dict(rhs) for lhs, rhs in rules.items()}
    changed = True
    while changed:
        changed = False
        # Re-orient any rule whose leading word is no longer the left-hand side
        # after earlier reductions, then drop inclusions.
        oriented = {}
        for lhs, rhs in current.items():
            relation = _rule_polynomial(lhs, rhs)
            item = _orient_relation(relation, order)
            if item is None:
                changed = True
                continue
            new_lhs, new_rhs = item
            if new_lhs != lhs or new_rhs != rhs:
                changed = True
            if new_lhs in oriented:
                combined = add(
                    _rule_polynomial(new_lhs, oriented[new_lhs]),
                    _rule_polynomial(new_lhs, new_rhs),
                    -1,
                )
                item = _orient_relation(combined, order)
                changed = True
                if item is None:
                    oriented.pop(new_lhs, None)
                    continue
                new_lhs, new_rhs = item
            oriented[new_lhs] = new_rhs
        kept = {}
        for lhs, rhs in oriented.items():
            if _lhs_reducible_by_other(lhs, oriented):
                changed = True
                continue
            kept[lhs] = rhs
        reduced = {}
        rewriter = Rewriter(kept)
        for lhs, rhs in kept.items():
            reduced_rhs = rewriter.reduce(rhs).terms
            if reduced_rhs != rhs:
                changed = True
            reduced[lhs] = reduced_rhs
        current = reduced
    return current


def _critical_polynomial(rewriter, kind, left, right, text):
    if kind == "overlap":
        suffix = text[len(left) :]
        prefix = text[: len(text) - len(right)]
        left_poly = _dict_mul(rewriter.rules[left], {suffix: Fraction(1)})
        right_poly = _dict_mul({prefix: Fraction(1)}, rewriter.rules[right])
    else:
        i = left.find(right)
        left_poly = rewriter.rules[left]
        right_poly = _dict_mul(
            _dict_mul({left[:i]: Fraction(1)}, rewriter.rules[right]),
            {left[i + len(right) :]: Fraction(1)},
        )
    left_n = rewriter.reduce(left_poly)
    right_n = rewriter.reduce(right_poly)
    return add(left_n, right_n, -1)


def complete(rules, alphabet, order=None, max_rules=200, max_iterations=1000):
    """Knuth–Bendix completion of a noncommutative rewriting system.

    Unresolved overlap and inclusion ambiguities contribute the difference of
    the two reduced branches. Each nonzero difference is oriented by its
    leading word in ``order``, with leading coefficient scaled to 1. Rules
    are interreduced: a left-hand side that contains another left-hand side
    is dropped, and right-hand sides are reduced. Completion need not
    terminate, so the search stops with ``status="limit"`` when ``max_rules``
    or ``max_iterations`` is reached.

    Coefficients must be rational. Symbolic coefficients raise ``TypeError``.

    Parameters
    ----------
    rules : dict of str to NCPoly or dict, or Rewriter
        Input rewriting rules.
    alphabet : str
        Generators, one character each.
    order : MonomialOrder, optional
        Admissible order. Default is :func:`deglex` of ``alphabet``.
    max_rules : int, optional
        Maximum number of rules. Default 200.
    max_iterations : int, optional
        Maximum number of completion loops. Default 1000.

    Returns
    -------
    CompletionResult
        ``status`` is ``"confluent"`` or ``"limit"``. When the status is
        ``"confluent"``, :meth:`Rewriter.check_confluence` succeeds.

    Examples
    --------
    >>> from ncalg import complete, diamond_failure
    >>> result = complete(diamond_failure().rewriter.rules, "xyz")
    >>> result.status
    'confluent'
    >>> sorted(result.rewriter.rules)
    ['x', 'yz']
    """
    if isinstance(rules, Rewriter):
        rules = rules.rules
    if order is None:
        order = deglex(alphabet)
    current = _require_rational_rules(rules)
    input_lhs = set(current)
    current = _interreduce(current, order)
    added_history = []
    iterations = 0
    status = "limit"
    while iterations < max_iterations:
        iterations += 1
        if len(current) > max_rules:
            status = "limit"
            break
        rewriter = Rewriter(current)
        ok, _failures, _count = rewriter.check_confluence()
        if ok:
            status = "confluent"
            break
        new_relations = []
        for kind, left, right, text, _pre, _suf in rewriter.ambiguities():
            if left not in rewriter.rules or right not in rewriter.rules:
                continue
            difference = rewriter.reduce(
                _critical_polynomial(rewriter, kind, left, right, text)
            )
            if difference:
                new_relations.append(difference)
        if not new_relations:
            # Ambiguities failed to resolve, but every difference reduced to
            # zero after a fresh reduction. Rebuild and re-check.
            current = _interreduce(current, order)
            rewriter = Rewriter(current)
            ok, _failures, _count = rewriter.check_confluence()
            status = "confluent" if ok else "limit"
            break
        progressed = False
        for relation in new_relations:
            reduced = Rewriter(current).reduce(relation)
            oriented = _orient_relation(reduced, order)
            if oriented is None:
                continue
            lhs, rhs = oriented
            if lhs in current and current[lhs] == rhs:
                continue
            current[lhs] = rhs
            added_history.append((lhs, NCPoly(rhs)))
            progressed = True
            if len(current) > max_rules:
                break
        current = _interreduce(current, order)
        if not progressed:
            status = "limit"
            break
        if len(current) > max_rules:
            status = "limit"
            break
    else:
        rewriter = Rewriter(current)
        ok, _failures, _count = rewriter.check_confluence()
        status = "confluent" if ok else "limit"

    rewriter = Rewriter(current)
    if status != "confluent":
        ok, _failures, _count = rewriter.check_confluence()
        if ok:
            status = "confluent"
    added = []
    for lhs, rhs in rewriter.rules.items():
        if lhs not in input_lhs:
            added.append((lhs, NCPoly(rhs)))
    return CompletionResult(rewriter, order, added, iterations, status)


def solve_nullspace(rows, ncols):
    """Right nullspace of a rational matrix, by Gaussian elimination.

    Symbolic matrix entries are not supported. Pass rational values, or
    specialize parameters before calling this function.

    Parameters
    ----------
    rows : sequence of sequence of rational
        Matrix stored by rows. Each row must have length ``ncols``.
        Entries must convert to ``Fraction``. A symbolic entry raises
        ``TypeError``.
    ncols : int
        Number of columns.

    Returns
    -------
    list of list of Fraction
        One vector for each free variable. The free coordinate is 1 and each
        pivot coordinate is the solved value.

    Raises
    ------
    TypeError
        If any entry is symbolic or otherwise not rational.
    """
    matrix = [[_as_matrix_entry(v) for v in row] for row in rows]
    pivots = []
    row_index = 0
    for col in range(ncols):
        pivot = next((i for i in range(row_index, len(matrix)) if matrix[i][col] != 0), None)
        if pivot is None:
            continue
        matrix[row_index], matrix[pivot] = matrix[pivot], matrix[row_index]
        scale = matrix[row_index][col]
        matrix[row_index] = [v / scale for v in matrix[row_index]]
        for i in range(len(matrix)):
            if i != row_index and matrix[i][col] != 0:
                factor = matrix[i][col]
                matrix[i] = [a - factor * b for a, b in zip(matrix[i], matrix[row_index])]
        pivots.append(col)
        row_index += 1
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for free_col in free:
        vec = [Fraction(0)] * ncols
        vec[free_col] = Fraction(1)
        for i, col in enumerate(pivots):
            vec[col] = -matrix[i][free_col]
        basis.append(vec)
    return basis


def centralizer(algebra, maxlen, generators):
    """Basis of normal polynomials of length at most ``maxlen`` commuting with each generator.

    The linear algebra is rational. If a reduced commutator has a symbolic
    coefficient, ``TypeError`` is raised. Specialize parameters first.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient in which commutators are reduced.
    maxlen : int
        Maximum word length of the unknown polynomial.
    generators : sequence of str
        Letters the unknown must commute with.

    Returns
    -------
    words : list of str
        Normal words of length at most ``maxlen``, in column order.
    vectors : list of list of Fraction
        Nullspace basis. A vector ``(c_w)`` is the element ``sum c_w w``.

    Raises
    ------
    TypeError
        If a reduced commutator has a symbolic coefficient.
    """
    basis = algebra.normal_words(maxlen)
    columns = []
    for text in basis:
        columns.append([algebra.commutator(word(gen), word(text)) for gen in generators])
    output_words = sorted({key for col in columns for poly in col for key in poly})
    rows = []
    for key in output_words:
        for gen_index in range(len(generators)):
            rows.append([col[gen_index].get(key, 0) for col in columns])
    if not rows:
        rows = [[0] * len(basis)]
    try:
        return basis, solve_nullspace(rows, len(basis))
    except TypeError as exc:
        raise TypeError(
            "centralizer requires rational coefficients in the reduced "
            "commutators; specialize symbolic parameters first"
        ) from exc


def count_normal_by_length(algebra, maxlen):
    """Number of irreducible words of each length from 0 through ``maxlen``.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient whose normal words are counted.
    maxlen : int
        Maximum length.

    Returns
    -------
    list of int
        ``counts[L]`` is the number of normal words of length ``L``.
        For the Weyl algebra on four generators this is ``binom(L + 3, 3)``.
    """
    words = algebra.normal_words(maxlen)
    return [sum(1 for w in words if len(w) == length) for length in range(maxlen + 1)]
