"""Ufnarovski graph of a finite monomial presentation."""

from __future__ import annotations

import warnings
from itertools import product


class UfnarovskiGraph:
    """Graph whose paths are normal words.

    Parameters
    ----------
    vertices : list of str
        Normal words of length ``m - 1``, where ``m`` is the longest
        forbidden factor. Length 0 is represented by the empty word when
        every forbidden factor has length 1.
    edges : list of tuple
        Edges ``(source, target, letter)``.
    alphabet : str
        Generators.
    forbidden : list of str
        Leading words of the rewriting rules.
    """

    def __init__(self, vertices, edges, alphabet, forbidden):
        self.vertices = list(vertices)
        self.edges = list(edges)
        self.alphabet = alphabet
        self.forbidden = list(forbidden)
        self._out = {vertex: [] for vertex in self.vertices}
        for source, target, letter in self.edges:
            self._out.setdefault(source, []).append((target, letter))

    def paths(self, length) -> list[str]:
        """Normal words of exactly ``length``, read from graph paths.

        Words shorter than the vertex length are listed directly when they
        are normal.
        """
        vertex_len = len(self.vertices[0]) if self.vertices else 0
        if length < vertex_len:
            return [
                "".join(item)
                for item in product(self.alphabet, repeat=length)
                if _is_normal("".join(item), self.forbidden)
            ]
        found = []
        steps = length - vertex_len

        def walk(vertex, built, remaining):
            if remaining == 0:
                found.append(built)
                return
            for target, letter in self._out.get(vertex, []):
                walk(target, built + letter, remaining - 1)

        for vertex in self.vertices:
            walk(vertex, vertex, steps)
        return found

    def has_cycle(self) -> bool:
        """Return whether the graph contains a directed cycle."""
        return bool(self._cycles())

    def growth_type(self) -> str:
        """Return ``"finite"``, ``"polynomial"``, or ``"exponential"``."""
        cycles = self._cycles()
        if not cycles:
            return "finite"
        if _intersecting_cycles(cycles):
            return "exponential"
        return "polynomial"

    def polynomial_growth_degree(self) -> int | None:
        """Largest number of distinct cycles on one path, or ``None``."""
        if self.growth_type() != "polynomial":
            return None
        cycles = self._cycles()
        return _max_cycles_on_path(self, cycles)

    def _cycles(self):
        cycles = []
        seen_cycles = set()

        def dfs(start, node, stack, onstack):
            for target, _letter in self._out.get(node, []):
                if target == start:
                    cycle = tuple(stack)
                    key = tuple(sorted(cycle))
                    if key not in seen_cycles:
                        seen_cycles.add(key)
                        cycles.append(set(cycle))
                elif target not in onstack and target >= start:
                    onstack.add(target)
                    stack.append(target)
                    dfs(start, target, stack, onstack)
                    stack.pop()
                    onstack.remove(target)

        for vertex in self.vertices:
            dfs(vertex, vertex, [vertex], {vertex})
        # Include self-loops missed when the start is compared by >= .
        return cycles


def _is_normal(text, forbidden):
    return all(factor not in text for factor in forbidden)


def _intersecting_cycles(cycles):
    for i, left in enumerate(cycles):
        for right in cycles[i + 1 :]:
            if left & right:
                return True
    return False


def _max_cycles_on_path(graph, cycles):
    cycle_of = {}
    for index, cycle in enumerate(cycles):
        for vertex in cycle:
            cycle_of.setdefault(vertex, set()).add(index)
    best = 0

    def dfs(node, used, seen_vertices):
        nonlocal best
        best = max(best, len(used))
        for target, _letter in graph._out.get(node, []):
            extra = cycle_of.get(target, set())
            new_used = used | extra
            state = (target, frozenset(new_used))
            if state in seen_vertices:
                continue
            seen_vertices.add(state)
            dfs(target, new_used, seen_vertices)

    for vertex in graph.vertices:
        dfs(vertex, set(cycle_of.get(vertex, ())), set())
    return best


def _leading_words(algebra):
    return list(algebra.rewriter.rules)


def ufnarovski_graph(algebra) -> UfnarovskiGraph:
    """Build the Ufnarovski graph of a quotient algebra.

    The forbidden factors are the left-hand sides of the rewriting rules.
    A warning is issued when ``check_confluence`` fails.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient with a finite rewriting presentation.

    Returns
    -------
    UfnarovskiGraph
    """
    ok, _failures, _count = algebra.check_confluence()
    if not ok:
        warnings.warn(
            "Ufnarovski graph assumes a confluent rewriting system",
            stacklevel=2,
        )
    forbidden = _leading_words(algebra)
    alphabet = algebra.alphabet
    if not forbidden:
        # Free algebra: one vertex per letter, with a loop on every letter
        # from a single root. Use length-1 vertices equal to the letters,
        # plus edges for every continuation. Growth is exponential when
        # there are at least two letters.
        vertices = list(alphabet) or [""]
        edges = []
        for source in vertices:
            for letter in alphabet:
                edges.append((source, letter if vertices != [""] else "", letter))
        if vertices == [""]:
            edges = [("", "", letter) for letter in alphabet]
        return UfnarovskiGraph(vertices, edges, alphabet, forbidden)
    width = max(len(word) for word in forbidden) - 1
    if width < 0:
        width = 0
    vertices = [
        "".join(item)
        for item in product(alphabet, repeat=width)
        if _is_normal("".join(item), forbidden)
    ]
    if width == 0:
        vertices = [""]
    edges = []
    vertex_set = set(vertices)
    for vertex in vertices:
        for letter in alphabet:
            extended = vertex + letter
            if not _is_normal(extended, forbidden):
                continue
            target = extended[-width:] if width else ""
            if target in vertex_set or width == 0:
                edges.append((vertex, target if width else "", letter))
    return UfnarovskiGraph(vertices, edges, alphabet, forbidden)


def normal_words_from_graph(algebra, maxlen) -> list[str]:
    """Normal words of length at most ``maxlen``, via the Ufnarovski graph.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.
    maxlen : int
        Maximum length, inclusive.

    Returns
    -------
    list of str
        Words in the same set as :meth:`QuotientAlgebra.normal_words`.
    """
    graph = ufnarovski_graph(algebra)
    found = []
    for length in range(maxlen + 1):
        found.extend(graph.paths(length))
    # Preserve the historical order: length, then lexicographic order.
    return sorted(set(found), key=lambda text: (len(text), text))
