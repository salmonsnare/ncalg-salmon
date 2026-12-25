"""Generator alphabets, including multi-character names.

One-character alphabets keep the historical word encoding: a word is the
concatenation of its letters. Multi-character names are interned to private
single characters so rewriting, substitution, and normal-word enumeration
stay unchanged. Public printing, parsing, and JSON restore the display names.
"""

from __future__ import annotations

import re

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_INTERN_START = 0xE000


def _as_names(names):
    if isinstance(names, Alphabet):
        return list(names.names)
    if isinstance(names, str):
        return list(names)
    return [str(name) for name in names]


class Alphabet:
    """Ordered generators of a free algebra.

    Parameters
    ----------
    names : str or sequence of str
        A string is read as one-character generators, matching the historical
        API. A sequence may contain identifiers matching
        ``[A-Za-z][A-Za-z0-9_]*``.

    Examples
    --------
    >>> Alphabet("xd").one_character
    True
    >>> Alphabet(["x1", "d1"]).names
    ('x1', 'd1')
    """

    def __init__(self, names):
        raw = _as_names(names)
        if not raw:
            raise ValueError("alphabet must contain at least one generator")
        cleaned = []
        for name in raw:
            if not isinstance(name, str) or not name:
                raise ValueError(f"generator names must be nonempty strings; got {name!r}")
            if not _NAME.match(name):
                raise ValueError(
                    "generator names must match [A-Za-z][A-Za-z0-9_]*; "
                    f"got {name!r}"
                )
            cleaned.append(name)
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"generator names must be distinct; got {cleaned!r}")
        self.names = tuple(cleaned)
        self.one_character = all(len(name) == 1 for name in self.names)
        if self.one_character:
            self._to_internal = {name: name for name in self.names}
        else:
            if len(self.names) > 0xF8FF - _INTERN_START + 1:
                raise ValueError("too many multi-character generators to intern")
            self._to_internal = {
                name: chr(_INTERN_START + index) for index, name in enumerate(self.names)
            }
        self._to_display = {internal: name for name, internal in self._to_internal.items()}

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        return name in self._to_internal

    def __repr__(self):
        return f"Alphabet({list(self.names)!r})"

    @property
    def internal_alphabet(self) -> str:
        """One-character alphabet used by the rewriting core."""
        return "".join(self._to_internal[name] for name in self.names)

    def intern_name(self, name: str) -> str:
        """Return the internal one-character code of ``name``."""
        try:
            return self._to_internal[name]
        except KeyError as exc:
            raise ValueError(f"unknown generator {name!r}") from exc

    def display_name(self, internal: str) -> str:
        """Return the display name of an internal letter."""
        return self._to_display.get(internal, internal)

    def encode_word(self, text: str) -> str:
        """Encode a display word as an internal one-character word.

        One-character alphabets return ``text`` unchanged. Multi-character
        alphabets tokenise by longest match and reject ambiguous
        concatenations.
        """
        if self.one_character:
            unknown = [ch for ch in text if ch not in self._to_internal]
            if unknown:
                raise ValueError(f"unknown generator {unknown[0]!r}")
            return text
        tokens = tokenize_word(text, self.names)
        return "".join(self._to_internal[token] for token in tokens)

    def decode_word(self, text: str) -> str:
        """Decode an internal word to display names joined by ``*``."""
        if not text:
            return ""
        if self.one_character:
            return text
        return "*".join(self.display_name(ch) for ch in text)

    def encode_poly_terms(self, terms):
        """Encode term keys of a polynomial dictionary."""
        if self.one_character:
            return dict(terms)
        encoded = {}
        for text, coeff in terms.items():
            key = self.encode_word(text) if not _looks_internal(text, self) else text
            encoded[key] = coeff
        return encoded


def _looks_internal(text, alphabet):
    return all(ch in alphabet._to_display for ch in text)


def tokenize_word(text, names):
    """Split ``text`` into generator names.

    Raises
    ------
    ValueError
        If ``text`` is empty and a token is required, if no tokenisation
        exists, or if more than one tokenisation exists.
    """
    names = tuple(names)
    if text == "":
        return []
    # Ambiguous when a proper prefix of one name is itself a name and the
    # unseparated text can be read in two ways, including the explicit
    # case of names ``x`` and ``x1`` with text ``x1``.
    ordered = sorted(names, key=len, reverse=True)

    def splits(rest):
        if rest == "":
            return [[]]
        found = []
        for name in ordered:
            if rest.startswith(name):
                for tail in splits(rest[len(name) :]):
                    found.append([name, *tail])
                    if len(found) > 1:
                        return found
        return found

    options = splits(text)
    if not options:
        raise ValueError(f"cannot tokenise {text!r} with generators {list(names)!r}")
    if len(options) > 1:
        raise ValueError(
            f"ambiguous concatenation {text!r} for generators {list(names)!r}"
        )
    # A name that properly contains another name as a prefix is ambiguous
    # when written without a separator, even if longest match is unique.
    token = options[0]
    if len(token) == 1:
        name = token[0]
        if any(other != name and name.startswith(other) for other in names):
            raise ValueError(
                f"ambiguous concatenation {text!r} for generators {list(names)!r}"
            )
    return token


def coerce_alphabet(alphabet):
    """Return an :class:`Alphabet`, or ``None``."""
    if alphabet is None:
        return None
    if isinstance(alphabet, Alphabet):
        return alphabet
    return Alphabet(alphabet)
