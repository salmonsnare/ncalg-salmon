"""Command-line interface for reduction, completion, and formatting."""

from __future__ import annotations

import argparse
import json
import sys

import sympy as sp

from ncalg.algebras import heisenberg, laurent, quantum_plane, sl2, toeplitz, weyl_a1
from ncalg.io import latex_poly, parse_poly, to_json
from ncalg.poly import format_poly
from ncalg.rewrite import Rewriter, complete


def _algebra(name, param):
    if name == "weyl":
        return weyl_a1()
    if name == "heisenberg":
        return heisenberg()
    if name == "toeplitz":
        return toeplitz()
    if name == "laurent":
        return laurent()
    if name == "sl2":
        return sl2()
    if name == "quantum-plane":
        q = sp.sympify(param) if param is not None else sp.symbols("q")
        return quantum_plane(q)
    raise ValueError(f"unknown algebra {name!r}")


def _expression(args):
    if args.expr is not None:
        return args.expr
    text = sys.stdin.read().strip()
    if not text:
        raise ValueError("missing expression")
    return text


def main(argv=None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status: 0 on success, 1 on failed confluence or completion,
        and 2 on invalid input.
    """
    parser = argparse.ArgumentParser(prog="ncalg")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("reduce", "confluence"):
        item = sub.add_parser(command)
        item.add_argument("--algebra", required=True)
        item.add_argument("--expr")
        item.add_argument("--param")
    complete_parser = sub.add_parser("complete")
    complete_parser.add_argument("--rules", required=True)
    complete_parser.add_argument("--alphabet", required=True)
    for command in ("latex", "json", "parse"):
        item = sub.add_parser(command)
        item.add_argument("--expr")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        if args.command == "reduce":
            algebra = _algebra(args.algebra, args.param)
            poly = parse_poly(_expression(args))
            print(format_poly(algebra.reduce(poly)))
            return 0
        if args.command == "confluence":
            algebra = _algebra(args.algebra, args.param)
            ok, _failures, _count = algebra.check_confluence()
            print("confluent" if ok else "not confluent")
            return 0 if ok else 1
        if args.command == "complete":
            with open(args.rules, encoding="utf-8") as handle:
                payload = json.load(handle)
            rules = {lhs: rhs for lhs, rhs in payload.items()}
            result = complete(rules, args.alphabet)
            print(result.status)
            return 0 if result.status == "confluent" else 1
        text = _expression(args)
        poly = parse_poly(text)
        if args.command == "latex":
            print(latex_poly(poly))
        elif args.command == "json":
            print(to_json(poly))
        else:
            print(format_poly(poly))
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI reports the input error.
        print(str(exc), file=sys.stderr)
        return 2
