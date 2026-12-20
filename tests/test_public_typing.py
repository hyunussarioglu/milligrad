"""Public annotations should resolve at runtime as well as in type checkers."""

import inspect
from typing import get_type_hints

import stdgrad as sg


def check_signature(function):
    hints = get_type_hints(inspect.unwrap(function))
    arguments = set(inspect.signature(function).parameters) - {"self", "cls"}
    missing = (arguments | {"return"}) - hints.keys()
    assert not missing, f"{function.__qualname__} lacks annotations for {sorted(missing)}"


def test_public_signatures_have_resolvable_annotations():
    special = {"__init__", "__call__", "__iter__", "__getitem__", "__len__", "__enter__", "__exit__"}
    for name in sg.__all__:
        obj = getattr(sg, name)
        if not inspect.isclass(obj):
            check_signature(obj)
            continue
        for key in vars(obj):
            if key.startswith("_") and key not in special:
                continue
            member = getattr(obj, key)
            if isinstance(member, property):
                member = member.fget
            if callable(member):
                check_signature(member)
