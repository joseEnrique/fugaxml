"""The public API recorded in data/api_surface.json is still there (docs/stability.md)."""
import copy
import importlib
import inspect
import json
import os

import pytest

import api_surface as A


def test_nothing_recorded_is_broken():
    found = A.breaks(json.load(open(A.RECORD)), A.surface())
    assert not found, "\n".join(found) + "\n(an intended addition: python python/tests/api_surface.py write)"


def test_the_comparison_sees_each_kind_of_break():
    old = {"m": {"f": {"kind": "function", "parameters": [["a", "POSITIONAL_OR_KEYWORD", "required"], ["b", "POSITIONAL_OR_KEYWORD", "1"]]},
                 "C": {"kind": "class", "parameters": [], "methods": {"train": [["x", "POSITIONAL_OR_KEYWORD", "required"]]}}}}

    def changed(edit):
        new = copy.deepcopy(old)
        edit(new["m"])
        return A.breaks(old, new)

    assert changed(lambda m: None) == []
    assert changed(lambda m: m["f"]["parameters"].append(["c", "KEYWORD_ONLY", "None"])) == []          # an optional parameter is fine
    assert changed(lambda m: m["C"]["methods"].update(score=[])) == []                                   # so is a new method
    assert changed(lambda m: m.pop("f")) == ["m.f is gone"]
    assert changed(lambda m: m["C"]["methods"].pop("train")) == ["m.C.train is gone"]
    assert changed(lambda m: m["f"]["parameters"].pop()) == ["m.f: parameter b is gone"]
    assert changed(lambda m: m["f"]["parameters"][1].__setitem__(2, "2")) == ["m.f: default of b was 1, is 2"]
    assert changed(lambda m: m["f"]["parameters"].reverse()) == ["m.f: positional parameters were ['a', 'b'], are ['b', 'a']"]
    assert changed(lambda m: m["f"]["parameters"].append(["c", "POSITIONAL_OR_KEYWORD", "required"])) == ["m.f: new parameter c has no default"]
    assert changed(lambda m: m["C"].update(kind="function")) == ["m.C was a class, is a function"]


def test_every_public_name_is_documented():
    """Every recorded class, function and method has a docstring of its own or of the class it comes from."""
    missing = set()
    for module_name, entries in json.load(open(A.RECORD)).items():
        try:
            module = importlib.import_module(module_name)
        except ImportError:        # an optional dependency is not installed, as in A.surface()
            continue
        for name, recorded in entries.items():
            obj = getattr(module, name, None)
            if obj is None or recorded["kind"] == "value":   # a missing name is for the test above; a value has its type's docstring
                continue
            if not (inspect.getdoc(obj) or "").strip():
                missing.add(f"{obj.__module__}.{obj.__qualname__}")
            for method in recorded.get("methods", {}):
                if not (getattr(getattr(obj, method, None), "__doc__", None) or "").strip():
                    owner = next((c for c in obj.__mro__ if method in vars(c)), obj)   # named once, where it is defined
                    missing.add(f"{owner.__module__}.{owner.__qualname__}.{method}")
    assert not missing, f"{len(missing)} public names without a docstring:\n" + "\n".join(sorted(missing))


def test_the_reference_pages_are_those_the_docstrings_give():
    pages = A.reference()
    if len(pages) - 1 < len(A.MODULES):      # an optional dependency is missing here: its pages cannot be made
        pytest.skip("not every module can be imported")
    stale = [name for name, text in pages.items()
             if not os.path.exists(os.path.join(A.API, name)) or open(os.path.join(A.API, name), encoding="utf-8").read() != text]
    assert not stale, f"run `python python/tests/api_surface.py reference`: {stale}"
