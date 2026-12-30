"""The public API recorded in data/api_surface.json is still there (docs/stability.md)."""
import copy
import json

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
