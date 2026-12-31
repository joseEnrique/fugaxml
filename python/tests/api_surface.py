"""The public API as data: every public name of every public module, with the parameters it takes.

    python python/tests/api_surface.py write    # after adding to the API: rewrites data/api_surface.json
    python python/tests/api_surface.py          # what the installed package breaks of the recorded API
    python python/tests/api_surface.py reference   # rewrites docs/api/ from the docstrings

`test_api_stable.py` runs the comparison. Adding a name, a method or an optional parameter is
compatible and is not reported; removing or renaming one, changing a default, or adding a parameter
without a default is a break (docs/stability.md says when those are allowed).
"""
import importlib
import inspect
import json
import os
import re
import sys

MODULES = ["fugaxml", "fugaxml.core", "fugaxml.stream", "fugaxml.classifier", "fugaxml.regressor", "fugaxml.anomaly", "fugaxml.cluster",
           "fugaxml.multilabel", "fugaxml.preprocessing", "fugaxml.evaluation", "fugaxml.drift", "fugaxml.drift.detectors",
           "fugaxml.drift.data_drift", "fugaxml.automl", "fugaxml.alerts", "fugaxml.checkpoints", "fugaxml.adapters", "fugaxml.deep",
           "fugaxml.foundation", "fugaxml.stream.generator", "fugaxml.stream.drift", "fugaxml.evaluation.results",
           "fugaxml.evaluation.visualization", "fugaxml.foundation.adapters", "fugaxml.foundation.automl",
           "fugaxml.foundation.continual", "fugaxml.foundation.forecasting", "fugaxml.foundation.loaders",
           "fugaxml.foundation.replay", "fugaxml.foundation.tabular"]
RECORD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "api_surface.json")


def parameters(obj):
    """[name, kind, default] of each parameter; None where Python cannot see the signature (some native methods)."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    out = []
    for p in signature.parameters.values():
        if p.name in ("self", "cls"):
            continue
        simple = p.default is None or isinstance(p.default, (bool, int, float, str))
        default = "required" if p.default is p.empty else repr(p.default) if simple else "object"
        out.append([p.name, p.kind.name, default])
    return out


def names(module):
    if hasattr(module, "__all__"):
        return [n for n in module.__all__ if not n.startswith("_")]
    own = lambda o: (inspect.isclass(o) or inspect.isroutine(o)) and (getattr(o, "__module__", "") or "").startswith("fugaxml")
    return [n for n, o in vars(module).items() if not n.startswith("_") and own(o)]


def surface():
    out = {}
    for name in MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:        # an optional dependency (PyTorch) is not installed: that module is not compared
            continue
        entries = {}
        for n in sorted(names(module)):
            obj = getattr(module, n)
            if inspect.isclass(obj):
                # methods of this package only: what a base class of Python or PyTorch has changes with their versions
                foreign = [b for b in obj.__mro__ if not (b.__module__ or "").startswith("fugaxml")]
                methods = {m: parameters(o) for m, o in inspect.getmembers(obj, callable)
                           if not m.startswith("_") and not any(hasattr(b, m) for b in foreign)}
                entries[n] = {"kind": "class", "parameters": parameters(obj), "methods": methods}
            elif callable(obj):
                entries[n] = {"kind": "function", "parameters": parameters(obj)}
            else:
                entries[n] = {"kind": "value"}
        out[name] = entries
    return out


def broken_parameters(where, old, new):
    if old is None or new is None:
        return []
    now, out = {p[0]: p for p in new}, []
    for name, kind, default in old:
        if name not in now:
            out.append(f"{where}: parameter {name} is gone")
        elif now[name][1] != kind:
            out.append(f"{where}: parameter {name} was {kind}, is {now[name][1]}")
        elif now[name][2] != default:
            out.append(f"{where}: default of {name} was {default}, is {now[name][2]}")
    positional = lambda ps: [p[0] for p in ps if p[1] in ("POSITIONAL_ONLY", "POSITIONAL_OR_KEYWORD")]
    if not out and positional(new)[:len(positional(old))] != positional(old):
        out.append(f"{where}: positional parameters were {positional(old)}, are {positional(new)}")
    out += [f"{where}: new parameter {p[0]} has no default" for p in new if p[0] not in {q[0] for q in old} and p[2] == "required"
            and p[1] not in ("VAR_POSITIONAL", "VAR_KEYWORD")]
    return out


def breaks(recorded, current):
    out = []
    for module, entries in recorded.items():
        if module not in current:
            continue
        for name, old in entries.items():
            new = current[module].get(name)
            if new is None:
                out.append(f"{module}.{name} is gone")
                continue
            if new["kind"] != old["kind"]:
                out.append(f"{module}.{name} was a {old['kind']}, is a {new['kind']}")
                continue
            out += broken_parameters(f"{module}.{name}", old.get("parameters"), new.get("parameters"))
            for method, ps in old.get("methods", {}).items():
                if method not in new["methods"]:
                    out.append(f"{module}.{name}.{method} is gone")
                else:
                    out += broken_parameters(f"{module}.{name}.{method}", ps, new["methods"][method])
    return out


API = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "api")


def signature(obj):
    try:
        text = str(inspect.signature(obj)).replace("(self, ", "(").replace("(self)", "()")
        return re.sub(r"(: |-> )'([^']*)'", r"\1\2", text)    # annotations kept as text lose their quotes
    except (TypeError, ValueError):     # a native method without a text signature
        return "(...)"


def reference():
    """{file name: text} of the reference pages: one per module, every name with its signature and docstring."""
    pages, written = {}, {}
    current = surface()
    for module in sorted(current, key=lambda m: (m == "fugaxml", m)):   # the top-level package last: it repeats names of the others
        lines, also = [f"# `{module}`", "", (inspect.getdoc(importlib.import_module(module)) or "").split("\n\n")[0], ""], []
        for name, entry in current[module].items():
            obj = getattr(importlib.import_module(module), name)
            if entry["kind"] == "value":
                shown = f"a dict with the keys {sorted(obj)}" if isinstance(obj, dict) else f"`{obj!r}`"[:200]   # no addresses
                lines += [f"## `{name}`", "", f"A value: {shown}.", ""]
                continue
            if id(obj) in written:
                also.append(f"[`{name}`]({written[id(obj)]}.md#{name.lower()})")
                continue
            written[id(obj)] = module
            lines += [f"## `{name}`", "", "```python", f"{name}{signature(obj)}", "```", "", inspect.getdoc(obj) or "", ""]
            methods = entry.get("methods", {})
            if methods:
                lines += ["| Method | What it does |", "|---|---|"]
                for m in methods:
                    doc = (inspect.getdoc(getattr(obj, m)) or "").split("\n\n")[0].replace("\n", " ").replace("|", "\\|")
                    lines.append(f"| `{m}{signature(getattr(obj, m))}`".replace("|", "\\|").replace("\\| `", "| `", 1) + f" | {doc} |")
                lines.append("")
        if also:
            lines += ["## Names documented in their own module", "", ", ".join(also), ""]
        pages[module + ".md"] = "\n".join(lines)
    index = ["# Python API reference", "", "Every public name of every public module, written from the docstrings of the installed package by",
             "`python python/tests/api_surface.py reference`. [The stability policy](../stability.md) says what is promised about them.", "",
             "| Module | Names |", "|---|---:|"] + [f"| [`{m}`]({m}.md) | {len(current[m])} |" for m in sorted(current)]
    pages["README.md"] = "\n".join(index) + "\n"
    return pages


if __name__ == "__main__":
    if sys.argv[1:] == ["reference"]:
        os.makedirs(API, exist_ok=True)
        for name, text in reference().items():
            with open(os.path.join(API, name), "w", encoding="utf-8") as f:
                f.write(text)
    elif sys.argv[1:] == ["write"]:
        current = surface()
        with open(RECORD, "w") as f:
            json.dump(current, f, indent=1, sort_keys=True)
        print({m: len(e) for m, e in current.items()})
    else:
        found = breaks(json.load(open(RECORD)), surface())
        print("\n".join(found) or "no breaks")
        sys.exit(bool(found))
