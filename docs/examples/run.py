"""Runs the code of the example pages and writes what each block prints.

    python docs/examples/run.py            # every page, outputs rewritten
    python docs/examples/run.py page.md    # one page

Each page is run from top to bottom in one namespace, in a temporary
folder. What a ```python block prints is written right after it, between
`<!-- output -->` and the end of the following ```text block. A block that
follows a `<!-- skip -->` line is shown but not run.
"""
import contextlib
import io
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def run(path: str) -> str:
    """The text of the page with fresh outputs; raises if a block fails."""
    lines = open(path, encoding="utf-8").read().split("\n")
    out, namespace, i = [], {"__name__": "__main__"}, 0
    start = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            while i < len(lines):
                line = lines[i]
                out.append(line)
                i += 1
                if line.strip() != "```python" or (len(out) > 1 and out[-2].strip() == "<!-- skip -->"):
                    continue
                first = i
                while lines[i].strip() != "```":
                    out.append(lines[i])
                    i += 1
                out.append(lines[i])
                i += 1
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    try:
                        exec(compile("\n".join(lines[first:i - 1]), f"{os.path.basename(path)}:{first + 1}", "exec"), namespace)
                    except Exception as error:
                        raise RuntimeError(f"{os.path.basename(path)}, block at line {first}: {error!r}") from error
                # Drop the output that was there.
                j = i
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and lines[j].strip() == "<!-- output -->":
                    j += 2
                    while lines[j].strip() != "```":
                        j += 1
                    i = j + 1
                text = "\n".join(l.rstrip() for l in printed.getvalue().rstrip().split("\n"))
                if text:
                    out += ["", "<!-- output -->", "```text", text, "```"]
        finally:
            os.chdir(start)
    return "\n".join(out)


def pages():
    return sorted(os.path.join(HERE, name) for name in os.listdir(HERE) if name.endswith(".md"))


if __name__ == "__main__":
    for path in [os.path.join(HERE, a) for a in sys.argv[1:]] or pages():
        text = run(path)
        open(path, "w", encoding="utf-8").write(text)
        print("ran", os.path.basename(path))
