"""Saving a running object into a directory and restoring it.

The directory holds `<name>.pkl` (a dict with a format number, the kind of
object and its state) and one file or folder per learner, written by the
learner's own `save_checkpoint(path)`, else its `save(path)` (when its class
has the matching `from_checkpoint` or `load`), else pickle.
A checkpoint replaces the previous one in one step, so a process stopped
while saving leaves the previous checkpoint intact.

The files hold pickled objects: unpickling runs code, so load only
checkpoints that you wrote or trust.
"""
from __future__ import annotations

import os
import pickle
import shutil
from contextlib import contextmanager


def save_learner(learner, path: str, name: str = "the learner") -> dict:
    """Saves `learner` at `path`; returns what `load_learner` needs."""
    # its own format only if its class can also read it back from the path
    how = next((save for save, load in (("save_checkpoint", "from_checkpoint"), ("save", "load"))
                if callable(getattr(learner, save, None)) and callable(getattr(type(learner), load, None))), "pickle")
    try:
        if how == "pickle":
            with open(path, "wb") as f:
                pickle.dump(learner, f)
        else:
            getattr(learner, how)(path)
    except Exception as error:
        raise ValueError(f"{name} cannot be saved ({error!r}); give it save_checkpoint(path) or make it picklable") from error
    return {"how": how, "class": type(learner)}


def load_learner(saved: dict, path: str, name: str = "the learner"):
    """The learner saved by `save_learner`."""
    try:
        if saved["how"] == "pickle":
            with open(path, "rb") as f:
                return pickle.load(f)
        return getattr(saved["class"], "from_checkpoint" if saved["how"] == "save_checkpoint" else "load")(path)
    except (pickle.UnpicklingError, EOFError) as error:
        raise ValueError(f"{path} is damaged or incomplete ({error})") from error
    except TypeError as error:
        raise ValueError(f"{name} needs more than its file to be restored ({error}); pass it, or a function that restores it") from error


def check_schema(learner, schema, name: str = "the learner") -> None:
    """Raises `ValueError` when `learner` was built for other data than `schema` describes: restoring a
    session around it would fail later, at the first label, with the observations in hand lost."""
    own = getattr(learner, "schema", None)
    try:
        ours, theirs = (
            (s.get_num_attributes(), s.is_regression(), s.is_multilabel(),
             s.get_num_labels() if s.is_multilabel() else 0 if s.is_regression() else s.get_num_classes())
            for s in (schema, own))
    except AttributeError:  # a learner of your own without a schema: nothing to compare
        return
    if ours != theirs:
        what = lambda s: f"{s[0]} features, " + ("a number" if s[1] else f"{s[3]} {'labels' if s[2] else 'classes'}")  # noqa: E731
        raise ValueError(f"{name} was built for {what(theirs)}; the session is of {what(ours)}")


@contextmanager
def replacing(directory):
    """Yields a new folder to write the checkpoint into; when the block ends
    without error it takes the place of `directory` (the previous content is
    removed), otherwise it is discarded and `directory` is as it was."""
    directory = os.fspath(directory).rstrip("/\\")
    new, old = directory + ".new", directory + ".old"
    for leftover in (new, old):
        shutil.rmtree(leftover, ignore_errors=True)
    os.makedirs(new)
    try:
        yield new
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    if os.path.exists(directory):
        os.rename(directory, old)
    os.rename(new, directory)
    shutil.rmtree(old, ignore_errors=True)


def write_state(directory: str, name: str, kind: str, format: int, state: dict) -> None:
    from . import __version__

    with open(os.path.join(directory, name + ".pkl"), "wb") as f:
        pickle.dump({"format": format, "kind": kind, "fugaxml": __version__, **state}, f)


def read_state(directory, name: str, kind: str, format: int) -> dict:
    """The state written by `write_state`, after checking that it is of this kind and that this version can read it."""
    path = os.path.join(directory, name + ".pkl")
    if not os.path.exists(path) and os.path.isdir(os.fspath(directory).rstrip("/\\") + ".old"):
        directory = os.fspath(directory).rstrip("/\\") + ".old"  # stopped between the two renames of `replacing`
        path = os.path.join(directory, name + ".pkl")
    try:
        with open(path, "rb") as f:
            state = pickle.load(f)
    except (pickle.UnpicklingError, EOFError) as error:
        raise ValueError(f"{path} is damaged or incomplete ({error})") from error
    if not isinstance(state, dict) or state.get("kind") != kind or not isinstance(state.get("format"), int):
        raise ValueError(f"not a {kind} checkpoint")
    if state["format"] > format:
        raise ValueError(f"checkpoint format {state['format']} (written by fugaxml {state.get('fugaxml')}) is newer than this version reads ({format})")
    return {**state, "directory": directory}
