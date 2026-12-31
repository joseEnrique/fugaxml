"""Saving a running object into a directory and restoring it.

The directory holds `<name>.pkl` (a dict with a format number, the kind of
object and its state) and one file or folder per learner, written by the
learner's own `save_checkpoint(path)`, else its `save(path)` (when its class
has the matching `from_checkpoint` or `load`), else pickle.
A checkpoint is written apart, flushed to disk, and takes the place of the
previous one with a rename, so a process or a machine stopped while saving
leaves the previous checkpoint intact. `MANIFEST.json` holds the size and
the hash of every file: a checkpoint that does not match it is refused,
and the previous one, kept as `<directory>.old`, is restored instead.

The files hold pickled objects: unpickling runs code, so load only
checkpoints that you wrote or trust.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import time
import uuid
import warnings
from contextlib import contextmanager


MANIFEST = "MANIFEST.json"


class CheckpointError(ValueError):
    """A checkpoint that cannot be used."""


class CheckpointDamaged(CheckpointError):
    """The files of a checkpoint are missing, cut or changed since they were written."""


class StaleOwner(CheckpointError):
    """Another worker has claimed the checkpoint since this one did: nothing was written."""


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


def _sync(path: str) -> None:
    """Flushes a file or a directory to disk (a directory cannot be opened on Windows: its renames are flushed by the system)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:  # a filesystem that cannot flush a directory
        pass
    finally:
        os.close(fd)


def _files(folder: str) -> dict:
    """`{relative path: [size, hash]}` of every file under `folder`, except the manifest."""
    found = {}
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            relative = os.path.relpath(path, folder).replace(os.sep, "/")
            if relative == MANIFEST:
                continue
            digest = hashlib.blake2b(digest_size=16)
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            found[relative] = [os.path.getsize(path), digest.hexdigest()]
    return found


def _check(content: dict) -> str:
    """The hash of a manifest's own content, so that a change in the manifest is found as one in a file is."""
    return hashlib.blake2b(json.dumps(content, sort_keys=True).encode(), digest_size=16).hexdigest()


def manifest(folder: str):
    """The manifest of the checkpoint in `folder` after checking every file against it; None for a
    checkpoint written before manifests existed. Raises `CheckpointDamaged`."""
    path = os.path.join(folder, MANIFEST)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            written = json.load(f)
        expected = written["files"]
        if written.pop("check") != _check(written):
            raise ValueError("it is not as it was written")
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise CheckpointDamaged(f"{path} is damaged or incomplete ({error!r})") from error
    found = _files(folder)
    for name, entry in expected.items():
        if name not in found:
            raise CheckpointDamaged(f"{folder} is damaged or incomplete: {name} is missing")
        if found[name] != entry:
            raise CheckpointDamaged(f"{folder} is damaged or incomplete: {name} is not as it was written")
    return written


@contextmanager
def writing(path):
    """Yields a file to write; when the block ends without error it is flushed to disk and takes the place
    of `path` in one step. A crash while writing leaves the file that was there."""
    path = os.fspath(path)
    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        with open(temporary, "wb") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


# -- owners ------------------------------------------------------------------------------------------------
def _owners(directory: str) -> list:
    try:
        return sorted(int(name) for name in os.listdir(directory + ".owner") if name.isdigit())
    except FileNotFoundError:
        return []


def claim(directory) -> int:
    """Takes the checkpoint at `directory` for this worker and returns its number as owner, higher than
    every one before. A checkpoint saved with `owner=` a lower number is refused from now on.

    Creating a file that must not exist is one step also on a network filesystem, so of two workers that
    claim at once each gets a different number."""
    directory = os.fspath(directory).rstrip("/\\")
    os.makedirs(directory + ".owner", exist_ok=True)
    while True:
        owners = _owners(directory)
        number = owners[-1] + 1 if owners else 1
        try:
            os.close(os.open(os.path.join(directory + ".owner", str(number)), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        # The list read above can be old: other workers may have claimed since and removed the file with
        # this number, and the name was then free again. The highest number is never removed, so a higher
        # one in the folder says that this one was taken late; it is given back and the claim starts again.
        if _owners(directory)[-1] != number:
            try:
                os.remove(os.path.join(directory + ".owner", str(number)))
            except OSError:
                pass
            continue
        _sync(directory + ".owner")
        for older in owners[:-1]:  # the last two are enough to tell who owns it
            try:
                os.remove(os.path.join(directory + ".owner", str(older)))
            except OSError:
                pass
        return number


def check_owner(directory: str, owner) -> None:
    if owner is None:
        return
    owners = _owners(directory)
    if owners and owners[-1] > owner:
        raise StaleOwner(f"{directory} was claimed by owner {owners[-1]} after this one ({owner}): nothing was written")


# -- writing and reading -----------------------------------------------------------------------------------
@contextmanager
def replacing(directory, owner=None, keep_previous: bool = True):
    """Yields a new folder to write the checkpoint into; when the block ends
    without error its files are flushed to disk and it takes the place of
    `directory`, otherwise it is discarded and `directory` is as it was.
    The checkpoint that was there stays as `<directory>.old` (removed with
    `keep_previous=False`). With `owner` (from `claim`), nothing is written
    if a later owner has claimed the directory."""
    directory = os.fspath(directory).rstrip("/\\")
    check_owner(directory, owner)
    new, old = f"{directory}.new-{uuid.uuid4().hex[:12]}", directory + ".old"
    parent = os.path.dirname(os.path.abspath(directory))
    for name in os.listdir(parent) if os.path.isdir(parent) else ():  # what a writer that died left behind
        leftover = os.path.join(parent, name)
        if name.startswith(os.path.basename(directory) + ".new") and time.time() - os.path.getmtime(leftover) > 3600:
            shutil.rmtree(leftover, ignore_errors=True)
    os.makedirs(new)
    try:
        yield new
        from . import __version__

        files = _files(new)
        with open(os.path.join(new, MANIFEST), "w", encoding="utf-8") as f:
            content = {"fugaxml": __version__, "written": time.time(), "owner": owner, "files": files}
            json.dump({**content, "check": _check(content)}, f, indent=1)
        for root, folders, names in os.walk(new):
            for name in names + folders:
                _sync(os.path.join(root, name))
        _sync(new)
        check_owner(directory, owner)  # again: writing took time
    except BaseException:
        shutil.rmtree(new, ignore_errors=True)
        raise
    if os.path.exists(directory):
        shutil.rmtree(old, ignore_errors=True)
        os.rename(directory, old)
    os.rename(new, directory)
    _sync(parent)
    if not keep_previous:
        shutil.rmtree(old, ignore_errors=True)


def write_state(directory: str, name: str, kind: str, format: int, state: dict) -> None:
    from . import __version__

    with open(os.path.join(directory, name + ".pkl"), "wb") as f:
        pickle.dump({"format": format, "kind": kind, "fugaxml": __version__, **state}, f)


def _read(directory: str, name: str, kind: str, format: int) -> dict:
    if not os.path.isdir(directory):
        raise CheckpointDamaged(f"{directory} is missing")
    written = manifest(directory)
    path = os.path.join(directory, name + ".pkl")
    try:
        with open(path, "rb") as f:
            state = pickle.load(f)
    except FileNotFoundError as error:
        raise CheckpointDamaged(f"{path} is missing") from error
    except (pickle.UnpicklingError, EOFError) as error:
        raise CheckpointDamaged(f"{path} is damaged or incomplete ({error})") from error
    if not isinstance(state, dict) or state.get("kind") != kind or not isinstance(state.get("format"), int):
        raise CheckpointError(f"not a {kind} checkpoint")
    if state["format"] > format:
        raise CheckpointError(f"checkpoint format {state['format']} (written by fugaxml {state.get('fugaxml')}) is newer than this version reads ({format})")
    return {**state, "directory": directory, "owner": (written or {}).get("owner")}


def read_state(directory, name: str, kind: str, format: int) -> dict:
    """The state written by `write_state`, after checking the files against their manifest, that it is of
    this kind and that this version can read it. A damaged or missing checkpoint gives way to the previous
    one (`<directory>.old`) with a warning; `recovered` in the result then says why."""
    directory = os.fspath(directory).rstrip("/\\")
    if not os.path.isdir(directory) and not os.path.isdir(directory + ".old"):
        raise FileNotFoundError(f"no checkpoint at {directory}")
    try:
        return {**_read(directory, name, kind, format), "recovered": None}
    except CheckpointDamaged as damage:
        if not os.path.isdir(directory + ".old"):
            raise
        try:
            state = _read(directory + ".old", name, kind, format)
        except CheckpointError as second:
            raise CheckpointDamaged(f"{damage}; the previous checkpoint cannot be used either: {second}") from damage
        if os.path.isdir(directory):  # absent: stopped between the two renames of `replacing`, nothing was damaged
            warnings.warn(f"{damage}: restoring the previous checkpoint, {directory}.old", RuntimeWarning, stacklevel=3)
            return {**state, "recovered": str(damage)}
        return {**state, "recovered": None}
