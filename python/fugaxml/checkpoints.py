"""Checkpoints that several workers share: owners, and checking what is on disk.

    owner = claim(directory)                       # when this worker takes the partition
    session.save_checkpoint(directory, position, owner=owner)

A worker that lost its partition without noticing still holds its old
number: its next `save_checkpoint` raises `StaleOwner` and writes nothing.

    python -m fugaxml.checkpoints state/partition-0 state/partition-1

prints what each checkpoint is and whether its files match their manifest;
the exit status is 1 if one cannot be used.
"""
from __future__ import annotations

import os
import pickle
import sys

from ._checkpoint import CheckpointDamaged, CheckpointError, StaleOwner, _owners, claim, manifest

__all__ = ["CheckpointDamaged", "CheckpointError", "StaleOwner", "claim", "verify"]


def verify(directory) -> dict:
    """What the checkpoint in `directory` is, without restoring it: `kind`,
    `format`, `fugaxml` (the version that wrote it), `written` (seconds
    since 1970, None before 0.9), `owner`, `claimed` (the highest owner
    number given out), `files`, `bytes`, and `previous` (the same for
    `<directory>.old`, or None). Raises `CheckpointDamaged` when the files
    do not match their manifest.

    The state file is unpickled to read its header: verify only
    checkpoints you trust."""
    directory = os.fspath(directory).rstrip("/\\")
    written = manifest(directory) or {}
    states = [name for name in sorted(os.listdir(directory)) if name.endswith(".pkl")]
    if not states:
        raise CheckpointDamaged(f"{directory} has no state file")
    try:
        with open(os.path.join(directory, states[0]), "rb") as f:
            state = pickle.load(f)
    except (pickle.UnpicklingError, EOFError) as error:
        raise CheckpointDamaged(f"{os.path.join(directory, states[0])} is damaged or incomplete ({error})") from error
    sizes = [os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(directory) for name in names]
    claimed = _owners(directory)
    previous = None
    if os.path.isdir(directory + ".old"):
        try:
            previous = verify(directory + ".old")
        except CheckpointError as error:
            previous = {"error": str(error)}
    return {"kind": state.get("kind"), "format": state.get("format"), "fugaxml": state.get("fugaxml"), "written": written.get("written"),
            "owner": written.get("owner"), "claimed": claimed[-1] if claimed else None, "files": len(sizes), "bytes": sum(sizes),
            "manifest": bool(written), "previous": previous}


if __name__ == "__main__":
    failed = False
    for directory in sys.argv[1:]:
        try:
            info = verify(directory)
            print(f"{directory}: ok - {info['kind']} format {info['format']}, written by fugaxml {info['fugaxml']}, {info['files']} files, "
                  f"{info['bytes']} bytes, owner {info['owner']}, " + ("checked against its manifest" if info["manifest"] else "no manifest (before 0.9)")
                  + ("" if info["previous"] is None else "; previous: " + ("ok" if "error" not in info["previous"] else info["previous"]["error"])))
        except (CheckpointError, OSError) as error:
            failed = True
            print(f"{directory}: cannot be used - {error}")
    sys.exit(1 if failed else 0)
