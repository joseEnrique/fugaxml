# Checkpoints that survive failures

A service that learns for weeks stops many times: a deploy, a crash, a
node that goes away. This page shows what a checkpoint of a session
guarantees, how to check one, and how to keep two workers from writing
the same one.

## A checkpoint is replaced in one step

```python
from fugaxml.classifier import HoeffdingTree
from fugaxml.evaluation import DelayedLabels
from fugaxml.stream.generator import SEA

stream = SEA()
session = DelayedLabels(HoeffdingTree(stream.get_schema()), stream.get_schema(), max_pending=1_000)
for row in range(2_000):
    instance = stream.next_instance()
    session.predict(row, instance)
    if row >= 100:
        session.label(row - 100, instance.y_index if row % 2 else 1 - instance.y_index)
    if row in (999, 1999):
        session.save_checkpoint("state", position={"row": row + 1})

import os

print(sorted(os.listdir(".")))
print(sorted(os.listdir("state")))
```

<!-- output -->
```text
['state', 'state.old']
['MANIFEST.json', 'learner.ckpt', 'session.pkl']
```

`save_checkpoint` writes the new checkpoint in a folder of its own, asks
the system to put every file and the folder on the disk, and only then
renames it into place. A process killed at any moment leaves `state`
either as it was or complete, never half written. The checkpoint that was
there before is kept as `state.old`; pass `keep_previous=False` to use
half the disk and do without it.

`MANIFEST.json` lists every file of the checkpoint with its size and a
hash of its content, the version that wrote it and when.

## Check a checkpoint without loading it

```python
from fugaxml.checkpoints import verify

info = verify("state")
print(info["kind"], "format", info["format"], "written by", info["fugaxml"], "-", info["files"], "files,", "manifest:", info["manifest"])
print("previous checkpoint usable:", "error" not in info["previous"])
```

<!-- output -->
```text
DelayedLabels format 2 written by 1.0.0 - 3 files, manifest: True
previous checkpoint usable: True
```

From a shell, for one or several folders (exit code 1 if any cannot be
used):

```bash
$ python -m fugaxml.checkpoints state/partition-0
state/partition-0: ok - DelayedLabels format 2, written by fugaxml 1.0.0, 3 files, 24845 bytes, owner 2, checked against its manifest; previous: ok
```

## A damaged checkpoint: the previous one is used

A disk that fails or a copy that was cut can leave a file that is not what
was written. Here one byte of the saved session is changed:

```python
import warnings

from fugaxml.checkpoints import CheckpointDamaged

with open("state/session.pkl", "r+b") as file:
    file.seek(200)
    byte = file.read(1)
    file.seek(200)
    file.write(bytes([byte[0] ^ 1]))

try:
    verify("state")
except CheckpointDamaged as damage:
    print("verify:", damage)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    restored = DelayedLabels.from_checkpoint("state")
print("restored position:", restored.position)
print("recovered:", restored.recovered)
print("warning:", caught[0].category.__name__)
```

<!-- output -->
```text
verify: state is damaged or incomplete: session.pkl is not as it was written
restored position: {'row': 1000}
recovered: state is damaged or incomplete: session.pkl is not as it was written
warning: RuntimeWarning
```

The session that comes back is the one of the previous checkpoint:
continue from `restored.position`, which is older, and read again what
came after it. `restored.recovered` says why (it is `None` after a normal
restore), so that a service can count it and alert. If the previous
checkpoint is damaged too, `CheckpointDamaged` is raised: the choice
between stopping and starting again from the source is yours.

A checkpoint that is whole but cannot be read by this version (a newer
format, or not a session) raises `CheckpointError` and the previous one is
**not** used in its place: that is a mistake to fix, not damage to work
around.

## Two workers, one checkpoint

When work moves from one worker to another (a Kafka rebalance, a failover),
the old worker may not know yet, and write its checkpoint over the new
worker's. `claim` gives each owner a number higher than every earlier
one, and a checkpoint saved with a number that is no longer the highest is
refused:

```python
from fugaxml.checkpoints import StaleOwner, claim

first = claim("state")                    # worker A takes the partition
second = claim("state")                   # later, worker B takes it; A has not noticed
restored.save_checkpoint("state", position=restored.position, owner=second)
try:
    session.save_checkpoint("state", position={"row": 2000}, owner=first)
except StaleOwner as stale:
    print(first, second, "refused:", stale)
print("the checkpoint is B's:", verify("state")["owner"] == second)
```

<!-- output -->
```text
1 2 refused: state was claimed by owner 2 after this one (1): nothing was written
the checkpoint is B's: True
```

The numbers are files created in `state.owner/`, each with a system call
that fails if the file exists, so two workers on two machines that share
the folder cannot get the same number. This needs a file system where that
call is atomic for every client: a local disk, and network file systems
that implement exclusive creation (NFS from version 3, CephFS). Object
stores mounted as a folder (S3 through FUSE) do not give that guarantee.
It was tested here on a local folder shared by containers, not on NFS.

The check closes the door for a worker that is slow to notice, which is
the common case. It is not a lock: a worker that passes the check and is
then frozen for a long time exactly before the final rename can still put
its checkpoint in place. Because a checkpoint holds its own position, the
worst outcome of that is work done again, not a state that disagrees with
its position.

## Versions

- A checkpoint written by an earlier version is read: the tests restore a
  session saved by 0.8.0 and compare its predictions with the ones 0.8.0
  gives. It has no manifest, so it is not checked for damage;
  `verify(...)["manifest"]` is `False` for it. The first checkpoint the new
  version saves has one.
- An earlier version refuses a checkpoint of a newer one by its number,
  before restoring anything: 0.8.0 says `checkpoint format 2 (written by
  fugaxml 1.0.0) is newer than this version reads (1)`. To go back to an
  earlier version, keep its last checkpoint.
- Model files (`model.save(path)`) are also written to a temporary file
  and renamed: a crash while saving leaves the previous file.

## What it costs

Saving a session of a pipeline with a Hoeffding tree and 5,000 readings
waiting takes 36 ms (30 ms in 0.8.0, which did not flush to the disk);
with 500 waiting, 7 ms (2 ms in 0.8.0). The measurements are in the
[report](../reports/2026-12-28-production-reliability.md).
