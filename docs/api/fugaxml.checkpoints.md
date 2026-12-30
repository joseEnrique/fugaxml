# `fugaxml.checkpoints`

Checkpoints that several workers share: owners, and checking what is on disk.

## `CheckpointDamaged`

```python
CheckpointDamaged(...)
```

The files of a checkpoint are missing, cut or changed since they were written.

## `CheckpointError`

```python
CheckpointError(...)
```

A checkpoint that cannot be used.

## `StaleOwner`

```python
StaleOwner(...)
```

Another worker has claimed the checkpoint since this one did: nothing was written.

## `claim`

```python
claim(directory) -> int
```

Takes the checkpoint at `directory` for this worker and returns its number as owner, higher than
every one before. A checkpoint saved with `owner=` a lower number is refused from now on.

Creating a file that must not exist is one step also on a network filesystem, so of two workers that
claim at once each gets a different number.

## `verify`

```python
verify(directory) -> dict
```

What the checkpoint in `directory` is, without restoring it: `kind`,
`format`, `fugaxml` (the version that wrote it), `written` (seconds
since 1970, None before 0.9), `owner`, `claimed` (the highest owner
number given out), `files`, `bytes`, and `previous` (the same for
`<directory>.old`, or None). Raises `CheckpointDamaged` when the files
do not match their manifest.

The state file is unpickled to read its header: verify only
checkpoints you trust.
