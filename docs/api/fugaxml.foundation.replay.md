# `fugaxml.foundation.replay`

Bounded replay buffers for continual learning. Each holds at most
`capacity` `(x, y)` pairs and samples without replacement, reproducibly for
a given seed. A buffer of your own needs `add(x, y)`, `sample(n)`, `clear()`
and `__len__`; if it has `update(losses)`, the learner calls it after each
step with the loss of every instance of the last sample.

## `ClassBalancedReplay`

```python
ClassBalancedReplay(capacity: int, seed: int = 1)
```

Keeps the classes as even as the stream allows: when full, a new
instance takes the place of a random one of the largest class (for a
class that is itself the largest, as a reservoir of that class).

| Method | What it does |
|---|---|
| `add(x, y) -> None` | Store an instance of class `y`; when full, it may take the place of one of the largest class. |
| `clear() -> None` | Empty the buffer and forget the counts of every class. |
| `sample(n: int) -> list` | `n` stored `(x, y)` pairs drawn at random without repetition; all of them if fewer are stored. |

## `FIFOReplay`

```python
FIFOReplay(capacity: int, seed: int = 1)
```

Keeps the most recent instances.

| Method | What it does |
|---|---|
| `add(x, y) -> None` | Store an instance; when full, the oldest one leaves. |
| `clear() -> None` | Empty the buffer. |
| `sample(n: int) -> list` | `n` stored `(x, y)` pairs drawn at random without repetition; all of them if fewer are stored. |

## `PrioritizedReplay`

```python
PrioritizedReplay(capacity: int, seed: int = 1, alpha: float = 1.0)
```

A reservoir that replays the instances the model gets most wrong more
often (Schaul et al., 2016, without the importance weights). An instance
is drawn with probability proportional to `priority ** alpha`; its
priority is its loss the last time it was replayed, and a new instance
starts at the highest priority in the buffer. `alpha=0` is a plain
reservoir.

The learner reports the losses through `update`, right after `sample`.

| Method | What it does |
|---|---|
| `add(x, y) -> None` | Store an instance as a reservoir does, with the highest priority now in the buffer. |
| `clear() -> None` | Empty the buffer and its priorities. |
| `sample(n: int) -> list` | Up to `n` stored `(x, y)` pairs without repetition, those of higher priority more likely. |
| `update(losses) -> None` | The losses of the instances of the last `sample`, in its order. |

## `ReservoirReplay`

```python
ReservoirReplay(capacity: int, seed: int = 1)
```

A uniform sample of everything seen so far (Vitter's algorithm R).

| Method | What it does |
|---|---|
| `add(x, y) -> None` | Store an instance; when full, it replaces a random stored one with probability capacity / instances seen. |
| `clear() -> None` | Empty the buffer and forget how many instances were seen. |
| `sample(n: int) -> list` | `n` stored `(x, y)` pairs drawn at random without repetition; all of them if fewer are stored. |
