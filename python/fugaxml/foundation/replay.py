"""Bounded replay buffers for continual learning. Each holds at most
`capacity` `(x, y)` pairs and samples without replacement, reproducibly for
a given seed. A buffer of your own needs `add(x, y)`, `sample(n)`, `clear()`
and `__len__`; if it has `update(losses)`, the learner calls it after each
step with the loss of every instance of the last sample."""

from __future__ import annotations

import random
from collections import deque


class _Replay:
    def __init__(self, capacity: int, seed: int = 1):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self._rng = random.Random(seed)

    def _items(self):
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self._items())

    def sample(self, n: int) -> list:
        """`n` stored `(x, y)` pairs drawn at random without repetition; all of them if fewer are stored."""
        items = self._items()
        return self._rng.sample(items, min(n, len(items)))


class FIFOReplay(_Replay):
    """Keeps the most recent instances."""

    def __init__(self, capacity: int, seed: int = 1):
        super().__init__(capacity, seed)
        self._data = deque(maxlen=capacity)

    def _items(self):
        return list(self._data)

    def add(self, x, y) -> None:
        """Store an instance; when full, the oldest one leaves."""
        self._data.append((x, y))

    def clear(self) -> None:
        """Empty the buffer."""
        self._data.clear()


class ReservoirReplay(_Replay):
    """A uniform sample of everything seen so far (Vitter's algorithm R)."""

    def __init__(self, capacity: int, seed: int = 1):
        super().__init__(capacity, seed)
        self._data, self._seen = [], 0

    def _items(self):
        return self._data

    def add(self, x, y) -> None:
        """Store an instance; when full, it replaces a random stored one with probability capacity / instances seen."""
        self._seen += 1
        if len(self._data) < self.capacity:
            self._data.append((x, y))
        elif (slot := self._rng.randrange(self._seen)) < self.capacity:
            self._data[slot] = (x, y)

    def clear(self) -> None:
        """Empty the buffer and forget how many instances were seen."""
        self._data, self._seen = [], 0


class ClassBalancedReplay(_Replay):
    """Keeps the classes as even as the stream allows: when full, a new
    instance takes the place of a random one of the largest class (for a
    class that is itself the largest, as a reservoir of that class)."""

    def __init__(self, capacity: int, seed: int = 1):
        super().__init__(capacity, seed)
        self._by_class, self._seen = {}, {}

    def _items(self):
        return [item for items in self._by_class.values() for item in items]

    def add(self, x, y) -> None:
        """Store an instance of class `y`; when full, it may take the place of one of the largest class."""
        own = self._by_class.setdefault(y, [])
        self._seen[y] = self._seen.get(y, 0) + 1
        if len(self) < self.capacity:
            own.append((x, y))
            return
        largest = max(self._by_class.values(), key=len)
        if largest is not own and len(largest) > len(own):
            largest.pop(self._rng.randrange(len(largest)))
            own.append((x, y))
        elif own and (slot := self._rng.randrange(self._seen[y])) < len(own):
            own[slot] = (x, y)

    def clear(self) -> None:
        """Empty the buffer and forget the counts of every class."""
        self._by_class, self._seen = {}, {}


class PrioritizedReplay(ReservoirReplay):
    """A reservoir that replays the instances the model gets most wrong more
    often (Schaul et al., 2016, without the importance weights). An instance
    is drawn with probability proportional to `priority ** alpha`; its
    priority is its loss the last time it was replayed, and a new instance
    starts at the highest priority in the buffer. `alpha=0` is a plain
    reservoir.

    The learner reports the losses through `update`, right after `sample`.
    """

    def __init__(self, capacity: int, seed: int = 1, alpha: float = 1.0):
        super().__init__(capacity, seed)
        if alpha < 0:
            raise ValueError("alpha must be at least 0")
        self.alpha, self._priority, self._last = alpha, [], []

    def add(self, x, y) -> None:
        """Store an instance as a reservoir does, with the highest priority now in the buffer."""
        self._seen += 1
        top = max(self._priority, default=1.0)
        if len(self._data) < self.capacity:
            self._data.append((x, y))
            self._priority.append(top)
        elif (slot := self._rng.randrange(self._seen)) < self.capacity:
            self._data[slot], self._priority[slot] = (x, y), top

    def sample(self, n: int) -> list:
        """Up to `n` stored `(x, y)` pairs without repetition, those of higher priority more likely."""
        # Weighted sampling without replacement (Efraimidis and Spirakis, 2006).
        keys = [self._rng.random() ** (1.0 / max(p**self.alpha, 1e-12)) for p in self._priority]
        self._last = sorted(range(len(keys)), key=keys.__getitem__, reverse=True)[:n]
        return [self._data[i] for i in self._last]

    def update(self, losses) -> None:
        """The losses of the instances of the last `sample`, in its order."""
        for i, loss in zip(self._last, losses):
            self._priority[i] = float(loss) + 1e-6
        self._last = []

    def clear(self) -> None:
        """Empty the buffer and its priorities."""
        super().clear()
        self._priority, self._last = [], []
