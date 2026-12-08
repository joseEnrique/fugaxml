"""Bounded replay buffers for continual learning. Each holds at most
`capacity` `(x, y)` pairs and samples without replacement, reproducibly for
a given seed."""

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
        self._data.append((x, y))

    def clear(self) -> None:
        self._data.clear()


class ReservoirReplay(_Replay):
    """A uniform sample of everything seen so far (Vitter's algorithm R)."""

    def __init__(self, capacity: int, seed: int = 1):
        super().__init__(capacity, seed)
        self._data, self._seen = [], 0

    def _items(self):
        return self._data

    def add(self, x, y) -> None:
        self._seen += 1
        if len(self._data) < self.capacity:
            self._data.append((x, y))
        elif (slot := self._rng.randrange(self._seen)) < self.capacity:
            self._data[slot] = (x, y)

    def clear(self) -> None:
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
        self._by_class, self._seen = {}, {}
