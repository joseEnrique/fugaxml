"""Stream clustering with CapyMOA's classes (`capymoa.cluster`).

Each class wraps a native `fugaxml.Clusterer` (`clusterer.native`), whose
`learn_snapshots(X, every)` learns a whole array in Rust. The results are
`ClusteringResult` objects with the same accessors as CapyMOA's
(`get_centers`, `get_weights`, `get_radii`, `get_ids`).

Differences from CapyMOA (see docs/DECISIONS.md):

* Only the features are clustered. CapyMOA passes MOA the whole instance,
  class label included, so the label is one more coordinate in every
  distance (its centers drop it afterwards).
* The algorithms follow the papers (CluStream, DenStream, ClusTree), not
  MOA's code, so the clusters are not identical to CapyMOA's.
* `Clustream_with_kmeans` and the base class take a `random_seed` (the
  k-means seeding); CapyMOA ignores its seed.

`ClusteringResult` is ported from CapyMOA (BSD-3-Clause).
"""
from __future__ import annotations

from . import _core
from .core import Instance
from .stream import Schema


class ClusteringResult:
    """Centers, weights, radii and ids (ids are not available: empty list)."""

    def __init__(self, centers, weights, radii, ids):
        self._centers = centers
        self._weights = weights
        self._radii = radii
        self._ids = ids

    def get_centers(self):
        """The cluster centers: a list with one list of coordinates per cluster."""
        return self._centers

    def get_weights(self):
        """The weight of each cluster, as a list."""
        return self._weights

    def get_radii(self):
        """The radius of each cluster, as a list."""
        return self._radii

    def get_ids(self):
        """The cluster ids: an empty list for the results of this package, which has none."""
        return self._ids

    def __str__(self) -> str:
        return f"Centers: {self._centers}, Weights: {self._weights}, Radii: {self._radii}, IDs: {self._ids}"


def _result(d) -> ClusteringResult:
    if d is None:
        return ClusteringResult([], [], [], [])
    return ClusteringResult(d["centers"].tolist(), d["weights"].tolist(), d["radii"].tolist(), [])


class Clusterer:
    """Base class: `train(instance)` plus the micro/macro clustering results."""

    _kind = ""
    _macro = False

    def __init__(self, schema: Schema | None, random_seed: int = 1, **params):
        if schema is None:
            raise ValueError("Schema must be initialised")
        if not isinstance(schema, Schema):
            raise TypeError(f"schema must be a fugaxml.stream.Schema, got {type(schema).__name__}")
        self.schema = schema
        self.random_seed = random_seed
        self.native = _core.Clusterer(self._kind, schema.get_num_attributes(), **params)

    def train(self, instance: Instance) -> None:
        """Update the clustering with the features of one instance."""
        self.native.learn_one(instance.x)

    def implements_micro_clusters(self) -> bool:
        """True: every clusterer of this module gives micro-clusters."""
        return True

    def implements_macro_clusters(self) -> bool:
        """True if this clusterer has an offline step that gives macro-clusters."""
        return self._macro

    def _get_micro_clusters_centers(self):
        return self.native.micro_clusters()["centers"].tolist()

    def _get_micro_clusters_radii(self):
        return self.native.micro_clusters()["radii"].tolist()

    def _get_micro_clusters_weights(self):
        return self.native.micro_clusters()["weights"].tolist()

    def _get_clusters_centers(self):
        return self.get_clustering_result().get_centers()

    def _get_clusters_radii(self):
        return self.get_clustering_result().get_radii()

    def _get_clusters_weights(self):
        return self.get_clustering_result().get_weights()

    def get_clustering_result(self) -> ClusteringResult:
        """The macro-clusters as a `ClusteringResult`; an empty one if the clusterer has no macro-clusters."""
        return _result(self.native.macro_clusters() if self._macro else None)

    def get_micro_clustering_result(self) -> ClusteringResult:
        """The current micro-clusters as a `ClusteringResult`."""
        return _result(self.native.micro_clusters())

    def __str__(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:
        return f"{type(self).__name__}(schema={self.schema.dataset_name!r})"


class Clustream(Clusterer):
    """CluStream online micro-clusters (Aggarwal et al. 2003), no macro-clustering
    (`capymoa.cluster.Clustream`).

    :param time_window: horizon: a micro-cluster whose relevance stamp is older
        than this many instances may be deleted to make room.
    :param max_num_kernels: number of micro-clusters.
    :param kernel_radi_factor: a point joins its nearest micro-cluster when it
        lies within this many RMS deviations of its center.
    """

    _kind = "clustream"

    def __init__(self, schema: Schema | None = None, time_window: int = 1000, max_num_kernels: int = 100,
                 kernel_radi_factor: float = 2):
        self.time_window, self.max_num_kernels = int(time_window), int(max_num_kernels)
        self.kernel_radi_factor = float(kernel_radi_factor)
        super().__init__(schema, time_window=self.time_window, max_num_kernels=self.max_num_kernels,
                         kernel_radi_factor=self.kernel_radi_factor)


class Clustream_with_kmeans(Clusterer):
    """CluStream with the offline weighted k-means on the micro-clusters
    (`capymoa.cluster.Clustream_with_kmeans`). The k-means uses k-means++
    seeding and keeps the best of 10 restarts; `random_seed` (not in CapyMOA)
    seeds it."""

    _kind = "clustream"
    _macro = True

    def __init__(self, schema: Schema | None = None, time_window: int = 1000, max_num_kernels: int = 100,
                 kernel_radi_factor: float = 2, k_option: int = 5, random_seed: int = 1):
        self.time_window, self.max_num_kernels = int(time_window), int(max_num_kernels)
        self.kernel_radi_factor, self.k_option = float(kernel_radi_factor), int(k_option)
        super().__init__(schema, random_seed, time_window=self.time_window, max_num_kernels=self.max_num_kernels,
                         kernel_radi_factor=self.kernel_radi_factor, k=self.k_option, seed=int(random_seed))

    def __str__(self) -> str:
        return "Clustream with KMeans"


class ClusTree(Clusterer):
    """ClusTree (Kranen et al. 2011), micro-clusters only (`capymoa.cluster.ClusTree`).

    :param horizon: instances after which a point's weight has faded to 0.05.
    :param max_height: maximum height of the tree.
    :param breadth_first_strategy: only False (depth-first descent) is implemented.
    """

    _kind = "clustree"

    def __init__(self, schema: Schema | None = None, horizon: int = 1000, max_height: int = 8,
                 breadth_first_strategy: bool = False):
        if breadth_first_strategy:
            raise NotImplementedError("breadth_first_strategy=True is not implemented")
        self.horizon, self.max_height = int(horizon), int(max_height)
        self.breadth_first_strategy = False
        super().__init__(schema, horizon=self.horizon, max_height=self.max_height)


class Denstream_with_dbscan(Clusterer):
    """DenStream (Cao et al. 2006) with the offline DBSCAN
    (`capymoa.cluster.Denstream_with_dbscan`).

    :param horizon: accepted for compatibility; DenStream has no horizon (the
        forgetting is set by `lambda_option` and `speed`) and MOA does not use
        it either.
    :param epsilon: maximum radius of a micro-cluster.
    :param beta: potential-micro-cluster threshold is `beta * mu`.
    :param mu: minimum weight of a core point of the offline DBSCAN.
    :param init_points: points clustered by DBSCAN to initialise.
    :param offline_option: the offline DBSCAN radius is `offline_option * epsilon`.
    :param lambda_option: fading 2^(-lambda t), t in time units.
    :param speed: instances per time unit.
    """

    _kind = "denstream"
    _macro = True

    def __init__(self, schema: Schema | None = None, horizon: int = 1000, epsilon: float = 0.02, beta: float = 0.2,
                 mu: int = 1, init_points: int = 1000, offline_option: float = 2, lambda_option: float = 0.25,
                 speed: int = 100):
        self.horizon = int(horizon)
        self.epsilon, self.beta, self.mu = float(epsilon), float(beta), float(mu)
        self.init_points, self.offline_option = int(init_points), float(offline_option)
        self.lambda_option, self.speed = float(lambda_option), int(speed)
        super().__init__(schema, epsilon=self.epsilon, beta=self.beta, mu=self.mu, init_points=self.init_points,
                         offline=self.offline_option, lambda_=self.lambda_option, speed=self.speed)

    def __str__(self) -> str:
        return "Denstream with DBSCAN"


__all__ = ["ClusTree", "Clustream", "Clustream_with_kmeans", "Denstream_with_dbscan", "Clusterer", "ClusteringResult"]
