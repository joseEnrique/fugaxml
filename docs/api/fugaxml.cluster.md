# `fugaxml.cluster`

Stream clustering with CapyMOA's classes (`capymoa.cluster`).

## `ClusTree`

```python
ClusTree(schema: Schema | None = None, horizon: int = 1000, max_height: int = 8, breadth_first_strategy: bool = False)
```

ClusTree (Kranen et al. 2011), micro-clusters only (`capymoa.cluster.ClusTree`).

:param horizon: instances after which a point's weight has faded to 0.05.
:param max_height: maximum height of the tree.
:param breadth_first_strategy: only False (depth-first descent) is implemented.

| Method | What it does |
|---|---|
| `get_clustering_result() -> ClusteringResult` | The macro-clusters as a `ClusteringResult`; an empty one if the clusterer has no macro-clusters. |
| `get_micro_clustering_result() -> ClusteringResult` | The current micro-clusters as a `ClusteringResult`. |
| `implements_macro_clusters() -> bool` | True if this clusterer has an offline step that gives macro-clusters. |
| `implements_micro_clusters() -> bool` | True: every clusterer of this module gives micro-clusters. |
| `train(instance: Instance) -> None` | Update the clustering with the features of one instance. |

## `Clusterer`

```python
Clusterer(schema: Schema | None, random_seed: int = 1, **params)
```

Base class: `train(instance)` plus the micro/macro clustering results.

| Method | What it does |
|---|---|
| `get_clustering_result() -> ClusteringResult` | The macro-clusters as a `ClusteringResult`; an empty one if the clusterer has no macro-clusters. |
| `get_micro_clustering_result() -> ClusteringResult` | The current micro-clusters as a `ClusteringResult`. |
| `implements_macro_clusters() -> bool` | True if this clusterer has an offline step that gives macro-clusters. |
| `implements_micro_clusters() -> bool` | True: every clusterer of this module gives micro-clusters. |
| `train(instance: Instance) -> None` | Update the clustering with the features of one instance. |

## `ClusteringResult`

```python
ClusteringResult(centers, weights, radii, ids)
```

Centers, weights, radii and ids (ids are not available: empty list).

| Method | What it does |
|---|---|
| `get_centers()` | The cluster centers: a list with one list of coordinates per cluster. |
| `get_ids()` | The cluster ids: an empty list for the results of this package, which has none. |
| `get_radii()` | The radius of each cluster, as a list. |
| `get_weights()` | The weight of each cluster, as a list. |

## `Clustream`

```python
Clustream(schema: Schema | None = None, time_window: int = 1000, max_num_kernels: int = 100, kernel_radi_factor: float = 2)
```

CluStream online micro-clusters (Aggarwal et al. 2003), no macro-clustering
(`capymoa.cluster.Clustream`).

:param time_window: horizon: a micro-cluster whose relevance stamp is older
    than this many instances may be deleted to make room.
:param max_num_kernels: number of micro-clusters.
:param kernel_radi_factor: a point joins its nearest micro-cluster when it
    lies within this many RMS deviations of its center.

| Method | What it does |
|---|---|
| `get_clustering_result() -> ClusteringResult` | The macro-clusters as a `ClusteringResult`; an empty one if the clusterer has no macro-clusters. |
| `get_micro_clustering_result() -> ClusteringResult` | The current micro-clusters as a `ClusteringResult`. |
| `implements_macro_clusters() -> bool` | True if this clusterer has an offline step that gives macro-clusters. |
| `implements_micro_clusters() -> bool` | True: every clusterer of this module gives micro-clusters. |
| `train(instance: Instance) -> None` | Update the clustering with the features of one instance. |

## `Clustream_with_kmeans`

```python
Clustream_with_kmeans(schema: Schema | None = None, time_window: int = 1000, max_num_kernels: int = 100, kernel_radi_factor: float = 2, k_option: int = 5, random_seed: int = 1)
```

CluStream with the offline weighted k-means on the micro-clusters
(`capymoa.cluster.Clustream_with_kmeans`). The k-means uses k-means++
seeding and keeps the best of 10 restarts; `random_seed` (not in CapyMOA)
seeds it.

| Method | What it does |
|---|---|
| `get_clustering_result() -> ClusteringResult` | The macro-clusters as a `ClusteringResult`; an empty one if the clusterer has no macro-clusters. |
| `get_micro_clustering_result() -> ClusteringResult` | The current micro-clusters as a `ClusteringResult`. |
| `implements_macro_clusters() -> bool` | True if this clusterer has an offline step that gives macro-clusters. |
| `implements_micro_clusters() -> bool` | True: every clusterer of this module gives micro-clusters. |
| `train(instance: Instance) -> None` | Update the clustering with the features of one instance. |

## `Denstream_with_dbscan`

```python
Denstream_with_dbscan(schema: Schema | None = None, horizon: int = 1000, epsilon: float = 0.02, beta: float = 0.2, mu: int = 1, init_points: int = 1000, offline_option: float = 2, lambda_option: float = 0.25, speed: int = 100)
```

DenStream (Cao et al. 2006) with the offline DBSCAN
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

| Method | What it does |
|---|---|
| `get_clustering_result() -> ClusteringResult` | The macro-clusters as a `ClusteringResult`; an empty one if the clusterer has no macro-clusters. |
| `get_micro_clustering_result() -> ClusteringResult` | The current micro-clusters as a `ClusteringResult`. |
| `implements_macro_clusters() -> bool` | True if this clusterer has an offline step that gives macro-clusters. |
| `implements_micro_clusters() -> bool` | True: every clusterer of this module gives micro-clusters. |
| `train(instance: Instance) -> None` | Update the clustering with the features of one instance. |
