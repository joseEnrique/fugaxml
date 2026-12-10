# Clustering

A stream clusterer summarises the instances seen so far into a bounded
number of micro-clusters, each a centre, a radius and a weight. Asked for a
clustering, it groups those into the final clusters. No instance is stored.

## Three groups of points

```python
import numpy as np

from fugaxml.stream import NumpyStream

rng = np.random.default_rng(0)
centres = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]])
group = rng.integers(0, 3, 6_000)
X = centres[group] + rng.normal(0, 0.6, size=(6_000, 2))

stream = NumpyStream(X, group)      # the labels are not used to cluster
schema = stream.get_schema()
```

## Learning and reading the clusters

```python
from fugaxml.cluster import Clustream_with_kmeans

clusterer = Clustream_with_kmeans(schema, k_option=3, max_num_kernels=50)
for instance in stream:
    clusterer.train(instance)

micro = clusterer.get_micro_clustering_result()
print(len(micro.get_centers()), "micro-clusters")

result = clusterer.get_clustering_result()
for centre, weight in zip(result.get_centers(), result.get_weights()):
    print(f"cluster at ({centre[0]:5.2f}, {centre[1]:5.2f}) with weight {weight:.0f}")
```

<!-- output -->
```text
50 micro-clusters
cluster at (10.06,  0.10) with weight 1070
cluster at ( 5.06,  4.89) with weight 1242
cluster at (-0.03, -0.02) with weight 935
```

The three centres found are close to the three the data was drawn from.

## Assigning an instance to a cluster

The result is a list of centres, so the cluster of a point is the nearest
one:

```python
found = np.array(result.get_centers())

def cluster_of(x):
    return int(np.argmin(((found - x) ** 2).sum(axis=1)))

for point in ([0.2, -0.1], [4.8, 5.3], [9.5, 0.4]):
    print(point, "-> cluster", cluster_of(np.array(point)))
```

<!-- output -->
```text
[0.2, -0.1] -> cluster 2
[4.8, 5.3] -> cluster 1
[9.5, 0.4] -> cluster 0
```

## Without choosing the number of clusters

`Denstream_with_dbscan` joins dense micro-clusters that touch, so the number
of clusters comes from the data:

```python
from fugaxml.cluster import Denstream_with_dbscan

density = Denstream_with_dbscan(schema, epsilon=0.3, mu=5)
stream.restart()
for instance in stream:
    density.train(instance)
print(len(density.get_clustering_result().get_centers()), "clusters found")
```

<!-- output -->
```text
3 clusters found
```
