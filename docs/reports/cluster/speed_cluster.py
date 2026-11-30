"""Informal speed: time to train on 20 000 points of the 2-D blob stream
(no snapshots), fugaxml native block / fugaxml instance by
instance (Python API) / CapyMOA instance by instance. One run each.

    python results/speed_cluster.py > results/speed_cluster.csv
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from compare_cluster import blobs  # noqa: E402

import fugaxml as rs  # noqa: E402
import fugaxml.cluster as rc  # noqa: E402
from fugaxml.stream import NumpyStream  # noqa: E402

X, y = blobs(20000, seed=0)
kinds = {"Clustream": ("clustream", {}), "Clustream_with_kmeans": ("clustream", {"k": 5}),
         "ClusTree": ("clustree", {}), "Denstream_with_dbscan": ("denstream", {})}
print("algo,ours_block_s,ours_per_instance_s,capymoa_per_instance_s")
for name, (kind, params) in kinds.items():
    c = rs.Clusterer(kind, 2, **params)
    t = time.perf_counter(); c.learn(X); tb = time.perf_counter() - t
    s = NumpyStream(X, y); o = getattr(rc, name)(s.get_schema())
    t = time.perf_counter()
    while s.has_more_instances():
        o.train(s.next_instance())
    ti = time.perf_counter() - t
    import capymoa.cluster as cc
    from capymoa.stream import NumpyStream as CS
    s = CS(X, np.zeros(len(X), dtype=int)); m = getattr(cc, name)(s.get_schema())
    t = time.perf_counter()
    while s.has_more_instances():
        m.train(s.next_instance())
    tc = time.perf_counter() - t
    print(f"{name},{tb:.4f},{ti:.4f},{tc:.4f}", flush=True)
