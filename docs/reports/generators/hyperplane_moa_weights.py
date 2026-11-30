# Weights of MOA's hyperplane for seeds 1..30 (noise 0, least squares on 200 rows): results/hyperplane_moa_weights.csv
import sys, os, csv; sys.path.insert(0, 'results')
import numpy as np, capymoa.stream.generator as C
from capymoa_sample import sample
with open('results/hyperplane_moa_weights.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['seed'] + [f'w{i}' for i in range(1, 11)])
    for seed in range(1, 31):
        X, y = sample(C.HyperPlaneRegression(instance_random_seed=seed, noise_percentage=0), 200)
        w.writerow([seed] + [round(v, 4) for v in np.linalg.lstsq(X, y, rcond=None)[0] / 100])
