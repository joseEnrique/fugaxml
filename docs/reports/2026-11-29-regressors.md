# reg2: SOKNLBT, SOKNL, ShrubsRegressor

All numbers below were measured in this copy (CapyMOA 0.15.1). They come from `results/`
(`raw.csv`, `raw_shrubs.csv`, `summary.md`, `shrubs_port_check.csv`).

- Protocol: prequential evaluation; metrics are cumulative RMSE and R².
- Seeds: 1-5; values are mean ± sd over seeds.
- Verdict rule (`results/summarize.py`): "better" if our mean RMSE is lower by more than the larger seed sd (or 1 %); "equal" if inside that margin; "worse" otherwise.
- Streams: 6 synthetic streams of 10,000 rows (linear, nonlinear, friedman, abrupt with the mean target going down, abrupt_up with it going up, recurring), plus CapyMOA's Fried (first 20,000 rows) and Bike (17,379 rows).

## Implemented

| CapyMOA class | Rust | Python | Notes |
|---|---|---|---|
| SOKNLBT | `ArfFimtdd` (existing) | `SOKNLBT` (subclass of `ARFFIMTDD`) | CapyMOA's SOKNLBT makes the same predictions as its ARFFIMTDD: max \|diff\| 0.0 on 4 streams × 5000 rows (`probes/bt_vs_arffimtdd.py`). |
| SOKNL | `soknl.rs` | `SOKNL` (CapyMOA signature) | Our ARF regressor plus leaf centroids and the k nearest leaves; k chosen by sum of squared errors, smallest k on ties. |
| ShrubsRegressor | `cart.rs` + `shrubs.rs` | `ShrubsRegressor` | Port of CapyMOA's own BSD-3 Python. `sk_dt` accepts max_depth, min_samples_split, min_samples_leaf and random_state. |

`cart.rs` is a batch CART for regression and also for classification (Gini, leaf access for `update_leaves`), unit-tested. **ShrubsClassifier was not done**; `CartTree::fit_classification` is ready for it.

## MOA's SOKNL, learnt as a black box (`results/probes/`)

Learnt with JPype reflection, calls to its private methods on hand-made inputs, and no MOA source.

- **Leaves:** they predict the mean (`learningModel` is null).
- **Centroid:** `sumsForAllAttrs / learntInstances`. It counts each instance once, ignores the Poisson weight and includes the target.
- **Distance:** Euclidean over all raw attributes.
- **k-prediction (`getKNLPrediction`):** the mean of the centroid targets of the k nearest leaves. An empty leaf contributes 0.
- **Choice of k:** one evaluator per k, arg-min squared error, fed with the predictions cached by the last `predict` call.
- **CapyMOA wrapper defect:** the default `SOKNLBT(grace_period=50, split_confidence=0.01)` reaches MOA without its options, so MOA runs with grace 200 and confidence 1e-7.

Our SOKNL follows the paper (Algorithm 1 and §3.2). Where MOA differs:
- The error of each k uses the prediction made before the instance is learnt (MOA reuses the cached predictions, which are stale if `predict` was not called).
- Each leaf contributes its own prediction.
- An empty leaf is ranked last and contributes its tree's prediction.
- The forest is our ARF regressor.
- The default trees use grace 50 and confidence 0.01.

## SOKNLBT vs CapyMOA (defaults)

Equal on 5 streams, better on 3.

| stream | ours | CapyMOA | R² ours / CapyMOA | verdict |
|---|---|---|---|---|
| linear | 2.376 ± 0.233 | 2.533 ± 0.217 | 0.596 / 0.542 | equal |
| nonlinear | 4.793 ± 0.226 | 4.821 ± 0.223 | 0.407 / 0.400 | equal |
| friedman | 4.050 ± 0.179 | 4.229 ± 0.168 | 0.335 / 0.275 | better |
| abrupt | 6.508 ± 1.767 | 7.681 ± 2.703 | 0.817 / 0.733 | equal |
| abrupt_up | 10.112 ± 0.817 | 10.201 ± 0.791 | 0.586 / 0.579 | equal |
| recurring | 5.131 ± 0.582 | 6.665 ± 0.429 | 0.697 / 0.494 | better |
| fried | 3.829 ± 0.138 | 4.008 ± 0.139 | 0.410 / 0.354 | better |
| bike | 126.93 ± 9.76 | 127.66 ± 9.10 | 0.508 / 0.502 | equal |

## SOKNL vs CapyMOA (100 trees, grace 50 / confidence 0.01 on both sides: `SOKNL_g50`)

Better on all 8 streams.

| stream | ours | CapyMOA | R² ours / CapyMOA | ratio |
|---|---|---|---|---|
| linear | 0.698 ± 0.006 | 0.869 ± 0.004 | 0.966 / 0.946 | 0.80 |
| nonlinear | 2.713 ± 0.022 | 3.020 ± 0.022 | 0.811 / 0.765 | 0.90 |
| friedman | 2.175 ± 0.007 | 2.370 ± 0.012 | 0.809 / 0.773 | 0.92 |
| abrupt | 3.048 ± 0.058 | 3.682 ± 0.064 | 0.963 / 0.945 | 0.83 |
| abrupt_up | 3.410 ± 0.031 | 4.913 ± 0.062 | 0.953 / 0.903 | 0.69 |
| recurring | 2.885 ± 0.010 | 3.712 ± 0.020 | 0.906 / 0.844 | 0.78 |
| fried | 2.011 ± 0.005 | 2.326 ± 0.017 | 0.838 / 0.783 | 0.86 |
| bike | 57.53 ± 0.55 | 81.81 ± 0.61 | 0.899 / 0.797 | 0.70 |

The other configurations, all better on every stream:

| case | what | RMSE ratio range |
|---|---|---|
| `SOKNL_default` | each wrapper's defaults (CapyMOA really runs 200 / 1e-7) | 0.60 to 0.92 |
| `SOKNL_g200` | 200 / 1e-7 on both sides | 0.71 to 0.91 |
| `SOKNL_fixed_k10` | k fixed at 10, 3 seeds, synthetic streams | 0.69 to 0.89 |

**SOKNL vs our own AdaptiveRandomForestRegressor**:
- better on 3 streams: linear 0.698 vs 0.731, friedman 2.175 vs 2.200, bike 57.5 vs 67.9;
- equal on 4 streams;
- **worse on abrupt_up**: 3.410 vs 3.368 (+1.3 %).

Most of the gain over CapyMOA comes from the forest fixes already made in our ARF regressor.

**Speed** (informal, shared machine): 1.2-2.6 s vs 11-17 s per 10,000 rows; 3.8-6.4 s vs 23-32 s on Fried and Bike.

## ShrubsRegressor

### Defects of CapyMOA (its own Python)
1. Window targets are stored as int32, so every target is truncated.
2. The window counts as full one instance early.
3. **`output` (B,1) − `target` (B,) broadcasts to a (B,B) matrix**, so the gradient uses the window's mean target (`probes/shrubs_shapes.py`).
4. `l_tree_reg != 0` raises an error for regression, and `update_leaves` is a no-op.
5. The steps are taken on the raw scale of the target. The weights overflow and CapyMOA **crashes** (TypeError in `to_prob_simplex`) on abrupt, abrupt_up, recurring and bike, for all 5 seeds.
6. Tree outputs are kept in float32.

### Port check (`shrubs_port_check.py`)
Reference: CapyMOA's code with defects 1-3 patched textually (`shrubs_reference.py`). The streams get targets in [0, 1] with the maximum and then the minimum first, so our scaling is the identity.

- **One attribute:** 100 % of the predictions are equal. Max \|diff\| over 3000 rows is 1.9e-8 (sin) and 3.6e-8 (step).
- **Several attributes:** ties between equally good cuts are broken by different random orders, so single runs diverge. Compared on 5-seed means, ours is at or slightly below the reference on all 8 streams:

| stream | ours | reference |
|---|---|---|
| linear | 0.0563 ± 0.0013 | 0.0576 ± 0.0005 |
| nonlinear | 0.0927 | 0.0929 |
| friedman | 0.0945 | 0.0950 |
| abrupt | 0.0904 | 0.0907 |
| abrupt_up | 0.0533 | 0.0535 |
| recurring | 0.0575 | 0.0589 |
| fried | 0.0990 | 0.1013 |
| bike | 0.1072 | 0.1103 |

### Our changes beyond the port
- **Scale.** The weights are optimised on targets mapped to [0, 1] with the minimum and maximum seen so far; the trees keep the original units. The algorithm and its step 1/(trees+1) were made for class probabilities. On the raw scale, one tree takes all the weight and large targets overflow. Measured on 10,000 rows (`probes/shrubs_scale_rust.py` and `probes/shrubs_minmax.py`):
  - linear: 2.68 when scaled by the sd, 1.15 by the range, 1.10 with the min-max mapping that is used;
  - recurring: 10.85 when scaled by the sd, 1.91 with min-max.
- **CART.** The target is centred per node, and proxies equal to 1e-12 relative count as ties. Affine changes of the target now change nothing: max diff 8.4e-10 on 3000 rows (tested).
- **Ties.** They are broken by a random attribute order, with one seed per tree drawn from `random_state`.
- **Other fixes.** `l_tree_reg` and `update_leaves` work for regression. Only zero weights are pruned.

### Results (RMSE, 5 seeds = `sk_dt.random_state`)

| stream | ours | CapyMOA | R² ours / CapyMOA | CapyMOA with defects 1-3 fixed |
|---|---|---|---|---|
| linear | 1.082 ± 0.002 | 2.642 ± 0.118 | 0.917 / 0.504 | 3.983 |
| nonlinear | 3.119 ± 0.063 | 7.976 ± 0.365 | 0.749 / -0.641 | 6.654 |
| friedman | 2.500 ± 0.026 | 5.044 ± 0.050 | 0.747 / -0.030 | 5.253 |
| abrupt | 2.548 ± 0.014 | crashes | 0.974 / – | 16.358 |
| abrupt_up | 2.729 ± 0.007 | crashes | 0.970 / – | crashes |
| recurring | 1.870 ± 0.018 | crashes | 0.960 / – | crashes |
| fried | 2.492 ± 0.021 | 5.140 ± 0.113 | 0.751 / -0.062 | 6.117 |
| bike | 101.2 ± 2.0 | crashes | 0.689 / – | crashes |

- **Better on the 4 streams where CapyMOA runs**, at 0.39-0.50 of its RMSE.
- **On the other 4 streams CapyMOA crashes.**
- Fixing only defects 1-3 makes CapyMOA worse, not better: the mean-target gradient acted as a shrinkage. The [0, 1] scaling is what makes the algorithm work for regression.

**Speed:** 0.7-1.0 s vs about 12 s per 10,000 rows.

## Tests
- `cargo test --release -p fugaxml`: 206 passed. New tests are in `soknl`, `cart` and `shrubs`.
- `python -m pytest python/tests -q`: 311 passed. That includes the new `python/tests/test_reg2.py` (15 tests), with these checks:
  - SOKNLBT ≡ ARFFIMTDD;
  - SOKNLBT and SOKNL ≤ CapyMOA;
  - SOKNL with k = n ≡ our ARF;
  - Shrubs exact against patched CapyMOA;
  - Shrubs better than CapyMOA;
  - affine invariance;
  - options;
  - pickle.

## For the integrator
- **New Rust modules:** `soknl.rs`, `cart.rs`, `shrubs.rs`.
  - `lib.rs`: 4 lines next to `arf_reg`.
  - `persist.rs`: kinds `soknl` and `shrubs_regressor`.
  - `FORMAT_VERSION` is unchanged.
- **`fimtdd.rs`:**
  - optional leaf centroids (new fields are `#[serde(default)]`);
  - `Node::leaf`;
  - `ArfFimtdd::keep_centroids` and `ArfFimtdd::predict_with_distance`;
  - nothing changes when centroids are off.
- **`arf_reg.rs`:** two `pub(crate)` methods.
- **Bindings:**
  - the `"arf"` parsing moved into `fn arf_reg_config` (shared with `"soknl"`);
  - new `RInner::Soknl` / `RInner::Shrubs` (kinds `"soknl"` and `"shrubs"`);
  - `info()` gives drifts, warnings and k for SOKNL.
- **`regressor.py`:** the three classes are appended at the end with `__all__ +=`.
- **No new dependencies.** `results/data/` holds the Fried and Bike ARFF files downloaded by capymoa.datasets.

## For docs/DECISIONS.md

### SOKNL, SOKNLBT and ShrubsRegressor

* **What there is.**
  * `SOKNLBT` is our `ArfFimtdd`: CapyMOA's SOKNLBT gives exactly the same predictions as its ARFFIMTDD (maximum difference 0.0 on 4 streams of 5000).
  * `soknl.rs` is SOKNL (Sun et al., DMKD 2022): our regression ARF forest. Each leaf stores the centroid of its instances, once per instance and without the Poisson weight.
  * To predict, SOKNL sorts the leaves by Euclidean distance (unnormalised attributes) and averages the k nearest. k is chosen by the smallest accumulated sum of squared errors; on a tie the smallest k wins.
  * `cart.rs` is a batch CART (regression and classification) and `shrubs.rs` is ShrubsRegressor, ported from CapyMOA's Python (BSD-3). ShrubsClassifier has not been done; the classification CART is already ready.
* **What MOA's SOKNL is like** (black box, with JPype reflection and calls to its private methods with hand-made data):
  * the leaves predict the mean;
  * the centroid carries no weight and includes the target;
  * the prediction from k leaves is the mean of the target of their centroids, and an empty leaf contributes 0;
  * the per-k errors use the prediction stored in the last call to `predict`.
* **What we do differently in SOKNL.** We follow the paper:
  * the errors for each k are measured with the prediction made before learning the instance;
  * each leaf contributes its own prediction;
  * an empty leaf goes last and contributes its tree's prediction.
* **CapyMOA wrapper defect.** The default `tree_learner`, `SOKNLBT(grace_period=50, split_confidence=0.01)`, reaches MOA without options, so MOA uses 200 and 1e-7. Our default values are the documented ones, 50 and 0.01.
* **SOKNL results** (mean RMSE over 5 seeds, 100 trees, same tree parameters):
  * better than CapyMOA on all 8 streams, with ratios from 0.69 (abrupt_up 3.41 versus 4.91; bike 57.5 versus 81.8) to 0.92 (friedman 2.175 versus 2.370);
  * also better with each one's default values (0.60–0.92), with 200 and 1e-7 in both (0.71–0.91) and with fixed k = 10 (0.69–0.89);
  * against our own regression ARF: better on 3 streams (bike 57.5 versus 67.9), equal on 4 and worse on abrupt_up (+1.3 %). Almost all of the advantage over CapyMOA comes from the forest fixes.
  * Speed: about 5–7 times faster (1.2–2.6 s versus 11–17 s per 10,000 rows).
* **SOKNLBT results:** equal on 5 streams and better on 3 (recurring 5.13 versus 6.67).
* **Defects of CapyMOA's ShrubsRegressor:**
  1. the target is stored as `int32`;
  2. the window is considered full one instance too early;
  3. `output` (B,1) − `target` (B,) forms a (B,B) matrix, so the gradient uses the mean of the window's target;
  4. `l_tree_reg` fails in regression and `update_leaves` does nothing;
  5. the steps are taken on the target's scale: the weights overflow and CapyMOA throws an exception on abrupt, abrupt_up, recurring and bike (in all 5 seeds).
* **Check of the Shrubs port.** With a single attribute, our port matches CapyMOA's code with defects 1–3 fixed to within 4e-8. With several attributes, ties between splits are broken with different random orders; the 5-seed means come out equal or somewhat better on all 8 streams.
* **Our own change in Shrubs (scale).** The weights are optimised with the target mapped to [0, 1] using the minimum and maximum seen so far, because the algorithm and its 1/(trees+1) step come from classification. In addition, the CART centres the target at each node; thus an affine change of the target changes nothing (maximum difference 8e-10).
* **Shrubs results:** RMSE 0.39–0.50 times CapyMOA's where CapyMOA works (linear 1.08 versus 2.64; friedman 2.50 versus 5.04; fried 2.49 versus 5.14). On the other 4 streams CapyMOA fails. Fixing only defects 1–3 makes CapyMOA worse (linear 3.98): the gradient with the mean acted as regularisation, and what makes the algorithm work is the [0, 1] scale.
