# Cases below CapyMOA: investigation (2026-11-29)

Prequential accuracy. "Before" = version of the Nov 28 real-data benchmark
(`benchmarks/results/2026-11-28-real-full/`); "Now" = after the two changes
described below. CapyMOA = same benchmark. Scripts:
`scripts/smooth.py` (NB and tree) and `scripts/ens.py` (OzaBag and ARF).

| Case | Before | Now | CapyMOA | Seeds (now) |
|---|---:|---:|---:|---|
| Naive Bayes, Airlines (539k) | 0.6456 | 0.6455 | 0.6455 | deterministic |
| Naive Bayes, Covertype (581k) | 0.6053 | 0.6052 | 0.6052 | deterministic |
| Hoeffding Tree, Airlines (539k) | 0.6492 | 0.6511 | 0.6508 | deterministic |
| Hoeffding Tree, Covertype (581k) | 0.8078 | 0.8064 | 0.8058 | deterministic |
| Hoeffding Tree, Electricity | 0.7921 | 0.7922 | 0.7920 | deterministic |
| OzaBag ×10, Airlines (539k) | 0.6473 | 0.6494 | 0.6494 | 3 (0.6491–0.6495) |
| OzaBag ×10, Covertype (581k) | 0.8360 | 0.8349 | 0.8395 | 3 (0.8326–0.8370); CapyMOA 0.8364–0.8413 |
| ARF ×100, Airlines (50k) | 0.6484 | 0.6666 | 0.6605 | 3 (0.6659–0.6676) |
| ARF ×100, Electricity | 0.9090 | 0.9081 | 0.9009 | 3 (0.9074–0.9086) |
| ARF ×100, Covertype (581k) | 0.9530 | 0.9518 | 0.9480 | 1 |

## Change 1: Laplace smoothing of nominal features

Before: `(n + 1) / (total + cardinality)`. Now: the denominator uses the number
of categories seen with that class (`cat_seen` in `observers.rs`). With 293
airports the previous method flattened the likelihoods. Effect: NB matches
CapyMOA to 4 decimals on Airlines and Covertype; the tree improves on
Airlines (+0.0019) and drops on Covertype (−0.0014, still above CapyMOA).

## Change 2: in forests, leaves without information abstain

In young leaves, some numeric feature has zero variance and Naive Bayes
gives zero probability to every class. Previously the leaf voted for its
majority class; now, only in ARF (and Streaming Random Patches), it abstains
and the other trees decide. Measured with 2 seeds (vote majority /
abstain):

| Dataset | ARF | OzaBag |
|---|---|---|
| Airlines 50k | 0.6485 / 0.6670 | — |
| Electricity | 0.9091 / 0.9084 | 0.8298 / 0.8284 |
| Covertype 100k | 0.9448 / 0.9415 | 0.8450 / 0.8446 |
| rbf20 100k | 0.9935 / 0.9940 | 0.9177 / 0.9175 |
| sea 100k | 0.8928 / 0.8925 | 0.8752 / 0.8750 |
| mixed 100k | 0.9226 / 0.9224 | 0.9192 / 0.9185 |

Abstaining only pays off clearly in ARF on Airlines; that is why it is applied
to ARF and not to OzaBag or the single tree.

## Hypotheses tested and discarded

* **A never-trained leaf answers with its parent's distribution:** no effect
  on Airlines (0.6492 unchanged). Reverted.
* **Recompute Naive Bayes ignoring zero-variance features** instead of
  voting the majority class: negligible effect (±0.0002 on the tree) and it
  does not fix ARF on Airlines (0.6475). Reverted.
* **ARF's shared seed was not the cause** on Airlines: with only that
  switch, 0.6435 (worse).

## Pending

* **OzaBag on Covertype**: about 4 thousandths below CapyMOA. The ranges
  across seeds overlap, but it looks real. Cause not found.
