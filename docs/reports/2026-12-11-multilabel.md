# Multi-label learning: classical learners and foundation models

Date: 2026-12-11. Scope: `fugaxml.multilabel.BinaryRelevance` and
`ClassifierChain` (and, added later, `EnsembleOfChains`) over the library's
classifiers on five public datasets, a
cross-check against river, and the foundation learners with a multi-label
schema on PTB-XL. Guide: [multi-label.md](../multi-label.md).

Results in short:

- A chain was above binary relevance with the same base classifier in 13
  comparisons of 15, by 0.1 to 4.4 points of macro-F1, for about the same
  time. Which base classifier is best depends on the dataset.
- With Naive Bayes our chain and river's are within 1.4 points of each
  other on three datasets. With Hoeffding trees they differ, because the
  trees do: on Scene river's stayed at one node.
- On PTB-XL (ECGs, five diagnostic groups), embeddings of a frozen time
  series model beat the raw signal (macro-F1 22 to 28 against 12), a linear
  head trained online beats a forest on those embeddings (32 to 35), and
  LoRA adds 0.5 to 1 point for Chronos-T5 and Chronos-Bolt and 7.7 for
  Chronos-3 (43.0).

## Classical learners

Datasets of the MEKA collection, in file order, test-then-train, at most
10,000 instances each. One run: the learners are deterministic given the
order (the forests use their default seed).

| | Instances used | Features | Labels | Labels per instance |
|---|---|---|---|---|
| Yeast | 2,417 | 103 | 14 | 4.24 |
| Scene | 2,407 | 294 | 6 | 1.07 |
| Music | 592 | 71 | 6 | 1.87 |
| TMC2007-500 | 10,000 | 500 | 22 | 2.22 |
| 20NG | 10,000 | 1006 | 20 | 1.03 |

Macro-F1 (percent; the mean over labels of each label's F1):

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| No labels | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Binary relevance, Naive Bayes | 44.4 | 60.5 | 63.0 | 35.3 | 40.9 |
| Binary relevance, Hoeffding tree | 30.1 | 59.1 | 48.1 | 34.8 | 45.3 |
| Classifier chain, Naive Bayes | 44.3 | 60.6 | 63.6 | 35.3 | 41.0 |
| Classifier chain, Hoeffding tree | 32.1 | 62.0 | 48.4 | 35.0 | 45.6 |
| Binary relevance, random forest of 10 | 29.5 | 88.5 | 53.6 | 40.3 | 47.0 |
| Classifier chain, random forest of 10 | 30.6 | 89.1 | 58.0 | 40.7 | 48.0 |

Micro-F1:

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| No labels | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Binary relevance, Naive Bayes | 55.3 | 57.9 | 63.6 | 58.6 | 42.2 |
| Binary relevance, Hoeffding tree | 60.3 | 61.0 | 58.2 | 52.7 | 46.6 |
| Classifier chain, Naive Bayes | 54.7 | 58.1 | 64.1 | 58.6 | 42.3 |
| Classifier chain, Hoeffding tree | 58.8 | 62.1 | 58.5 | 52.6 | 47.0 |
| Binary relevance, random forest of 10 | 59.3 | 88.2 | 57.5 | 59.5 | 48.2 |
| Classifier chain, random forest of 10 | 58.6 | 88.8 | 61.5 | 59.5 | 49.3 |

Hamming loss (percent of label decisions that are wrong; lower is better.
"No labels" predicts none, which is hard to beat on this metric when
labels are rare, and is why it should not be read alone):

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| No labels | 30.3 | 17.9 | 31.2 | 10.1 | 5.2 |
| Binary relevance, Naive Bayes | 29.0 | 22.1 | 26.4 | 7.5 | 4.9 |
| Binary relevance, Hoeffding tree | 21.9 | 13.3 | 24.7 | 8.1 | 4.5 |
| Classifier chain, Naive Bayes | 29.3 | 21.9 | 25.7 | 7.5 | 4.9 |
| Classifier chain, Hoeffding tree | 23.0 | 12.4 | 24.5 | 8.1 | 4.5 |
| Binary relevance, random forest of 10 | 21.0 | 4.1 | 22.7 | 8.1 | 5.7 |
| Classifier chain, random forest of 10 | 21.6 | 3.9 | 21.6 | 8.2 | 5.5 |

Exact match (percent of instances with every label right):

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| No labels | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Binary relevance, Naive Bayes | 9.5 | 28.0 | 17.7 | 17.8 | 23.2 |
| Binary relevance, Hoeffding tree | 10.0 | 45.6 | 19.4 | 15.2 | 28.0 |
| Classifier chain, Naive Bayes | 10.8 | 28.0 | 19.1 | 17.9 | 23.3 |
| Classifier chain, Hoeffding tree | 11.2 | 47.6 | 20.3 | 15.1 | 28.3 |
| Binary relevance, random forest of 10 | 9.6 | 81.6 | 19.6 | 17.1 | 28.4 |
| Classifier chain, random forest of 10 | 13.4 | 82.6 | 25.3 | 17.1 | 30.2 |

Seconds for the whole stream (16-core CPU; one learner per label, so time
grows with the number of labels):

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| No labels | 0.2 | 0.2 | 0.1 | 1.0 | 1.0 |
| Binary relevance, Naive Bayes | 0.5 | 0.4 | 0.1 | 4.5 | 5.6 |
| Binary relevance, Hoeffding tree | 0.7 | 0.4 | 0.1 | 5.7 | 7.6 |
| Classifier chain, Naive Bayes | 0.6 | 0.5 | 0.1 | 5.4 | 6.5 |
| Classifier chain, Hoeffding tree | 0.7 | 0.5 | 0.1 | 7.1 | 9.5 |
| Binary relevance, random forest of 10 | 3.7 | 2.4 | 0.3 | 61.8 | 106.0 |
| Classifier chain, random forest of 10 | 3.5 | 2.3 | 0.3 | 65.8 | 114.8 |

## Ensembles of chains

Added after the first version of this report. `EnsembleOfChains`: 10
chains, each with a random order of the labels and trained with online
bagging; a label is predicted when at least half of the chains predict it.
Same streams, one run (seed 1). The tables above do not include it.

Macro-F1:

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| Classifier chain, Naive Bayes | 44.3 | 60.6 | 63.6 | 35.3 | 41.0 |
| Ensemble of 10 chains, Naive Bayes | 44.4 | 60.6 | 62.2 | 30.9 | 30.6 |
| Classifier chain, Hoeffding tree | 32.1 | 62.0 | 48.4 | 35.0 | 45.6 |
| Ensemble of 10 chains, Hoeffding tree | 36.3 | 64.0 | 52.4 | 30.5 | 44.3 |

Hamming loss:

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| Classifier chain, Naive Bayes | 29.3 | 21.9 | 25.7 | 7.5 | 4.9 |
| Ensemble of 10 chains, Naive Bayes | 28.0 | 21.5 | 25.8 | 7.3 | 4.5 |
| Classifier chain, Hoeffding tree | 23.0 | 12.4 | 24.5 | 8.1 | 4.5 |
| Ensemble of 10 chains, Hoeffding tree | 21.5 | 12.8 | 25.2 | 7.6 | 4.3 |

Exact match:

| | Yeast | Scene | Music | TMC2007-500 | 20NG |
|---|---|---|---|---|---|
| Classifier chain, Naive Bayes | 10.8 | 28.0 | 19.1 | 17.9 | 23.3 |
| Ensemble of 10 chains, Naive Bayes | 10.7 | 28.8 | 20.8 | 18.3 | 17.7 |
| Classifier chain, Hoeffding tree | 11.2 | 47.6 | 20.3 | 15.1 | 28.3 |
| Ensemble of 10 chains, Hoeffding tree | 16.0 | 50.5 | 21.6 | 17.6 | 28.2 |

- With Hoeffding trees the ensemble is better than one chain on the three
  small datasets in macro-F1 (by 2.0 to 4.2 points) and in exact match on
  four of five. With Naive Bayes it changes little there: the chains
  differ only in their order and their sample, and Naive Bayes is stable
  under both.
- On the two datasets with many rare labels (TMC2007-500 and 20NG) the
  ensemble has a lower macro-F1 than one chain, by 1.3 to 10.4 points,
  and a lower Hamming loss: a vote of half the chains predicts a rare label
  less often. Whether that is better depends on which metric matters.
- It costs 5 to 10 times the time of one chain.
- CapyMOA and river have no ensemble of chains to compare with.

So the ensemble is offered, and is not a default recommendation: it pays
with unstable base learners and labels that are not rare.

## Cross-check against river

CapyMOA has no multi-label learners, so the chain was compared with
`river.multioutput.ClassifierChain` (river 0.27.0) on the three small
datasets, same order of instances and labels, scored with the same
evaluator. Macro-F1:

| | Yeast | Scene | Music |
|---|---|---|---|
| river, Naive Bayes | 43.7 | 62.0 | 63.2 |
| FugaxML, Naive Bayes | 44.3 | 60.6 | 63.6 |
| river, Hoeffding tree | 29.2 | 34.5 | 46.4 |
| FugaxML, Hoeffding tree | 32.1 | 62.0 | 48.4 |

The Naive Bayes rows agree within 1.4 points; the two implementations
handle the chain's extra features differently (ours adds them as nominal
features), so equality is not expected. The Hoeffding tree rows compare
two different tree implementations with different defaults. On Scene
river's trees did not split in 2,407 instances and ours did; we did not
look for the setting that explains it, so this row says nothing about the
chain itself.

## Foundation learners on PTB-XL

PTB-XL 1.0.3 (PhysioNet, CC BY 4.0): the first 3,000 records by identifier,
lead II at 100 Hz (1,000 values), and as target the five diagnostic
superclasses as a 0/1 vector. Share of records with each: NORM 54 %, MI 19 %, STTC 22 %, CD 21 %, HYP 11 %;
1.26 labels per record. Test-then-train, instance
by instance. "Last 1,000" is the macro-F1 over the last 1,000 records only.
The adapted learners (`OnlineAdapterLearner` with a multi-label schema: one
sigmoid output per label) were run with seeds 1 to 3: mean, and lowest and
highest macro-F1 in brackets. RTX 4060, torch 2.11.0+cu128.

| | Macro-F1 | Macro-F1, last 1,000 | Micro-F1 | Hamming loss | Exact match | Seconds |
|---|---|---|---|---|---|---|
| No labels | 0.0 | 0.0 | 0.0 | 25.2 | 1.1 | 0 |
| Raw signal, binary relevance, random forest of 10 | 12.4 | 13.3 | 36.5 | 23.5 | 32.5 | 16 |
| Chronos-t5-tiny, frozen embeddings, binary relevance, random forest of 10 | 22.3 | 23.7 | 47.3 | 20.4 | 40.8 | 11 |
| Chronos-t5-tiny, linear head | 32.3 [32.1, 32.4] | 35.0 | 52.2 | 20.4 | 43.3 | 20 |
| Chronos-t5-tiny, LoRA rank 8 | 32.8 [32.7, 32.9] | 36.1 | 52.7 | 20.3 | 43.6 | 35 |
| Chronos-bolt-tiny, frozen embeddings, binary relevance, random forest of 10 | 25.5 | 26.1 | 50.5 | 19.7 | 43.6 | 5 |
| Chronos-bolt-tiny, linear head | 35.3 [34.8, 36.0] | 38.7 | 54.5 | 19.8 | 45.4 | 14 |
| Chronos-bolt-tiny, LoRA rank 8 | 36.3 [35.6, 37.6] | 41.9 | 54.9 | 19.6 | 45.5 | 17 |
| Chronos-3-tiny, frozen embeddings, binary relevance, random forest of 10 | 27.8 | 28.7 | 51.8 | 19.1 | 43.9 | 8 |
| Chronos-3-tiny, linear head | 35.3 [35.1, 35.5] | 39.0 | 54.4 | 19.6 | 44.9 | 40 |
| Chronos-3-tiny, LoRA rank 8 | 43.0 [42.1, 44.6] | 46.7 | 58.2 | 18.6 | 46.5 | 44 |

- The raw signal is a poor input for a forest: 1,000 values whose position
  shifts with the heartbeat.
- Frozen embeddings with a forest per label are better on every metric, and
  a linear head on the same embeddings is better still on macro-F1 (it
  finds the rare labels sooner), with about the same Hamming loss.
- LoRA helps Chronos-3 clearly (35.3 to 43.0) and the other two little.
  These are small models and 3,000 records; nothing was tuned.
- All of this is far below what offline models reach on PTB-XL with twelve
  leads and several passes. The measurement shows that the multi-label
  path works on real data and orders the options; it is not a result on
  ECG classification.

## Reproducing

```
python docs/reports/multilabel/bench_multilabel.py DATA_DIR          # results_multilabel.json
python docs/reports/multilabel/bench_multilabel.py DATA_DIR river    # results_river.json (pip install river)
python docs/reports/multilabel/bench_ptbxl.py cuda CACHE_DIR out.json # results_ptbxl.json; downloads the records
```

The MEKA files (Yeast.arff, Scene.arff, Music.arff,
A-TMC7-REDU-X2-500.arff, 20NG-F.arff) come from
https://sourceforge.net/projects/meka/files/Datasets/ and are not
redistributed here.

## Limits

- One run per classical learner; one order of instances (the file's).
- One lead of twelve and 3,000 of 21,799 records of PTB-XL; no patient
  split is needed for test-then-train, but records of the same patient can
  follow each other.
- Thresholds are fixed at 0.5; macro-F1 on rare labels would change with
  them.
- The ensemble's vote uses a fixed threshold of half the chains; a lower
  one would predict rare labels more often and was not measured.
- No label-powerset method was implemented.
