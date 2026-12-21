# Several variables per window in the classification learners

Date: 2026-12-11. Scope: `variates=n` and `joint=True` in
`FoundationModel.embed`, `OnlineTransferLearner`, `OnlineAdapterLearner`
and `DriftAwareFoundationLearner`. An instance holds `n` variables one
after another; each goes through the encoder and the learner reads their
embeddings side by side. With `joint=True` (Chronos-2 and Chronos-3) the
variables attend to each other inside the encoder. Guide:
[foundation.md](../foundation.md#several-variables-per-window).

Result: more variables helped on all three datasets and for every model.
On PTB-XL with LoRA, macro-F1 went from 37 to 42 with one ECG lead to 41 to
53 with the twelve. On two UEA datasets accuracy rose by 14 to 23 points
from the first variable to all of them. Encoding the variables jointly
added 0.1 to 1.8 points over encoding each on its own in 13 comparisons of
15, and lost 0.1 and 1.2 in the other two; it is not the main effect.

Added later the same day: variables of different lengths in one window
(`variates=[96, 24]`) and adapters in the layers that mix the variables
(`LoRA(mixing_layers=True)`). With some variables at a quarter of the
rate, accuracy stayed within 1.7 points of having them whole; encoded
jointly, the values of a slower variable are repeated up to the rate of
the fastest. Adapters in
the mixing layers added 0.1 to 2.1 points in the seven cells measured.

## Setup

- PTB-XL: the 3,000 records of the [multi-label report](2026-12-11-multilabel.md),
  five diagnostic groups as a 0/1 vector, with lead II alone, leads I, II
  and V2, and all twelve (1,000 values each). Macro-F1.
- UEA archive: LSST (4,925 series, 6 variables of 36 values, 14 classes)
  and WalkingSittingStanding (10,299 series, 3 variables of 206 values, 6
  classes; 5,000 shuffled series used). Accuracy.
- `OnlineAdapterLearner`, linear head or LoRA rank 8, default rates,
  test-then-train, seeds 1 and 2 (means).
- Chronos-2 small with twelve leads did not fit in 8 GB with the default
  steps (32 new and 32 replayed instances, 768 series of 1,000 values per
  step), so its four twelve-lead cells use `update_every=8`. They are
  comparable with each other, and not strictly with the cells of one and
  three leads of the same model. Chronos-3 tiny with twelve leads encoded
  jointly and LoRA did not fit either; that cell is left empty instead of
  changing its settings.
- Chronos-2 on an RTX 4060, the others on an RTX 2070; torch 2.11.0+cu128.
  `python docs/reports/foundation/bench_variates.py DEVICE PTBXL_CACHE OUT.json [model ...]`;
  raw output in `foundation/results_variates.json`.

## PTB-XL, macro-F1

| Model | Learner | Lead II | 3 leads, each on its own | 3 leads, jointly | 12 leads, each on its own | 12 leads, jointly |
|---|---|---|---|---|---|---|
| Chronos-Bolt tiny | linear head | 35.5 | 35.6 | not available | 38.4 | not available |
| Chronos-Bolt tiny | LoRA rank 8 | 36.7 | 37.6 | not available | 40.7 | not available |
| Chronos-2 small | linear head | 31.9 | 31.9 | 33.7 | 43.0 | 44.0 |
| Chronos-2 small | LoRA rank 8 | 37.3 | 41.2 | 41.3 | 51.2 | 52.7 |
| Chronos-3 tiny | linear head | 35.3 | 37.2 | 37.8 | 39.2 | 38.0 |
| Chronos-3 tiny | LoRA rank 8 | 42.2 | 45.6 | 45.5 | 48.6 | did not fit |

Seconds for the stream with LoRA: Chronos-Bolt 17, 19 and 32 for one,
three and twelve leads; Chronos-3 41, 51 and 96; Chronos-2 48, 69 and 181.

## LSST, accuracy

| Model | Learner | First variable | 6 variables, each on its own | 6 variables, jointly |
|---|---|---|---|---|
| Chronos-Bolt tiny | linear head | 33.5 | 55.9 | not available |
| Chronos-Bolt tiny | LoRA rank 8 | 34.2 | 56.6 | not available |
| Chronos-2 small | linear head | 33.9 | 56.4 | 56.6 |
| Chronos-2 small | LoRA rank 8 | 35.3 | 58.0 | 58.4 |
| Chronos-3 tiny | linear head | 37.7 | 60.2 | 60.3 |
| Chronos-3 tiny | LoRA rank 8 | 39.9 | 62.1 | 63.3 |

## WalkingSittingStanding, accuracy

| Model | Learner | First variable | 3 variables, each on its own | 3 variables, jointly |
|---|---|---|---|---|
| Chronos-Bolt tiny | linear head | 65.8 | 84.5 | not available |
| Chronos-Bolt tiny | LoRA rank 8 | 66.6 | 86.0 | not available |
| Chronos-2 small | linear head | 64.0 | 84.8 | 86.0 |
| Chronos-2 small | LoRA rank 8 | 68.7 | 86.6 | 88.2 |
| Chronos-3 tiny | linear head | 72.2 | 86.4 | 87.5 |
| Chronos-3 tiny | LoRA rank 8 | 74.8 | 88.4 | 90.0 |

## Reading

- The gain comes from reading the other variables at all, and a model
  without joint encoding (Chronos-Bolt) gets it too.
- Joint encoding is a small, fairly consistent addition on these datasets:
  +1.1 to +1.6 on WalkingSittingStanding, +0.1 to +1.2 on LSST, +0.1 to
  +1.8 on PTB-XL in five cells of seven, -0.1 and -1.2 in the other two.
  With two seeds, differences under about a point are within the spread.
  It matters more when the class is in how the variables relate: in the
  guide's example, where the class is whether two sensors move together,
  encoding each on its own gives 61 % and encoding jointly 99 %.
- Memory and time grow with the number of variables: each is a series
  through the encoder, in prediction and in every training step.

## Different lengths

`variates` also takes the length of each variable, for sensors sampled at
different rates: an instance is the values of the first, then those of
the second, and so on.

- Each on its own (any model): a variable is embedded as a series of its
  own length; variables of one length go through the model together.
- Jointly (Chronos-2 and Chronos-3): the variables are taken to cover the
  same span of time. All are put on the steps of the longest: each value
  of a shorter one goes at its moment and is repeated over the steps since
  the value before it. It is what is usually done with sensors at several
  rates, and it was chosen by measurement (below).

No dataset of this section is sampled at several rates at its source (one
is in "Different rates at the source", below), so the rates
were made: the variables at odd positions at a quarter of the rate (each
value the mean of four), the others whole. For reference, every variable
whole and every variable at a quarter. Same data, learner (LoRA rank 8)
and seeds as above; means of two seeds. Two earlier versions of the joint
encoding were measured before being replaced and are kept in the tables:
"values at the end" put the values of a shorter variable at the end of
the window with NaN before them, and "steps between masked" put each
value at its moment with NaN, which the model masks, at the steps between.

PTB-XL, leads I, II and V2 (macro-F1; lead II at a quarter):

| | Every variable whole | Odd variables at a quarter | Every variable at a quarter |
|---|---|---|---|
| chronos-bolt-tiny, each on its own | 37.6 | 38.4 | 40.1 |
| chronos-2-small, each on its own | 41.2 | 41.4 | 41.6 |
| chronos-2-small, joint | 41.3 | 40.4 | 44.0 |
| chronos-2-small, joint, steps between masked | | 38.3 | |
| chronos-2-small, joint, values at the end | | 42.2 | |
| chronos-3-tiny, each on its own | 45.6 | 44.5 | 44.8 |
| chronos-3-tiny, joint | 45.5 | 45.1 | 44.7 |
| chronos-3-tiny, joint, steps between masked | | 44.4 | |
| chronos-3-tiny, joint, values at the end | | 45.2 | |

LSST (accuracy; three of six variables at a quarter):

| | Every variable whole | Odd variables at a quarter | Every variable at a quarter |
|---|---|---|---|
| chronos-bolt-tiny, each on its own | 56.6 | 55.2 | 48.9 |
| chronos-2-small, each on its own | 58.0 | 56.5 | 50.3 |
| chronos-2-small, joint | 58.4 | 55.8 | 50.5 |
| chronos-2-small, joint, steps between masked | | 55.8 | |
| chronos-2-small, joint, values at the end | | 56.1 | |
| chronos-3-tiny, each on its own | 62.1 | 60.4 | 56.7 |
| chronos-3-tiny, joint | 63.3 | 62.7 | 59.1 |
| chronos-3-tiny, joint, steps between masked | | 62.8 | |
| chronos-3-tiny, joint, values at the end | | 62.5 | |

WalkingSittingStanding (accuracy; one of three variables at a quarter):

| | Every variable whole | Odd variables at a quarter | Every variable at a quarter |
|---|---|---|---|
| chronos-bolt-tiny, each on its own | 86.0 | 85.7 | 83.3 |
| chronos-2-small, each on its own | 86.6 | 86.3 | 85.1 |
| chronos-2-small, joint | 88.2 | 87.8 | 86.4 |
| chronos-2-small, joint, steps between masked | | 86.1 | |
| chronos-2-small, joint, values at the end | | 87.0 | |
| chronos-3-tiny, each on its own | 88.4 | 88.1 | 87.1 |
| chronos-3-tiny, joint | 90.0 | 89.9 | 88.0 |
| chronos-3-tiny, joint, steps between masked | | 90.1 | |
| chronos-3-tiny, joint, values at the end | | 89.7 | |
- Each on its own, with some variables at a quarter: within 1.7 points of
  every variable whole in the nine cells (-1.7 to +0.8). On LSST and
  WalkingSittingStanding it is 1.0 to 6.3 points above every variable at a
  quarter, so the whole variables are used. On PTB-XL a quarter of the
  rate is about as good as the whole (-0.8 to +2.5 points), so there is
  nothing to lose there.
- It takes 1.4 to 2.0 times the time of equal lengths (two lengths, two
  passes through the model per step). A first version made one pass per
  variable and took up to 5.6 times; the results were the same within 0.3
  points and the cells were measured again.
- Jointly against each on its own: Chronos-3 gains on the three (+0.6, +2.3, +1.8);
  Chronos-2 gains on WalkingSittingStanding and loses on the other two
  (+1.5, -1.0, -0.7). It takes the time of equal lengths.
- The three joint encodings: repeating the values is above masking the
  steps between for Chronos-2 on PTB-XL and WalkingSittingStanding (by 2.1
  and 1.7) and level on LSST, and within 0.7 points for Chronos-3 (+0.7, -0.1, -0.2).
  Against values at the end it is within 0.3 points except for Chronos-2
  on PTB-XL (-1.8) and WalkingSittingStanding (+0.8).
- The guide's example, where the class is whether two sensors move
  together, separates them: frozen, 98.8 with repeated values and 99.0
  with masked steps, against 79.8 with values at the end (the last one in
  an exploratory run that is not stored); with LoRA, 91.7 with repeated
  values against 82.0 with masked steps. Values at the end lose the
  moment of each value, and masked steps leave Chronos-2 patches with one
  observed value in four. Repeating keeps the moment and gives the model
  whole patches, so it is the one kept.

## Adapters in the mixing layers

Chronos-2 and Chronos-3 have layers in which the series of a group attend
to each other. LoRA skipped them, since with one series per group they mix
nothing. `LoRA(mixing_layers=True)` adapts them too. Joint encoding, LoRA
rank 8, means of two seeds; in every cell: adapters in the series layers,
then in the mixing layers too.

| | Chronos-2 small | Chronos-3 tiny |
|---|---|---|
| PTB-XL, leads I, II and V2 (macro-F1) | 41.3, 41.7 | 45.5, 47.7 |
| PTB-XL, all 12 leads (macro-F1) | 52.7, 53.0 | does not fit |
| LSST (accuracy) | 58.4, 59.0 | 63.3, 64.2 |
| WalkingSittingStanding (accuracy) | 88.2, 88.9 | 90.0, 90.2 |

- Higher in the seven cells, by 0.1 to 2.1 points (differences taken
  before rounding), and in 12 of the 14
  runs. Under a point in six cells, which is within the spread of two
  seeds; the 2.1 of Chronos-3 on three leads holds in both seeds (1.9 and
  2.4).
- 4 to 11 % more time.
- It stays an option, off by default: the gain is small, and turning it
  on would change the results of learners already in use.

`python docs/reports/foundation/bench_variates_more.py DEVICE PTBXL_CACHE OUT.json [model ...]`;
raw output in `foundation/results_variates_more.json` (same machines and
versions as above).

## Different rates at the source

Added on 2026-12-11. PAMAP2 (https://archive.ics.uci.edu/dataset/231): nine
people did twelve activities wearing inertial units at 100 values per
second and a heart-rate monitor at about 9, with uneven gaps between its
readings.

- A window is 2.56 seconds of one activity: 256 values of each of six
  variables (the three axes of the accelerometers of the hand and of the
  chest; lost values, 0.4 %, hold the value before), without overlap.
  7,542 windows, 12 classes, the largest with 12.3 % of the windows.
- Windows are shuffled and the first 5,000 used, test-then-train; LoRA
  rank 8 as above; seeds 1 and 2 (shuffle and learner).
- "Motion only": the six variables. "Heart rate at its own rate": plus
  the 20 heart-rate readings before the end of the window, as a seventh
  variable of length 20 (`variates=[256] * 6 + [20]`). "Heart rate held":
  plus the last reading at each of the 256 moments, the usual preparation
  (`variates=7`).

Accuracy, mean of two seeds:

| | Motion only | Heart rate at its own rate | Heart rate held |
|---|---|---|---|
| Chronos-Bolt tiny, each on its own | 78.1 | 78.2 | 78.3 |
| Chronos-2 small, each on its own | 78.6 | 78.5 | 78.7 |
| Chronos-2 small, jointly | 78.1 | 78.4 | 78.3 |
| Chronos-3 tiny, each on its own | 86.5 | 86.3 | 86.3 |
| Chronos-3 tiny, jointly | 85.9 | 85.7 | 85.7 |

- The heart rate added nothing: every cell is within 0.3 points of
  motion only, less than the difference between the two seeds (up to 1.1
  points). A negative result for the variable, in both forms.
- The variable at its own rate gave the same as the one held up to the
  fast rate (within 0.2 points), so a slow sensor can be given as it
  comes, without preparing it. Each on its own it took 1.6 to 1.8 times
  the time (a second pass for the short variable); jointly, the same.
- A possible reason, not checked: over 2.56 seconds the heart rate hardly
  moves, and the models scale each series, so its level, which is what
  tells a run from a rest, does not reach the embedding. Checked later:
  see [the report on `statistics`](2026-12-21-foundation-statistics.md).
- Jointly was not better than each on its own here (0.1 to 0.6 points
  lower), as with Chronos-2 on the datasets above.
- Chronos-3 tiny was 8 points above the other two.

`python docs/reports/foundation/bench_source_rates.py DEVICE PAMAP2_DIR OUT.json [model ...]`;
raw output in `foundation/results_source_rates.json`. Chronos-2 on an RTX
4060, the others on an RTX 2070; torch 2.11.0+cu128. Limits: one dataset,
two seeds, shuffled windows (in the order of recording, windows of one
activity come together), two of the three inertial units and only their
accelerometers.

## Limits

- Three datasets, two seeds, the smallest models; nothing tuned.
- In the three datasets the different rates were made by averaging, a
  whole and a quarter. The one dataset with rates of its own (PAMAP2)
  showed that the path works, not that it helps: its slow variable added
  nothing.
- Joint encoding of different lengths assumes the variables cover the
  same span of time.
- The step size of Chronos-2 on twelve leads differs from its other cells,
  as said above.
