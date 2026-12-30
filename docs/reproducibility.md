# Reproducibility

An experiment with FugaxML can be repeated and gives the same numbers. This
page says what "the same" covers, how it is tested, and how the reports of
this repository are made again.

## What gives the same answers

The same version, the same data in the same order and the same parameters
give the same predictions and scores, bit for bit:

- **In another run and another process.** Nothing depends on the clock, on
  the address of an object or on the order of a hash table. Every source of
  chance is a generator with a seed, and the seed is a parameter with a
  fixed default (`random_seed`, `seed`, `instance_random_seed` in the
  generators). A learner that is not given a seed uses its default, not the
  time.
- **With another number of threads.** The learners that take
  `number_of_jobs` (`OnlineBagging`, `AdaptiveRandomForestClassifier`,
  `StreamingRandomPatches`, `StreamingIsolationForest`,
  `RobustRandomCutForest`, `StreamRHF`) or `n_jobs` (`SGDClassifier`,
  `PassiveAggressiveClassifier`) give the same answers with one
  thread and with several: each member of an ensemble has its own
  generator, and the results are joined in a fixed order.
- **After saving and loading.** A learner that is saved and loaded goes on
  as the original would have ([what each learner
  supports](capabilities.md), column "Persistence").
- **In the next version.** [The stability policy](stability.md) promises
  the same results in every `1.y` release, and the changelog names any
  learner whose results a correction changes.

- **On another platform, almost always.** The digests of the 51 learners
  made on Linux x86-64 were compared with those of macOS arm64 and Windows
  x86-64 in the `platforms` workflow on 2026-12-30: all 51 are the same on
  macOS, and 50 on Windows, where `SGDRegressor` differs. The workflow
  prints the comparison on every run. It is an observation and not a
  promise: a mathematical function of the system (a power, a logarithm) can
  differ in its last bit between systems, and a learner that uses it then
  differs too.

`python/tests/test_reproducible.py` checks the first two for every
classifier, regressor, multi-label learner and anomaly detector (51
learners): it runs each one in two processes, and again with four threads
where the learner takes them, and compares every bit of every answer. It
also compares them with the digests recorded in
`python/tests/data/reproducible.txt`, so a change of results cannot enter a
version without being seen.

## What is not promised

- **The PyTorch layer** (`fugaxml.deep`, `fugaxml.foundation`). FugaxML
  seeds what it draws itself; the arithmetic is PyTorch's, which gives the
  same results on the same machine, library version and device, and not
  always between them (a GPU against a CPU, one version against another).
  The reports of that layer give means over several seeds for this reason.
- **Models of other libraries** run through `fugaxml.adapters`: they are as
  reproducible as their library makes them.
- **Times and memory.** They are measurements; the reports say the machine
  and repeat them.

## Making your own experiment repeatable

1. Write the seeds in the code, also the ones you leave at their defaults.
2. Keep the data in its order; a stream that is shuffled is another stream.
3. Record `fugaxml.__version__`, and for the PyTorch layer the versions of
   PyTorch and of the model.
4. Save the learner at the end ([Saving and
   loading](examples/saving-loading.md)); a loaded learner gives the
   predictions of the one that was saved.

```python
from fugaxml.classifier import AdaptiveRandomForestClassifier
from fugaxml.evaluation import prequential_evaluation
from fugaxml.stream.generator import RandomRBFGeneratorDrift


def experiment(threads):
    stream = RandomRBFGeneratorDrift(model_random_seed=3, instance_random_seed=5, magnitude_of_change=0.001)
    forest = AdaptiveRandomForestClassifier(stream.get_schema(), ensemble_size=10, random_seed=7, number_of_jobs=threads)
    return prequential_evaluation(stream, forest, max_instances=5_000, store_predictions=True).predictions()


first = experiment(1)
print(all(first == experiment(1)), all(first == experiment(4)), len(first))
```

It prints `True True 5000`: the 5,000 predictions are the same in a second
run and with four threads.

## Making the reports again

Every report in `docs/reports/` names its scripts, which are in the folder
of the same name next to it, and states the datasets, seeds, hardware,
versions and protocol. The scripts make their synthetic data from seeds and
fetch their real data ([Datasets](examples/datasets.md)); none of them
needs a file that is not in the repository or that it does not fetch.

The benchmarks against other libraries have one command:

```bash
python benchmarks/compare.py                 # every run; writes benchmarks/results/<date>/
python benchmarks/compare.py --summarise benchmarks/results/<date>   # rebuilds its summary.md
```

It writes what was measured in `raw.jsonl`, one line per repetition, the
exact list of runs in `suite.json`, and the machine and versions in
`environment.json`, so that a table can be traced to its measurements.
Accuracies are repeated exactly; times depend on the machine.
