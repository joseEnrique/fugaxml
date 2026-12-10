# A text encoder on a stream of posts

Date: 2026-12-11. Scope: `load_text_encoder` (all-MiniLM-L6-v2, 23 M
parameters, Apache-2.0) with the learners of `fugaxml.foundation`, on 20
Newsgroups as a stream. Guide:
[foundation-custom-models.md](../foundation-custom-models.md#text).

Result: embeddings of the frozen encoder with Naive Bayes reach 57.5 %
where hashed word counts reach 14.8 %; a linear head trained online reaches
63.7 % and LoRA 64.3 %. When the labels are renamed at the middle, the
drift-aware learner is the best (55.9 %), and the learners without a
detector do not recover in the 500 posts that follow.

## Setup

- 20 Newsgroups through scikit-learn 1.9.1 (training part; headers, footers
  and quotes removed; empty posts dropped), shuffled with the seed, the
  first 5,000 posts, 20 classes. Seeds 1 to 3 (the seed sets the order of
  the posts and the learner's seed): mean, lowest and highest in brackets.
- A post is cut to 128 tokens (97 real tokens per post on average).
- Test-then-train, instance by instance. "Labels renamed": from post 2,500
  on, class k is labelled k + 1.
- Baseline without a pretrained model: 1,024 hashed word counts (English
  stop words removed). It is kept simple and is weak: Gaussian Naive Bayes
  and trees on raw counts, no weighting.
- LoRA rank 8 on the query and value layers, default rates; the drift-aware
  learner uses ADWIN on the error and its default actions.
- RTX 4060, torch 2.11.0+cu128, transformers 5.27.0.
  `python docs/reports/foundation/bench_text.py cuda out.json`; raw output
  in `foundation/results_text.json`.

## Accuracy (percent)

| | Stationary | Labels renamed at the middle | In the 500 posts after the change | Seconds |
|---|---|---|---|---|
| Majority class so far | 4.9 [4.7, 5.1] | 5.0 [4.4, 5.5] | 5.7 | 0 |
| Hashed word counts + Naive Bayes | 14.8 [14.2, 15.4] | 10.5 [10.0, 10.9] | 6.7 | 0 |
| Hashed word counts + ARF of 10 | 12.3 [11.2, 13.2] | 11.4 [11.1, 11.8] | 7.1 | 19 |
| Frozen encoder + Naive Bayes | 57.5 [57.0, 58.1] | 35.9 [35.6, 36.3] | 6.9 | 0 |
| Frozen encoder + ARF of 10 | 53.3 [52.9, 53.9] | 51.2 [50.5, 52.5] | 34.6 | 10 |
| Linear head | 63.7 [63.5, 64.0] | 48.0 [47.7, 48.3] | 7.1 | 27 |
| LoRA rank 8 | 64.3 [63.9, 64.6] | 46.9 [46.2, 47.2] | 6.3 | 43 |
| Drift-aware LoRA, continuous | 64.3 [63.9, 64.6] | 55.9 [55.3, 56.5] | 18.3 | 43 |

- The encoder is what matters: 57.5 against 14.8 % with the same Naive
  Bayes. A stronger classical text baseline would narrow this; none was
  built.
- Training a head online adds 6 points over Naive Bayes on the embeddings,
  and LoRA 0.6 more for 1.6 times the time.
- On the stationary stream the detector never fired, so the drift-aware
  learner is the LoRA learner.
- After the labels are renamed, the head and LoRA learners keep answering
  with the old names (7.1 and 6.3 % in the next 500 posts, near the 5 % of
  chance); the forest, which has its own detectors, recovers to 34.6 %,
  and the drift-aware learner to 18.3 % in those 500 posts and to the best
  accuracy over the whole stream.

## Limits

- One encoder, one dataset, 5,000 posts, 128 tokens.
- The classical baseline is deliberately simple.
- Nothing was tuned; the drift actions are the defaults, which keep the
  head (see the report on head handling for what resetting it changes).
