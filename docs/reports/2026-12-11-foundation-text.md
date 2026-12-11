# A text encoder on a stream of posts

Date: 2026-12-11. Scope: `load_text_encoder` (all-MiniLM-L6-v2, 23 M
parameters, Apache-2.0) with the learners of `fugaxml.foundation`, on 20
Newsgroups as a stream. Guide:
[foundation-custom-models.md](../foundation-custom-models.md#text).

Later sections add three more encoders, long texts read in pieces and
comments with several labels.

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

## Other encoders

The same stationary stream (5,000 posts, 128 tokens, three seeds) with the
four encoders that `load_text_encoder` pins. Accuracy in percent, mean
[lowest, highest]; seconds for the stream on an RTX 4060.

| Encoder | Frozen + Naive Bayes | Linear head | LoRA rank 8 | Seconds with LoRA |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (default, 6 layers) | 57.5 [57.0, 58.1] | 63.7 [63.5, 64.0] | 64.3 [63.9, 64.6] | 38 |
| paraphrase-multilingual-MiniLM-L12-v2 | 59.5 [59.2, 59.8] | 58.6 [58.3, 58.8] | 59.4 [59.0, 59.9] | 72 |
| BAAI/bge-small-en-v1.5 | 66.1 [65.6, 66.6] | 65.5 [65.0, 66.2] | 65.7 [65.1, 66.2] | 70 |
| intfloat/e5-small-v2 | 64.6 [64.6, 64.6] | 57.0 [56.6, 57.3] | 61.3 [60.4, 62.4] | 71 |

- bge-small is the best here, and its frozen embeddings with Naive Bayes
  (6 seconds) are as good as training on it.
- Training a head online helped only the default encoder. With e5-small it
  lost 7.6 points against Naive Bayes on the same embeddings, and LoRA
  recovered about half. The cause was not investigated and nothing was
  tuned.
- The rows of the default encoder repeat the first table to the decimal:
  same code path, run again.

## Long texts

Half of these posts have more than 128 tokens (mean 285; 24 % over 256,
9 % over 512). Default encoder, three seeds. "On long posts" is the
accuracy on the posts of more than 128 tokens.

| What the encoder reads | Frozen + Naive Bayes | Linear head | LoRA rank 8 | LoRA, on long posts | Seconds with LoRA |
|---|---|---|---|---|---|
| The first 128 tokens | 57.5 | 63.7 | 64.3 | 69.9 | 40 |
| The first 256 tokens | 55.7 | 65.2 | 65.5 | 72.0 | 60 |
| The first 512 tokens (the model's limit) | 55.3 | 65.4 | 65.8 | 72.4 | 117 |
| Up to 4 pieces of 128 tokens (`chunks=4`) | 54.9 | 65.6 | 65.9 | 72.7 | 54 |
| Up to 2 pieces of 256 tokens (`chunks=2`) | 54.8 | 65.4 | 65.9 | 72.9 | 69 |

- Reading the rest of a post adds 1.6 points with LoRA (2.8 on the long
  posts) and 1.9 with a linear head. Most of it comes from the second
  128 tokens.
- Pieces match one pass of 512 tokens in accuracy and take half the time,
  because the cost of attention grows with the square of the length. They
  also go past 512 tokens, which one pass cannot.
- With Naive Bayes on frozen embeddings, reading more lowered accuracy by 2
  to 3 points in every variant: the mean over more tokens is a blurrier
  vector, and only a trained head made use of it.

## Several labels per text

GoEmotions (Google Research; the published training part, 43,410 Reddit
comments in English with one or more of 28 emotions, "neutral" included):
shuffled with the seed, the first 10,000, 64 tokens. 1.19 labels per
comment; the commonest label is on 32 % of them, five labels on fewer than
1 %. Three seeds, means; test-then-train.

| Encoder | Learner | Macro-F1 | Micro-F1 | Exact match | Hamming loss | Seconds |
|---|---|---|---|---|---|---|
| none | no labels | 0.0 | 0.0 | 0.0 | 4.2 | 2 |
| none | hashed word counts, binary relevance, Naive Bayes | 1.6 | 13.7 | 8.6 | 4.5 | 8 |
| all-MiniLM-L6-v2 | frozen, binary relevance, Naive Bayes | 20.6 | 24.3 | 6.3 | 13.6 | 7 |
| all-MiniLM-L6-v2 | frozen, classifier chain, Naive Bayes | 21.2 | 24.7 | 6.8 | 12.5 | 9 |
| all-MiniLM-L6-v2 | linear head | 14.3 | 28.6 | 17.3 | 4.6 | 44 |
| all-MiniLM-L6-v2 | LoRA rank 8 | 24.2 | 39.2 | 26.1 | 4.0 | 61 |
| paraphrase-multilingual-MiniLM-L12-v2 | frozen, binary relevance, Naive Bayes | 23.2 | 30.1 | 6.6 | 11.6 | 10 |
| paraphrase-multilingual-MiniLM-L12-v2 | frozen, classifier chain, Naive Bayes | 23.1 | 29.0 | 6.9 | 11.2 | 12 |
| paraphrase-multilingual-MiniLM-L12-v2 | linear head | 15.9 | 31.0 | 19.2 | 4.5 | 74 |
| paraphrase-multilingual-MiniLM-L12-v2 | LoRA rank 8 | 25.3 | 40.9 | 27.6 | 4.0 | 108 |
| bge-small-en-v1.5 | frozen, binary relevance, Naive Bayes | 25.6 | 32.3 | 7.5 | 11.0 | 8 |
| bge-small-en-v1.5 | frozen, classifier chain, Naive Bayes | 25.6 | 31.4 | 7.8 | 10.7 | 11 |
| bge-small-en-v1.5 | linear head | 17.3 | 32.4 | 20.6 | 4.2 | 72 |
| bge-small-en-v1.5 | LoRA rank 8 | 26.8 | 42.2 | 28.8 | 3.9 | 104 |
| e5-small-v2 | frozen, binary relevance, Naive Bayes | 27.8 | 34.0 | 8.4 | 10.3 | 8 |
| e5-small-v2 | frozen, classifier chain, Naive Bayes | 27.7 | 32.9 | 8.9 | 10.0 | 11 |
| e5-small-v2 | linear head | 11.9 | 27.9 | 17.6 | 4.2 | 73 |
| e5-small-v2 | LoRA rank 8 | 24.6 | 41.5 | 28.6 | 3.8 | 106 |

- The task is hard and the scores are low for every learner: 28 labels,
  many of them rare, read once in 10,000 comments.
- LoRA is the best on micro-F1 (39 to 42) and exact match (26 to 29) with
  every encoder, 10 to 14 micro-F1 points over the linear head, and on
  macro-F1 with three encoders of four.
- Naive Bayes on frozen embeddings answers many labels per comment: its
  macro-F1 is 1 to 4 points under LoRA's with three encoders and 3 over it
  with e5-small (it finds all 28 labels, LoRA 25 to 27), and it is far
  worse on exact match (6 to 9) and on
  Hamming loss (10 to 14 against 4, where answering no label at all gives
  4.2). Which is better depends on whether a missed rare label or a wrong
  one costs more.
- The linear head alone is low on macro-F1 (12 to 17): with a 0.5
  threshold it seldom answers a rare label. Thresholds learned online
  were built and measured after this report: macro-F1 14.3 to 18.2 for the
  linear head and 24.2 to 27.8 for LoRA, with a lower exact match
  ([multi-label report](2026-12-11-multilabel.md), "Thresholds learned
  online").
- A classifier chain changed Naive Bayes by less than a point.

Commands: `python docs/reports/foundation/bench_text_more.py DEVICE CACHE_DIR OUT.json PART`
with PART `encoders`, `long` (run on an RTX 2070) or `multilabel`; torch
2.11.0+cu128, transformers 5.27.0; raw output in
`foundation/results_text_more.json`.

## Limits

- Small encoders (22 to 118 M parameters), two datasets, both in English;
  the multilingual encoder was tested on a Spanish sentence, not measured
  on a stream in another language.
- Pieces of a long text are encoded apart: no piece sees the others.
- The classical baseline is deliberately simple.
- Nothing was tuned; the drift actions are the defaults, which keep the
  head (see the report on head handling for what resetting it changes).
