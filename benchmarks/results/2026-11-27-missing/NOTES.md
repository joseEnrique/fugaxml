# Notes on this result set

* The `rustystream` and `rustystream-moa` rows were measured again after the
  missing-value handling of split nodes changed (`missing_split`, see
  docs/DECISIONS.md, point 7). `rustystream-moa` now also sets
  `missing_split="stop"`.
* The `capymoa` and `river` rows are copied unchanged from
  `../2026-11-27/raw.jsonl` (same machine, same day, same data files); those
  libraries were not run again.
* `ozabag_seeds.json`: OzaBag accuracy per seed on `rbf20` (rustystream 40
  seeds, River 13). The means are equal to three decimals; the 5-seed mean in
  the summary table is below River's 1-seed figure only by chance.
