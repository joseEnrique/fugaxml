# `fugaxml.stream.generator`

Synthetic stream generators (`capymoa.stream.generator`).

## `AgrawalGenerator`

```python
AgrawalGenerator(instance_random_seed: int = 1, classification_function: int = 1, peturbation: float = 0.05, balance_classes: bool = False)
```

Agrawal et al. (1993) loan functions.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `HyperPlaneClassification`

```python
HyperPlaneClassification(instance_random_seed: int = 1, number_of_classes: int = 2, number_of_attributes: int = 10, number_of_drifting_attributes: int = 2, magnitude_of_change: float = 0.0, noise_percentage: int = 5, sigma_percentage: int = 10)
```

Rotating hyperplane (Hulten et al., 2001), classification.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `HyperPlaneRegression`

```python
HyperPlaneRegression(instance_random_seed: int = 1, number_of_classes: int = 2, number_of_attributes: int = 10, number_of_drifting_attributes: int = 2, magnitude_of_change: float = 0.0, noise_percentage: int = 5, sigma_percentage: int = 10)
```

Rotating hyperplane, regression: target `100 * sum(w_i x_i)`.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `LEDGenerator`

```python
LEDGenerator(instance_random_seed: int = 1, noise_percentage: int = 10, reduce_data: bool = False)
```

LED display digits (Breiman et al., 1984).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `LEDGeneratorDrift`

```python
LEDGeneratorDrift(instance_random_seed: int = 1, noise_percentage: int = 10, reduce_data: bool = False, number_of_attributes_with_drift: int = 7)
```

LED digits with the first `number_of_attributes_with_drift` segments
swapped onto irrelevant attributes.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `MixedGenerator`

```python
MixedGenerator(instance_random_seed: int = 1, function: int = 1, balance_classes: bool = False)
```

Mixed concept (Gama et al., 2004).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `RandomRBFGenerator`

```python
RandomRBFGenerator(model_random_seed: int = 1, instance_random_seed: int = 1, number_of_classes: int = 2, number_of_attributes: int = 10, number_of_centroids: int = 50)
```

Random radial basis functions.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `RandomRBFGeneratorDrift`

```python
RandomRBFGeneratorDrift(model_random_seed: int = 1, instance_random_seed: int = 1, number_of_classes: int = 2, number_of_attributes: int = 10, number_of_centroids: int = 50, number_of_drifting_centroids: int = 2, magnitude_of_change: float = 0.0)
```

Random RBF with `number_of_drifting_centroids` centroids moving by
`magnitude_of_change` per instance.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `RandomTreeGenerator`

```python
RandomTreeGenerator(instance_random_seed: int = 1, tree_random_seed: int = 1, num_classes: int = 2, num_nominals: int = 5, num_numerics: int = 5, num_vals_per_nominal: int = 5, max_tree_depth: int = 5, first_leaf_level: int = 3, leaf_fraction: float = 0.15)
```

Random tree concept (Domingos & Hulten, 2000).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `SEA`

```python
SEA(instance_random_seed: int = 1, function: int = 1, balance_classes: bool = False, noise_percentage: int = 10)
```

SEA concepts (Street & Kim, 2001).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `STAGGERGenerator`

```python
STAGGERGenerator(instance_random_seed: int = 1, classification_function: int = 1, balance_classes: bool = False)
```

STAGGER concepts (Schlimmer & Granger, 1986).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `SineGenerator`

```python
SineGenerator(instance_random_seed: int = 1, classification_function: int = 1, suppress_irrelevant_attributes: bool = False, balance_classes: bool = False)
```

Sine concepts (Gama et al., 2004).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `WaveformGenerator`

```python
WaveformGenerator(instance_random_seed: int = 1, noise: bool = False)
```

Waveform (Breiman et al., 1984).

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |

## `WaveformGeneratorDrift`

```python
WaveformGeneratorDrift(instance_random_seed: int = 1, noise: bool = False, number_of_attributes_with_drift: int = 10)
```

Waveform with `number_of_attributes_with_drift` random swaps of
attribute positions.

| Method | What it does |
|---|---|
| `get_moa_stream()` | Always None: there is no MOA object behind these streams. |
| `get_schema() -> Schema` | The schema of the instances the generator makes. |
| `has_more_instances() -> bool` | Always True: a generator does not end. |
| `next_instance()` | The next instance: labeled, or with a number as target for a regression generator. |
| `restart() -> None` | Go back to the first instance; the same sequence follows. |
