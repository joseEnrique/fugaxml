# `fugaxml.foundation.adapters`

Parameter-efficient adapters for the PyTorch backend.

## `inject`

```python
inject(module, config: LoRA, generator)
```

Wraps the targeted linear layers of `module` in place and returns the
wrappers. The original weights are frozen by the caller.

## Names documented in their own module

[`LoRA`](fugaxml.foundation.md#lora)
