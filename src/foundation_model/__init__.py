"""foundation_model — an original, modular decoder-only Transformer foundation-model codebase.

Importing this package (or any of its sub-modules) never:

* starts any training, fine-tuning, RL or tokenizer-training job,
* downloads datasets, tokenizers or model weights,
* allocates model weights or launches background processes.

Sub-packages are imported explicitly by the caller.  Nothing heavy (e.g. ``torch``) is
imported here so that configuration, tokenizer and safety tooling remain usable on machines
without PyTorch.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
