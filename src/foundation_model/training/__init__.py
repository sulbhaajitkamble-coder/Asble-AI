"""Training subsystem — implemented, **locked by default**, never executed during development.

Importing this package never starts training, allocates models or reads datasets.  Every
training entry point passes through :mod:`foundation_model.training.approval`, which refuses
unless the owner has explicitly approved a specific run (see docs/TRAINING_GUIDE.md).
Heavy (torch-dependent) modules are imported only by the code that needs them.
"""

from foundation_model.training.approval import LOCKED_MESSAGE

__all__ = ["LOCKED_MESSAGE"]
