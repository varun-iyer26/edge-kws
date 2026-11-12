"""Keyword spotting at a microcontroller budget.

The package holds everything needed to go from raw Speech Commands v2 audio to
an int8 model that fits in 64 kB of flash and 32 kB of activation memory:
feature extraction, data splits and augmentation, three small model families,
training with checkpoint restart, quantization, budget accounting, and the
statistics used in the report.
"""

__version__ = "0.1.0"
