"""Optional local Qwen fine-tuning, structured generation and screening."""

import os

# Loading and PEFT metadata checks stay local, including during adapter export.
for name, value in {
    "USE_TF": "0",
    "USE_FLAX": "0",
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ.setdefault(name, value)
