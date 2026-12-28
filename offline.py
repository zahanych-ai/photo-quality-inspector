"""Import this first. It keeps the libraries from calling home: no downloads, no usage reports."""
import os

for name, value in {
    "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
    "MLFLOW_DISABLE_TELEMETRY": "true", "MLFLOW_DISABLE_AGENT_HINT": "1", "TOKENIZERS_PARALLELISM": "false",
}.items():
    os.environ[name] = value
