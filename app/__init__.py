"""Topic Watch - Self-hosted news watchdog with AI-powered novelty detection."""

import os
from importlib.metadata import version

# litellm downloads its model-price map from GitHub while it is being imported,
# which delays every start and fails one offline. The copy bundled with the pinned
# litellm is the one the locks were tested with. Set here because this is the one
# module the server, the CLI and ``python -m evals`` all import before litellm.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

__version__ = version("topic-watch")
