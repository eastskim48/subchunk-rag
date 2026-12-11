"""Sphinx configuration for the CASS Python reference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

project = "CASS"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.viewcode", "sphinx_rtd_theme"]
add_module_names = False
# The reference imports CASS for signatures without executing its models.
autodoc_mock_imports = [
    "chromadb",
    "huggingface_hub",
    "npy_append_array",
    "numpy",
    "safetensors",
    "torch",
    "tqdm",
    "transformers",
]
autodoc_preserve_defaults = True
autodoc_typehints_format = "short"
html_theme = "sphinx_rtd_theme"
