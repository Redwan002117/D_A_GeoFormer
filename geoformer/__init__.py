"""One-command operator CLI for D_A_GeoFormer.

The deployed dashboard lives on Vercel, but training needs a real GPU/CPU
machine. This package is the "client" for that machine: install it once
(``pip install -e .``) and use ``geoformer`` for setup checks, dataset
download, training, artifact sync and sample processing -- instead of
remembering a dozen different python invocations and their order.
"""
from __future__ import annotations

__version__ = "0.1.0"
