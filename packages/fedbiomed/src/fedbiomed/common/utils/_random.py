# This file is originally part of Fed-BioMed
# SPDX-License-Identifier: Apache-2.0

"""Utility functions for handling the global random state.

The random state covers the python `random` module, `numpy.random` and `torch`.
"""

import hashlib
import random
from typing import Any, Dict

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """Seeds the python, numpy and torch random number generators.

    Args:
        seed: the random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_random_state() -> Dict[str, Any]:
    """Returns the current state of the python, numpy and torch random number generators.

    Returns:
        a dictionary with the state of each random number generator
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }


def set_random_state(state: Dict[str, Any]) -> None:
    """Sets the state of the python, numpy and torch random number generators.

    Args:
        state: a dictionary with the state of each random number generator,
            as returned by `get_random_state`
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def derive_seed(seed: int, node_id: str) -> int:
    """Derives a node-specific seed from an experiment seed.

    Uses a cryptographic hash instead of python's `hash`, because the latter
    is not stable across processes for strings.

    Args:
        seed: the experiment random seed
        node_id: the ID of the node

    Returns:
        a 32-bit seed, unique to this node and experiment seed
    """
    digest = hashlib.sha256(f"{seed}-{node_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")
