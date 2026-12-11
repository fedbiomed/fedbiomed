import random

import numpy as np
import torch
from fedbiomed.common.serializer import Serializer
from fedbiomed.common.utils import (
    derive_seed,
    get_random_state,
    seed_all,
    set_random_state,
)


def _draw():
    """Draws one value from each global random number generator."""
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_seed_all_is_reproducible():
    seed_all(42)
    first = _draw()
    seed_all(42)
    assert _draw() == first


def test_random_state_survives_serialization():
    seed_all(42)
    _draw()
    state = Serializer.loads(Serializer.dumps(get_random_state()))
    expected = _draw()

    seed_all(0)  # move the global state elsewhere
    set_random_state(state)
    assert _draw() == expected


def test_derive_seed():
    seed = derive_seed(42, "NODE_1")
    assert seed == derive_seed(42, "NODE_1")
    assert 0 <= seed < 2**32
    assert seed != derive_seed(42, "NODE_2")
    assert seed != derive_seed(43, "NODE_1")
