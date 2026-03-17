"""Generate a simple synthetic poker hand-history dataset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def sigmoid(value):
    return 1 / (1 + np.exp(-value))


