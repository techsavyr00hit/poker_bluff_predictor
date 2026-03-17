"""Generate a simple synthetic poker hand-history dataset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def sigmoid(value):
    return 1 / (1 + np.exp(-value))


def generate(rows: int) -> pd.DataFrame:
    streets = RNG.choice(["flop", "turn", "river"], rows, p=[0.35, 0.35, 0.30])
    positions = RNG.choice(["early", "middle", "late", "blind"], rows)
    textures = RNG.choice(["dry", "semi_wet", "wet"], rows, p=[0.4, 0.35, 0.25])

    bet_to_pot = np.clip(RNG.lognormal(mean=-0.05, sigma=0.55, size=rows), 0.15, 3.0)
    aggression = RNG.beta(3, 2, rows)
    bluff_rate = RNG.beta(2.2, 4.5, rows)
    previous_raises = RNG.poisson(1.1, rows).clip(0, 5)
    recent_losses = RNG.poisson(1.0, rows).clip(0, 5)
    hand_strength = RNG.beta(3.0, 2.0, rows)

