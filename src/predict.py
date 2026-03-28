"""Interactive prediction script."""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("models/bluff_model.joblib")


def ask_float(message, minimum, maximum):
    while True:
        try:
            value = float(input(message))
            if minimum <= value <= maximum:
                return value
        except ValueError:
            pass
        print(f"Please enter a number between {minimum} and {maximum}.")


def ask_int(message, minimum, maximum):
    while True:
        try:
            value = int(input(message))
            if minimum <= value <= maximum:
                return value
        except ValueError:
            pass
        print(f"Please enter an integer between {minimum} and {maximum}.")


def ask_choice(message, choices):
    while True:
        value = input(f"{message} ({'/'.join(choices)}): ").strip().lower()
        if value in choices:
            return value
        print("Please choose one of the listed options.")


