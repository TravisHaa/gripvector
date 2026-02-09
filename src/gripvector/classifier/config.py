"""
config.py

"""
from dataclasses import dataclass


@dataclass
class UNetEncoderConfig:
    # Data
    labels: tuple[str, str, str, str, str, str] = (
            "neutral", "north", "south", "east", "west", "fist")
    normalize_emg: bool = True

    # Architecture

    # Training
    # Logging
