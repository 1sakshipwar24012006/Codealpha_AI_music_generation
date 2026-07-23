"""
utils.py
========
Shared utilities, configuration constants, logging helpers, and small
reusable functions used across preprocessing, training, generation, and
the Streamlit app.

Keeping these in one module avoids duplication and keeps the rest of the
codebase focused on its own concern (data prep / model / training / UI).
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create (or fetch) a configured logger.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Logging level (default INFO).

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers on re-import
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    """
    Central configuration object for the whole pipeline.

    Having a single dataclass keeps preprocessing/training/generation
    in sync instead of scattering magic numbers across files.
    """

    # Paths
    dataset_dir: str = "dataset"
    processed_dir: str = "processed_data"
    model_dir: str = "saved_model"
    output_dir: str = "output"

    # Preprocessing
    sequence_length: int = 100

    # Model architecture
    lstm_units: int = 512
    dense_units: int = 256
    dropout_rate: float = 0.3
    embedding_dim: int = 100

    # Training
    batch_size: int = 64
    epochs: int = 100
    validation_split: float = 0.1
    learning_rate: float = 1e-3

    # Generation
    generate_length: int = 500
    default_temperature: float = 1.0

    def genre_processed_path(self, genre: str) -> Path:
        """Path to the pickled preprocessed data for a given genre."""
        return Path(self.processed_dir) / f"{genre}_data.pkl"

    def genre_model_path(self, genre: str) -> Path:
        """Path to the saved best model (.keras) for a given genre."""
        return Path(self.model_dir) / f"{genre}_best_model.keras"

    def genre_history_path(self, genre: str) -> Path:
        """Path to the pickled training history for a given genre."""
        return Path(self.model_dir) / f"{genre}_history.pkl"

    def genre_loss_plot_path(self, genre: str) -> Path:
        """Path to the saved loss-curve PNG for a given genre."""
        return Path(self.model_dir) / f"{genre}_loss_curve.png"


CONFIG = Config()


# --------------------------------------------------------------------------- #
# Filesystem helpers
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | Path) -> Path:
    """Create a directory (including parents) if it doesn't already exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def list_midi_files(folder: str | Path) -> List[Path]:
    """
    Recursively list every ``.mid`` / ``.midi`` file under ``folder``.

    Args:
        folder: Root directory to search.

    Returns:
        Sorted list of paths to MIDI files. Empty list if the folder
        doesn't exist or contains no MIDI files.
    """
    folder = Path(folder)
    if not folder.exists():
        log.warning("Folder does not exist: %s", folder)
        return []
    extensions = (".mid", ".midi", ".MID", ".MIDI")
    files = sorted(p for p in folder.rglob("*") if p.suffix in extensions)
    return files


# --------------------------------------------------------------------------- #
# Pickle helpers
# --------------------------------------------------------------------------- #
def save_pickle(obj: Any, path: str | Path) -> None:
    """Serialize ``obj`` to ``path`` using pickle, creating parent dirs."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    log.info("Saved pickle -> %s", path)


def load_pickle(path: str | Path) -> Any:
    """Load and return a pickled object from ``path``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No pickle file found at {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------- #
# Vocabulary / encoding helpers
# --------------------------------------------------------------------------- #
def build_vocabulary(events: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """
    Build note-to-int and int-to-note lookup dictionaries.

    Args:
        events: List of all note/chord "event" strings seen in the corpus.

    Returns:
        Tuple of (note_to_int, int_to_note).
    """
    unique_events = sorted(set(events))
    note_to_int = {event: idx for idx, event in enumerate(unique_events)}
    int_to_note = {idx: event for event, idx in note_to_int.items()}
    return note_to_int, int_to_note


def sample_with_temperature(probabilities: np.ndarray, temperature: float = 1.0) -> int:
    """
    Sample an index from a probability distribution, adjusted by temperature.

    Temperature controls the randomness of predictions:
        - temperature < 1.0 => more conservative / "safe" (peaky distribution)
        - temperature > 1.0 => more random / "creative" (flatter distribution)
        - temperature == 1.0 => unmodified distribution

    Args:
        probabilities: 1D array of class probabilities (softmax output),
            summing to ~1.0.
        temperature: Sampling temperature, must be > 0.

    Returns:
        The sampled class index.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    probabilities = np.asarray(probabilities).astype("float64")
    # avoid log(0)
    probabilities = np.clip(probabilities, 1e-10, 1.0)
    log_preds = np.log(probabilities) / temperature
    exp_preds = np.exp(log_preds)
    scaled = exp_preds / np.sum(exp_preds)
    # Multinomial sample
    sampled = np.random.choice(len(scaled), p=scaled)
    return int(sampled)


def available_genres(dataset_dir: str | Path = CONFIG.dataset_dir) -> List[str]:
    """Return the list of genre sub-folders found under the dataset directory."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        return []
    return sorted(p.name for p in dataset_dir.iterdir() if p.is_dir())
