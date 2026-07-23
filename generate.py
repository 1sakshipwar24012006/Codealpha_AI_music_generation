"""
generate.py
===========
Loads a trained model for a given genre, seeds it with a random sequence
from the training data, and autoregressively generates new notes/chords,
which are then converted back into a playable MIDI file.

Usage:
    python generate.py --genre classical --length 500 --temperature 1.0
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf

try:
    from music21 import chord, instrument, note, stream
except ImportError as exc:  # pragma: no cover
    raise ImportError("music21 is required. Install it with `pip install music21`.") from exc

from utils import CONFIG, ensure_dir, get_logger, load_pickle, sample_with_temperature

log = get_logger(__name__)


class MusicGenerator:
    """
    Wraps a trained Keras model + vocabulary for a given genre and exposes
    a simple ``generate()`` API that returns a list of event strings.
    """

    def __init__(self, genre: str):
        self.genre = genre
        self.model_path = CONFIG.genre_model_path(genre)
        self.data_path = CONFIG.genre_processed_path(genre)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model found for genre '{genre}' at {self.model_path}.\n"
                f"Run `python train.py --genre {genre}` first."
            )
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"No processed data found for genre '{genre}' at {self.data_path}.\n"
                f"Run `python preprocessing.py --genre {genre}` first."
            )

        log.info("Loading model for genre '%s' from %s", genre, self.model_path)
        self.model: tf.keras.Model = tf.keras.models.load_model(self.model_path)

        data = load_pickle(self.data_path)
        self.X = data["X"]
        self.note_to_int = data["note_to_int"]
        self.int_to_note = data["int_to_note"]
        self.vocab_size = data["vocab_size"]
        self.sequence_length = data["sequence_length"]

        # Detect whether the loaded model expects integer-index input
        # (Embedding/Transformer) or normalized-float input (plain LSTM),
        # based on its declared input shape.
        input_shape = self.model.input_shape
        self.expects_indices = len(input_shape) == 2  # (batch, timesteps) vs (batch, timesteps, 1)

    # ------------------------------------------------------------------ #
    def _random_seed(self) -> np.ndarray:
        """Pick a random training sequence to use as the generation seed."""
        start = random.randint(0, len(self.X) - 1)
        seed = self.X[start]
        return seed.copy()

    def generate(
        self,
        length: int = CONFIG.generate_length,
        temperature: float = CONFIG.default_temperature,
        seed: Optional[np.ndarray] = None,
        progress_callback=None,
    ) -> List[str]:
        """
        Autoregressively generate a sequence of note/chord event strings.

        Args:
            length: Number of new events to generate.
            temperature: Sampling temperature (0.2 = safe, 2.0 = creative).
            seed: Optional custom seed sequence (normalized floats, shape
                (sequence_length, 1), or raw indices, shape (sequence_length,)).
                If None, a random sequence from the training data is used.
            progress_callback: Optional callable(int current, int total)
                invoked after each generated note -- used to drive a
                Streamlit progress bar.

        Returns:
            List of ``length`` generated event strings (notes/chords).
        """
        pattern = seed if seed is not None else self._random_seed()
        pattern = np.array(pattern, dtype="float32").reshape(self.sequence_length, -1)

        generated_events: List[str] = []

        for i in range(length):
            if self.expects_indices:
                model_input = pattern.reshape(1, self.sequence_length).astype("int32")
            else:
                model_input = pattern.reshape(1, self.sequence_length, 1)

            prediction = self.model.predict(model_input, verbose=0)[0]  # (vocab_size,)
            predicted_idx = sample_with_temperature(prediction, temperature=temperature)
            predicted_event = self.int_to_note.get(predicted_idx, list(self.note_to_int.keys())[0])
            generated_events.append(predicted_event)

            # Slide the window forward by one step
            next_value = predicted_idx if self.expects_indices else predicted_idx / float(max(self.vocab_size - 1, 1))
            pattern = np.vstack([pattern[1:], [[next_value]] if not self.expects_indices else [[next_value]]])

            if progress_callback:
                progress_callback(i + 1, length)

        return generated_events


# --------------------------------------------------------------------------- #
# Event strings -> MIDI file
# --------------------------------------------------------------------------- #
def events_to_midi(
    events: List[str],
    output_path: str | Path,
    step_duration: float = 0.5,
    instrument_name: str = "Piano",
) -> Path:
    """
    Convert a list of note/chord event strings back into a MIDI file.

    Mirrors the encoding used in ``preprocessing.py``:
        - A plain pitch name (e.g. "C4") becomes a single Note.
        - A dot-joined string of integers (e.g. "0.4.7") becomes a Chord
          built from those pitch classes.

    Args:
        events: List of event strings, as produced by ``MusicGenerator.generate``.
        output_path: Where to write the resulting ``.mid`` file.
        step_duration: Quarter-length duration assigned to each event.
        instrument_name: General MIDI instrument to assign (default Piano).

    Returns:
        Path to the written MIDI file.
    """
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    output_stream = stream.Stream()
    try:
        output_stream.append(getattr(instrument, instrument_name)())
    except AttributeError:
        output_stream.append(instrument.Piano())

    offset = 0.0
    for event in events:
        try:
            if "." in event or event.isdigit():
                # Chord: dot-joined pitch classes
                pitches = [int(p) for p in event.split(".")]
                new_chord = chord.Chord(pitches)
                new_chord.offset = offset
                output_stream.append(new_chord)
            else:
                # Single note
                new_note = note.Note(event)
                new_note.offset = offset
                output_stream.append(new_note)
        except Exception as exc:
            log.warning("Skipping malformed event '%s' (%s)", event, exc)
        offset += step_duration

    output_stream.write("midi", fp=str(output_path))
    log.info("Wrote generated MIDI -> %s", output_path)
    return output_path


def generate_music(
    genre: str = "classical",
    length: int = CONFIG.generate_length,
    temperature: float = CONFIG.default_temperature,
    output_path: Optional[str | Path] = None,
    progress_callback=None,
) -> Tuple[List[str], Path]:
    """
    High-level convenience function: generate events for ``genre`` and
    write them to a MIDI file in one call.

    Returns:
        Tuple of (generated_events, path_to_midi_file).
    """
    generator = MusicGenerator(genre)
    events = generator.generate(length=length, temperature=temperature, progress_callback=progress_callback)

    output_path = Path(output_path) if output_path else Path(CONFIG.output_dir) / "generated_music.mid"
    midi_path = events_to_midi(events, output_path)
    return events, midi_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate music from a trained model.")
    parser.add_argument("--genre", type=str, default="classical", help="Genre model to use.")
    parser.add_argument("--length", type=int, default=CONFIG.generate_length, help="Number of notes to generate.")
    parser.add_argument(
        "--temperature", type=float, default=CONFIG.default_temperature, help="Sampling temperature (0.2-2.0)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(CONFIG.output_dir) / "generated_music.mid"),
        help="Output MIDI file path.",
    )
    args = parser.parse_args()

    events, path = generate_music(
        genre=args.genre, length=args.length, temperature=args.temperature, output_path=args.output
    )
    log.info("Generated %d events. Saved to %s", len(events), path)
