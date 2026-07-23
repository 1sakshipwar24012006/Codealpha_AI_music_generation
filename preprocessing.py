"""
preprocessing.py
=================
Turns a folder of raw MIDI files into training-ready sequences for the
LSTM music generation model.

Pipeline:
    1. Read every MIDI file in a genre folder with ``music21``.
    2. Flatten each piece into a list of "events" -- a note is represented
       as its pitch name + octave (e.g. ``C4``), a chord as a dot-joined
       string of pitch classes (e.g. ``4.7.11``).
    3. Build a vocabulary mapping every unique event to an integer.
    4. Slide a fixed-length window (``sequence_length``) over each piece's
       event list to build (input_sequence -> next_event) training pairs.
    5. Normalize inputs and one-hot encode outputs.
    6. Persist everything (X, y, vocab, raw event list) to a pickle file
       so training can be re-run without re-parsing MIDI files.

This module is intentionally decoupled from TensorFlow so it can be
reused/tested without a GPU or a Keras install.
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from music21 import chord, converter, note, stream
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "music21 is required for preprocessing. Install it with `pip install music21`."
    ) from exc

from utils import CONFIG, build_vocabulary, ensure_dir, get_logger, list_midi_files, save_pickle

log = get_logger(__name__)


class MidiPreprocessor:
    """
    Encapsulates the full MIDI -> training-sequence pipeline for one genre.

    Usage:
        pre = MidiPreprocessor(sequence_length=100)
        X, y, note_to_int, int_to_note, vocab_size = pre.run("dataset/classical", "classical")
    """

    def __init__(self, sequence_length: int = CONFIG.sequence_length):
        self.sequence_length = sequence_length

    # ------------------------------------------------------------------ #
    # Step 1 + 2: Read MIDI, extract notes/chords
    # ------------------------------------------------------------------ #
    def extract_events_from_file(self, midi_path: str | Path) -> List[str]:
        """
        Parse a single MIDI file and return a flat list of note/chord events
        in performance order.

        Notes become ``"<pitch><octave>"`` (e.g. ``"C4"``).
        Chords become dot-joined pitch-class integers (e.g. ``"0.4.7"``),
        which is the conventional, compact encoding used in most
        LSTM-music-generation tutorials.

        Args:
            midi_path: Path to a ``.mid``/``.midi`` file.

        Returns:
            List of event strings. Empty list if the file could not be parsed.
        """
        try:
            midi = converter.parse(str(midi_path))
        except Exception as exc:  # music21 raises many different exception types
            log.warning("Skipping unreadable MIDI file %s (%s)", midi_path, exc)
            return []

        def _flatten(m21_stream):
            """Support both modern (.flatten()) and legacy (.flat) music21 APIs."""
            return m21_stream.flatten() if hasattr(m21_stream, "flatten") else m21_stream.flat

        events: List[str] = []
        try:
            parts = getattr(midi, "instrumentParts", None)
            elements_to_parse = _flatten(midi).notes if parts is None or len(parts) == 0 else _flatten(parts[0]).notes
        except Exception:
            elements_to_parse = _flatten(midi).notes

        for element in elements_to_parse:
            if isinstance(element, note.Note):
                events.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                events.append(".".join(str(n) for n in element.normalOrder))

        return events

    def extract_events_from_folder(self, folder: str | Path) -> List[List[str]]:
        """
        Extract per-song event lists for every MIDI file in a folder.

        Args:
            folder: Directory containing MIDI files (searched recursively).

        Returns:
            List of event-lists, one per successfully parsed song.
        """
        midi_files = list_midi_files(folder)
        log.info("Found %d MIDI files in %s", len(midi_files), folder)

        songs: List[List[str]] = []
        for i, path in enumerate(midi_files, start=1):
            events = self.extract_events_from_file(path)
            if events:
                songs.append(events)
            if i % 25 == 0 or i == len(midi_files):
                log.info("Parsed %d/%d files", i, len(midi_files))

        if not songs:
            log.warning(
                "No playable notes/chords extracted from %s. "
                "Check that the folder actually contains valid MIDI files.",
                folder,
            )
        return songs

    # ------------------------------------------------------------------ #
    # Step 3 + 4: Vocabulary + sequence generation
    # ------------------------------------------------------------------ #
    def build_sequences(
        self, songs: List[List[str]]
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], Dict[int, str], int]:
        """
        Convert per-song event lists into normalized (X, y) training arrays.

        Args:
            songs: List of event-lists (one per song), as returned by
                ``extract_events_from_folder``.

        Returns:
            X: float32 array, shape (num_sequences, sequence_length, 1), normalized to [0, 1].
            y: float32 array, shape (num_sequences, vocab_size), one-hot encoded.
            note_to_int: event -> integer mapping.
            int_to_note: integer -> event mapping.
            vocab_size: number of unique events in the corpus.
        """
        all_events = [ev for song in songs for ev in song]
        if len(all_events) < self.sequence_length + 1:
            raise ValueError(
                f"Not enough events ({len(all_events)}) to build a single "
                f"sequence of length {self.sequence_length}. Add more MIDI files."
            )

        note_to_int, int_to_note = build_vocabulary(all_events)
        vocab_size = len(note_to_int)
        log.info("Vocabulary size: %d unique notes/chords", vocab_size)

        network_input: List[List[int]] = []
        network_output: List[int] = []

        # Build sequences *within* each song so we never slide a window
        # across the artificial boundary between two unrelated pieces.
        for song in songs:
            if len(song) <= self.sequence_length:
                continue
            encoded = [note_to_int[ev] for ev in song]
            for i in range(len(encoded) - self.sequence_length):
                seq_in = encoded[i : i + self.sequence_length]
                seq_out = encoded[i + self.sequence_length]
                network_input.append(seq_in)
                network_output.append(seq_out)

        n_patterns = len(network_input)
        log.info("Generated %d input-output training sequences", n_patterns)

        # Reshape and normalize input for LSTM: (samples, timesteps, features)
        X = np.reshape(network_input, (n_patterns, self.sequence_length, 1)).astype("float32")
        X = X / float(max(vocab_size - 1, 1))  # normalize to [0, 1]

        # One-hot encode output
        y = np.zeros((n_patterns, vocab_size), dtype="float32")
        for i, out_idx in enumerate(network_output):
            y[i, out_idx] = 1.0

        return X, y, note_to_int, int_to_note, vocab_size

    # ------------------------------------------------------------------ #
    # Orchestration
    # ------------------------------------------------------------------ #
    def run(self, folder: str | Path, genre: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], Dict[int, str], int]:
        """
        Full pipeline: parse folder -> build sequences -> persist to disk.

        Args:
            folder: Directory of MIDI files for this genre.
            genre: Genre label, used to name the output pickle file.

        Returns:
            Same tuple as ``build_sequences``.
        """
        songs = self.extract_events_from_folder(folder)
        X, y, note_to_int, int_to_note, vocab_size = self.build_sequences(songs)

        ensure_dir(CONFIG.processed_dir)
        save_pickle(
            {
                "X": X,
                "y": y,
                "note_to_int": note_to_int,
                "int_to_note": int_to_note,
                "vocab_size": vocab_size,
                "sequence_length": self.sequence_length,
                "num_songs": len(songs),
                "num_events": sum(len(s) for s in songs),
            },
            CONFIG.genre_processed_path(genre),
        )
        return X, y, note_to_int, int_to_note, vocab_size


def preprocess_genre(genre: str, dataset_dir: str | Path = CONFIG.dataset_dir) -> None:
    """
    Convenience wrapper: preprocess a single genre folder end-to-end.

    Args:
        genre: Sub-folder name under ``dataset_dir`` (e.g. "classical").
        dataset_dir: Root dataset directory.
    """
    folder = Path(dataset_dir) / genre
    preprocessor = MidiPreprocessor(sequence_length=CONFIG.sequence_length)
    preprocessor.run(folder, genre)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess MIDI files into training sequences.")
    parser.add_argument(
        "--genre",
        type=str,
        default="classical",
        help="Genre folder name under dataset/ (e.g. classical, jazz, pop).",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=CONFIG.dataset_dir,
        help="Root dataset directory containing genre sub-folders.",
    )
    args = parser.parse_args()

    preprocess_genre(args.genre, args.dataset_dir)
