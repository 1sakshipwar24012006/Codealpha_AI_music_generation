"""
app.py
======
Streamlit front-end for the AI Music Generation project.

Features:
    - Genre selection (any genre that has a trained model in saved_model/)
    - Temperature slider (0.2 -> 2.0)
    - Optional MIDI upload, used to derive a custom seed sequence
    - "Generate Music" button with a live progress bar
    - Piano-roll visualization of the generated notes
    - Playback (via a rendered WAV, if FluidSynth + a soundfont are available)
    - Download button for the generated .mid file
    - Evaluation panel: vocabulary size, dataset size, training curves
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from generate import MusicGenerator, events_to_midi
from preprocessing import MidiPreprocessor
from utils import CONFIG, available_genres, get_logger, load_pickle

log = get_logger(__name__)

st.set_page_config(page_title="AI Music Generator", page_icon="🎵", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def trained_genres() -> List[str]:
    """Return genres that have both processed data AND a saved model."""
    genres = []
    for genre in available_genres(CONFIG.dataset_dir):
        if CONFIG.genre_model_path(genre).exists() and CONFIG.genre_processed_path(genre).exists():
            genres.append(genre)
    return genres


def event_to_midi_pitch(event: str) -> Optional[int]:
    """
    Convert an event string (note or chord) into a single representative
    MIDI pitch number, for the piano-roll plot. Chords are represented by
    their lowest pitch class (+ a fixed octave) for a readable plot.
    """
    try:
        if "." in event:
            pitch_classes = [int(p) for p in event.split(".")]
            return 60 + min(pitch_classes)  # anchor chords around middle C
        from music21 import note as m21note

        return m21note.Note(event).pitch.midi
    except Exception:
        return None


def plot_piano_roll(events: List[str]) -> plt.Figure:
    """Render a simple piano-roll style scatter/line plot of generated events."""
    pitches = [event_to_midi_pitch(e) for e in events]
    xs = [i for i, p in enumerate(pitches) if p is not None]
    ys = [p for p in pitches if p is not None]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.scatter(xs, ys, s=14, c=ys, cmap="viridis")
    ax.set_xlabel("Step")
    ax.set_ylabel("MIDI Pitch")
    ax.set_title("Generated Piano Roll")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def try_midi_to_wav(midi_path: Path) -> Optional[Path]:
    """
    Attempt to convert a MIDI file to WAV using FluidSynth, if it and a
    soundfont are available on the system. Returns None if unavailable
    so the UI can fall back gracefully (offering the .mid download only).
    """
    soundfont_candidates = [
        "/usr/share/sounds/sf2/FluidR3_GM.sf2",
        "/usr/share/soundfonts/default.sf2",
    ]
    soundfont = next((p for p in soundfont_candidates if Path(p).exists()), None)
    if soundfont is None:
        return None

    wav_path = midi_path.with_suffix(".wav")
    try:
        subprocess.run(
            ["fluidsynth", "-ni", soundfont, str(midi_path), "-F", str(wav_path), "-r", "44100"],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return wav_path if wav_path.exists() else None
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        log.warning("FluidSynth conversion unavailable: %s", exc)
        return None


def build_seed_from_upload(uploaded_file, genre: str) -> Optional[np.ndarray]:
    """
    Turn an uploaded MIDI file into a seed sequence compatible with the
    trained model for ``genre`` (same vocabulary, same sequence length).

    Notes/chords not present in the training vocabulary are dropped;
    if too few usable events remain, returns None so the caller can fall
    back to a random seed instead.
    """
    data = load_pickle(CONFIG.genre_processed_path(genre))
    note_to_int = data["note_to_int"]
    seq_len = data["sequence_length"]
    vocab_size = data["vocab_size"]

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    events = MidiPreprocessor(sequence_length=seq_len).extract_events_from_file(tmp_path)
    known_events = [e for e in events if e in note_to_int]

    if len(known_events) < seq_len:
        st.warning(
            "Uploaded MIDI didn't contain enough notes recognized by this genre's "
            "vocabulary -- using a random seed from the training set instead."
        )
        return None

    window = known_events[-seq_len:]
    encoded = [note_to_int[e] for e in window]
    seed = np.array(encoded, dtype="float32").reshape(seq_len, 1) / float(max(vocab_size - 1, 1))
    return seed


# --------------------------------------------------------------------------- #
# UI layout
# --------------------------------------------------------------------------- #
st.title("🎵 AI Music Generation")
st.caption("Generate original music with an LSTM trained on MIDI files.")

genres = trained_genres()

with st.sidebar:
    st.header("Settings")

    if not genres:
        st.error(
            "No trained models found. Run preprocessing.py and train.py "
            "for at least one genre before using this app."
        )
        st.stop()

    genre = st.selectbox("Genre", genres, index=0)
    temperature = st.slider(
        "Temperature",
        min_value=0.2,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Lower = safer, more predictable music. Higher = more creative / random.",
    )
    length = st.slider("Notes to generate", min_value=50, max_value=1000, value=CONFIG.generate_length, step=50)

    st.divider()
    st.subheader("Optional: Seed MIDI")
    uploaded_file = st.file_uploader("Upload a MIDI file to seed generation", type=["mid", "midi"])

    st.divider()
    generate_clicked = st.button("🎼 Generate Music", type="primary", use_container_width=True)

# --------------------------------------------------------------------------- #
# Evaluation / dataset info panel
# --------------------------------------------------------------------------- #
with st.expander("📊 Dataset & Vocabulary Info", expanded=False):
    try:
        data = load_pickle(CONFIG.genre_processed_path(genre))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Vocabulary size", data["vocab_size"])
        c2.metric("Training sequences", data["X"].shape[0])
        c3.metric("Songs parsed", data.get("num_songs", "N/A"))
        c4.metric("Total events", data.get("num_events", "N/A"))
    except FileNotFoundError:
        st.info("No processed data found for this genre yet.")

    history_path = CONFIG.genre_history_path(genre)
    loss_plot_path = CONFIG.genre_loss_plot_path(genre)
    if history_path.exists():
        history = load_pickle(history_path)
        best_val_loss = min(history.get("val_loss", [float("nan")]))
        best_val_acc = max(history.get("val_accuracy", [float("nan")]))
        c1, c2 = st.columns(2)
        c1.metric("Best validation loss", f"{best_val_loss:.4f}")
        c2.metric("Best validation accuracy", f"{best_val_acc:.4f}")
    if loss_plot_path.exists():
        st.image(str(loss_plot_path), caption=f"Training curves - {genre}")

# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
if generate_clicked:
    seed = None
    if uploaded_file is not None:
        with st.spinner("Processing uploaded MIDI seed..."):
            seed = build_seed_from_upload(uploaded_file, genre)

    progress_bar = st.progress(0, text="Generating music...")

    def _update_progress(current: int, total: int) -> None:
        progress_bar.progress(current / total, text=f"Generating note {current}/{total}...")

    with st.spinner("Loading model..."):
        generator = MusicGenerator(genre)

    events = generator.generate(
        length=length, temperature=temperature, seed=seed, progress_callback=_update_progress
    )
    progress_bar.progress(1.0, text="Done!")

    output_path = Path(CONFIG.output_dir) / "generated_music.mid"
    midi_path = events_to_midi(events, output_path)

    st.session_state["last_events"] = events
    st.session_state["last_midi_path"] = str(midi_path)
    st.session_state["last_genre"] = genre

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
if "last_events" in st.session_state:
    events = st.session_state["last_events"]
    midi_path = Path(st.session_state["last_midi_path"])

    st.success(f"Generated {len(events)} notes/chords using the '{st.session_state['last_genre']}' model.")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Piano Roll")
        fig = plot_piano_roll(events)
        st.pyplot(fig)

    with col2:
        st.subheader("Playback & Download")
        with open(midi_path, "rb") as f:
            midi_bytes = f.read()
        st.download_button(
            "⬇️ Download generated_music.mid",
            data=midi_bytes,
            file_name="generated_music.mid",
            mime="audio/midi",
            use_container_width=True,
        )

        wav_path = try_midi_to_wav(midi_path)
        if wav_path is not None:
            st.audio(str(wav_path))
        else:
            st.info(
                "Install FluidSynth + a General MIDI soundfont on the server to "
                "enable in-browser playback. You can still download the .mid file "
                "and play it locally."
            )

    with st.expander("🎹 Generated Note Sequence"):
        st.code(", ".join(events), language="text")
else:
    st.info("Configure your settings in the sidebar and click **Generate Music** to begin.")
