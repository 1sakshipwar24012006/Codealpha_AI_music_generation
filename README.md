# 🎵 AI Music Generation

Generate original music with a deep-learning model trained on MIDI files.
The project learns note/chord patterns from a corpus of MIDI songs using a
stacked-LSTM (with optional Attention and Transformer variants), then
autoregressively generates brand-new sequences that can be exported as a
`.mid` file, visualized as a piano roll, and played back — all from a
Streamlit web app.

---

## 📖 Project Overview

| Stage | Script | What it does |
|---|---|---|
| 1. Collect | `dataset/<genre>/*.mid` | You supply a folder of MIDI files per genre |
| 2. Preprocess | `preprocessing.py` | Parses MIDI with `music21`, extracts notes/chords, builds vocabulary, generates 100-step training sequences |
| 3. Model | `model.py` | Defines the LSTM (+ optional Attention / Transformer) architecture |
| 4. Train | `train.py` | Trains with EarlyStopping + ModelCheckpoint, saves loss/accuracy curves |
| 5. Generate | `generate.py` | Loads the trained model, seeds it, samples 500 new notes, writes a MIDI file |
| 6. UI | `app.py` | Streamlit app to configure, generate, visualize, play, and download music |

---

## ✨ Features

- **End-to-end pipeline**: raw MIDI → trained model → generated `.mid` file
- **Stacked LSTM architecture**: `LSTM(512) → Dropout → LSTM(512) → Dense(256) → Dense(vocab) → Softmax`
- **Optional Attention-augmented LSTM** (`model.py: build_attention_lstm_model`)
- **Optional Transformer-based generator** (`model.py: build_transformer_model`)
- **Genre selection** — train and generate separate models per genre (classical / jazz / pop / your own)
- **Temperature-controlled sampling** (0.2 = conservative, 2.0 = highly creative)
- **Streamlit UI** with:
  - Genre dropdown
  - Optional MIDI upload used as a custom seed
  - Progress bar while generating
  - Piano-roll visualization (matplotlib)
  - Generated note sequence viewer
  - Download button for the generated MIDI
  - In-browser playback (via FluidSynth, if installed)
  - Dataset/vocabulary/training evaluation panel
- **Training evaluation**: automatically saved loss & accuracy curves, vocabulary size, dataset size, best val loss/accuracy
- Clean, modular, type-hinted, exception-handled, OOP-where-appropriate codebase

---

## 🗂 Project Structure

```
music-generation-ai/
│
├── dataset/
│   ├── classical/         # put your .mid files here
│   ├── jazz/
│   └── pop/
│
├── preprocessing.py       # MIDI -> training sequences
├── model.py                # LSTM / Attention-LSTM / Transformer architectures
├── train.py                # training loop, callbacks, loss curve plotting
├── generate.py             # seed -> autoregressive generation -> MIDI
├── app.py                  # Streamlit UI
├── utils.py                 # shared config, logging, IO helpers
├── requirements.txt
├── README.md
│
├── processed_data/         # pickled (X, y, vocab) per genre — created by preprocessing.py
├── saved_model/            # best model, history, loss-curve PNG per genre — created by train.py
└── output/                 # generated_music.mid — created by generate.py / app.py
```

---

## 🛠 Installation

Requires **Python 3.11**.

```bash
git clone <this-repo-url>
cd music-generation-ai

python3.11 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> If you don't have a GPU, install `tensorflow-cpu` instead of `tensorflow`
> in `requirements.txt` for a lighter install.

---

## 🎼 Dataset Download Instructions

Place MIDI files inside `dataset/<genre>/` (any nested sub-folders are fine —
they're searched recursively). Suggested public datasets:

- **[MAESTRO Dataset](https://magenta.tensorflow.org/datasets/maestro)** — ~200 hours of virtuosic piano performances
- **[Nottingham Dataset](https://github.com/jukedeck/nottingham-dataset)** — ~1200 folk/jazz tunes
- **[Classical Piano MIDI Page](http://www.piano-midi.de/)** — classical piano pieces by composer
- **[Lakh MIDI Dataset](https://colinraffel.com/projects/lakh/)** — 176,000+ MIDI files across many genres

Example layout:

```
dataset/
├── classical/
│   ├── chopin/*.mid
│   └── beethoven/*.mid
├── jazz/
│   └── *.mid
└── pop/
    └── *.mid
```

You only need MIDI files for the genre(s) you intend to train.

---

## 🚀 Training Steps

**1. Preprocess a genre's MIDI files:**

```bash
python preprocessing.py --genre classical
```

This parses every MIDI file in `dataset/classical/`, extracts notes/chords,
builds a vocabulary, creates sliding-window sequences of length 100, and
saves everything to `processed_data/classical_data.pkl`.

**2. Train the model:**

```bash
python train.py --genre classical --epochs 100 --batch_size 64
```

Optional flags:
```bash
python train.py --genre jazz --architecture attention     # LSTM + Attention
python train.py --genre pop --architecture transformer     # Transformer version
python train.py --genre classical --use_embedding           # Embedding-layer LSTM variant
```

This trains with `EarlyStopping` (patience=10, restores best weights),
`ModelCheckpoint` (saves best `val_loss` model), and `ReduceLROnPlateau`.
Outputs land in `saved_model/`:
- `<genre>_best_model.keras` — the trained model
- `<genre>_history.pkl` — full training history
- `<genre>_loss_curve.png` — loss & accuracy plots

Repeat steps 1–2 for each genre you want available in the app.

**3. Generate music from the command line (optional):**

```bash
python generate.py --genre classical --length 500 --temperature 1.0
```

Writes `output/generated_music.mid`.

---

## 🖥 Running the Streamlit App

```bash
streamlit run app.py
```

Then open the printed local URL (typically `http://localhost:8501`).

In the app you can:
1. Pick a **genre** (only genres with a trained model appear)
2. Adjust the **temperature** slider (0.2 → 2.0)
3. Choose how many **notes to generate**
4. Optionally **upload a MIDI file** to seed generation instead of a random seed
5. Click **Generate Music** and watch the progress bar
6. View the **piano roll**, the **note sequence**, and **download** the `.mid`
7. **Play back** the result in-browser (requires FluidSynth + soundfont, see below)

### MIDI → WAV playback (optional)

To enable in-browser audio playback, install FluidSynth and a General MIDI
soundfont at the OS level:

```bash
# Debian/Ubuntu
sudo apt-get install fluidsynth
sudo mkdir -p /usr/share/sounds/sf2
# download a soundfont, e.g. FluidR3_GM.sf2, into /usr/share/sounds/sf2/
```

If FluidSynth/soundfont aren't found, the app still works — you just won't
get in-browser playback, only the `.mid` download (which plays fine in any
local MIDI player, DAW, or `pygame`).

---

## 🎧 Sample Outputs

After training and generating, you'll find:
- `output/generated_music.mid` — the generated piece
- `saved_model/<genre>_loss_curve.png` — training curves for that genre

*(Add your own generated audio/MIDI samples here once you've trained a model.)*

---

## 📸 Screenshots

*(Add screenshots of the Streamlit app here: sidebar controls, piano roll, playback panel.)*

```
assets/screenshot_sidebar.png
assets/screenshot_pianoroll.png
assets/screenshot_playback.png
```

---

## 📊 Evaluation Metrics Shown in the App

- Vocabulary size (unique notes/chords)
- Number of training sequences
- Number of songs parsed / total events
- Best validation loss & accuracy
- Training vs. validation loss curves (and accuracy, if available)

---

## 🔮 Future Improvements

- Multi-track / multi-instrument generation (drums, bass, melody together)
- Conditional generation (e.g. condition on tempo, key, or mood tag)
- Beam search / nucleus sampling as alternatives to temperature sampling
- Fine-tune a pretrained symbolic-music Transformer (e.g. Music Transformer, MuseNet-style) instead of training from scratch
- Bar-level / rhythm-aware tokenization instead of flat event sequences
- Human-in-the-loop editing of generated output directly in the UI
- Dockerfile + hosted demo

---

## 🧩 Code Quality Notes

- Fully modular: each pipeline stage is its own file with a clear public API
- Type hints throughout (`from __future__ import annotations` + `typing`)
- Docstrings on every public class/function
- Centralized `Config` dataclass (`utils.py`) instead of scattered magic numbers
- Defensive exception handling around MIDI parsing (corrupt files are skipped, not fatal)
- Reusable helpers (`sample_with_temperature`, `build_vocabulary`, pickle I/O, etc.)
- `MidiPreprocessor` and `MusicGenerator` are small, testable classes rather than free-floating scripts
#   C o d e a l p h a _ A I _ m u s i c _ g e n e r a t i o n  
 