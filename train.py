"""
train.py
========
Trains the LSTM music generation model on preprocessed sequences for a
given genre, with EarlyStopping + ModelCheckpoint, and saves a training
loss/accuracy curve plot.

Usage:
    python train.py --genre classical --epochs 100 --batch_size 64
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # headless backend, safe for servers / no display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from model import build_attention_lstm_model, build_lstm_model, build_transformer_model, get_model_summary_str
from utils import CONFIG, ensure_dir, get_logger, load_pickle, save_pickle

log = get_logger(__name__)


def load_training_data(genre: str):
    """
    Load the pickled preprocessed data for ``genre``.

    Raises:
        FileNotFoundError: if preprocessing hasn't been run for this genre yet.
    """
    path = CONFIG.genre_processed_path(genre)
    if not path.exists():
        raise FileNotFoundError(
            f"No processed data found for genre '{genre}' at {path}.\n"
            f"Run `python preprocessing.py --genre {genre}` first."
        )
    data = load_pickle(path)
    log.info(
        "Loaded data for '%s': %d sequences, vocab size %d, %d songs",
        genre,
        data["X"].shape[0],
        data["vocab_size"],
        data.get("num_songs", "?"),
    )
    return data


def get_callbacks(genre: str) -> list:
    """Build the standard EarlyStopping / ModelCheckpoint / ReduceLROnPlateau callbacks."""
    ensure_dir(CONFIG.model_dir)
    checkpoint_path = CONFIG.genre_model_path(genre)

    callbacks = [
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]
    return callbacks


def plot_history(history: tf.keras.callbacks.History, genre: str) -> Path:
    """
    Plot training/validation loss and accuracy curves and save to disk.

    Args:
        history: The ``History`` object returned by ``model.fit``.
        genre: Genre label, used for the output filename and plot title.

    Returns:
        Path to the saved PNG file.
    """
    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(hist.get("loss", []), label="Training Loss")
    if "val_loss" in hist:
        axes[0].plot(hist["val_loss"], label="Validation Loss")
    axes[0].set_title(f"Loss - {genre}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "accuracy" in hist:
        axes[1].plot(hist["accuracy"], label="Training Accuracy")
        if "val_accuracy" in hist:
            axes[1].plot(hist["val_accuracy"], label="Validation Accuracy")
        axes[1].set_title(f"Accuracy - {genre}")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_path = CONFIG.genre_loss_plot_path(genre)
    ensure_dir(out_path.parent)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info("Saved training curves -> %s", out_path)
    return out_path


def train(
    genre: str = "classical",
    epochs: int = CONFIG.epochs,
    batch_size: int = CONFIG.batch_size,
    architecture: str = "lstm",
    use_embedding: bool = False,
) -> None:
    """
    Full training routine: load data -> build model -> fit -> save -> plot.

    Args:
        genre: Which genre's preprocessed data to train on.
        epochs: Max number of epochs (EarlyStopping may stop sooner).
        batch_size: Mini-batch size.
        architecture: One of "lstm", "attention", "transformer".
        use_embedding: If True and architecture == "lstm", use the
            Embedding-layer variant instead of feeding normalized floats.
    """
    data = load_training_data(genre)
    X, y, vocab_size = data["X"], data["y"], data["vocab_size"]
    sequence_length = data["sequence_length"]

    # For embedding-based / transformer models, the input needs to be
    # integer indices of shape (samples, timesteps), not the normalized
    # float (samples, timesteps, 1) array used by the plain LSTM.
    if architecture == "transformer" or (architecture == "lstm" and use_embedding):
        X = (X.squeeze(-1) * (vocab_size - 1)).round().astype("int32")

    log.info("Building '%s' model (vocab_size=%d, seq_len=%d)", architecture, vocab_size, sequence_length)
    if architecture == "attention":
        model = build_attention_lstm_model(vocab_size=vocab_size, sequence_length=sequence_length)
    elif architecture == "transformer":
        model = build_transformer_model(vocab_size=vocab_size, sequence_length=sequence_length)
    else:
        model = build_lstm_model(
            vocab_size=vocab_size,
            sequence_length=sequence_length,
            embedding_dim=CONFIG.embedding_dim if use_embedding else None,
        )

    print(get_model_summary_str(model))

    callbacks = get_callbacks(genre)

    start = time.time()
    history = model.fit(
        X,
        y,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=CONFIG.validation_split,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - start
    log.info("Training finished in %.1f seconds", elapsed)

    # Ensure the best model is saved even if ModelCheckpoint's monitored
    # metric never improved past the very first epoch (edge case on tiny data).
    ensure_dir(CONFIG.model_dir)
    final_path = CONFIG.genre_model_path(genre)
    if not final_path.exists():
        model.save(final_path)
        log.info("Saved final model -> %s", final_path)

    save_pickle(history.history, CONFIG.genre_history_path(genre))
    plot_history(history, genre)

    best_val_loss = min(history.history.get("val_loss", [float("nan")]))
    best_val_acc = max(history.history.get("val_accuracy", [float("nan")]))
    log.info("Best val_loss=%.4f | Best val_accuracy=%.4f", best_val_loss, best_val_acc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the music generation model.")
    parser.add_argument("--genre", type=str, default="classical", help="Genre to train on.")
    parser.add_argument("--epochs", type=int, default=CONFIG.epochs, help="Max training epochs.")
    parser.add_argument("--batch_size", type=int, default=CONFIG.batch_size, help="Mini-batch size.")
    parser.add_argument(
        "--architecture",
        type=str,
        default="lstm",
        choices=["lstm", "attention", "transformer"],
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--use_embedding",
        action="store_true",
        help="Use an Embedding layer instead of normalized-float input (LSTM only).",
    )
    args = parser.parse_args()

    train(
        genre=args.genre,
        epochs=args.epochs,
        batch_size=args.batch_size,
        architecture=args.architecture,
        use_embedding=args.use_embedding,
    )
