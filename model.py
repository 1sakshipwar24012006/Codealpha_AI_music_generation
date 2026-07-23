"""
model.py
========
Deep learning model definitions for music generation.

Provides:
    - ``build_lstm_model``: the primary stacked-LSTM architecture requested
      in the spec (Embedding -> LSTM(512) -> Dropout -> LSTM(512) ->
      Dense(256) -> Dense(vocab) -> Softmax).
    - ``build_attention_lstm_model``: optional variant that adds a
      Bahdanau-style attention layer over the LSTM outputs.
    - ``build_transformer_model``: optional Transformer-encoder-based
      generator, included as an alternative architecture.

All builders return a compiled ``tf.keras.Model`` ready for ``model.fit``.
"""

from __future__ import annotations

from typing import Optional

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from utils import CONFIG, get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# 1. Primary architecture: stacked LSTM
# --------------------------------------------------------------------------- #
def build_lstm_model(
    vocab_size: int,
    sequence_length: int = CONFIG.sequence_length,
    lstm_units: int = CONFIG.lstm_units,
    dense_units: int = CONFIG.dense_units,
    dropout_rate: float = CONFIG.dropout_rate,
    embedding_dim: Optional[int] = CONFIG.embedding_dim,
    learning_rate: float = CONFIG.learning_rate,
) -> tf.keras.Model:
    """
    Build and compile the stacked-LSTM music generation model.

    Architecture:
        Input -> [Embedding] -> LSTM(units) -> Dropout -> LSTM(units)
               -> Dense(dense_units, relu) -> Dropout -> Dense(vocab_size, softmax)

    The embedding layer is optional: our preprocessing already normalizes
    the integer-encoded notes into [0, 1] floats fed directly to the first
    LSTM, matching the classic architecture. If ``embedding_dim`` is set,
    we instead embed raw integer indices, which often gives the model a
    richer representation of each note/chord.

    Args:
        vocab_size: Number of unique notes/chords in the corpus.
        sequence_length: Number of timesteps per input sequence.
        lstm_units: Number of units in each LSTM layer.
        dense_units: Number of units in the intermediate Dense layer.
        dropout_rate: Dropout probability applied after each LSTM/Dense block.
        embedding_dim: If not None, use an Embedding layer with this
            dimensionality instead of feeding normalized floats directly.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled ``tf.keras.Model``.
    """
    if embedding_dim:
        inputs = layers.Input(shape=(sequence_length,), name="note_sequence")
        x = layers.Embedding(
            input_dim=vocab_size, output_dim=embedding_dim, name="note_embedding"
        )(inputs)
    else:
        inputs = layers.Input(shape=(sequence_length, 1), name="note_sequence")
        x = inputs

    x = layers.LSTM(lstm_units, return_sequences=True, name="lstm_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)
    x = layers.LSTM(lstm_units, name="lstm_2")(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(x)
    x = layers.Dropout(dropout_rate / 2, name="dropout_3")(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="next_note")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="lstm_music_generator")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# --------------------------------------------------------------------------- #
# 2. Optional: LSTM + Attention
# --------------------------------------------------------------------------- #
class BahdanauAttention(layers.Layer):
    """
    Simple additive (Bahdanau-style) attention layer.

    Learns a weighted sum over LSTM hidden states across the time axis,
    letting the model focus on the most relevant past notes when
    predicting the next one -- rather than relying solely on the final
    LSTM hidden state.
    """

    def __init__(self, units: int, **kwargs):
        super().__init__(**kwargs)
        self.W = layers.Dense(units)
        self.V = layers.Dense(1)

    def call(self, hidden_states: tf.Tensor) -> tf.Tensor:
        # hidden_states: (batch, timesteps, features)
        score = self.V(tf.nn.tanh(self.W(hidden_states)))  # (batch, timesteps, 1)
        attention_weights = tf.nn.softmax(score, axis=1)  # (batch, timesteps, 1)
        context_vector = attention_weights * hidden_states
        context_vector = tf.reduce_sum(context_vector, axis=1)  # (batch, features)
        return context_vector


def build_attention_lstm_model(
    vocab_size: int,
    sequence_length: int = CONFIG.sequence_length,
    lstm_units: int = CONFIG.lstm_units,
    dense_units: int = CONFIG.dense_units,
    dropout_rate: float = CONFIG.dropout_rate,
    learning_rate: float = CONFIG.learning_rate,
) -> tf.keras.Model:
    """
    Build and compile an LSTM model augmented with an attention layer.

    Same overall shape as ``build_lstm_model`` but replaces the final
    LSTM's last-hidden-state output with an attention-weighted context
    vector computed over every timestep of the second LSTM.

    Args:
        vocab_size: Number of unique notes/chords in the corpus.
        sequence_length: Number of timesteps per input sequence.
        lstm_units: Number of units in each LSTM layer.
        dense_units: Number of units in the intermediate Dense layer.
        dropout_rate: Dropout probability.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled ``tf.keras.Model``.
    """
    inputs = layers.Input(shape=(sequence_length, 1), name="note_sequence")
    x = layers.LSTM(lstm_units, return_sequences=True, name="lstm_1")(inputs)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)
    x = layers.LSTM(lstm_units, return_sequences=True, name="lstm_2")(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)
    context = BahdanauAttention(lstm_units, name="attention")(x)
    x = layers.Dense(dense_units, activation="relu", name="dense_1")(context)
    x = layers.Dropout(dropout_rate / 2, name="dropout_3")(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="next_note")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="attention_lstm_music_generator")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# --------------------------------------------------------------------------- #
# 3. Optional: Transformer-based generator
# --------------------------------------------------------------------------- #
class TransformerBlock(layers.Layer):
    """A standard pre-norm Transformer encoder block."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim // num_heads)
        self.ffn = models.Sequential(
            [layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)]
        )
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(dropout_rate)
        self.drop2 = layers.Dropout(dropout_rate)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        attn_out = self.att(x, x)
        attn_out = self.drop1(attn_out, training=training)
        out1 = self.norm1(x + attn_out)
        ffn_out = self.ffn(out1)
        ffn_out = self.drop2(ffn_out, training=training)
        return self.norm2(out1 + ffn_out)


class PositionalEncoding(layers.Layer):
    """Learned positional embedding added to note embeddings."""

    def __init__(self, sequence_length: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.pos_emb = layers.Embedding(input_dim=sequence_length, output_dim=embed_dim)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        positions = tf.range(start=0, limit=tf.shape(x)[1], delta=1)
        return x + self.pos_emb(positions)


def build_transformer_model(
    vocab_size: int,
    sequence_length: int = CONFIG.sequence_length,
    embed_dim: int = 256,
    num_heads: int = 8,
    ff_dim: int = 512,
    num_blocks: int = 4,
    dropout_rate: float = 0.2,
    learning_rate: float = CONFIG.learning_rate,
) -> tf.keras.Model:
    """
    Build and compile a Transformer-encoder-based next-note predictor.

    An alternative to the LSTM architecture: encodes the input sequence
    with self-attention blocks instead of recurrence, then pools and
    classifies the next note. Included as the optional "Transformer
    Version" from the spec.

    Args:
        vocab_size: Number of unique notes/chords in the corpus.
        sequence_length: Number of timesteps per input sequence.
        embed_dim: Embedding / model dimensionality.
        num_heads: Number of self-attention heads per block.
        ff_dim: Hidden size of the feed-forward sub-layer.
        num_blocks: Number of stacked Transformer blocks.
        dropout_rate: Dropout probability.
        learning_rate: Adam optimizer learning rate.

    Returns:
        A compiled ``tf.keras.Model``.
    """
    inputs = layers.Input(shape=(sequence_length,), name="note_sequence")
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="note_embedding")(inputs)
    x = PositionalEncoding(sequence_length, embed_dim, name="positional_encoding")(x)
    x = layers.Dropout(dropout_rate)(x)

    for i in range(num_blocks):
        x = TransformerBlock(embed_dim, num_heads, ff_dim, dropout_rate, name=f"transformer_block_{i}")(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(ff_dim, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="next_note")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="transformer_music_generator")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_summary_str(model: tf.keras.Model) -> str:
    """Capture ``model.summary()`` output as a string (useful for the UI/logs)."""
    lines: list[str] = []
    model.summary(print_fn=lambda line: lines.append(line))
    return "\n".join(lines)


if __name__ == "__main__":
    # Quick sanity check / architecture display
    demo_vocab_size = 300
    m = build_lstm_model(vocab_size=demo_vocab_size, embedding_dim=None)
    print(get_model_summary_str(m))
