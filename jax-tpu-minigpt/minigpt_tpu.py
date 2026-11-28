#!/usr/bin/env python3
"""Train a miniGPT language model with JAX and Flax NNX on a single TPU chip.

A standalone program that runs the whole job of minigpt_tpu.ipynb: it checks
the pinned stack and the TPU, downloads TinyStories if the file is missing,
trains miniGPT, prints a step-timing summary taken from the training loop and
generates a sample. The explanations, and the experiments that only teach
(looking at the data, recompiling for a new model), live in the notebook.

Install the pinned stack first (see requirements.txt), in a fresh environment:

    pip install -r requirements.txt
    python minigpt_tpu.py

Or, with uv on a Linux x86_64 TPU host:

    uv run python minigpt_tpu.py

Typical usage:

    python minigpt_tpu.py --max-steps 20
    python minigpt_tpu.py --prompt "One day" --max-new-tokens 64
"""

import argparse
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
import os
import statistics
import time
import urllib.request

import flax
from flax import nnx
import grain.python as pygrain
import jax
import jax.numpy as jnp
import optax
import pandas as pd
import tiktoken

# Pinned versions; see requirements.txt.
EXPECTED_VERSIONS = {"jax": "0.12.1", "flax": "0.12.12", "optax": "0.2.8"}
EXPECTED_LIBTPU_PREFIX = "0.0.53."

DATA_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
    "TinyStories-train.txt?download=true"
)
END_OF_TEXT = "<|endoftext|>"

# Model size. These match the original JAX miniGPT tutorial.
VOCAB_SIZE = 50257  # GPT-2 tokenizer
MAXLEN = 256
EMBED_DIM = 256
NUM_HEADS = 8
FEED_FORWARD_DIM = 256
NUM_TRANSFORMER_BLOCKS = 8
NUM_EPOCHS = 1

# Defaults for the command-line flags.
DEFAULT_DATA_FILE = "TinyStories-train.txt"
DEFAULT_MAX_STEPS = 500  # a full epoch is ~30 min on v5e-1
DEFAULT_BATCH_SIZE = 144
DEFAULT_LEARNING_RATE = 3e-4  # 1e-3 does not train this model
DEFAULT_PROMPT = "Once upon a time"
DEFAULT_MAX_NEW_TOKENS = 48
DEFAULT_SEED = 0

LOG_EVERY = 50


def check_environment() -> None:
    """Checks the pinned versions and that a TPU device is visible.

    Raises:
        RuntimeError: If a version differs from the pins or there is no TPU.
    """
    for mod in (jax, flax, optax):
        got, want = mod.__version__, EXPECTED_VERSIONS[mod.__name__]
        if got != want:
            raise RuntimeError(
                f"{mod.__name__} is {got}, expected {want}. "
                "Install requirements.txt in a fresh environment."
            )
    try:
        libtpu = version("libtpu")
    except PackageNotFoundError:
        libtpu = "(not installed)"
    if not libtpu.startswith(EXPECTED_LIBTPU_PREFIX):
        raise RuntimeError(
            f"libtpu is {libtpu}, expected {EXPECTED_LIBTPU_PREFIX}x. "
            "Install requirements.txt."
        )
    print(
        "jax",
        jax.__version__,
        "| flax",
        flax.__version__,
        "| optax",
        optax.__version__,
        "| libtpu",
        libtpu,
    )
    devices = jax.devices()
    print(devices)
    if not any(d.platform == "tpu" for d in devices):
        raise RuntimeError("No TPU device found.")


def download_data(data_file: str) -> None:
    """Downloads TinyStories to `data_file` unless the file already exists.

    Args:
        data_file: Local path of the TinyStories training text.
    """
    if not os.path.exists(data_file):
        print(f"downloading {data_file} (1.8 GB) ...")
        urllib.request.urlretrieve(DATA_URL, data_file)
    print(f"{data_file}: {os.path.getsize(data_file) / 2**30:.2f} GiB")


def causal_attention_mask(seq_len: int) -> jax.Array:
    """Return a lower-triangular mask so each position sees only the past.

    Args:
        seq_len: Sequence length.

    Returns:
        A `(seq_len, seq_len)` boolean array.
    """
    return jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))


class TransformerBlock(nnx.Module):
    """One post-norm Transformer block: causal self-attention, then an MLP."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        *,
        rngs: nnx.Rngs,
        rate: float = 0.1,
    ):
        """Initializes the block.

        Args:
            embed_dim: Width of the token embeddings.
            num_heads: Number of attention heads.
            ff_dim: Hidden width of the feed-forward layer.
            rngs: Flax NNX random number streams.
            rate: Dropout rate.
        """
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            decode=False,
            rngs=rngs,
        )
        self.norm1 = nnx.LayerNorm(embed_dim, epsilon=1e-6, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, epsilon=1e-6, rngs=rngs)
        self.dense1 = nnx.Linear(embed_dim, ff_dim, rngs=rngs)
        self.dense2 = nnx.Linear(ff_dim, embed_dim, rngs=rngs)
        self.drop1 = nnx.Dropout(rate=rate, rngs=rngs)
        self.drop2 = nnx.Dropout(rate=rate, rngs=rngs)

    def __call__(self, inputs: jax.Array, training: bool = False) -> jax.Array:
        """Applies the block.

        Args:
            inputs: Activations of shape `(batch, seq_len, embed_dim)`.
            training: Whether dropout is active.

        Returns:
            Activations of the same shape as `inputs`.
        """
        mask = causal_attention_mask(inputs.shape[1])
        attn = self.attn(inputs, mask=mask, decode=False)
        attn = self.drop1(attn, deterministic=not training)
        x = self.norm1(inputs + attn)
        ff = self.dense2(nnx.relu(self.dense1(x)))
        ff = self.drop2(ff, deterministic=not training)
        return self.norm2(x + ff)


class TokenAndPositionEmbedding(nnx.Module):
    """Sum of a learned token embedding and a learned position embedding."""

    def __init__(
        self, maxlen: int, vocab_size: int, embed_dim: int, *, rngs: nnx.Rngs
    ):
        """Initializes both embedding tables.

        Args:
            maxlen: Maximum sequence length.
            vocab_size: Number of tokens in the vocabulary.
            embed_dim: Width of the embeddings.
            rngs: Flax NNX random number streams.
        """
        self.token_emb = nnx.Embed(
            num_embeddings=vocab_size, features=embed_dim, rngs=rngs
        )
        self.pos_emb = nnx.Embed(
            num_embeddings=maxlen, features=embed_dim, rngs=rngs
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Embeds a batch of token ids.

        Args:
            x: Token ids of shape `(batch, seq_len)`.

        Returns:
            Embeddings of shape `(batch, seq_len, embed_dim)`.
        """
        return self.token_emb(x) + self.pos_emb(jnp.arange(x.shape[1]))


class MiniGPT(nnx.Module):
    """A decoder-only Transformer language model."""

    def __init__(
        self,
        maxlen: int,
        vocab_size: int,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        num_blocks: int,
        *,
        rngs: nnx.Rngs,
    ):
        """Initializes the model.

        Args:
            maxlen: Maximum sequence length.
            vocab_size: Number of tokens in the vocabulary.
            embed_dim: Width of the token embeddings.
            num_heads: Number of attention heads per block.
            ff_dim: Hidden width of each feed-forward layer.
            num_blocks: Number of Transformer blocks.
            rngs: Flax NNX random number streams.
        """
        self.embedding = TokenAndPositionEmbedding(
            maxlen, vocab_size, embed_dim, rngs=rngs
        )
        # nnx.List, not []: a plain list becomes a static attribute and the
        # model does not train.
        self.blocks = nnx.List(
            [
                TransformerBlock(embed_dim, num_heads, ff_dim, rngs=rngs)
                for _ in range(num_blocks)
            ]
        )
        self.output_layer = nnx.Linear(embed_dim, vocab_size, rngs=rngs)

    def __call__(self, inputs: jax.Array, training: bool = False) -> jax.Array:
        """Computes next-token logits.

        Args:
            inputs: Token ids of shape `(batch, seq_len)`.
            training: Whether dropout is active.

        Returns:
            Logits of shape `(batch, seq_len, vocab_size)`.
        """
        x = self.embedding(inputs)
        for block in self.blocks:
            x = block(x, training=training)
        return self.output_layer(x)


class TextDataset:
    """Stories as fixed-length, zero-padded arrays of GPT-2 token ids."""

    def __init__(
        self, data: list[str], maxlen: int, tokenizer: tiktoken.Encoding
    ):
        """Initializes the dataset.

        Args:
            data: List of story strings.
            maxlen: Length to truncate or pad each story to.
            tokenizer: The GPT-2 tokenizer.
        """
        self.data = data
        self.maxlen = maxlen
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        """Returns the number of stories."""
        return len(self.data)

    def __getitem__(self, idx: int) -> jax.Array:
        """Returns story `idx` as an int32 array of length `maxlen`."""
        ids = self.tokenizer.encode(
            self.data[idx], allowed_special={END_OF_TEXT}
        )[: self.maxlen]
        return jnp.array(ids + [0] * (self.maxlen - len(ids)), dtype=jnp.int32)


def load_and_preprocess_data(
    file_path: str,
    batch_size: int,
    maxlen: int,
    tokenizer: tiktoken.Encoding,
) -> pygrain.DataLoader:
    """Builds a Grain data loader over the stories in a text file.

    Args:
        file_path: Path to the TinyStories text file.
        batch_size: Number of stories per batch.
        maxlen: Length to truncate or pad each story to.
        tokenizer: The GPT-2 tokenizer.

    Returns:
        A `grain.python.DataLoader` that yields `(batch_size, maxlen)` arrays.
    """
    with open(file_path) as f:
        text = f.read()
    stories = [s + END_OF_TEXT for s in text.split(END_OF_TEXT) if s.strip()]
    dataset = TextDataset(
        pd.Series(stories).dropna().tolist(), maxlen, tokenizer
    )
    sampler = pygrain.IndexSampler(
        len(dataset),
        shuffle=False,
        seed=42,
        shard_options=pygrain.NoSharding(),
        num_epochs=NUM_EPOCHS,
    )
    return pygrain.DataLoader(
        data_source=dataset,
        sampler=sampler,
        operations=[pygrain.Batch(batch_size=batch_size, drop_remainder=True)],
    )


def loss_fn(model: MiniGPT, batch: jax.Array) -> jax.Array:
    """Returns the mean next-token cross-entropy over a batch.

    Args:
        model: The `MiniGPT` model.
        batch: Token ids of shape `(batch, seq_len)`.

    Returns:
        A scalar loss.
    """
    logits = model(batch[:, :-1], training=True)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits, batch[:, 1:]
    ).mean()


@nnx.jit
def train_step(
    model: MiniGPT, optimizer: nnx.Optimizer, batch: jax.Array
) -> jax.Array:
    """Runs one optimizer step and returns the loss before the update.

    Args:
        model: The `MiniGPT` model, updated in place.
        optimizer: The `nnx.Optimizer` for `model`, updated in place.
        batch: Token ids of shape `(batch, seq_len)`.

    Returns:
        The scalar loss.
    """
    loss, grads = nnx.value_and_grad(loss_fn)(model, batch)
    optimizer.update(model, grads)
    return loss


def train(
    model: MiniGPT,
    optimizer: nnx.Optimizer,
    data: Iterable[jax.Array],
    max_steps: int,
) -> list[float]:
    """Trains for up to `max_steps` steps and logs the loss periodically.

    Every step is waited on with `jax.block_until_ready` so that its wall time
    can be measured. The timed span covers the step only, not fetching the
    batch.

    Args:
        model: The `MiniGPT` model, updated in place.
        optimizer: The `nnx.Optimizer` for `model`, updated in place.
        data: Batches of token ids.
        max_steps: Maximum number of steps.

    Returns:
        The wall time of each step in seconds, in step order.
    """
    step_times = []
    start = time.perf_counter()
    for step, batch in enumerate(data):
        if step >= max_steps:
            break
        t0 = time.perf_counter()
        loss = jax.block_until_ready(train_step(model, optimizer, batch))
        step_times.append(time.perf_counter() - t0)
        if step % LOG_EVERY == 0:
            loss = float(loss)
            print(
                f"step {step:4d}  loss {loss:.4f}  "
                f"elapsed {time.perf_counter() - start:6.1f}s"
            )
    print(f"done in {time.perf_counter() - start:.1f}s")
    return step_times


def print_timing(step_times: list[float], batch_size: int, maxlen: int) -> None:
    """Prints the first-step time and the steady-state step time.

    Args:
        step_times: Wall time of each training step in seconds.
        batch_size: Number of sequences per batch.
        maxlen: Sequence length.
    """
    if not step_times:
        print("no training steps were run")
        return
    first = step_times[0]
    print(f"first step : {first:6.2f} s   (tracing + XLA compilation)")
    steady_times = step_times[1:]
    if not steady_times:
        print("steady step: n/a (only one step was run)")
        return
    steady = statistics.median(steady_times)
    print(
        f"steady step: {steady * 1000:6.1f} ms"
        f"   (median of {len(steady_times)} steps after the first)"
    )
    print(f"ratio      : {first / steady:6.0f}x")
    print(f"throughput : {batch_size * maxlen / steady:,.0f} tokens/s")


def generate(
    model: MiniGPT,
    tokenizer: tiktoken.Encoding,
    prompt: str,
    max_tokens: int = 64,
    top_k: int = 10,
    seed: int = 0,
    maxlen: int = MAXLEN,
) -> str:
    """Samples a continuation of `prompt` with top-k sampling.

    Args:
        model: The trained `MiniGPT` model.
        tokenizer: The GPT-2 tokenizer.
        prompt: Text to continue.
        max_tokens: Number of tokens to generate.
        top_k: Number of most likely tokens to sample from at each step.
        seed: Seed for the sampling key.
        maxlen: Context length of the model.

    Returns:
        The prompt followed by the generated text.
    """
    key = jax.random.key(seed)
    tokens = tokenizer.encode(prompt, allowed_special={END_OF_TEXT})
    for _ in range(max_tokens):
        window = tokens[-maxlen:]
        padded = jnp.array(
            window + [0] * (maxlen - len(window)), dtype=jnp.int32
        )[None, :]
        logits = model(padded, training=False)[0, len(window) - 1]
        top_logits, top_ids = jax.lax.top_k(logits, top_k)
        key, sub = jax.random.split(key)
        choice = jax.random.categorical(sub, top_logits)
        tokens.append(int(top_ids[choice]))
    return tokenizer.decode(tokens)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command-line flags.

    Args:
        argv: Arguments to parse; `None` reads `sys.argv`.

    Returns:
        The parsed flags.
    """
    parser = argparse.ArgumentParser(
        description="Train miniGPT on TinyStories on a single TPU chip.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-file",
        default=DEFAULT_DATA_FILE,
        help="TinyStories training text; downloaded if missing",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="number of training steps",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="sequences per batch",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help="Adam learning rate",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="text to continue after training",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="number of tokens to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="seed for the model initialisation and for sampling",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Runs the whole job: checks, data, training, timing and a sample.

    Args:
        argv: Command-line arguments; `None` reads `sys.argv`.

    Returns:
        The process exit code.
    """
    args = parse_args(argv)
    check_environment()
    download_data(args.data_file)

    tokenizer = tiktoken.get_encoding("gpt2")
    text_dl = load_and_preprocess_data(
        args.data_file, args.batch_size, MAXLEN, tokenizer
    )

    model = MiniGPT(
        MAXLEN,
        VOCAB_SIZE,
        EMBED_DIM,
        NUM_HEADS,
        FEED_FORWARD_DIM,
        NUM_TRANSFORMER_BLOCKS,
        rngs=nnx.Rngs(args.seed),
    )
    n_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
    print(f"parameters: {n_params:,}")
    optimizer = nnx.Optimizer(
        model, optax.adam(args.learning_rate), wrt=nnx.Param
    )

    step_times = train(model, optimizer, text_dl, args.max_steps)
    print_timing(step_times, args.batch_size, MAXLEN)

    print(
        generate(
            model,
            tokenizer,
            args.prompt,
            max_tokens=args.max_new_tokens,
            seed=args.seed,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
