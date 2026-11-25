#!/usr/bin/env python3
"""Generate minigpt_tpu.ipynb and minigpt_tpu.py from one source.

Editing here keeps diffs readable and keeps the notebook and the script identical in what they
run. Cells that use notebook shell lines (`!wget`, `!pip`, `!head`) carry a plain-Python
equivalent for the script through the `py=` argument; `py=""` leaves the cell out of the script.
"""
import json, pathlib

# nbformat joins the "source" list with no separator, so every line except the last must keep
# its trailing newline. Splitting on "\n" drops them and the cell collapses into one line.
def _lines(src): return src.splitlines(keepends=True)

script = []   # (kind, text) pieces of minigpt_tpu.py, in notebook order

def md(src):
    src = src.strip()
    head = src.split("\n")[0]
    if head.startswith("## "):          # section headings become comment banners in the script
        script.append(("heading", head[3:]))
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}

def code(src, py=None):
    src = src.strip("\n")
    body = src if py is None else py.strip("\n")
    if body:
        script.append(("code", body))
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": _lines(src)}

cells = []

cells.append(md("""
# Train a miniGPT language model with JAX on a single TPU

Adapted from the official [JAX miniGPT tutorial](https://docs.jaxstack.ai/en/latest/JAX_for_LLM_pretraining.html)
for the **single-chip TPU** that Colab provides.

**What changed and why.** The original builds its headline feature on a `(4, 2)` device mesh —
4-way data parallel by 2-way tensor parallel — which needs 8 devices and targets Kaggle's
TPU v5e-8. Colab offers **v5e-1 and v6e-1, one chip**, so none of that runs here. Rather than
leave dead code behind a `device_count() == 1` branch, the sharding is removed entirely and the
notebook focuses on what a single chip can actually teach. Multi-device parallelism belongs in
its own notebook on 8-chip hardware.

**You will:**
1. Build miniGPT with Flax NNX
2. Train it on TinyStories
3. Generate text
4. Look at *why* the first step is slow and how batch size moves throughput

Measured on Colab **TPU v5e-1** with `jax 0.12.1`, 2026-11-25.
"""))

cells.append(md("""
## 1. Get the data first

TinyStories is **1.8 GB**. On Colab the download took 14 seconds when this was last run
(2026-11-25, about 138 MB/s); on a slower connection it can take a few minutes. The cell blocks
until it finishes.
"""))

cells.append(code("""
!wget -q --show-progress \\
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt?download=true" \\
  -O TinyStories-train.txt
!ls -lh TinyStories-train.txt
""", py="""
import os
import urllib.request

DATA_FILE = "TinyStories-train.txt"
DATA_URL = ("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
            "TinyStories-train.txt?download=true")
if not os.path.exists(DATA_FILE):
    print(f"downloading {DATA_FILE} (1.8 GB) ...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
print(f"{DATA_FILE}: {os.path.getsize(DATA_FILE) / 2**30:.2f} GiB")
"""))

cells.append(md("""
Look at what was downloaded before building anything on it. The file is plain text: short
stories in simple English, separated by the marker `<|endoftext|>`. The data pipeline in
section 5 splits on that marker, so each story becomes one training example.
"""))

cells.append(code("""
!head -n 20 TinyStories-train.txt
!echo "---"
!echo "stories: $(grep -c '<|endoftext|>' TinyStories-train.txt)"
""", py="""
with open(DATA_FILE, "r") as f:
    for _ in range(20):
        print(f.readline(), end="")
print("---")
with open(DATA_FILE, "r") as f:
    print("stories:", sum(line.count("<|endoftext|>") for line in f))
"""))

cells.append(md("""
## 2. Pin the environment

Colab preinstalls `jax 0.11.2` with `flax 0.11.2`, and **that pair cannot import `flax.nnx`** —
the old Flax reaches for `jax._src.core.mutable_array`, which this JAX no longer has. So a newer
Flax is required, not optional.

Every version is pinned. A notebook that floats on whatever the runtime happens to ship stops
being reproducible the moment the runtime moves.

`jax[tpu]==0.12.1` also replaces the TPU runtime library: it requires `libtpu 0.0.53`, while the
Colab image this notebook was first written against shipped `0.0.50`.
"""))

cells.append(code("""
!pip install -q \\
    "jax[tpu]==0.12.1" \\
    "flax==0.12.12" \\
    "optax==0.2.8" \\
    "grain==0.2.18" \\
    "tiktoken==0.14.0"
""", py=""))

cells.append(md("""
### Restart the runtime now

**Runtime > Restart session**, then continue from the next cell.

`pip` wrote new files to disk, but Python keeps the already-imported modules. Skip the restart
and you get the old JAX with the new Flax — which fails with the same `mutable_array`
`ImportError` described above. The next cell asserts the versions so this cannot pass silently.
"""))

cells.append(code("""
from importlib.metadata import version

import jax, flax, optax

EXPECTED = {"jax": "0.12.1", "flax": "0.12.12", "optax": "0.2.8"}
for mod in (jax, flax, optax):
    got, want = mod.__version__, EXPECTED[mod.__name__]
    assert got == want, (
        f"{mod.__name__} is {got}, expected {want}. "
        "Restart the runtime (Runtime > Restart session) and run this cell again."
    )

assert version("libtpu").startswith("0.0.53"), (
    f"libtpu is {version('libtpu')}, expected 0.0.53.x. "
    "Run the install cell, then restart the runtime."
)

print("jax", jax.__version__, "| flax", flax.__version__, "| optax", optax.__version__,
      "| libtpu", version("libtpu"))
print(jax.devices())
assert any(d.platform == "tpu" for d in jax.devices()), \\
    "No TPU. Runtime > Change runtime type > TPU."
""", py="""
from importlib.metadata import version

import jax, flax, optax

EXPECTED = {"jax": "0.12.1", "flax": "0.12.12", "optax": "0.2.8"}
for mod in (jax, flax, optax):
    got, want = mod.__version__, EXPECTED[mod.__name__]
    assert got == want, (
        f"{mod.__name__} is {got}, expected {want}. Install requirements.txt in a fresh environment."
    )

assert version("libtpu").startswith("0.0.53"), (
    f"libtpu is {version('libtpu')}, expected 0.0.53.x. Install requirements.txt."
)

print("jax", jax.__version__, "| flax", flax.__version__, "| optax", optax.__version__,
      "| libtpu", version("libtpu"))
print(jax.devices())
assert any(d.platform == "tpu" for d in jax.devices()), "No TPU device found."
"""))

cells.append(md("""
## 3. Imports and hyperparameters

These match the original tutorial. `batch_size = 144` was chosen there for 8 devices; it was
re-measured here and still works on one chip, so it stays (see the last section).
"""))

cells.append(code("""
import time
import jax.numpy as jnp
import optax
import pandas as pd
import tiktoken
import grain.python as pygrain
from flax import nnx

vocab_size = 50257          # GPT-2 tokenizer
maxlen = 256
embed_dim = 256
num_heads = 8
feed_forward_dim = 256
num_transformer_blocks = 8
batch_size = 144
num_epochs = 1
max_steps = 500             # cap the run; a full epoch is ~30 min on v5e-1
learning_rate = 3e-4        # 1e-3 does not train this model; see section 6
"""))

cells.append(md("""
## 4. The model

Note `nnx.List` rather than a plain Python list. Assigning a bare list makes Flax treat it as a
*static* attribute and the model will not train:

```
ValueError: Found data on value of type '<class 'list'>' assigned to static attribute 'blocks'
```
"""))

cells.append(code("""
def causal_attention_mask(seq_len):
    return jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))


class TransformerBlock(nnx.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, *, rngs, rate=0.1):
        self.attn = nnx.MultiHeadAttention(
            num_heads=num_heads, in_features=embed_dim, qkv_features=embed_dim,
            decode=False, rngs=rngs,
        )
        self.norm1 = nnx.LayerNorm(embed_dim, epsilon=1e-6, rngs=rngs)
        self.norm2 = nnx.LayerNorm(embed_dim, epsilon=1e-6, rngs=rngs)
        self.dense1 = nnx.Linear(embed_dim, ff_dim, rngs=rngs)
        self.dense2 = nnx.Linear(ff_dim, embed_dim, rngs=rngs)
        self.drop1 = nnx.Dropout(rate=rate, rngs=rngs)
        self.drop2 = nnx.Dropout(rate=rate, rngs=rngs)

    def __call__(self, inputs, training=False):
        mask = causal_attention_mask(inputs.shape[1])
        attn = self.attn(inputs, mask=mask, decode=False)
        attn = self.drop1(attn, deterministic=not training)
        x = self.norm1(inputs + attn)
        ff = self.dense2(nnx.relu(self.dense1(x)))
        ff = self.drop2(ff, deterministic=not training)
        return self.norm2(x + ff)


class TokenAndPositionEmbedding(nnx.Module):
    def __init__(self, maxlen, vocab_size, embed_dim, *, rngs):
        self.token_emb = nnx.Embed(num_embeddings=vocab_size, features=embed_dim, rngs=rngs)
        self.pos_emb = nnx.Embed(num_embeddings=maxlen, features=embed_dim, rngs=rngs)

    def __call__(self, x):
        return self.token_emb(x) + self.pos_emb(jnp.arange(x.shape[1]))


class MiniGPT(nnx.Module):
    def __init__(self, maxlen, vocab_size, embed_dim, num_heads, ff_dim, num_blocks, *, rngs):
        self.embedding = TokenAndPositionEmbedding(maxlen, vocab_size, embed_dim, rngs=rngs)
        # nnx.List, not [] — see the note above.
        self.blocks = nnx.List(
            [TransformerBlock(embed_dim, num_heads, ff_dim, rngs=rngs) for _ in range(num_blocks)]
        )
        self.output_layer = nnx.Linear(embed_dim, vocab_size, rngs=rngs)

    def __call__(self, inputs, training=False):
        x = self.embedding(inputs)
        for block in self.blocks:
            x = block(x, training=training)
        return self.output_layer(x)


model = MiniGPT(maxlen, vocab_size, embed_dim, num_heads, feed_forward_dim,
                num_transformer_blocks, rngs=nnx.Rngs(0))
n_params = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
print(f"parameters: {n_params:,}")
"""))

cells.append(md("## 5. Data pipeline"))

cells.append(code("""
tokenizer = tiktoken.get_encoding("gpt2")


class TextDataset:
    def __init__(self, data, maxlen):
        self.data = data
        self.maxlen = maxlen

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids = tokenizer.encode(self.data[idx], allowed_special={"<|endoftext|>"})[: self.maxlen]
        return jnp.array(ids + [0] * (self.maxlen - len(ids)), dtype=jnp.int32)


def load_and_preprocess_data(file_path, batch_size, maxlen):
    with open(file_path, "r") as f:
        text = f.read()
    stories = [s + "<|endoftext|>" for s in text.split("<|endoftext|>") if s.strip()]
    dataset = TextDataset(pd.Series(stories).dropna().tolist(), maxlen)
    sampler = pygrain.IndexSampler(
        len(dataset), shuffle=False, seed=42,
        shard_options=pygrain.NoSharding(), num_epochs=num_epochs,
    )
    return pygrain.DataLoader(
        data_source=dataset, sampler=sampler,
        operations=[pygrain.Batch(batch_size=batch_size, drop_remainder=True)],
    )


text_dl = load_and_preprocess_data("TinyStories-train.txt", batch_size, maxlen)
"""))

cells.append(md("""
## 6. Loss and training step

`nnx.jit` compiles the whole step. The first call pays for tracing and XLA compilation; later
calls with the same model and optimizer objects reuse the compiled program. Section 8 measures
that gap.

The learning rate is `3e-4`. With `1e-3` and no warmup this model stops learning almost at once:
measured on this notebook, the loss stays between 4.7 and 5.4 for 500 steps and generation
returns mostly `!` (token 0, the padding value). With `3e-4` the loss reaches about 3.1 by step
300 and the samples read as TinyStories.
"""))

cells.append(code("""
def loss_fn(model, batch):
    logits = model(batch[:, :-1], training=True)
    return optax.softmax_cross_entropy_with_integer_labels(logits, batch[:, 1:]).mean()


@nnx.jit
def train_step(model, optimizer, batch):
    loss, grads = nnx.value_and_grad(loss_fn)(model, batch)
    optimizer.update(model, grads)
    return loss


optimizer = nnx.Optimizer(model, optax.adam(learning_rate), wrt=nnx.Param)
"""))

cells.append(md("""
## 7. Train

Capped at `max_steps` so the cell finishes in a couple of minutes. A full epoch over TinyStories
is roughly 30 minutes at about 130 ms per step.

Watch the `elapsed` column. Step 0 appears only after about 45 seconds, and from then on every
50 steps take under 10 seconds. Section 8 takes that first step apart.
"""))

cells.append(code("""
losses, start = [], time.perf_counter()
for step, batch in enumerate(text_dl):
    if step >= max_steps:
        break
    loss = train_step(model, optimizer, batch)
    if step % 50 == 0:
        loss = float(loss)
        losses.append((step, loss))
        print(f"step {step:4d}  loss {loss:.4f}  elapsed {time.perf_counter() - start:6.1f}s")
print(f"done in {time.perf_counter() - start:.1f}s")
"""))

cells.append(md("""
## 8. Why the first step is slow

In section 7, step 0 took about 45 seconds and the following steps about 0.13 seconds each. This
section isolates that difference by timing a single step: once cold, then five more times.

It uses a second model, `m2`, instead of `model`. Timing runs real optimizer updates on one
repeated batch, and doing that to `model` would change the text generated in section 10.
"""))

cells.append(code("""
batch = next(iter(text_dl))

m2 = MiniGPT(maxlen, vocab_size, embed_dim, num_heads, feed_forward_dim,
             num_transformer_blocks, rngs=nnx.Rngs(1))
o2 = nnx.Optimizer(m2, optax.adam(learning_rate), wrt=nnx.Param)

t0 = time.perf_counter()
jax.block_until_ready(train_step(m2, o2, batch))
first = time.perf_counter() - t0

times = []
for _ in range(5):
    t0 = time.perf_counter()
    jax.block_until_ready(train_step(m2, o2, batch))
    times.append(time.perf_counter() - t0)
steady = sorted(times)[len(times) // 2]

print(f"first step : {first:6.2f} s   (tracing + XLA compilation)")
print(f"steady step: {steady * 1000:6.1f} ms")
print(f"ratio      : {first / steady:6.0f}x")
print(f"throughput : {batch.shape[0] * maxlen / steady:,.0f} tokens/s")
"""))

cells.append(md("""
The first step is slow because of tracing and XLA compilation, not because of the computation:
the same step takes about 0.13 seconds once the compiled program exists.

**The first step is slow again here, even though section 7 already compiled `train_step`.**
Measured on this notebook (Colab v5e-1, `jax 0.12.1`, `flax 0.12.12`):

| Call | Time |
|---|---:|
| new model and new optimizer, first call | 45.6 s |
| same model and optimizer, second call | 0.13 s |
| same model, **new optimizer**, first call | 46.0 s |
| an earlier model and optimizer pair, called again afterwards | 0.13 s |

So the compiled program is reused only for the same model and optimizer objects; a new instance
of either compiles again, even with an identical architecture and batch shape. In practice:
build the model and optimizer once, outside any loop, and keep passing the same objects.
Why `nnx.jit` keys its cache this way was not investigated here.

**`jax.block_until_ready` is not optional.** JAX dispatches asynchronously, so timing without it
measures how fast Python queued the work, not how fast the TPU did it.
"""))

cells.append(md("""
## 9. Batch size and throughput

Measured on Colab v5e-1 with this model and `jax 0.12.1`, 2026-11-25. Steady is the median of
ten steps after the first:

| batch | first step | steady | tokens/s |
|---:|---:|---:|---:|
| 16 | 32.98 s | 23.2 ms | 176,384 |
| 32 | 44.12 s | 35.1 ms | 233,080 |
| 64 | 42.93 s | 62.8 ms | 260,976 |
| **144** | 45.80 s | 130.3 ms | **282,828** |

Nine times the batch buys 1.6x the throughput: the step time grows more slowly than the batch
at the small end (16 to 32 costs 1.5x the time for 2x the tokens) and closer to proportion
at the large end (64 to 144 costs 2.1x the time for 2.25x the tokens). Where the fixed per-step time goes was not profiled here. Since the
largest batch is still the fastest per token, `batch_size = 144` — the value the original
tutorial picked for eight devices — is a reasonable default on one chip too.

It also fits: no out-of-memory at 144 on v5e-1.
"""))

cells.append(md("""
## 10. Generate text
"""))

cells.append(code("""
def generate(model, prompt, max_tokens=64, top_k=10, seed=0):
    key = jax.random.key(seed)
    tokens = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
    for _ in range(max_tokens):
        window = tokens[-maxlen:]
        padded = jnp.array(window + [0] * (maxlen - len(window)), dtype=jnp.int32)[None, :]
        logits = model(padded, training=False)[0, len(window) - 1]
        top_logits, top_ids = jax.lax.top_k(logits, top_k)
        key, sub = jax.random.split(key)
        choice = jax.random.categorical(sub, top_logits)
        tokens.append(int(top_ids[choice]))
    return tokenizer.decode(tokens)


print(generate(model, "Once upon a time", max_tokens=48))
"""))

cells.append(md("""
## What this notebook does not cover

**Multi-device parallelism.** The original tutorial's `(4, 2)` mesh needs 8 chips. Colab gives
one, so data and tensor parallelism are out of scope here and deserve their own notebook on
Kaggle TPU v5e-8 or a Cloud TPU slice.

---

Code and measurements: [`tsho-lab/jax-tpu-minigpt`](https://github.com/tsho/tsho-lab/tree/main/jax-tpu-minigpt) · Apache-2.0
"""))

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "TPU",
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
pathlib.Path("minigpt_tpu.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote minigpt_tpu.ipynb ({len(cells)} cells)")

HEADER = '''#!/usr/bin/env python3
"""Train a miniGPT language model with JAX and Flax NNX on a single TPU chip.

Script form of minigpt_tpu.ipynb, generated by build_notebook.py; edit that file, not this one.
The explanations live in the notebook. This file runs the same steps top to bottom.

Install the pinned stack first (see requirements.txt), in a fresh environment:

    pip install -r requirements.txt

Then:

    python minigpt_tpu.py
"""
'''
parts = [HEADER]
for kind, text in script:
    if kind == "heading":
        parts.append(f"\n# {'-' * 76}\n# {text}\n# {'-' * 76}\n")
    else:
        parts.append("\n" + text + "\n")
pathlib.Path("minigpt_tpu.py").write_text("".join(parts))
print("wrote minigpt_tpu.py")
