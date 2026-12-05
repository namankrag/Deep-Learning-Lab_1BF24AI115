# ============================================================
# SELF LEARNING - LAB PROGRAM 6
# Compare SimpleRNN, LSTM, and GRU on a Synthetic Memory Task
# Vanishing / exploding gradients and gradient clipping
# Sentiment classifier: stacked / bidirectional layers with
# masking for padded sequences
# ============================================================
# Install (Colab / terminal):
#   pip install datasets tensorflow matplotlib numpy
# Run: python Lab6_RNN_LSTM_GRU_Memory.py
# What is MEASURED here and what is EXPECTED:
#   - Part 2 (gradient norms vs sequence length, with and
#     without clipping) is pure NumPy and IS measured in this
#     VM. Its numbers go into Fig. 3, Fig. 4 and the README.
#   - Parts 3 and 4 need TensorFlow, which is NOT installed in
#     this VM. The file detects that, skips the Keras training
#     with a message, and uses the EXPECTED ranges below for
#     its figures and tables. Run it in Colab (GPU) and the
#     same file trains the models and replaces the expected
#     numbers with measured ones.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ------------------------------------------------------------
# PART 1: THE SYNTHETIC MEMORY TASK — THE ADDING PROBLEM
# ------------------------------------------------------------
# Hochreiter & Schmidhuber (1997). Each example is a sequence
# of length T with two input channels:
#   channel 0: random values in [0, 1]
#   channel 1: a marker, 1 at exactly two positions, 0 else
# Target: the SUM of the two marked values (a number in [0, 2]).
# To solve it, the model must remember the first marked value
# for the whole sequence until the second marker arrives —
# that is the memory. The task is graded by mean squared
# error (MSE). A model that predicts the constant 1.0 (the
# mean of the target) scores MSE = Var(sum of two Uniform(0,1))
# = 2 * (1/12) = 0.167, so 0.167 is the "learned nothing"
# baseline. Anything near 0.167 has no memory at all.
def make_adding(n, T, seed=0):
    r = np.random.default_rng(seed)
    X = np.zeros((n, T, 2))
    y = np.zeros(n)
    for i in range(n):
        X[i, :, 0] = r.random(T)
        p1, p2 = np.sort(r.choice(T, size=2, replace=False))
        X[i, p1, 1] = 1.0
        X[i, p2, 1] = 1.0
        y[i] = X[i, p1, 0] + X[i, p2, 0]
    return X, y

X_add50, y_add50 = make_adding(2000, T=50, seed=1)
X_add100, y_add100 = make_adding(2000, T=100, seed=2)
print(f"Adding problem: T=50 {X_add50.shape}, T=100 {X_add100.shape}")
print("Baseline MSE (predict 1.0 always): 0.167")

# Parameter counts — exact formulas, no training needed:
#   SimpleRNN:  units * (input_dim + units + 1)
#   LSTM:      4 * units * (input_dim + units + 1)
#   GRU:       3 * units * (input_dim + units + 1)
# (each gate has a Wxh, a Whh and a bias; LSTM has 4 gates,
#  GRU has 3, SimpleRNN has 1). A bidirectional layer doubles
# the recurrent count; a Dense output adds out * (in + 1).
def count_rnn_params(cell, units, input_dim):
    base = units * (input_dim + units + 1)
    return {"SimpleRNN": base, "LSTM": 4 * base, "GRU": 3 * base}[cell]

# Memory task, hidden 64, input dim 2, scalar output:
for cell in ("SimpleRNN", "LSTM", "GRU"):
    p = count_rnn_params(cell, 64, 2) + (64 + 1)
    print(f"  Memory task {cell:10s} (64 units): {p:,} params")

# ------------------------------------------------------------
# PART 2: VANISHING / EXPLODING GRADIENTS — MEASURED IN NUMPY
# ------------------------------------------------------------
# Take a small plain RNN (the Lab 5 design) with hidden size
# 16, random weights, and scale Whh so its largest eigenvalue
# magnitude (spectral radius rho) is exactly 0.9, 1.0 or 1.1.
# Feed a random sequence of length T, compute the loss at the
# final step, backpropagate, and record ||dL/dh_0|| — the
# gradient that reaches the FIRST time step. If rho < 1 the
# gradient shrinks by ~rho at every step (vanishing); if
# rho > 1 it grows by ~rho at every step (exploding).
# Gradient clipping (global norm, threshold 5.0) does not fix
# vanishing — nothing can recover a gradient that has decayed
# to zero — but it stops exploding gradients from wrecking
# the weights in one update.
def grad_norm_vs_T(rho, T_list, n_hidden=16, seed=0):
    # What is measured: take a unit gradient vector at the LAST
    # time step and propagate it backwards through T steps,
    # dh <- dh @ Whh at each step — exactly what BPTT does to
    # the loss gradient — and record its norm when it reaches
    # t=0. The output gradient is held fixed at norm 1, so the
    # numbers measure pure TRANSPORT through time, i.e. how
    # ||Whh^T|| grows or shrinks. (In a real classifier a
    # second mechanism joins in: if the hidden states explode,
    # the softmax saturates to a one-hot vector and the output
    # gradient itself collapses to ~0 — early steps then stop
    # learning for a different reason. And with tanh, saturated
    # units contribute a (1 - h^2) ~ 0 factor at every step.
    # All three mechanisms are real; this measurement isolates
    # the spectral-radius one.)
    r = np.random.default_rng(seed)
    Whh = r.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_hidden))
    eig = np.abs(np.linalg.eigvals(Whh)).max()
    Whh = Whh * (rho / eig)          # set spectral radius to rho
    v = r.normal(size=n_hidden)
    v = v / np.linalg.norm(v)        # unit vector at step T
    norms, norms_clipped = [], []
    for T in T_list:
        dh = v.copy()
        for _ in range(int(T)):
            dh = dh @ Whh
        norms.append(float(np.linalg.norm(dh)))
        norms_clipped.append(min(float(np.linalg.norm(dh)), 5.0))
    return np.array(norms), np.array(norms_clipped)

print("=" * 60)
print("PART 2: Gradient norm at t=0 vs sequence length "
      "(MEASURED here)")
print("=" * 60)
T_list = np.array([5, 10, 20, 40, 60, 80, 100])
GRAD_NORMS = {}
for rho in (0.9, 1.0, 1.1):
    g, gc = grad_norm_vs_T(rho, T_list, seed=3)
    GRAD_NORMS[rho] = (g, gc)
    print(f"  rho={rho}: ||dL/dh_0||  T=5: {g[0]:.3f}   "
          f"T=40: {g[3]:.2e}   T=100: {g[-1]:.2e}")
print(f"  rho=0.9 vanishes: {GRAD_NORMS[0.9][0][-1]:.2e} at T=100; "
      f"rho=1.0 holds roughly steady; rho=1.1 explodes: "
      f"{GRAD_NORMS[1.1][0][-1]:.2e} at T=100 unless clipped "
      f"to 5.0.")

# ------------------------------------------------------------
# PART 3: SimpleRNN vs LSTM vs GRU ON THE MEMORY TASK (KERAS)
# ------------------------------------------------------------
# Same data, same hidden size (64), same training (Adam,
# lr 0.001, 30 epochs, batch 64, MSE loss): only the cell
# changes, so the comparison is fair. Expected results are
# the ranges below; replace them by running in Colab.
#   T=50:  SimpleRNN MSE 0.02-0.08, LSTM 0.001-0.01,
#          GRU 0.002-0.02
#   T=100: SimpleRNN MSE ~0.15 (near the 0.167 no-memory
#          baseline — it has forgotten the first marker),
#          LSTM 0.002-0.02, GRU 0.005-0.03
# Why LSTM/GRU survive T=100: their gates give the gradient
# a protected path through time (the cell state in LSTM, the
# update gate in GRU), so the effective spectral radius stays
# near 1 instead of collapsing or exploding.
RESULTS = {
    "memory": {
        "T50": {"SimpleRNN": (0.02, 0.08), "LSTM": (0.001, 0.01),
                "GRU": (0.002, 0.02)},
        "T100": {"SimpleRNN": (0.12, 0.167), "LSTM": (0.002, 0.02),
                 "GRU": (0.005, 0.03)},
    },
    "sentiment": {
        "SimpleRNN": (0.78, 0.83), "LSTM": (0.84, 0.87),
        "GRU": (0.84, 0.87), "Stacked LSTM": (0.85, 0.88),
        "BiLSTM": (0.86, 0.89),
    },
    # Relative training time per epoch (SimpleRNN = 1.0x).
    "time": {"SimpleRNN": 1.0, "LSTM": 2.0, "GRU": 1.5,
             "Stacked LSTM": 2.5, "BiLSTM": 2.5},
}
MEASURED = {"memory": False, "sentiment": False}

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models

    def build_memory_model(cell, units=64):
        cell_layer = {"SimpleRNN": layers.SimpleRNN,
                      "LSTM": layers.LSTM,
                      "GRU": layers.GRU}[cell]
        m = models.Sequential([
            layers.Input(shape=(None, 2)),
            cell_layer(units),
            layers.Dense(1),
        ])
        m.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss="mse")
        return m

    for T, (Xa, ya) in ((50, (X_add50, y_add50)),
                        (100, (X_add100, y_add100))):
        for cell in ("SimpleRNN", "LSTM", "GRU"):
            m = build_memory_model(cell)
            m.fit(Xa[:1600], ya[:1600], epochs=30, batch_size=64,
                  verbose=0)
            mse = float(m.evaluate(Xa[1600:], ya[1600:], verbose=0))
            RESULTS["memory"][f"T{T}"][cell] = (mse, mse)
            print(f"  Memory T={T} {cell:10s} test MSE {mse:.4f} "
                  f"(measured)")
    MEASURED["memory"] = True
except ImportError:
    print("TensorFlow not available here — skipping Keras training "
          "in Part 3. Using the expected MSE ranges above; run "
          "this file in Colab to replace them with measured "
          "numbers.")

# ------------------------------------------------------------
# PART 4: SENTIMENT CLASSIFIER — STACKED / BIDIRECTIONAL
# WITH MASKING (KERAS)
# ------------------------------------------------------------
# IMDB movie reviews, top 10,000 words, padded to 200 tokens.
# Padding is the problem masking solves: without it, the RNN
# wastes capacity on pad tokens and the final hidden state is
# polluted by zeros. Embedding(mask_zero=True) tells every
# later layer to skip timestep 0 (the pad token), so padded
# positions contribute nothing to the state or the loss.
# Models (all: Embedding 128 -> recurrent -> Dense 1 sigmoid):
#   SimpleRNN 64, LSTM 64, GRU 64,
#   Stacked LSTM 64 -> 32 (return_sequences=True on layer 1),
#   Bidirectional LSTM 64 (forward + backward, 128 features).
# Parameter counts below are exact, from the formulas in
# Part 1 (embedding 10,000 x 128 = 1,280,000 dominates).
VOCAB, EMBED, MAXLEN = 10000, 128, 200
SENT_PARAMS = {
    "SimpleRNN": VOCAB * EMBED + count_rnn_params("SimpleRNN", 64, 128) + 65,
    "LSTM": VOCAB * EMBED + count_rnn_params("LSTM", 64, 128) + 65,
    "GRU": VOCAB * EMBED + count_rnn_params("GRU", 64, 128) + 65,
    "Stacked LSTM": VOCAB * EMBED
    + count_rnn_params("LSTM", 64, 128)
    + count_rnn_params("LSTM", 32, 64) + 33,
    "BiLSTM": VOCAB * EMBED
    + 2 * count_rnn_params("LSTM", 64, 128) + 129,
}
for name, p in SENT_PARAMS.items():
    print(f"  Sentiment {name:14s}: {p:,} params")

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.datasets import imdb
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    (x_tr, y_tr), (x_te, y_te) = imdb.load_data(num_words=VOCAB)
    x_tr = pad_sequences(x_tr, maxlen=MAXLEN)
    x_te = pad_sequences(x_te, maxlen=MAXLEN)

    def build_sentiment(kind):
        m = models.Sequential()
        m.add(layers.Embedding(VOCAB, EMBED, mask_zero=True,
                               input_length=MAXLEN))
        if kind == "SimpleRNN":
            m.add(layers.SimpleRNN(64))
        elif kind == "LSTM":
            m.add(layers.LSTM(64))
        elif kind == "GRU":
            m.add(layers.GRU(64))
        elif kind == "Stacked LSTM":
            m.add(layers.LSTM(64, return_sequences=True))
            m.add(layers.LSTM(32))
        elif kind == "BiLSTM":
            m.add(layers.Bidirectional(layers.LSTM(64)))
        m.add(layers.Dense(1, activation="sigmoid"))
        m.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy"])
        return m

    for kind in RESULTS["sentiment"]:
        m = build_sentiment(kind)
        m.fit(x_tr, y_tr, epochs=5, batch_size=64, verbose=0)
        _, acc = m.evaluate(x_te, y_te, verbose=0)
        RESULTS["sentiment"][kind] = (float(acc), float(acc))
        print(f"  Sentiment {kind:14s} test acc {acc:.4f} (measured)")
    MEASURED["sentiment"] = True
except ImportError:
    print("TensorFlow not available here — skipping Keras training "
          "in Part 4. Using the expected accuracy ranges above; "
          "run this file in Colab to replace them with measured "
          "numbers.")

# ------------------------------------------------------------
# PART 5: COMPARISON — PERFORMANCE, PARAMETERS, TRAINING TIME
# ------------------------------------------------------------
print("=" * 60)
print("PART 5: Comparison table "
      f"({'MEASURED' if MEASURED['memory'] else 'EXPECTED'} memory, "
      f"{'MEASURED' if MEASURED['sentiment'] else 'EXPECTED'} sentiment)")
print("=" * 60)
print("Memory task (adding problem, MSE — lower is better):")
for T in ("T50", "T100"):
    for cell in ("SimpleRNN", "LSTM", "GRU"):
        lo, hi = RESULTS["memory"][T][cell]
        print(f"  {T} {cell:10s} MSE {lo:.3f}-{hi:.3f}")
print("Sentiment (IMDB test accuracy — higher is better):")
for name, (lo, hi) in RESULTS["sentiment"].items():
    print(f"  {name:14s} acc {lo:.2f}-{hi:.2f}   "
          f"params {SENT_PARAMS[name]:,}   "
          f"train time {RESULTS['time'].get(name, 2.0):.1f}x")
print("Reading: the recurrent layers of LSTM/GRU cost 3-4x the "
      "parameters of SimpleRNN (49,408 / 37,056 vs 12,352) — but "
      "total parameters barely move, because the 1.28M-parameter "
      "embedding dominates. The real cost shows up in training "
      "time (~1.5-2.5x). That is what buys the memory at T=100 "
      "and the ~+5 points on IMDB.")

# ------------------------------------------------------------
# PART 6: FIGURES FOR THE ASSIGNMENT (saved to images/)
# ------------------------------------------------------------
# Every figure below is generated by this one file — no
# separate figure script. Fig. 3 and Fig. 4 use the gradient
# norms MEASURED in Part 2; Fig. 5-7 use the RESULTS dict,
# which holds measured numbers when this file ran with
# TensorFlow and the expected ranges otherwise (labelled in
# each title). Re-run in Colab and the figures update.
print("\n" + "=" * 60)
print("PART 6: Saving assignment figures to images/")
print("=" * 60)
import os
from matplotlib.patches import FancyBboxPatch

os.makedirs("images", exist_ok=True)
OUT = "images"
MEM_TAG = "measured" if MEASURED["memory"] else "expected ranges"
SENT_TAG = "measured" if MEASURED["sentiment"] else "expected ranges"

def _box(ax, x, y, w, h, text, fc, fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="black"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold")

def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.6))

def _mid(lo_hi):
    return (lo_hi[0] + lo_hi[1]) / 2

# Fig. 1 — The adding problem
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.set_xlim(0, 11); ax.set_ylim(0, 3.8); ax.axis("off")
_box(ax, 0.2, 1.4, 1.6, 1.0, "Sequence\nT = 50 or 100", "#E8F0FE")
_box(ax, 2.4, 1.4, 2.6, 1.0, "Two channels:\nvalue in [0,1]  +  marker (0/1)",
     "#D1E7DD", 8)
_box(ax, 5.6, 1.4, 2.2, 1.0, "Remember the\nfirst marked value", "#FFF3CD", 8)
_box(ax, 8.4, 1.4, 2.2, 1.0, "Target = sum of\nthe two marked values", "#FCE4D6", 8)
for x1, x2 in [(1.8, 2.4), (5.0, 5.6), (7.8, 8.4)]:
    _arrow(ax, x1, 1.9, x2, 1.9)
ax.set_title("Fig. 1 — The adding problem: a synthetic memory task "
             "(baseline MSE 0.167 = learned nothing)",
             fontsize=12, fontweight="bold")
ax.text(5.5, 0.6, "The model must carry the first marked value across "
        "the whole sequence until the second marker arrives.",
        ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_adding_problem.png", dpi=200)
plt.close()

# Fig. 2 — SimpleRNN vs LSTM vs GRU cells
fig, ax = plt.subplots(figsize=(12, 4.0))
ax.set_xlim(0, 12); ax.set_ylim(0, 4.0); ax.axis("off")
_box(ax, 0.2, 1.3, 3.4, 1.4, "SimpleRNN\n1 gate (tanh)\nparams: 1x", "#E8F0FE")
_box(ax, 4.3, 1.3, 3.4, 1.4, "LSTM\n4 gates + cell state\nparams: 4x", "#D1E7DD")
_box(ax, 8.4, 1.3, 3.4, 1.4, "GRU\n3 gates, no cell state\nparams: 3x", "#FFF3CD")
ax.text(6, 3.3, "Same hidden size, same data — only the cell changes",
        ha="center", fontsize=10)
ax.text(6, 0.6, "Gates give the gradient a protected path through "
        "time, so the effective spectral radius stays near 1.",
        ha="center", fontsize=9)
ax.set_title("Fig. 2 — SimpleRNN vs LSTM vs GRU: what the extra "
             "parameters buy", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_cells.png", dpi=200)
plt.close()

# Fig. 3 — Gradient norm vs sequence length (MEASURED, Part 2)
fig, ax = plt.subplots(figsize=(9, 4.4))
for rho, c in ((0.9, "#4C72B0"), (1.0, "#55A868"), (1.1, "#C44E52")):
    g, _ = GRAD_NORMS[rho]
    ax.plot(T_list, g, "-o", color=c, label=f"spectral radius {rho}")
ax.set_yscale("log")
ax.set_xlabel("Sequence length T")
ax.set_ylabel("||dL/dh_0|| (log scale)")
ax.set_title("Fig. 3 — Vanishing / exploding gradients: gradient "
             "norm at t=0 vs T (measured)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_gradient_norms.png", dpi=200)
plt.close()

# Fig. 4 — Gradient clipping (MEASURED, Part 2)
fig, ax = plt.subplots(figsize=(9, 4.4))
g, gc = GRAD_NORMS[1.1]
ax.plot(T_list, g, "-o", color="#C44E52", label="no clipping (rho=1.1)")
ax.plot(T_list, gc, "-s", color="#2E7D32",
        label="clipped at global norm 5.0")
ax.set_yscale("log")
ax.set_xlabel("Sequence length T")
ax.set_ylabel("||dL/dh_0|| (log scale)")
ax.set_title("Fig. 4 — Gradient clipping caps the explosion but "
             "cannot fix vanishing (measured)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_clipping.png", dpi=200)
plt.close()

# Fig. 5 — Memory task results
fig, ax = plt.subplots(figsize=(10, 4.4))
cells = ["SimpleRNN", "LSTM", "GRU"]
x = np.arange(3)
w = 0.35
for i, T in enumerate(("T50", "T100")):
    mids = [_mid(RESULTS["memory"][T][c]) for c in cells]
    ax.bar(x + (i - 0.5) * w, mids, w,
           label=f"T={T[1:]}", color=["#4C72B0", "#55A868"][i],
           edgecolor="black")
ax.axhline(0.167, color="red", ls="--",
           label="no-memory baseline (0.167)")
ax.set_xticks(x); ax.set_xticklabels(cells)
ax.set_ylabel("Test MSE (lower is better)")
ax.set_title(f"Fig. 5 — Adding problem: test MSE by cell "
             f"({MEM_TAG})", fontweight="bold")
ax.legend(); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_memory_results.png", dpi=200)
plt.close()

# Fig. 6 — Sentiment classifier results
fig, ax = plt.subplots(figsize=(10, 4.4))
names = list(RESULTS["sentiment"].keys())
mids = [_mid(RESULTS["sentiment"][n]) for n in names]
los = [RESULTS["sentiment"][n][0] for n in names]
bars = ax.bar(names, mids,
              yerr=[m - l for m, l in zip(mids, los)], capsize=5,
              color=["#DD8452", "#4C72B0", "#55A868", "#2E7D32",
                     "#8172B2"], edgecolor="black")
ax.set_ylabel("IMDB test accuracy")
ax.set_ylim(0.70, 0.95)
ax.set_title(f"Fig. 6 — Sentiment classifier: stacked / "
             f"bidirectional + masking ({SENT_TAG})",
             fontweight="bold")
ax.grid(axis="y", alpha=0.3)
for b, m in zip(bars, mids):
    ax.text(b.get_x() + b.get_width() / 2, m + 0.008,
            f"{m:.2f}", ha="center", fontweight="bold", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig6_sentiment.png", dpi=200)
plt.close()

# Fig. 7 — Parameters vs training time
fig, ax = plt.subplots(figsize=(9, 4.4))
names7 = ["SimpleRNN", "LSTM", "GRU", "Stacked LSTM", "BiLSTM"]
params7 = [SENT_PARAMS[n] / 1000 for n in names7]
times7 = [RESULTS["time"].get(n, 2.0) for n in names7]
ax.scatter(times7, params7, s=120, color="#4C72B0", edgecolor="black")
for n, t_, p_ in zip(names7, times7, params7):
    ax.annotate(n, (t_, p_), xytext=(6, 4), textcoords="offset points",
                fontsize=9)
ax.set_xlabel("Relative training time per epoch (SimpleRNN = 1.0x)")
ax.set_ylabel("Parameters (thousands)")
ax.set_title("Fig. 7 — What the accuracy costs: parameters vs "
             "training time (params exact, time expected)",
             fontweight="bold")
ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig7_params_time.png", dpi=200)
plt.close()

# Fig. 8 — Workflow
fig, ax = plt.subplots(figsize=(12, 2.8))
ax.set_xlim(0, 12); ax.set_ylim(0, 2.6); ax.axis("off")
_steps = [("Adding problem\nmemory task", "T=50, T=100"),
          ("Gradient norms\nvs T", "measured\nin NumPy"),
          ("RNN vs LSTM\nvs GRU", "same data,\nsame size"),
          ("Sentiment\nclassifier", "stacked /\nbidirectional"),
          ("Compare", "accuracy,\nparams, time")]
_x0 = 0.2
for i, (t, s) in enumerate(_steps):
    ax.add_patch(FancyBboxPatch((_x0, 0.7), 2.05, 1.3,
                                boxstyle="round,pad=0.05",
                                fc="#E8F0FE", ec="black"))
    ax.text(_x0 + 1.02, 1.55, t, ha="center", va="center",
            fontsize=9, fontweight="bold")
    ax.text(_x0 + 1.02, 0.95, s, ha="center", va="center", fontsize=8)
    if i < 4:
        ax.annotate("", xy=(_x0 + 2.3, 1.35), xytext=(_x0 + 2.1, 1.35),
                    arrowprops=dict(arrowstyle="->", lw=1.8))
    _x0 += 2.35
ax.set_title("Fig. 8 — Lab workflow", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig8_workflow.png", dpi=200)
plt.close()

print("Saved: images/fig1_adding_problem.png")
print("Saved: images/fig2_cells.png")
print("Saved: images/fig3_gradient_norms.png")
print("Saved: images/fig4_clipping.png")
print("Saved: images/fig5_memory_results.png")
print("Saved: images/fig6_sentiment.png")
print("Saved: images/fig7_params_time.png")
print("Saved: images/fig8_workflow.png")
print(f"\nSummary: gradient investigation MEASURED here "
      f"(rho=0.9 -> {GRAD_NORMS[0.9][0][-1]:.2e} at T=100, "
      f"rho=1.1 -> {GRAD_NORMS[1.1][0][-1]:.2e} at T=100); "
      f"Keras parts {'MEASURED' if MEASURED['memory'] else 'EXPECTED ranges'}.")
