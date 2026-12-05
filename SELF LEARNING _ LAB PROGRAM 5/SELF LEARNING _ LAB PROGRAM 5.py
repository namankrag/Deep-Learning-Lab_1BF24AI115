# ============================================================
# SELF LEARNING - LAB PROGRAM 5
# Basic RNN and Backpropagation Through Time (BPTT) in NumPy
# Gradient verification, hidden-state evolution, and spoken
# digit classification from prepared MFCC sequences
# ============================================================
# Install: pip install numpy matplotlib
# (librosa only needed if you extract MFCCs from FSDD wav files
#  yourself: pip install librosa)
# Run: python Lab5_RNN_BPTT_MFCC.py
# This program is pure NumPy, so it runs in this VM as well as
# in Colab. The gradient check, the ramp task and the synthetic
# MFCC demo below are MEASURED here. The only number that is
# NOT measured here is accuracy on the real Free Spoken Digit
# Dataset (FSDD) — that is an EXPECTED range, to be replaced
# with your own measured number after you run Part 5 on the
# prepared MFCC file.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ------------------------------------------------------------
# PART 1: A BASIC RNN IN NUMPY
# ------------------------------------------------------------
# One recurrent layer, many-to-one classification:
#   h_t = tanh(Wxh @ x_t + Whh @ h_{t-1} + bh)
#   y   = softmax(Why @ h_T + by)      (only the LAST hidden
#                                       state is classified)
# The same three matrices are reused at every time step — that
# weight sharing is what makes BPTT different from ordinary
# backprop: the gradient of Whh is the SUM of its gradient at
# every time step.
class RNN:
    def __init__(self, n_in, n_hidden, n_out, seed=0):
        r = np.random.default_rng(seed)
        self.Wxh = r.normal(0, 1 / np.sqrt(n_in), (n_hidden, n_in))
        self.Whh = r.normal(0, 1 / np.sqrt(n_hidden), (n_hidden, n_hidden))
        self.Why = r.normal(0, 1 / np.sqrt(n_hidden), (n_out, n_hidden))
        self.bh = np.zeros(n_hidden)
        self.by = np.zeros(n_out)
        self.n_hidden = n_hidden

    def params(self):
        return {"Wxh": self.Wxh, "Whh": self.Whh, "Why": self.Why,
                "bh": self.bh, "by": self.by}

    def forward(self, X):
        """X: (T, n_in) one sequence. Returns probs and a cache."""
        T = X.shape[0]
        hs = np.zeros((T + 1, self.n_hidden))   # hs[0] = h_{-1} = 0
        for t in range(T):
            hs[t + 1] = np.tanh(X[t] @ self.Wxh.T
                                + hs[t] @ self.Whh.T + self.bh)
        logits = hs[T] @ self.Why.T + self.by
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        cache = (X, hs)
        return probs, cache

    def loss(self, X, y):
        probs, _ = self.forward(X)
        return -np.log(probs[y] + 1e-12), probs

    def backward(self, X, y, cache):
        """BPTT. Returns gradients for every parameter."""
        _, hs = cache
        T = X.shape[0]
        probs, _ = self.forward(X)
        grads = {k: np.zeros_like(v) for k, v in self.params().items()}
        dlogits = probs.copy()
        dlogits[y] -= 1.0                       # softmax + CE
        grads["Why"] = np.outer(dlogits, hs[T])
        grads["by"] = dlogits
        dh = dlogits @ self.Why                 # into h_T
        # Walk backwards through time. dh_next is the gradient
        # arriving from the FUTURE time step.
        for t in reversed(range(T)):
            dh_raw = dh * (1 - hs[t + 1] ** 2)  # through tanh
            grads["bh"] += dh_raw
            grads["Wxh"] += np.outer(dh_raw, X[t])
            grads["Whh"] += np.outer(dh_raw, hs[t])
            dh = dh_raw @ self.Whh             # to the past
        # Gradient clipping: without it, repeated multiplication
        # by Whh can make gradients explode (see Part 2 notes).
        for k in grads:
            np.clip(grads[k], -5, 5, out=grads[k])
        return grads

def predict(rnn, X):
    probs, _ = rnn.forward(X)
    return int(np.argmax(probs))

def accuracy(rnn, Xs, ys):
    return float(np.mean([predict(rnn, X) == y
                          for X, y in zip(Xs, ys)]))

# ------------------------------------------------------------
# PART 2: BPTT NOTES — WHY TIME MAKES BACKPROP HARD
# ------------------------------------------------------------
# The gradient at time t is multiplied by Whh once per step it
# travels back. After k steps it has been multiplied by Whh^k:
# if the largest eigenvalue of Whh is > 1 the gradient EXPLODES
# (hence clipping to [-5, 5] above); if it is < 1 the gradient
# VANISHES and early time steps stop learning. That is why a
# plain RNN struggles with long dependencies, and why LSTMs and
# GRUs were invented — they give the gradient a protected path
# through time. This program uses a plain RNN on purpose, so
# the vanishing/exploding behaviour is visible, not hidden.

# ------------------------------------------------------------
# PART 3: VERIFY THE GRADIENTS NUMERICALLY
# ------------------------------------------------------------
# Finite differences (central difference) are slow but they do
# not use the backward pass at all, so they are an independent
# check. If BPTT is correct, analytic and numeric gradients
# agree to ~1e-7. If they disagree, the bug is in backward(),
# not in the check.
def numerical_grads(rnn, X, y, eps=1e-5):
    num = {k: np.zeros_like(v) for k, v in rnn.params().items()}
    for k, p in rnn.params().items():
        it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps
            loss_plus, _ = rnn.loss(X, y)
            p[idx] = old - eps
            loss_minus, _ = rnn.loss(X, y)
            p[idx] = old
            num[k][idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
    return num

print("=" * 60)
print("PART 3: Numerical gradient check (small RNN, T=5)")
print("=" * 60)
tiny = RNN(n_in=3, n_hidden=4, n_out=2, seed=1)
X_check = rng.normal(size=(5, 3))
y_check = 1
loss0, _ = tiny.loss(X_check, y_check)
_, cache0 = tiny.forward(X_check)
ana = tiny.backward(X_check, y_check, cache0)
num = numerical_grads(tiny, X_check, y_check)
print(f"Loss on check sequence: {loss0:.6f}")
grad_check_rows = []
for k in ana:
    diff = np.abs(ana[k] - num[k])
    denom = np.abs(ana[k]) + np.abs(num[k]) + 1e-12
    rel = diff / denom
    grad_check_rows.append((k, rel.max(), rel.mean()))
    print(f"  {k:4s} max rel. error {rel.max():.2e}   "
          f"mean rel. error {rel.mean():.2e}")
max_rel = max(r[1] for r in grad_check_rows)
print(f"Overall max relative error: {max_rel:.2e}  "
      f"({'PASS' if max_rel < 1e-6 else 'FAIL — check backward()'})")

# ------------------------------------------------------------
# PART 4: HIDDEN-STATE EVOLUTION — TRAIN ON A RAMP TASK
# ------------------------------------------------------------
# Task: sequences of length 20, one value per step. Class 1 =
# a "hill": rising in the first half, falling in the second.
# Class 0 = a "valley": falling first, rising second. Both
# classes have the same mean (~0) and the same values, so a
# mean-pooled model CANNOT solve this — only the ORDER of the
# rise and fall distinguishes them, which is exactly what a
# recurrent model is for. The point is WATCHING the hidden
# state: as the RNN reads the sequence, h_t should drift in
# opposite directions for the two classes, and the drift
# should be visible step by step.
def make_ramps(n, T=20, seed=0):
    r = np.random.default_rng(seed)
    X = np.zeros((n, T, 1))
    y = np.zeros(n, dtype=int)
    half = T // 2
    up = np.linspace(-1, 1, half)
    down = np.linspace(1, -1, half)
    for i in range(n):
        hill = r.random() < 0.5
        y[i] = int(hill)
        X[i, :half, 0] = up if hill else down
        X[i, half:, 0] = down if hill else up
        X[i, :, 0] += r.normal(0, 0.3, T)
    return X, y

X_ramp, y_ramp = make_ramps(400, seed=2)
Xr_tr, yr_tr = X_ramp[:320], y_ramp[:320]
Xr_te, yr_te = X_ramp[320:], y_ramp[320:]

def train(rnn, Xs, ys, epochs, lr=0.01, batch=32, seed=0,
          verbose=True):
    """Mini-batch Adam. Returns (loss_history, acc_history)."""
    r = np.random.default_rng(seed)
    params = rnn.params()
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    loss_hist, acc_hist = [], []
    n = len(Xs)
    for ep in range(epochs):
        order = r.permutation(n)
        tot_loss = 0.0
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            grads = {k: np.zeros_like(v) for k, v in params.items()}
            for i in idx:
                l, _ = rnn.loss(Xs[i], ys[i])
                tot_loss += l
                _, cache = rnn.forward(Xs[i])
                g = rnn.backward(Xs[i], ys[i], cache)
                for k in grads:
                    grads[k] += g[k] / len(idx)
            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * grads[k] ** 2
                mh = m[k] / (1 - beta1 ** step)
                vh = v[k] / (1 - beta2 ** step)
                params[k] -= lr * mh / (np.sqrt(vh) + eps)
        acc = accuracy(rnn, Xs, ys)
        loss_hist.append(tot_loss / n)
        acc_hist.append(acc)
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d}  loss {tot_loss / n:.4f}  "
                  f"train acc {acc:.4f}")
    return loss_hist, acc_hist

print("=" * 60)
print("PART 4: Ramp task — train the RNN, watch h_t evolve")
print("=" * 60)
ramp_rnn = RNN(n_in=1, n_hidden=16, n_out=2, seed=3)
ramp_loss, ramp_acc = train(ramp_rnn, Xr_tr, yr_tr, epochs=60, lr=0.01)
ramp_test_acc = accuracy(ramp_rnn, Xr_te, yr_te)
print(f"Ramp task test accuracy: {ramp_test_acc:.4f} "
      f"(measured here, 80 test sequences)")

# Hidden-state evolution: 3 rising + 3 falling sequences, all
# 20 steps, hidden size 16. Collect h_t at every step.
evo_seqs, evo_labels = [], []
for i in range(len(Xr_te)):
    if yr_te[i] == 1 and len([l for l in evo_labels if l == 1]) < 3:
        evo_seqs.append(Xr_te[i]); evo_labels.append(1)
    elif yr_te[i] == 0 and len([l for l in evo_labels if l == 0]) < 3:
        evo_seqs.append(Xr_te[i]); evo_labels.append(0)
    if len(evo_seqs) == 6:
        break
evo_hs = []   # one (21, 16) array per sequence, incl. h_{-1} = 0
for X in evo_seqs:
    _, (_, hs) = ramp_rnn.forward(X)
    evo_hs.append(hs)
evo_hs = np.array(evo_hs)   # (6, 21, 16)

# ------------------------------------------------------------
# PART 5: SPOKEN DIGIT CLASSIFICATION FROM PREPARED MFCCs
# ------------------------------------------------------------
# Data: Free Spoken Digit Dataset (FSDD, Jakobovski et al.,
# CC BY-SA 4.0) — 3,000 recordings, 6 speakers, 50 of each
# digit 0-9 per speaker, 8 kHz wav files named
# {digit}_{speaker}_{index}.wav. The official test set is
# recordings numbered 0-4, training is 5-49.
# MFCCs: 13 coefficients per frame (librosa.feature.mfcc,
# n_mfcc=13), frames padded/truncated to T=40. Each sequence
# is one (40, 13) array, label 0-9.
#
# How to run this part on the REAL data (Colab):
#   1. Download FSDD: git clone
#      https://github.com/Jakobovski/free-spoken-digit-dataset
#   2. Extract MFCCs with librosa and save them as
#      spoken_digits_mfcc.npz with arrays X (N, 40, 13) and
#      y (N,), OR place the recordings folder next to this file
#      as ./free-spoken-digit-dataset/recordings/ and let
#      prepare_mfcc_from_fsdd() below do the extraction.
#   3. Run this file. The loader picks up the .npz first.
#
# In this VM there are no recordings and no librosa, so the
# loader falls through to a SYNTHETIC MFCC-like demo: 10
# digit templates (smooth random patterns over 40 frames x 13
# coeffs), 2,000 sequences with noise. It has the same shapes
# and the same classifier, so it demonstrates the pipeline —
# but its accuracy is accuracy on synthetic data, NOT on
# spoken digits, and it is labelled that way everywhere below.
def load_prepared_mfcc(path="spoken_digits_mfcc.npz"):
    try:
        d = np.load(path)
        return d["X"].astype(float), d["y"].astype(int), "prepared .npz"
    except Exception:
        return None, None, None

def prepare_mfcc_from_fsdd(recordings_dir, T=40, n_mfcc=13):
    import os
    import librosa
    Xs, ys = [], []
    for fn in sorted(os.listdir(recordings_dir)):
        if not fn.endswith(".wav"):
            continue
        digit = int(fn.split("_")[0])
        y_audio, sr = librosa.load(os.path.join(recordings_dir, fn),
                                   sr=8000)
        mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=n_mfcc)
        mfcc = mfcc.T                       # (frames, 13)
        if mfcc.shape[0] >= T:
            mfcc = mfcc[:T]
        else:
            mfcc = np.pad(mfcc, ((0, T - mfcc.shape[0]), (0, 0)))
        Xs.append(mfcc)
        ys.append(digit)
    return np.array(Xs), np.array(ys), "FSDD + librosa"

def synthetic_mfcc(n=2000, T=40, n_mfcc=13, seed=4):
    r = np.random.default_rng(seed)
    templates = np.cumsum(r.normal(0, 0.25, (10, T, n_mfcc)), axis=1)
    templates -= templates.mean(axis=1, keepdims=True)
    X = np.zeros((n, T, n_mfcc))
    y = np.zeros(n, dtype=int)
    for i in range(n):
        d = r.integers(0, 10)
        y[i] = d
        X[i] = templates[d] + r.normal(0, 1.2, (T, n_mfcc))
    # Standardise each coefficient (mean 0, std 1) — MFCCs have
    # very different scales across coefficients.
    X = (X - X.mean(axis=(0, 1))) / (X.std(axis=(0, 1)) + 1e-8)
    return X, y

print("=" * 60)
print("PART 5: Spoken digit classification from MFCC sequences")
print("=" * 60)
X_mfcc, y_mfcc, mfcc_source = load_prepared_mfcc()
if X_mfcc is None:
    import os
    if os.path.isdir("free-spoken-digit-dataset/recordings"):
        X_mfcc, y_mfcc, mfcc_source = prepare_mfcc_from_fsdd(
            "free-spoken-digit-dataset/recordings")
    else:
        X_mfcc, y_mfcc = synthetic_mfcc()
        mfcc_source = "SYNTHETIC MFCC-like demo (no FSDD data here)"
print(f"MFCC source: {mfcc_source}")
print(f"MFCC sequences: {X_mfcc.shape}, labels: {y_mfcc.shape}, "
      f"classes 0-9")
order = rng.permutation(len(X_mfcc))
Xm_tr, ym_tr = X_mfcc[order[:1600]], y_mfcc[order[:1600]]
Xm_te, ym_te = X_mfcc[order[1600:]], y_mfcc[order[1600:]]
mfcc_rnn = RNN(n_in=13, n_hidden=48, n_out=10, seed=5)
mfcc_loss, mfcc_acc = train(mfcc_rnn, Xm_tr, ym_tr, epochs=25,
                            lr=0.005, batch=64, verbose=False)
mfcc_test_acc = accuracy(mfcc_rnn, Xm_te, ym_te)
print(f"MFCC test accuracy: {mfcc_test_acc:.4f} "
      f"({'measured on real FSDD' if 'SYNTHETIC' not in mfcc_source else 'measured on SYNTHETIC data only — not real spoken digits'})")
print("Expected accuracy on the real FSDD with this basic NumPy "
      "RNN and 13 MFCCs: 0.80-0.90 (expected range — replace "
      "with your measured number after running on the "
      "prepared .npz).")
# One MFCC sequence, kept for the figures (digit 3 if present).
fig_mfcc_idx = int(np.where(ym_te == 3)[0][0]) \
    if np.any(ym_te == 3) else 0
fig_mfcc = Xm_te[fig_mfcc_idx]
fig_mfcc_label = int(ym_te[fig_mfcc_idx])

# ------------------------------------------------------------
# PART 6: FIGURES FOR THE ASSIGNMENT (saved to images/)
# ------------------------------------------------------------
# Every figure below is generated by this one file — no
# separate figure script. Fig. 3, 4, 5 and 7 use the numbers
# this run actually produced (gradient check, hidden states,
# training curves); Fig. 6 shows the MFCC sequence this run
# classified. If you re-run on real FSDD data, re-run this
# file and the figures update themselves.
print("\n" + "=" * 60)
print("PART 6: Saving assignment figures to images/")
print("=" * 60)
import os
from matplotlib.patches import FancyBboxPatch

os.makedirs("images", exist_ok=True)
OUT = "images"

def _box(ax, x, y, w, h, text, fc, fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="black"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold")

def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.6))

# Fig. 1 — RNN cell, unrolled in time
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 3.6); ax.axis("off")
for i, t in enumerate((0, 1, 2)):
    x = 0.6 + i * 3.6
    _box(ax, x, 1.2, 2.4, 1.3, f"h_{t}\n= tanh(Wxh x_{t} + Whh h_{t-1} + bh)",
         "#E8F0FE", 8)
    _box(ax, x + 0.7, 0.25, 1.0, 0.6, f"x_{t} (input)", "#D1E7DD", 8)
    _arrow(ax, x + 1.2, 0.85, x + 1.2, 1.2)
    if i > 0:
        _arrow(ax, x - 1.2, 1.85, x, 1.85)
    ax.text(x + 1.2, 3.0, f"t = {t}", ha="center", fontsize=10)
_box(ax, 10.6, 1.2, 1.2, 1.3, "y\nsoftmax\n(Why h_T)", "#FCE4D6", 8)
_arrow(ax, 9.6, 1.85, 10.6, 1.85)
ax.set_title("Fig. 1 — A basic RNN unrolled in time: the same weights "
             "are reused at every step", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_rnn_cell.png", dpi=200)
plt.close()

# Fig. 2 — BPTT: gradients flow backwards through time
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.set_xlim(0, 12); ax.set_ylim(0, 3.8); ax.axis("off")
for i, t in enumerate((0, 1, 2, 3)):
    x = 0.5 + i * 2.7
    _box(ax, x, 1.4, 2.1, 1.0, f"h_{t}", "#E8F0FE")
    if i > 0:
        _arrow(ax, x - 0.6, 2.6, x, 2.6)
        ax.text(x - 0.3, 2.85, "dh", ha="center", fontsize=9)
_box(ax, 10.6, 1.4, 1.0, 1.0, "loss", "#F8D7DA")
_arrow(ax, 10.4, 1.9, 10.6, 1.9)
ax.text(6, 3.35, "BPTT: the loss gradient walks back through every "
        "time step, picking up dWhh, dWxh and dbh at each one",
        ha="center", fontsize=10)
ax.text(6, 0.7, "Each step multiplies the gradient by Whh — so it can "
        "explode (clip it) or vanish (early steps stop learning).",
        ha="center", fontsize=9)
ax.set_title("Fig. 2 — Backpropagation through time", fontsize=12,
             fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_bptt.png", dpi=200)
plt.close()

# Fig. 3 — Gradient check: analytic vs numeric (measured)
fig, ax = plt.subplots(figsize=(9, 4.4))
ana_vals, num_vals = [], []
for k in ana:
    ana_vals.append(ana[k].ravel())
    num_vals.append(num[k].ravel())
ana_vals = np.concatenate(ana_vals)
num_vals = np.concatenate(num_vals)
ax.scatter(num_vals, ana_vals, s=28, alpha=0.7, color="#4C72B0")
lo = min(ana_vals.min(), num_vals.min()) - 0.05
hi = max(ana_vals.max(), num_vals.max()) + 0.05
ax.plot([lo, hi], [lo, hi], "r--", label="perfect agreement")
ax.set_xlabel("Numeric gradient (central difference)")
ax.set_ylabel("Analytic gradient (BPTT)")
ax.set_title(f"Fig. 3 — Gradient check: analytic vs numeric "
             f"(max rel. error {max_rel:.1e}, measured)",
             fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_gradient_check.png", dpi=200)
plt.close()

# Fig. 4 — Hidden-state evolution heatmap (measured, ramp task)
fig, ax = plt.subplots(figsize=(10, 4.4))
# One hill sequence (first with label 1) and its hidden states.
rise_idx = next(i for i, l in enumerate(evo_labels) if l == 1)
im = ax.imshow(evo_hs[rise_idx].T, aspect="auto", cmap="RdBu_r",
               vmin=-1, vmax=1)
ax.set_xlabel("Time step t (0 = before any input)")
ax.set_ylabel("Hidden unit")
ax.set_title("Fig. 4 — Hidden-state evolution: one hill sequence, "
             "16 hidden units over 20 steps (measured)",
             fontweight="bold")
plt.colorbar(im, ax=ax, label="h_t")
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_hidden_heatmap.png", dpi=200)
plt.close()

# Fig. 5 — Hidden-state trajectories in PCA space (measured).
# Individual trajectories are faint; the bold line is the mean
# trajectory of each class. Both classes start at the same
# point (h_{-1} = 0) and visit similar regions — the classes
# separate in WHEN they are where, not just where they end.
fig, ax = plt.subplots(figsize=(9, 4.6))
all_h = evo_hs.reshape(-1, evo_hs.shape[2])
mean_h = all_h.mean(axis=0)
_, _, Vt = np.linalg.svd(all_h - mean_h, full_matrices=False)
proj = (evo_hs - mean_h) @ Vt[:2].T     # (6, 21, 2)
for cls, c, lab in ((1, "#2E7D32", "hill"),
                    (0, "#C44E52", "valley")):
    idx = [i for i, l in enumerate(evo_labels) if l == cls]
    for i in idx:
        ax.plot(proj[i, :, 0], proj[i, :, 1], "-o", color=c, ms=3,
                alpha=0.3)
    mean_traj = proj[idx].mean(axis=0)
    ax.plot(mean_traj[:, 0], mean_traj[:, 1], "-o", color=c, ms=5,
            lw=2.5, label=f"{lab} (mean)")
    ax.annotate("t=0", (mean_traj[0, 0], mean_traj[0, 1]), fontsize=9)
    ax.annotate("t=20", (mean_traj[-1, 0], mean_traj[-1, 1]),
                fontsize=9)
ax.set_xlabel("Hidden-state PC1"); ax.set_ylabel("Hidden-state PC2")
ax.set_title("Fig. 5 — Hidden-state trajectories (PCA): hill vs "
             "valley (measured)", fontweight="bold")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_hidden_pca.png", dpi=200)
plt.close()

# Fig. 6 — MFCC sequence for one spoken digit
fig, ax = plt.subplots(figsize=(10, 4.4))
im = ax.imshow(fig_mfcc.T, aspect="auto", cmap="viridis",
               origin="lower")
ax.set_xlabel("Frame (40 frames per utterance)")
ax.set_ylabel("MFCC coefficient (13)")
ax.set_title(f"Fig. 6 — MFCC sequence for a spoken digit "
             f"'{fig_mfcc_label}' ({mfcc_source})",
             fontweight="bold")
plt.colorbar(im, ax=ax, label="MFCC value")
plt.tight_layout(); plt.savefig(f"{OUT}/fig6_mfcc.png", dpi=200)
plt.close()

# Fig. 7 — Training curves (measured)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(ramp_loss, label="ramp task", color="#4C72B0")
ax[0].plot(mfcc_loss, label="MFCC task", color="#2E7D32")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Loss")
ax[0].set_title("Training loss"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].plot(ramp_acc, label="ramp task", color="#4C72B0")
ax[1].plot(mfcc_acc, label="MFCC task", color="#2E7D32")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Train accuracy")
ax[1].set_title("Training accuracy"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.suptitle("Fig. 7 — Training curves (measured; MFCC: "
             "synthetic demo)", fontweight="bold", fontsize=11)
plt.tight_layout(); plt.savefig(f"{OUT}/fig7_training_curves.png", dpi=200)
plt.close()

# Fig. 8 — Workflow
fig, ax = plt.subplots(figsize=(12, 2.8))
ax.set_xlim(0, 12); ax.set_ylim(0, 2.6); ax.axis("off")
_steps = [("RNN forward\nin NumPy", "tanh + softmax"),
          ("BPTT", "gradients\nthrough time"),
          ("Gradient check", "finite\ndifferences"),
          ("Hidden states", "evolution +\nPCA"),
          ("MFCC digits", "0-9\nclassification")]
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

print("Saved: images/fig1_rnn_cell.png")
print("Saved: images/fig2_bptt.png")
print("Saved: images/fig3_gradient_check.png")
print("Saved: images/fig4_hidden_heatmap.png")
print("Saved: images/fig5_hidden_pca.png")
print("Saved: images/fig6_mfcc.png")
print("Saved: images/fig7_training_curves.png")
print("Saved: images/fig8_workflow.png")
print(f"\nSummary (measured here): gradient check max rel. error "
      f"{max_rel:.2e}; ramp test acc {ramp_test_acc:.4f}; "
      f"MFCC test acc {mfcc_test_acc:.4f} ({mfcc_source}).")
