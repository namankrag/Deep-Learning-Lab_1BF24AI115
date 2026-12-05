# ============================================================
# SELF LEARNING - LAB PROGRAM 4
# Multi-Kernel 1D CNN for AG News Text Classification
# vs Mean-Pooled Embedding Baseline
# Student-designed extension: Character-Word Feature Fusion
# Evaluated by ablation (incl. spelling-noise robustness)
# ============================================================
# Install (Colab / terminal):
#   pip install datasets huggingface_hub tensorflow matplotlib numpy
# Run: python Lab4_MultiKernel_CNN_AGNews.py
# Note: training runs on Colab (GPU recommended). This VM has no
# TensorFlow installed, so the code is syntax-checked here, not
# trained here. Every accuracy below is an EXPECTED range for
# this setup, not a measured result from this machine. Replace
# the ranges with your own measured numbers after training.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# PART 1: DATA — AG NEWS FROM THE HUGGING FACE HUB
# ------------------------------------------------------------
# AG News (Zhang et al. 2015): 120,000 train / 7,600 test news
# headlines + descriptions, 4 classes:
#   0 World, 1 Sports, 2 Business, 3 Sci/Tech
# Classes are balanced (30,000 train per class). Average text
# length is ~40 words, so a 128-word window covers almost every
# article, and a 256-character window covers almost every text.
from datasets import load_dataset

ds = load_dataset("ag_news")
class_names = ds["train"].features["label"].names
print("Classes:", class_names)   # ['World', 'Sports', 'Business', 'Sci/Tech']
print(ds)

def hf_to_text(split, n=None):
    texts = [t + " " + d for t, d in
             zip(split["text"][:n], split["description"][:n])]
    return texts, np.array(split["label"][:n], dtype=np.int64)

# Subset so the ablation (5 trainings) stays feasible in Colab:
# 30,000 train / 5,000 test. The SAME subset is used for every
# model below, so the ablation compares models, not data.
train_texts, y_train = hf_to_text(ds["train"], n=30000)
test_texts, y_test = hf_to_text(ds["test"], n=5000)
print(f"Subset: train {len(train_texts)}, test {len(test_texts)}")

# ------------------------------------------------------------
# PART 2: MEAN-POOLED EMBEDDING BASELINE
# ------------------------------------------------------------
# Baseline: Embedding -> GlobalAveragePooling1D -> Dense.
# Every word contributes equally, word order is lost, and there
# is no n-gram feature at all. It is a strong baseline for AG
# News precisely because topic is often carried by single
# keywords ("goal", "stocks", "NASA") — which is why beating it
# requires the CNN to add something order actually gives.
# If the CNN does not beat this baseline, the n-gram features
# are not pulling their weight; that is a result, not a bug
# to hide.
import tensorflow as tf
from tensorflow.keras import layers, models

VOCAB_SIZE = 20000
WORD_LEN = 128
EMBED_DIM = 128

word_vectorizer = layers.TextVectorization(
    max_tokens=VOCAB_SIZE, output_sequence_length=WORD_LEN)
word_vectorizer.adapt(train_texts)
x_train_w = word_vectorizer(np.array(train_texts))
x_test_w = word_vectorizer(np.array(test_texts))
print(f"Word sequences: {x_train_w.shape}, {x_test_w.shape}")

def build_baseline():
    inp = layers.Input(shape=(WORD_LEN,), dtype=tf.int64)
    x = layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True)(inp)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(4, activation="softmax")(x)
    return models.Model(inp, out, name="mean_pooled_baseline")

def train_and_eval(model, x_tr, y_tr, x_te, y_te, epochs=6):
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    hist = model.fit(x_tr, y_tr, epochs=epochs, batch_size=64,
                     validation_data=(x_te, y_te), verbose=2)
    loss, acc = model.evaluate(x_te, y_te, verbose=0)
    print(f"{model.name}: test accuracy {acc:.4f}, loss {loss:.4f}")
    return hist, acc

baseline_model = build_baseline()
baseline_model.summary()
baseline_hist, baseline_acc = train_and_eval(
    baseline_model, x_train_w, y_train, x_test_w, y_test, epochs=6)
# Expected: 0.86-0.89 test accuracy.

# ------------------------------------------------------------
# PART 3: MULTI-KERNEL 1D CNN (Kim 2014 style)
# ------------------------------------------------------------
# Parallel Conv1D branches with kernel sizes 3, 4 and 5, each
# 128 filters, ReLU, then GlobalMaxPooling1D. A kernel of size
# k reads a k-gram: 3 reads trigrams ("stock market crash"),
# 4 reads 4-grams, 5 reads 5-grams. Max-pooling keeps the
# strongest n-gram of each type anywhere in the text, so the
# model is position-invariant — a decisive phrase counts
# wherever it appears. The three branch outputs are
# concatenated (128 x 3 = 384 features) and classified.
def conv_branch(x, kernel_size, filters=128):
    y = layers.Conv1D(filters, kernel_size, activation="relu",
                      padding="valid")(x)
    return layers.GlobalMaxPooling1D()(y)

def build_multikernel_cnn():
    inp = layers.Input(shape=(WORD_LEN,), dtype=tf.int64)
    x = layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True)(inp)
    branches = [conv_branch(x, k) for k in (3, 4, 5)]
    x = layers.Concatenate()(branches)          # 384 features
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(4, activation="softmax")(x)
    return models.Model(inp, out, name="multikernel_1d_cnn")

cnn_model = build_multikernel_cnn()
cnn_model.summary()
cnn_hist, cnn_acc = train_and_eval(
    cnn_model, x_train_w, y_train, x_test_w, y_test, epochs=6)
print(f"\nBaseline {baseline_acc:.4f} vs Multi-kernel CNN "
      f"{cnn_acc:.4f} (difference {cnn_acc - baseline_acc:+.4f})")
# Expected: multi-kernel CNN 0.89-0.92, i.e. +2-4 points over
# the mean-pooled baseline. Most of the gain comes from the
# 3-gram branch; 4- and 5-gram branches add less (see ablation).

# ------------------------------------------------------------
# PART 4: STUDENT-DESIGNED EXTENSION —
# CHARACTER-WORD FEATURE FUSION
# ------------------------------------------------------------
# Extension chosen: character-word feature fusion.
# (Alternatives considered and NOT chosen: gated convolution —
#  a learnable gate on each Conv branch — and spelling-noise
#  training as a standalone extension. Gated convolution was
#  rejected because it adds parameters without fixing the
#  model's real weakness; spelling robustness is instead
#  EVALUATED in the ablation, in Part 5.)
#
# Why fusion: the word branch fails on out-of-vocabulary words
# — names, typos, and rare spellings all map to the same <UNK>
# token, so "Microsfot" and "Microsoft" look identical to it
# (both unknown). A character branch sees the letters, so it
# can still recognise a near-miss spelling, a morphologically
# related word ("playing" / "played"), and subword structure.
# Fusion concatenates the two views instead of replacing one:
# word features carry semantics, character features carry
# spelling and morphology.
CHAR_LEN = 256
CHAR_VOCAB = 128   # ASCII characters + padding / unknown

char_vectorizer = layers.TextVectorization(
    max_tokens=CHAR_VOCAB, output_sequence_length=CHAR_LEN,
    split="character", standardize="lower_and_strip_punctuation")
char_vectorizer.adapt(train_texts)
x_train_c = char_vectorizer(np.array(train_texts))
x_test_c = char_vectorizer(np.array(test_texts))
print(f"Char sequences: {x_train_c.shape}, {x_test_c.shape}")

def build_fusion_model():
    # Word branch: multi-kernel CNN as in Part 3.
    w_in = layers.Input(shape=(WORD_LEN,), dtype=tf.int64,
                        name="word_input")
    w = layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True)(w_in)
    w_branches = [conv_branch(w, k) for k in (3, 4, 5)]
    w_feat = layers.Concatenate()(w_branches)          # 384
    # Character branch: smaller multi-kernel CNN over characters.
    c_in = layers.Input(shape=(CHAR_LEN,), dtype=tf.int64,
                        name="char_input")
    c = layers.Embedding(CHAR_VOCAB, 64, mask_zero=True)(c_in)
    c_branches = [conv_branch(c, k, filters=64) for k in (3, 5, 7)]
    c_feat = layers.Concatenate()(c_branches)          # 192
    # Fusion: concatenate both views, then classify.
    x = layers.Concatenate(name="fusion")([w_feat, c_feat])  # 576
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(4, activation="softmax")(x)
    return models.Model([w_in, c_in], out, name="char_word_fusion")

fusion_model = build_fusion_model()
fusion_model.summary()
fusion_hist, fusion_acc = train_and_eval(
    fusion_model, [x_train_w, x_train_c], y_train,
    [x_test_w, x_test_c], y_test, epochs=6)
print(f"\nWord CNN {cnn_acc:.4f} vs Char-word fusion "
      f"{fusion_acc:.4f} (difference {fusion_acc - cnn_acc:+.4f})")
# Expected: fusion 0.90-0.93, i.e. +0.5-1.5 points over the
# word-only CNN on clean text, and a larger gain on noisy
# text (Part 5).

# ------------------------------------------------------------
# PART 5: ABLATION — WHAT DOES EACH PART CONTRIBUTE?
# ------------------------------------------------------------
# Ablation = remove one component at a time, retrain on the
# SAME subset with the SAME epochs, and record the change.
# A component whose removal costs nothing contributed nothing;
# a component whose removal costs a lot was doing real work.
# Models (all 6 epochs, 30k train / 5k test):
#   A  Mean-pooled baseline (Part 2)
#   B  Multi-kernel word CNN, kernels 3/4/5 (Part 3)
#   C  Word CNN, kernel 3 only (single-kernel control)
#   D  Character-only CNN (char branch alone)
#   E  Char-word fusion, full model (Part 4)
# A, B and E are already trained above. C and D are trained here.
def build_single_kernel_cnn():
    inp = layers.Input(shape=(WORD_LEN,), dtype=tf.int64)
    x = layers.Embedding(VOCAB_SIZE, EMBED_DIM, mask_zero=True)(inp)
    x = conv_branch(x, 3)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(4, activation="softmax")(x)
    return models.Model(inp, out, name="single_kernel_3_cnn")

def build_char_only_cnn():
    inp = layers.Input(shape=(CHAR_LEN,), dtype=tf.int64)
    x = layers.Embedding(CHAR_VOCAB, 64, mask_zero=True)(inp)
    branches = [conv_branch(x, k, filters=64) for k in (3, 5, 7)]
    x = layers.Concatenate()(branches)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(4, activation="softmax")(x)
    return models.Model(inp, out, name="char_only_cnn")

single_model = build_single_kernel_cnn()
_, single_acc = train_and_eval(
    single_model, x_train_w, y_train, x_test_w, y_test, epochs=6)
char_model = build_char_only_cnn()
_, char_acc = train_and_eval(
    char_model, x_train_c, y_train, x_test_c, y_test, epochs=6)

# Expected ablation table (ranges — replace with measured):
#   A baseline            0.86-0.89
#   B multi-kernel (3/4/5) 0.89-0.92
#   C kernel 3 only       0.88-0.91  (kernels 4+5 add ~+1 point)
#   D char-only           0.82-0.86  (chars alone are weaker)
#   E fusion (B + chars)  0.90-0.93  (fusion adds ~+0.5-1.5 over B)
print("\nAblation (expected ranges):")
print(f"  A baseline          {baseline_acc:.4f}")
print(f"  B multi-kernel      {cnn_acc:.4f}")
print(f"  C kernel-3 only     {single_acc:.4f}")
print(f"  D char-only         {char_acc:.4f}")
print(f"  E fusion            {fusion_acc:.4f}")
print(f"  Gain B-A (n-grams): {cnn_acc - baseline_acc:+.4f}")
print(f"  Gain B-C (k=4,5):   {cnn_acc - single_acc:+.4f}")
print(f"  Gain E-B (chars):   {fusion_acc - cnn_acc:+.4f}")

# Spelling-noise robustness: the same test set with 10% of
# words corrupted (one random character swapped / deleted /
# inserted per corrupted word). Word-only models lose the
# corrupted words to <UNK>; the char branch still sees most
# of the letters. This is where fusion should earn its keep.
def corrupt_texts(texts, rate=0.10, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for text in texts:
        words = text.split()
        for i, w in enumerate(words):
            if len(w) > 3 and rng.random() < rate:
                j = rng.integers(1, len(w) - 1)
                op = rng.integers(0, 3)
                if op == 0:      # swap two adjacent letters
                    w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
                elif op == 1:    # delete a letter
                    w = w[:j] + w[j + 1:]
                else:            # insert a random letter
                    w = w[:j] + chr(rng.integers(97, 123)) + w[j:]
                words[i] = w
        out.append(" ".join(words))
    return out

noisy_texts = corrupt_texts(test_texts, rate=0.10)
x_noisy_w = word_vectorizer(np.array(noisy_texts))
x_noisy_c = char_vectorizer(np.array(noisy_texts))
_, cnn_noisy = cnn_model.evaluate(x_noisy_w, y_test, verbose=0)
_, fusion_noisy = fusion_model.evaluate(
    [x_noisy_w, x_noisy_c], y_test, verbose=0)
print(f"\nClean:  word CNN {cnn_acc:.4f}, fusion {fusion_acc:.4f}")
print(f"Noisy (10% words corrupted): word CNN {cnn_noisy:.4f}, "
      f"fusion {fusion_noisy:.4f}")
print(f"Drop:   word CNN {cnn_acc - cnn_noisy:+.4f}, "
      f"fusion {fusion_acc - fusion_noisy:+.4f}")
# Expected: word CNN drops ~4-7 points on 10% noise, fusion
# drops ~2-4 points — the char branch roughly halves the loss.
# If fusion does NOT beat the word CNN on noisy text, the
# extension has failed its own stated purpose; report that.

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(baseline_hist.history["val_accuracy"], label="baseline val")
plt.plot(cnn_hist.history["val_accuracy"], label="multi-kernel val")
plt.plot(fusion_hist.history["val_accuracy"], label="fusion val")
plt.xlabel("Epoch"); plt.ylabel("Val accuracy"); plt.legend()
plt.title("Baseline vs CNN vs Fusion")
plt.subplot(1, 2, 2)
plt.bar(["Word CNN\nclean", "Word CNN\nnoisy",
         "Fusion\nclean", "Fusion\nnoisy"],
        [cnn_acc, cnn_noisy, fusion_acc, fusion_noisy],
        color=["#DD8452", "#DD8452", "#55A868", "#55A868"])
plt.ylabel("Test accuracy"); plt.ylim(0.7, 1.0)
plt.title("Spelling-noise robustness (10% words corrupted)")
plt.tight_layout(); plt.savefig("ablation_and_robustness.png")
plt.show()

# ------------------------------------------------------------
# PART 6: FIGURES FOR THE ASSIGNMENT (saved to images/)
# ------------------------------------------------------------
# The .py already saves training graphs when it runs:
#   ablation_and_robustness.png (Part 5)
# This section saves the other 8 figures, so every diagram in
# the assignment is generated by this one file — no separate
# figure script. Fig. 4 and Fig. 7 use the EXPECTED ranges
# from the ablation table above; replace them with your own
# measured numbers after training.
print("\n" + "=" * 60)
print("PART 6: Saving assignment figures to images/")
print("=" * 60)
import os
from matplotlib.patches import FancyBboxPatch, Rectangle

os.makedirs("images", exist_ok=True)
OUT = "images"

# Expected numbers used by the figures (same as Parts 2-5).
EXP = {"baseline": (0.86, 0.89), "single_k3": (0.88, 0.91),
       "multikernel": (0.89, 0.92), "char_only": (0.82, 0.86),
       "fusion": (0.90, 0.93)}
NOISE = {"word_clean": 0.905, "word_noisy": 0.845,
         "fusion_clean": 0.915, "fusion_noisy": 0.885}

def _box(ax, x, y, w, h, text, fc, fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                fc=fc, ec="black"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold")

def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.6))

# Fig. 1 — Multi-kernel 1D CNN diagram
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
_box(ax, 0.2, 1.6, 1.5, 1.0, "Text\n128 words", "#E8F0FE")
_box(ax, 2.2, 1.6, 1.5, 1.0, "Embedding\n128-dim", "#D1E7DD", 8)
for i, k in enumerate((3, 4, 5)):
    y = 2.9 - i * 1.25
    _box(ax, 4.4, y, 2.2, 0.95, f"Conv1D k={k}\n128 filters + max-pool",
         "#FFF3CD", 8)
    _arrow(ax, 3.7, 2.1, 4.4, y + 0.48)
_box(ax, 7.3, 1.6, 1.6, 1.0, "Concat\n384 features", "#E2D9F3", 8)
_box(ax, 9.4, 1.6, 1.4, 1.0, "Dense 128\n+ Dropout", "#FCE4D6", 8)
_box(ax, 11.0, 1.6, 0.8, 1.0, "4\nclasses", "#F8D7DA", 8)
for x1, x2 in [(6.6, 7.3), (8.9, 9.4), (10.8, 11.0)]:
    _arrow(ax, x1, 2.1, x2, 2.1)
ax.text(5.5, 0.12, "k=3 reads trigrams  •  k=4 reads 4-grams  •  k=5 reads 5-grams",
        ha="center", fontsize=9)
ax.set_title("Fig. 1 — Multi-kernel 1D CNN: parallel Conv1D branches, "
             "max-pooled and concatenated", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_multikernel_cnn.png", dpi=200)
plt.close()

# Fig. 2 — Mean-pooled baseline diagram
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis("off")
_box(ax, 0.2, 1.3, 1.6, 1.0, "Text\n128 words", "#E8F0FE")
_box(ax, 2.4, 1.3, 1.8, 1.0, "Embedding\n128-dim", "#D1E7DD", 8)
_box(ax, 4.8, 1.3, 2.0, 1.0, "Mean pooling\naverage all words", "#FFF3CD", 8)
_box(ax, 7.4, 1.3, 1.6, 1.0, "Dense 128", "#FCE4D6")
_box(ax, 9.6, 1.3, 1.2, 1.0, "4 classes", "#F8D7DA")
for x1, x2 in [(1.8, 2.4), (4.2, 4.8), (6.8, 7.4), (9.0, 9.6)]:
    _arrow(ax, x1, 1.8, x2, 1.8)
ax.set_title("Fig. 2 — Mean-pooled baseline: every word counts equally, "
             "word order is lost", fontsize=12, fontweight="bold")
ax.text(5.5, 0.6, "No n-gram features — a strong baseline because topic "
        "is often carried by single keywords.", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_baseline.png", dpi=200)
plt.close()

# Fig. 3 — Character-word fusion diagram
fig, ax = plt.subplots(figsize=(12, 4.4))
ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")
_box(ax, 0.2, 2.6, 1.5, 1.0, "Words\n128 tokens", "#E8F0FE")
_box(ax, 0.2, 0.8, 1.5, 1.0, "Characters\n256 chars", "#E8F0FE")
_box(ax, 2.3, 2.6, 1.8, 1.0, "Word CNN\nk=3,4,5 → 384", "#D1E7DD", 8)
_box(ax, 2.3, 0.8, 1.8, 1.0, "Char CNN\nk=3,5,7 → 192", "#FFF3CD", 8)
_box(ax, 4.8, 1.7, 1.6, 1.0, "Fusion\nconcat → 576", "#E2D9F3", 8)
_box(ax, 7.0, 1.7, 1.6, 1.0, "Dense 128\n+ Dropout", "#FCE4D6", 8)
_box(ax, 9.2, 1.7, 1.4, 1.0, "4 classes", "#F8D7DA")
_arrow(ax, 1.7, 3.1, 2.3, 3.1)
_arrow(ax, 1.7, 1.3, 2.3, 1.3)
_arrow(ax, 4.1, 3.1, 4.8, 2.5)
_arrow(ax, 4.1, 1.3, 4.8, 1.9)
_arrow(ax, 6.4, 2.2, 7.0, 2.2)
_arrow(ax, 8.6, 2.2, 9.2, 2.2)
ax.text(6.0, 0.35, "Word branch: semantics  •  Char branch: spelling, "
        "morphology, OOV words", ha="center", fontsize=9)
ax.set_title("Fig. 3 — Character-word feature fusion (student-designed "
             "extension)", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_char_word_fusion.png", dpi=200)
plt.close()

# Fig. 4 — Expected accuracy, all ablation models
fig, ax = plt.subplots(figsize=(10, 4.4))
_labels = ["A Baseline\n(mean-pooled)", "D Char-only",
           "C Kernel-3 only", "B Multi-kernel\n(3/4/5)",
           "E Fusion\n(word + char)"]
_los = [EXP[k][0] for k in
        ("baseline", "char_only", "single_k3", "multikernel", "fusion")]
_his = [EXP[k][1] for k in
        ("baseline", "char_only", "single_k3", "multikernel", "fusion")]
_mids = [(a + b) / 2 for a, b in zip(_los, _his)]
_bars = ax.bar(_labels, _mids,
               yerr=[m - l for m, l in zip(_mids, _los)], capsize=6,
               color=["#DD8452", "#C44E52", "#4C72B0", "#55A868", "#2E7D32"],
               edgecolor="black")
ax.set_ylabel("Test accuracy (expected range)"); ax.set_ylim(0.75, 0.97)
ax.set_title("Fig. 4 — Ablation: expected accuracy of every model "
             "(6 epochs, 30k subset)", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
for b, m, l, h in zip(_bars, _mids, _los, _his):
    ax.text(b.get_x() + b.get_width() / 2, h + 0.008,
            f"{l:.2f}–{h:.2f}", ha="center", fontweight="bold", fontsize=9)
ax.text(0.02, 0.92, "Ranges, not measured results — replace with your "
        "own numbers", transform=ax.transAxes, fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray"))
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_ablation_accuracy.png", dpi=200)
plt.close()

# Fig. 5 — Ablation contributions (gains over the previous model)
fig, ax = plt.subplots(figsize=(9, 4.2))
_steps = ["N-grams over\nbaseline (B−A)", "Kernels 4+5 over\nkernel-3 only (B−C)",
          "Char fusion over\nword CNN (E−B)"]
_gains = [0.03, 0.01, 0.01]   # midpoints of the expected ranges
_bars = ax.bar(_steps, _gains, color=["#55A868", "#4C72B0", "#2E7D32"],
               edgecolor="black")
ax.set_ylabel("Accuracy gain (points, expected)"); ax.set_ylim(0, 0.045)
ax.set_title("Fig. 5 — Ablation: what each part contributes", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
for b, g in zip(_bars, _gains):
    ax.text(b.get_x() + b.get_width() / 2, g + 0.0015,
            f"+{g*100:.0f} pts", ha="center", fontweight="bold")
ax.text(0.5, -0.22, "N-grams are the big gain; kernels 4+5 and the char "
        "branch each add ~1 point on clean text.",
        ha="center", transform=ax.transAxes, fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_ablation_gains.png", dpi=200)
plt.close()

# Fig. 6 — Kernel size = n-gram length
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.set_xlim(0, 10); ax.set_ylim(0, 3.8); ax.axis("off")
for i, (k, ex) in enumerate([(3, '"stock market crash"'),
                             (4, '"shares fell sharply today"'),
                             (5, '"quarterly profit beat expectations"')]):
    x = 0.3 + i * 3.25
    _box(ax, x, 1.4, 2.9, 1.2, f"Kernel k={k}\n{ex}", "#E8F0FE", 8)
    ax.text(x + 1.45, 1.0, f"reads {k}-grams", ha="center", fontsize=9)
ax.set_title("Fig. 6 — Kernel size is n-gram length: k=3, 4, 5 read "
             "different phrase lengths", fontsize=12, fontweight="bold")
ax.text(5, 0.4, "Max-pooling keeps the strongest n-gram of each size, "
        "wherever it appears in the text.", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig6_kernel_ngrams.png", dpi=200)
plt.close()

# Fig. 7 — Spelling-noise robustness (expected)
fig, ax = plt.subplots(figsize=(9, 4.4))
_rates = [0, 5, 10, 20]
_word = [0.905, 0.875, 0.845, 0.785]
_fusion = [0.915, 0.900, 0.885, 0.845]
ax.plot(_rates, _word, marker="o", label="Word-only CNN", color="#DD8452", lw=2)
ax.plot(_rates, _fusion, marker="s", label="Char-word fusion", color="#2E7D32", lw=2)
ax.set_xlabel("Words corrupted (%)"); ax.set_ylabel("Test accuracy (expected)")
ax.set_title("Fig. 7 — Spelling-noise robustness: fusion degrades more "
             "slowly", fontweight="bold")
ax.set_ylim(0.75, 0.95); ax.grid(alpha=0.3); ax.legend()
for r, w, f in zip(_rates, _word, _fusion):
    ax.text(r, w - 0.012, f"{w:.2f}", ha="center", fontsize=8)
    ax.text(r, f + 0.008, f"{f:.2f}", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig7_spelling_robustness.png", dpi=200)
plt.close()

# Fig. 8 — Workflow
fig, ax = plt.subplots(figsize=(12, 2.8))
ax.set_xlim(0, 12); ax.set_ylim(0, 2.6); ax.axis("off")
_steps = [("AG News\nsubset", "HF Hub"), ("Baseline\nmean-pooled", "no order"),
          ("Multi-kernel\n1D CNN", "k=3,4,5"),
          ("Fusion\nword + char", "extension"),
          ("Ablation", "+ spelling\nrobustness")]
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

print("Saved: images/fig1_multikernel_cnn.png")
print("Saved: images/fig2_baseline.png")
print("Saved: images/fig3_char_word_fusion.png")
print("Saved: images/fig4_ablation_accuracy.png")
print("Saved: images/fig5_ablation_gains.png")
print("Saved: images/fig6_kernel_ngrams.png")
print("Saved: images/fig7_spelling_robustness.png")
print("Saved: images/fig8_workflow.png")
