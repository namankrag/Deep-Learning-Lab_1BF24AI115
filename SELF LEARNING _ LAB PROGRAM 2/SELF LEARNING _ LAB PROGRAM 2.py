# ============================================================
# SELF LEARNING - LAB PROGRAM 2 (CONTINUOUS EVALUATION)
# Hugging Face Hub, NumPy Convolution & Max-Pooling,
# Kernel / Stride / Padding, and CNN for CIFAR-10
# ============================================================
# Install (Colab / terminal):
#   pip install datasets huggingface_hub tensorflow matplotlib numpy
# Run: python Lab2_CNN_CIFAR10.py
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# PART 1: HUGGING FACE HUB - Dataset Loading & Model Cards
# ------------------------------------------------------------
# Hugging Face Hub (huggingface.co) is a central repository of
# datasets, pretrained models and model cards.
# A Model Card is the README.md of a model repo: architecture,
# training data, intended use, limitations, metrics, licence.
# A Dataset Card is the same idea for a dataset.

from datasets import load_dataset
from huggingface_hub import HfApi

print("=" * 60)
print("PART 1: Hugging Face Hub")
print("=" * 60)

# 1.1 List models on the Hub (example: Vision Transformers)
api = HfApi()
print("\nTop ViT models on the Hub:")
for m in api.list_models(search="vit-base", limit=5):
    print(" -", m.id)

# 1.2 Model card / model info
info = api.model_info("google/vit-base-patch16-224")
print("\nModel: google/vit-base-patch16-224")
print(" Pipeline tag:", info.pipeline_tag)
print(" Library:", info.library_name)
print(" Downloads (last month):", info.downloads)

# 1.3 Load CIFAR-10 from the Hub
#     60,000 colour images, 32x32x3, 10 classes, train 50k / test 10k
#     Classes: 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer,
#              5 dog, 6 frog, 7 horse, 8 ship, 9 truck
ds = load_dataset("cifar10")
print("\nDataset:", ds)
print("Train:", ds["train"])
print("Test :", ds["test"])

class_names = ds["train"].features["label"].names
print("Classes:", class_names)

# Show one sample
sample = ds["train"][0]
print("\nSample 0 -> label:", sample["label"],
      "=", class_names[sample["label"]],
      "| image size:", sample["img"].size)

# Convert HF dataset (PIL images) -> NumPy for Keras
def hf_to_numpy(split):
    imgs = np.array([np.array(im) for im in split["img"]], dtype=np.float32)
    labels = np.array(split["label"], dtype=np.int64)
    return imgs, labels

x_train, y_train = hf_to_numpy(ds["train"])
x_test, y_test = hf_to_numpy(ds["test"])
print(f"\nx_train: {x_train.shape}  y_train: {y_train.shape}")
print(f"x_test : {x_test.shape}  y_test : {y_test.shape}")
print("Pixel range before normalisation:", x_train.min(), "-", x_train.max())

# Visualise 9 training images
fig, axes = plt.subplots(3, 3, figsize=(6, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(x_train[i].astype(np.uint8))
    ax.set_title(class_names[y_train[i]])
    ax.axis("off")
plt.tight_layout()
plt.savefig("cifar10_samples.png")
plt.show()

# ------------------------------------------------------------
# PART 2: CONVOLUTION AND MAX-POOLING USING NumPy
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("PART 2: NumPy Convolution & Max-Pooling")
print("=" * 60)

def conv2d(x, kernel, stride=1, padding=0):
    """2D cross-correlation (as used in CNNs).
    x: (C, H, W), kernel: (F, C, KH, KW) -> (F, OH, OW)
    OH = floor((H + 2P - KH)/S) + 1, OW likewise.
    """
    if padding > 0:
        x = np.pad(x, ((0, 0), (padding, padding), (padding, padding)),
                   mode="constant")
    C, H, W = x.shape
    F, _, KH, KW = kernel.shape
    OH = (H - KH) // stride + 1
    OW = (W - KW) // stride + 1
    out = np.zeros((F, OH, OW))
    for f in range(F):
        for i in range(OH):
            for j in range(OW):
                h, w = i * stride, j * stride
                out[f, i, j] = np.sum(x[:, h:h + KH, w:w + KW] * kernel[f])
    return out

def maxpool2d(x, size=2, stride=2):
    """Max-pooling. x: (C, H, W) -> (C, OH, OW)."""
    C, H, W = x.shape
    OH = (H - size) // stride + 1
    OW = (W - size) // stride + 1
    out = np.zeros((C, OH, OW))
    for i in range(OH):
        for j in range(OW):
            patch = x[:, i * stride:i * stride + size,
                         j * stride:j * stride + size]
            out[:, i, j] = np.max(patch, axis=(1, 2))
    return out

def relu(x):
    return np.maximum(0, x)

# Demo on a 5x5 image, 3x3 kernel of ones
x = np.arange(25, dtype=float).reshape(1, 5, 5)
kernel = np.ones((1, 1, 3, 3))
print("\nInput 5x5:\n", x[0])
print("\nConv 3x3, stride=1, pad=0 -> shape",
      conv2d(x, kernel).shape, "\n", conv2d(x, kernel)[0])
print("\nConv 3x3, stride=1, pad=1 -> shape",
      conv2d(x, kernel, padding=1).shape)
print("\nMaxPool 2x2, stride=2 -> shape",
      maxpool2d(x).shape, "\n", maxpool2d(x)[0])

# Edge-detection kernel (Sobel-X) on the same input
sobel_x = np.array([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=float)
print("\nSobel-X response:\n", conv2d(x, sobel_x)[0])

# ------------------------------------------------------------
# PART 3: EXPLORING KERNEL SIZE, STRIDE AND PADDING
# ------------------------------------------------------------
# Output size:  O = floor((W - K + 2P) / S) + 1
#  - Larger K  -> larger receptive field, smaller output, more params
#  - Larger S  -> smaller output (downsampling), fewer computations
#  - Padding P -> preserves spatial size; P=(K-1)/2 with S=1 gives
#                 "same" padding, i.e. output size = input size.
print("\n" + "=" * 60)
print("PART 3: Kernel / Stride / Padding (input 32x32, 1 channel)")
print("=" * 60)
print(f"{'K':>3} {'S':>3} {'P':>3} {'Output':>8}  {'Notes'}")
for K, S, P in [(3, 1, 0), (3, 1, 1), (5, 1, 0), (5, 1, 2),
                (7, 1, 3), (3, 2, 0), (3, 2, 1), (5, 2, 2)]:
    O = (32 - K + 2 * P) // S + 1
    note = "same padding" if (S == 1 and O == 32) else ""
    print(f"{K:>3} {S:>3} {P:>3} {O:>5}x{O:<3}  {note}")
    # verify with the NumPy implementation
    _x = np.random.randn(1, 32, 32)
    _k = np.random.randn(1, 1, K, K)
    assert conv2d(_x, _k, stride=S, padding=P).shape == (1, O, O)

# Receptive field grows with stacked 3x3 layers:
# 1 layer: 3x3, 2 layers: 5x5, 3 layers: 7x7 -- which is why
# modern CNNs stack small 3x3 kernels instead of one large kernel.

# ------------------------------------------------------------
# PART 4: BASIC CNN FOR CIFAR-10 CLASSIFICATION (Keras)
# ------------------------------------------------------------
print("\n" + "=" * 60)
print("PART 4: CNN for CIFAR-10")
print("=" * 60)

import tensorflow as tf
from tensorflow.keras import layers, models

# Normalise to [0, 1]
x_train_n = x_train / 255.0
x_test_n = x_test / 255.0

model = models.Sequential([
    # Block 1: 32x32x3 -> Conv 3x3, same pad -> 32x32x32 -> Pool -> 16x16x32
    layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                  input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    # Block 2: 16x16x32 -> Conv 3x3 -> 16x16x64 -> Pool -> 8x8x64
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    # Block 3: 8x8x64 -> Conv 3x3 -> 8x8x64 -> Pool -> 4x4x64
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),                    # 4*4*64 = 1024
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])
model.summary()

model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

history = model.fit(x_train_n, y_train, epochs=10, batch_size=64,
                    validation_data=(x_test_n, y_test), verbose=2)

test_loss, test_acc = model.evaluate(x_test_n, y_test, verbose=0)
print(f"\nTest accuracy: {test_acc:.4f}  |  Test loss: {test_loss:.4f}")
# Expected (10 epochs, this architecture): ~0.68-0.75 test accuracy.
# More epochs / augmentation / BatchNorm push it to ~0.80+.

# Plot accuracy curves
plt.figure()
plt.plot(history.history["accuracy"], label="train acc")
plt.plot(history.history["val_accuracy"], label="val acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend(); plt.savefig("cifar10_accuracy.png"); plt.show()

# Predict on 5 test images
preds = np.argmax(model.predict(x_test_n[:5]), axis=1)
for i, p in enumerate(preds):
    print(f"Test {i}: true={class_names[y_test[i]]:10s} "
          f"pred={class_names[p]}")

# ------------------------------------------------------------
# PART 5: FIGURES FOR THE ASSIGNMENT (saved to images/)
# ------------------------------------------------------------
# The .py already saves 2 graphs above when it runs:
#   cifar10_samples.png  (Part 1, 3x3 CIFAR-10 grid)
#   cifar10_accuracy.png (Part 4, train/val accuracy curves)
# This section saves the other 7 figures, so every image in the
# assignment is generated by this one file — no separate script.
print("\n" + "=" * 60)
print("PART 5: Saving assignment figures to images/")
print("=" * 60)
import os
from matplotlib.patches import FancyBboxPatch, Rectangle

os.makedirs("images", exist_ok=True)

# Fig. 1 — Convolution: 5x5 input * 3x3 kernel -> 3x3 output
_x = np.arange(25, dtype=float).reshape(1, 5, 5)
_k = np.ones((1, 1, 3, 3))
_y = conv2d(_x, _k)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, data, title in [(axes[0], _x[0], "Input  5x5"),
                        (axes[1], _k[0, 0], "Kernel  3x3 (all ones)"),
                        (axes[2], _y[0], "Output  3x3")]:
    ax.imshow(data, cmap="Blues", vmin=0, vmax=162)
    ax.set_title(title, fontweight="bold")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                    fontsize=9, color="black" if data[i, j] < 100 else "white")
    ax.set_xticks([]); ax.set_yticks([])
axes[0].add_patch(Rectangle((-0.5, -0.5), 3, 3, fill=False,
                            edgecolor="red", lw=2.5))
axes[0].text(1, -1.2, "sliding window", ha="center", color="red",
             fontsize=9, fontweight="bold")
fig.suptitle("Fig. 1 — Convolution: 5x5 input * 3x3 kernel, stride 1, "
             "pad 0  ->  3x3 output", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("images/fig1_convolution.png", dpi=200); plt.close()

# Fig. 2 — Max-pooling: 4x4 -> 2x2
_inp = np.array([[6, 8, 3, 1], [16, 18, 5, 2],
                [4, 7, 12, 9], [3, 2, 10, 11]], dtype=float)
_pooled = np.array([[18, 5], [7, 12]], dtype=float)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, data, title in [(axes[0], _inp, "Input  4x4"),
                        (axes[1], _pooled, "MaxPool 2x2, stride 2  ->  2x2")]:
    ax.imshow(data, cmap="Greens", vmin=0, vmax=18)
    ax.set_title(title, fontweight="bold")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                    fontsize=11, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
for (r, c, col) in [(0, 0, "red"), (0, 2, "orange"),
                    (2, 0, "blue"), (2, 2, "purple")]:
    axes[0].add_patch(Rectangle((c - 0.5, r - 0.5), 2, 2, fill=False,
                                edgecolor=col, lw=2.5))
fig.suptitle("Fig. 2 — Max-Pooling: keep the maximum of each 2x2 block",
             fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig("images/fig2_maxpooling.png", dpi=200); plt.close()

# Fig. 3 — Kernel / stride / padding chart (32x32 input)
_labels = ["K3\nS1 P0", "K3\nS1 P1", "K5\nS1 P0", "K5\nS1 P2",
           "K7\nS1 P3", "K3\nS2 P0", "K3\nS2 P1", "K5\nS2 P2"]
_sizes = [30, 32, 28, 32, 32, 15, 16, 16]
_colors = ["#4C72B0" if s == 32 else "#DD8452" if s < 20 else "#55A868"
           for s in _sizes]
fig, ax = plt.subplots(figsize=(10, 4.2))
_bars = ax.bar(_labels, _sizes, color=_colors, edgecolor="black")
ax.set_ylabel("Output size (pixels)"); ax.set_ylim(0, 36)
ax.set_title("Fig. 3 — Output size for a 32x32 input:  "
             "O = floor((W-K+2P)/S)+1", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
for b, s in zip(_bars, _sizes):
    ax.text(b.get_x() + b.get_width() / 2, s + 0.8, f"{s}x{s}",
            ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("images/fig3_kernel_stride_padding.png", dpi=200); plt.close()

# Fig. 4 — CNN architecture
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 3); ax.axis("off")
_boxes = [("Input\n32x32x3", "#E8F0FE"),
          ("Conv 3x3\n32 filters\nrelu, same", "#D1E7DD"),
          ("MaxPool\n2x2", "#FFF3CD"),
          ("Conv 3x3\n64 filters", "#D1E7DD"),
          ("MaxPool\n2x2", "#FFF3CD"),
          ("Conv 3x3\n64 filters", "#D1E7DD"),
          ("MaxPool\n2x2", "#FFF3CD"),
          ("Flatten\n1024", "#F8D7DA"),
          ("Dense 64\n+ Dropout", "#E2D9F3"),
          ("Dense 10\nsoftmax", "#FCE4D6")]
_subs = ["32x32x3", "32x32x32", "16x16x32", "16x16x64", "8x8x64",
         "8x8x64", "4x4x64", "1024", "64", "10"]
_x0 = 0.15
for i, (txt, col) in enumerate(_boxes):
    w = 1.05
    ax.add_patch(FancyBboxPatch((_x0, 0.9), w, 1.4,
                                boxstyle="round,pad=0.05", fc=col, ec="black"))
    ax.text(_x0 + w / 2, 1.6, txt, ha="center", va="center",
            fontsize=7.5, fontweight="bold")
    ax.text(_x0 + w / 2, 0.65, _subs[i], ha="center", va="center", fontsize=7.5)
    if i < len(_boxes) - 1:
        ax.annotate("", xy=(_x0 + w + 0.12, 1.6), xytext=(_x0 + w + 0.02, 1.6),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
    _x0 += 1.18
ax.set_title("Fig. 4 — CNN architecture for CIFAR-10 "
             "(3 Conv blocks + classifier)", fontsize=12,
             fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("images/fig4_cnn_architecture.png", dpi=200); plt.close()

# Fig. 5 — What a kernel does: Sobel-X / Sobel-Y / blur on 32x32
_img = np.zeros((32, 32)); _img[8:24, 8:24] = 1.0
_yy, _xx = np.mgrid[0:32, 0:32]
_img += 0.6 * np.exp(-((_xx - 24) ** 2 + (_yy - 8) ** 2) / 18)
_img = np.clip(_img, 0, 1)
_sx = np.array([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], float)
_sy = np.array([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], float)
_blur = np.ones((1, 1, 3, 3)) / 9.0
_ex = conv2d(_img[None], _sx, padding=1)[0]
_ey = conv2d(_img[None], _sy, padding=1)[0]
_bl = conv2d(_img[None], _blur, padding=1)[0]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, data, title, cmap in [
        (axes[0], _img, "Original\n32x32", "gray"),
        (axes[1], _ex, "Sobel-X\nvertical edges", "coolwarm"),
        (axes[2], _ey, "Sobel-Y\nhorizontal edges", "coolwarm"),
        (axes[3], _bl, "3x3 blur\n(averaging kernel)", "gray")]:
    ax.imshow(data, cmap=cmap); ax.set_title(title, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Fig. 5 — What a kernel does: same NumPy conv2d, "
             "different kernels", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.88])
plt.savefig("images/fig5_edge_detection.png", dpi=200); plt.close()

# Fig. 6 — Receptive field: stacked 3x3 vs single 7x7
fig, ax = plt.subplots(figsize=(8, 3.8))
_layers = ["1 layer\n3x3", "2 layers\n3x3+3x3",
           "3 layers\n3x3+3x3+3x3", "1 layer\n7x7 (single)"]
_rf = [3, 5, 7, 7]; _params = [9, 18, 27, 49]
_bars = ax.bar(_layers, _rf,
              color=["#4C72B0", "#55A868", "#DD8452", "#C44E52"],
              edgecolor="black")
ax.set_ylabel("Receptive field (pixels)"); ax.set_ylim(0, 9)
ax.set_title("Fig. 6 — Stacked 3x3 kernels: same 7x7 field, "
             "fewer parameters", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
for b, r, p in zip(_bars, _rf, _params):
    ax.text(b.get_x() + b.get_width() / 2, r + 0.3,
            f"{r}x{r}  ({p} weights)", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("images/fig6_receptive_field.png", dpi=200); plt.close()

# Fig. 7 — Lab workflow
fig, ax = plt.subplots(figsize=(11, 2.8))
ax.set_xlim(0, 11); ax.set_ylim(0, 2.6); ax.axis("off")
_steps = [("Hugging Face\nHub", "huggingface.co"),
          ("load_dataset\n('cifar10')", "50k train /\n10k test"),
          ("NumPy\nconv + pool", "from scratch"),
          ("CNN\nKeras", "3 Conv blocks"),
          ("Evaluate", "~70% in\n10 epochs")]
_x0 = 0.2
for i, (t, s) in enumerate(_steps):
    ax.add_patch(FancyBboxPatch((_x0, 0.7), 1.85, 1.3,
                                boxstyle="round,pad=0.05",
                                fc="#E8F0FE", ec="black"))
    ax.text(_x0 + 0.925, 1.55, t, ha="center", va="center",
            fontsize=9, fontweight="bold")
    ax.text(_x0 + 0.925, 0.95, s, ha="center", va="center", fontsize=8)
    if i < 4:
        ax.annotate("", xy=(_x0 + 2.05, 1.35), xytext=(_x0 + 1.9, 1.35),
                    arrowprops=dict(arrowstyle="->", lw=1.8))
    _x0 += 2.1
ax.set_title("Fig. 7 — Lab workflow: Hub -> dataset -> NumPy ops -> "
             "CNN -> evaluation", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("images/fig7_hf_workflow.png", dpi=200); plt.close()

print("Saved: images/fig1_convolution.png")
print("Saved: images/fig2_maxpooling.png")
print("Saved: images/fig3_kernel_stride_padding.png")
print("Saved: images/fig4_cnn_architecture.png")
print("Saved: images/fig5_edge_detection.png")
print("Saved: images/fig6_receptive_field.png")
print("Saved: images/fig7_hf_workflow.png")
