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
