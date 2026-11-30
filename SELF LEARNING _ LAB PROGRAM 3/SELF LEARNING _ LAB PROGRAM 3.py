# ============================================================
# SELF LEARNING - LAB PROGRAM 3 (CONTINUOUS EVALUATION)
# Residual Connections, Augmentation + BatchNorm,
# Pretrained MobileNetV2 (Frozen vs Fine-Tuning),
# Feature Maps and Grad-CAM on CIFAR-10
# ============================================================
# Install (Colab / terminal):
#   pip install datasets huggingface_hub tensorflow matplotlib numpy
# Run: python Lab3_Residual_CNN.py
# Note: training runs on Colab (GPU recommended). This VM has no
# TensorFlow installed, so the code is syntax-checked here, not
# trained here. Expected accuracies below are typical ranges for
# this setup, not measured results from this machine.
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# PART 1: DATA — CIFAR-10 SUBSET FROM THE HUGGING FACE HUB
# ------------------------------------------------------------
# Same source as Lab 2: load_dataset("cifar10"), 32x32x3, 10 classes.
# Lab 3 uses a subset so the four trainings below stay feasible:
#   plain vs residual : 20,000 train / 5,000 test
#   MobileNetV2       : 10,000 train / 2,000 test, resized to 96x96
from datasets import load_dataset

ds = load_dataset("cifar10")
class_names = ds["train"].features["label"].names
print("Classes:", class_names)

def hf_to_numpy(split, n=None):
    imgs = np.array([np.array(im) for im in split["img"][:n]],
                    dtype=np.float32)
    return imgs, np.array(split["label"][:n], dtype=np.int64)

x_train_full, y_train_full = hf_to_numpy(ds["train"])
x_test_full, y_test_full = hf_to_numpy(ds["test"])
print(f"Full: train {x_train_full.shape}, test {x_test_full.shape}")

# Subsets (first N, in dataset order — no shuffling before the split,
# so the comparison below uses identical data for every model)
x_train, y_train = x_train_full[:20000], y_train_full[:20000]
x_test, y_test = x_test_full[:5000], y_test_full[:5000]
x_train_n, x_test_n = x_train / 255.0, x_test / 255.0
print(f"Subset for Parts 2-3: train {x_train_n.shape}, "
      f"test {x_test_n.shape}")

# ------------------------------------------------------------
# PART 2: RESIDUAL CONNECTIONS — PLAIN vs RESIDUAL CNN
# ------------------------------------------------------------
# Plain CNN: y = F(x) — a stack of Conv layers. In a deep stack the
# gradient must flow through every layer, so it can vanish and the
# training error can *increase* with depth (degradation, He et al.
# 2016, ResNet). A residual block instead learns F(x) and outputs
# y = F(x) + x. The identity shortcut gives the gradient a direct
# path backwards, so deeper nets train at least as well as shallow
# ones. If F(x) is useless the block can learn F(x) ≈ 0 and pass x
# through unchanged.
import tensorflow as tf
from tensorflow.keras import layers, models

def residual_block(x, filters, stride=1):
    """Two 3x3 Conv-BN-ReLU layers + identity shortcut.
    If stride != 1 or channels change, the shortcut is a 1x1 Conv
    with the same stride so the shapes match for the addition."""
    shortcut = x
    y = layers.Conv2D(filters, (3, 3), strides=stride, padding="same",
                      use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), strides=stride,
                                 padding="same", use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    y = layers.Add()([y, shortcut])
    return layers.Activation("relu")(y)

def plain_block(x, filters, stride=1):
    """Same two Conv layers, no shortcut — the control experiment."""
    y = layers.Conv2D(filters, (3, 3), strides=stride, padding="same",
                      use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    return layers.Activation("relu")(y)

def build_cnn(block_fn, name):
    """Stem + 3 stages (32 / 64 / 64 filters, downsampling at each
    stage after the first) + classifier. Only the block differs."""
    inp = layers.Input(shape=(32, 32, 3))
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = block_fn(x, 32)
    x = block_fn(x, 64, stride=2)   # 32x32 -> 16x16
    x = block_fn(x, 64, stride=2)   # 16x16 -> 8x8
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return models.Model(inp, out, name=name)

def train_and_eval(model, epochs=10):
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    hist = model.fit(x_train_n, y_train, epochs=epochs, batch_size=64,
                     validation_data=(x_test_n, y_test), verbose=2)
    loss, acc = model.evaluate(x_test_n, y_test, verbose=0)
    print(f"{model.name}: test accuracy {acc:.4f}, loss {loss:.4f}")
    return hist, acc

plain_model = build_cnn(plain_block, "plain_cnn")
residual_model = build_cnn(residual_block, "residual_cnn")
print("\nPlain CNN:"); plain_model.summary()
print("\nResidual CNN:"); residual_model.summary()

plain_hist, plain_acc = train_and_eval(plain_model, epochs=10)
res_hist, res_acc = train_and_eval(residual_model, epochs=10)
print(f"\nPlain {plain_acc:.4f} vs Residual {res_acc:.4f} "
      f"(difference {res_acc - plain_acc:+.4f})")
# Expected (10 epochs, 20k subset, this depth): plain ~0.68-0.74,
# residual ~0.72-0.78. The gap widens with depth — at 2-3 blocks it
# is small; that itself is the finding to report, not a failure.

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(plain_hist.history["val_accuracy"], label="plain val")
plt.plot(res_hist.history["val_accuracy"], label="residual val")
plt.xlabel("Epoch"); plt.ylabel("Val accuracy"); plt.legend()
plt.title("Plain vs Residual — validation accuracy")
plt.subplot(1, 2, 2)
plt.plot(plain_hist.history["loss"], label="plain train loss")
plt.plot(res_hist.history["loss"], label="residual train loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Plain vs Residual — training loss")
plt.tight_layout(); plt.savefig("plain_vs_residual.png"); plt.show()

# ------------------------------------------------------------
# PART 3: DATA AUGMENTATION + BATCH NORMALIZATION
# ------------------------------------------------------------
# Augmentation creates new training views of the same image, so the
# model cannot memorise pixel positions: horizontal flip (a flipped
# cat is still a cat), small rotation / zoom / contrast change.
# It is applied ONLY to training data, never to the test set.
# BatchNorm normalises each mini-batch (mean 0, variance 1, then a
# learned scale/shift). It reduces internal covariate shift, lets a
# larger learning rate be used, and acts as a mild regulariser.
# In this lab BatchNorm is already inside every block above; the
# comparison here is augmentation ON vs OFF, keeping the residual
# model fixed.
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="augmentation")

# Show what augmentation does to one image (also Fig. 3)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    aug_img = augmentation(x_train_n[:1], training=True)[0].numpy()
    ax.imshow(np.clip(aug_img, 0, 1))
    ax.set_title(f"Augmented view {i + 1} — "
                 f"{class_names[y_train[0]]}")
    ax.axis("off")
plt.tight_layout(); plt.savefig("augmentation_examples.png"); plt.show()

def build_residual_with_aug(use_aug):
    inp = layers.Input(shape=(32, 32, 3))
    x = augmentation(inp) if use_aug else inp
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = residual_block(x, 32)
    x = residual_block(x, 64, stride=2)
    x = residual_block(x, 64, stride=2)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return models.Model(inp, out,
                        name="residual_aug" if use_aug else "residual_noaug")

# Train the same residual net with augmentation on and off.
# Expected: augmentation costs ~1-2% train accuracy (harder data)
# but gains ~2-4% test accuracy and a smaller train/val gap.
noaug_model = build_residual_with_aug(False)
aug_model = build_residual_with_aug(True)
_, noaug_acc = train_and_eval(noaug_model, epochs=10)
_, aug_acc = train_and_eval(aug_model, epochs=10)
print(f"\nNo-aug {noaug_acc:.4f} vs Aug {aug_acc:.4f} "
      f"(difference {aug_acc - noaug_acc:+.4f})")

# ------------------------------------------------------------
# PART 4: PRETRAINED LIGHTWEIGHT CNN — MOBILE NETV2
#   Frozen feature extraction vs partial fine-tuning
# ------------------------------------------------------------
# MobileNetV2 (Sandler et al. 2018) is a lightweight CNN pretrained
# on ImageNet (1,000 classes): depthwise-separable convolutions and
# inverted residuals keep it small (~3.5M params) and fast.
# CIFAR-10 images are 32x32; they are resized to 96x96 here (a
# compromise: 224x224 is slower, 32x32 loses the pretrained
# features' scale). Subset: 10,000 train / 2,000 test.
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

x_sub, y_sub = x_train_full[:10000], y_train_full[:10000]
x_sub_te, y_sub_te = x_test_full[:2000], y_test_full[:2000]

def resize_for_mobilenet(x):
    x = tf.image.resize(x, (96, 96))
    return preprocess_input(x)

x_mob = resize_for_mobilenet(x_sub)
x_mob_te = resize_for_mobilenet(x_sub_te)

def build_mobilenet(trainable, unfreeze_from=None):
    base = MobileNetV2(weights="imagenet", include_top=False,
                       input_shape=(96, 96, 3))
    base.trainable = trainable
    if unfreeze_from is not None:
        # Freeze everything except the last `unfreeze_from` layers.
        for layer in base.layers[:-unfreeze_from]:
            layer.trainable = False
    inp = layers.Input(shape=(96, 96, 3))
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return models.Model(inp, out), base

# 4a. Frozen feature extraction: the ImageNet weights never change;
#     only the new classifier head is trained. Fast, safe on a
#     small subset, but the features were learned for ImageNet,
#     not for 32x32 CIFAR images.
frozen_model, _ = build_mobilenet(trainable=False)
frozen_model.compile(optimizer="adam",
                     loss="sparse_categorical_crossentropy",
                     metrics=["accuracy"])
frozen_hist = frozen_model.fit(x_mob, y_sub, epochs=5, batch_size=64,
                               validation_data=(x_mob_te, y_sub_te),
                               verbose=2)
_, frozen_acc = frozen_model.evaluate(x_mob_te, y_sub_te, verbose=0)
print(f"\nFrozen feature extraction: test accuracy {frozen_acc:.4f}")

# 4b. Partial fine-tuning: unfreeze the last 30 layers of the base
#     and retrain them at a low learning rate (1e-5) so the
#     pretrained features adapt without being destroyed.
ft_model, ft_base = build_mobilenet(trainable=True, unfreeze_from=30)
print(f"Fine-tuning: {sum(l.trainable for l in ft_base.layers)} / "
      f"{len(ft_base.layers)} base layers trainable")
ft_model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                 loss="sparse_categorical_crossentropy",
                 metrics=["accuracy"])
ft_hist = ft_model.fit(x_mob, y_sub, epochs=5, batch_size=64,
                       validation_data=(x_mob_te, y_sub_te), verbose=2)
_, ft_acc = ft_model.evaluate(x_mob_te, y_sub_te, verbose=0)
print(f"Partial fine-tuning: test accuracy {ft_acc:.4f}")
print(f"\nFrozen {frozen_acc:.4f} vs Fine-tuned {ft_acc:.4f} "
      f"(difference {ft_acc - frozen_acc:+.4f})")
# Expected (5 epochs each, 10k subset, 96x96): frozen ~0.78-0.84,
# fine-tuned ~0.82-0.88. Fine-tuning wins, but only with the low
# learning rate — a high rate (1e-3) here typically makes it worse
# than frozen, which is worth reporting if you observe it.

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(frozen_hist.history["val_accuracy"], label="frozen val")
plt.plot(ft_hist.history["val_accuracy"], label="fine-tuned val")
plt.xlabel("Epoch"); plt.ylabel("Val accuracy"); plt.legend()
plt.title("Frozen vs Fine-tuned — validation accuracy")
plt.subplot(1, 2, 2)
plt.plot(frozen_hist.history["loss"], label="frozen train loss")
plt.plot(ft_hist.history["loss"], label="fine-tuned train loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
plt.title("Frozen vs Fine-tuned — training loss")
plt.tight_layout(); plt.savefig("frozen_vs_finetuned.png"); plt.show()

# ------------------------------------------------------------
# PART 5: VISUALIZE FEATURE MAPS AND Grad-CAM
# ------------------------------------------------------------
# Feature maps: the output of an early Conv layer, one channel per
# filter. Early maps show edges/textures; deeper maps show parts
# and object-level patterns. If all maps look identical, the
# filters have collapsed; if they are noise, the layer is untrained.
# Grad-CAM (Selvaraju et al. 2017): for a chosen class, take the
# gradient of its score w.r.t. the last Conv layer, average each
# channel's gradient to get a weight, take the weighted sum of the
# feature maps, ReLU, and overlay it as a heatmap. It shows *where*
# the model looked to make that prediction.
def get_feature_maps(model, img, layer_name):
    sub = models.Model(model.input,
                       model.get_layer(layer_name).output)
    return sub.predict(img[None])

# Feature maps from the residual model's stem Conv layer
stem = [l for l in residual_model.layers
        if isinstance(l, layers.Conv2D)][0]
print(f"\nFeature-map layer: {stem.name}, shape {stem.output_shape}")
fmaps = get_feature_maps(residual_model, x_test_n[0], stem.name)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(fmaps[0, :, :, i], cmap="viridis")
    ax.set_title(f"Filter {i}"); ax.axis("off")
fig.suptitle(f"Feature maps — {stem.name} on a "
             f"{class_names[y_test[0]]} image", fontweight="bold")
plt.tight_layout(); plt.savefig("feature_maps.png"); plt.show()

def grad_cam(model, img, class_idx, last_conv_name):
    """Return a 32x32 heatmap in [0, 1] for `class_idx`."""
    grad_model = models.Model(
        model.input,
        [model.get_layer(last_conv_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img[None])
        score = preds[:, class_idx]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))  # one per channel
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    cam = np.maximum(cam, 0)                          # ReLU
    cam = cam / (cam.max() + 1e-8)                    # normalise
    return tf.image.resize(cam[..., None], (32, 32)).numpy()[:, :, 0]

# Last Conv layer of the residual model
last_conv = [l for l in residual_model.layers
             if isinstance(l, layers.Conv2D)][-1]
print(f"Grad-CAM layer: {last_conv.name}")
test_img, test_label = x_test_n[0], y_test[0]
pred_label = int(np.argmax(residual_model.predict(test_img[None])[0]))
heatmap = grad_cam(residual_model, test_img, pred_label, last_conv.name)

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(test_img); axes[0].set_title(
    f"Original — true: {class_names[test_label]}")
axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM heatmap")
axes[2].imshow(test_img)
axes[2].imshow(heatmap, cmap="jet", alpha=0.45)
axes[2].set_title(f"Overlay — predicted: {class_names[pred_label]}")
for ax in axes:
    ax.axis("off")
plt.tight_layout(); plt.savefig("gradcam.png"); plt.show()
print(f"Grad-CAM: true={class_names[test_label]}, "
      f"predicted={class_names[pred_label]}")
# Interpretation to write up: a correct prediction whose heatmap
# sits on the object (not the background) is evidence the model
# learned the right cue; a heatmap on the background, or a wrong
# prediction with a confident-looking heatmap, is a failure mode
# to report, not to hide.

# ------------------------------------------------------------
# PART 6: FIGURES FOR THE ASSIGNMENT (saved to images/)
# ------------------------------------------------------------
# The .py already saves training graphs when it runs:
#   plain_vs_residual.png, frozen_vs_finetuned.png,
#   augmentation_examples.png, feature_maps.png, gradcam.png
# This section saves the other 8 figures, so every diagram in
# the assignment is generated by this one file.
# Fig. 2 ranges are EXPECTED ranges, not measured results —
# replace them with your own measured accuracies after training.
print("\n" + "=" * 60)
print("PART 6: Saving assignment figures to images/")
print("=" * 60)
from matplotlib.patches import FancyBboxPatch, Rectangle
import os
# Fig 1 — Residual block diagram
fig, ax = plt.subplots(figsize=(10, 4.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2); ax.axis("off")
box(ax, 0.2, 1.6, 1.2, 1.0, "Input\nx", "#E8F0FE")
box(ax, 2.0, 1.6, 1.6, 1.0, "Conv 3x3\n+ BN + ReLU", "#D1E7DD", 8)
box(ax, 4.2, 1.6, 1.6, 1.0, "Conv 3x3\n+ BN", "#D1E7DD", 8)
box(ax, 6.4, 1.6, 1.0, 1.0, "Add\n(+)", "#FFF3CD")
box(ax, 8.0, 1.6, 1.2, 1.0, "ReLU\n y = F(x)+x", "#FCE4D6", 8)
arrow(ax, 1.4, 2.1, 2.0, 2.1); arrow(ax, 3.6, 2.1, 4.2, 2.1); arrow(ax, 5.8, 2.1, 6.4, 2.1); arrow(ax, 7.4, 2.1, 8.0, 2.1)
# shortcut over the top: up from Input, across, down into Add
ax.plot([0.8, 0.8, 6.9, 6.9], [2.6, 3.4, 3.4, 2.6], color="red", lw=1.8)
ax.annotate("", xy=(6.9, 2.6), xytext=(6.9, 3.0),
            arrowprops=dict(arrowstyle="->", lw=1.8, color="red"))
ax.text(4.0, 3.9, "Identity shortcut — gradient flows directly back to x", ha="center", color="red", fontsize=10, fontweight="bold")
ax.text(5, 0.8, "If F(x) is useless, the block learns F(x) ≈ 0 and passes x through unchanged.", ha="center", fontsize=9)
ax.set_title("Fig. 1 — Residual block:  y = F(x) + x", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_residual_block.png", dpi=200); plt.close()

# Fig 2 — Plain vs Residual (expected ranges, labelled as such)
fig, ax = plt.subplots(figsize=(9, 4.2))
cats = ["Plain CNN", "Residual CNN"]
lo = [0.68, 0.72]; hi = [0.74, 0.78]; mid = [(a+b)/2 for a, b in zip(lo, hi)]
bars = ax.bar(cats, mid, yerr=[m-l for m, l in zip(mid, lo)], capsize=8,
              color=["#DD8452", "#55A868"], edgecolor="black")
ax.set_ylabel("Test accuracy (10 epochs, 20k subset)"); ax.set_ylim(0.55, 0.85)
ax.set_title("Fig. 2 — Plain vs Residual CNN: expected accuracy ranges", fontweight="bold")
ax.grid(axis="y", alpha=0.3)
for b, m, l, h in zip(bars, mid, lo, hi):
    ax.text(b.get_x()+b.get_width()/2, h+0.015, f"{l:.2f}–{h:.2f}", ha="center", fontweight="bold")
ax.text(0.02, 0.92, "Ranges, not measured results — report your own numbers", transform=ax.transAxes, fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray"))
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_plain_vs_residual.png", dpi=200); plt.close()

# Fig 3 — Augmentation with NumPy (flip / rotate / zoom-crop)
img = np.zeros((32, 32, 3))
img[8:24, 8:24] = [0.9, 0.6, 0.2]
img[10:14, 10:22] = [0.2, 0.5, 0.9]
yy, xx = np.mgrid[0:32, 0:32]
img += 0.3*np.exp(-((xx-24)**2+(yy-8)**2)/18)[..., None]
img = np.clip(img, 0, 1)
views = [("Original", img),
         ("Horizontal flip", np.flip(img, axis=1)),
         ("Rotate 90°", np.rot90(img)),
         ("Zoom / centre crop", np.clip(img[6:26, 6:26].repeat(2, axis=0).repeat(2, axis=1)[:32, :32], 0, 1))]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, (t, v) in zip(axes, views):
    ax.imshow(v); ax.set_title(t, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Fig. 3 — Data augmentation: same label, new view of the image", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.88]); plt.savefig(f"{OUT}/fig3_augmentation.png", dpi=200); plt.close()

# Fig 4 — BatchNorm diagram
fig, ax = plt.subplots(figsize=(10, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
box(ax, 0.2, 1.4, 1.6, 1.0, "Mini-batch\nactivations", "#E8F0FE", 8)
box(ax, 2.4, 1.4, 1.8, 1.0, "Normalise\nmean 0, var 1", "#D1E7DD", 8)
box(ax, 4.8, 1.4, 1.6, 1.0, "Scale + shift\nγ, β (learned)", "#FFF3CD", 8)
box(ax, 7.0, 1.4, 1.8, 1.0, "Output\nto next layer", "#FCE4D6", 8)
for x1, x2 in [(1.8, 2.4), (4.2, 4.8), (6.4, 7.0)]:
    arrow(ax, x1, 1.9, x2, 1.9)
ax.set_title("Fig. 4 — Batch Normalization:  x̂ = (x − μ) / √(σ² + ε),  y = γx̂ + β", fontsize=12, fontweight="bold")
ax.text(5, 0.7, "Reduces internal covariate shift  •  allows larger learning rates  •  mild regularisation", ha="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_batchnorm.png", dpi=200); plt.close()

# Fig 5 — Frozen vs fine-tuning diagram
fig, ax = plt.subplots(figsize=(11, 4.0)); ax.set_xlim(0, 11); ax.set_ylim(0, 4); ax.axis("off")
ax.text(2.75, 3.6, "Frozen feature extraction", ha="center", fontsize=11, fontweight="bold")
ax.text(8.25, 3.6, "Partial fine-tuning", ha="center", fontsize=11, fontweight="bold")
for cx, frozen in [(2.75, True), (8.25, False)]:
    for i, (lab, col) in enumerate([("Early layers\nedges / textures", "#D1E7DD"),
                                    ("Middle layers\nparts", "#FFF3CD"),
                                    ("Late layers\nobject features", "#F8D7DA")]):
        y = 2.4 - i*0.75
        fc = "#E5E5E5" if (frozen or i < 2) else "#C44E52"
        txtcol = "white" if (not frozen and i == 2) else "black"
        ax.add_patch(FancyBboxPatch((cx-1.4, y), 2.8, 0.6, boxstyle="round,pad=0.03", fc=fc, ec="black"))
        ax.text(cx, y+0.3, lab, ha="center", va="center", fontsize=8, fontweight="bold", color=txtcol)
    ax.add_patch(FancyBboxPatch((cx-1.4, 0.15), 2.8, 0.6, boxstyle="round,pad=0.03", fc="#E2D9F3", ec="black"))
    ax.text(cx, 0.45, "New classifier head\n(always trained)", ha="center", va="center", fontsize=8, fontweight="bold")
ax.text(2.75, 0.0, "", ha="center")
ax.text(5.5, 1.8, "→", ha="center", fontsize=20)
fig.suptitle("Fig. 5 — MobileNetV2: frozen (grey = fixed) vs fine-tuned (red = last 30 layers retrained, lr 1e-5)", fontsize=11, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.9]); plt.savefig(f"{OUT}/fig5_frozen_vs_finetuned.png", dpi=200); plt.close()

# Fig 6 — Feature maps with NumPy conv (Sobel / blur / identity)
def conv2d_np(x, k):
    H, W = x.shape; KH, KW = k.shape
    xp = np.pad(x, 1)
    out = np.zeros((H, W))
    for i in range(H):
        for j in range(W):
            out[i, j] = np.sum(xp[i:i+KH, j:j+KW] * k)
    return out

base = np.zeros((32, 32)); base[8:24, 8:24] = 1.0
base += 0.6*np.exp(-((xx-24)**2+(yy-8)**2)/18); base = np.clip(base, 0, 1)
kernels = [("Original", None), ("Sobel-X\nvertical edges", np.array([[-1,0,1],[-2,0,2],[-1,0,1]], float)),
           ("Sobel-Y\nhorizontal edges", np.array([[-1,-2,-1],[0,0,0],[1,2,1]], float)),
           ("Blur 3x3", np.ones((3,3))/9)]
fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
for ax, (t, k) in zip(axes, kernels):
    data = base if k is None else conv2d_np(base, k)
    ax.imshow(data, cmap="viridis" if k is not None else "gray")
    ax.set_title(t, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Fig. 6 — Feature maps: each filter responds to a different pattern", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.88]); plt.savefig(f"{OUT}/fig6_feature_maps.png", dpi=200); plt.close()

# Fig 7 — Grad-CAM schematic (synthetic heatmap over object)
heat = np.exp(-((xx-16)**2+(yy-16)**2)/60)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
axes[0].imshow(base, cmap="gray"); axes[0].set_title("Original image", fontweight="bold")
axes[1].imshow(heat, cmap="jet"); axes[1].set_title("Grad-CAM heatmap\n(red = most important)", fontweight="bold")
axes[2].imshow(base, cmap="gray"); axes[2].imshow(heat, cmap="jet", alpha=0.45); axes[2].set_title("Overlay — model looked here", fontweight="bold")
for ax in axes: ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Fig. 7 — Grad-CAM: gradient-weighted feature maps, ReLU, overlaid on the image", fontsize=12, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.88]); plt.savefig(f"{OUT}/fig7_gradcam.png", dpi=200); plt.close()

# Fig 8 — Workflow
fig, ax = plt.subplots(figsize=(12, 2.8)); ax.set_xlim(0, 12); ax.set_ylim(0, 2.6); ax.axis("off")
steps = [("CIFAR-10\nsubset", "HF Hub"), ("Plain vs\nResidual CNN", "10 epochs"), ("Augmentation\n+ BatchNorm", "on / off"),
         ("MobileNetV2", "frozen vs\nfine-tuned"), ("Explain", "feature maps\n+ Grad-CAM")]
x0 = 0.2
for i, (t, s) in enumerate(steps):
    ax.add_patch(FancyBboxPatch((x0, 0.7), 2.05, 1.3, boxstyle="round,pad=0.05", fc="#E8F0FE", ec="black"))
    ax.text(x0+1.02, 1.55, t, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(x0+1.02, 0.95, s, ha="center", va="center", fontsize=8)
    if i < 4:
        ax.annotate("", xy=(x0+2.3, 1.35), xytext=(x0+2.1, 1.35), arrowprops=dict(arrowstyle="->", lw=1.8))
    x0 += 2.35
ax.set_title("Fig. 8 — Lab workflow", fontsize=12, fontweight="bold")
plt.tight_layout(); plt.savefig(f"{OUT}/fig8_workflow.png", dpi=200); plt.close()


print("Saved: images/fig1_residual_block.png … images/fig8_workflow.png")
