# SELF LEARNING — LAB PROGRAM 2 (Continuous Evaluation)

**Topic:** Introduce the Hugging Face Hub, dataset loading, and model cards. Implement convolution and max-pooling using NumPy. Explore kernel size, stride, and padding, and build a basic CNN for CIFAR-10 classification.

**Author:** Naman Kumar Agrawal — 1BF24AI115
**Course:** Deep Learning Lab
**Repository:** namankrag/Deep-Learning-Lab_1BF24AI115

## Files in this folder

| File | Description |
| --- | --- |
| `SELF LEARNING _ LAB PROGRAM 2.py` | Complete runnable program — Parts 1–4 |
| `README.md` | This file |

## How to run

```bash
pip install datasets huggingface_hub tensorflow matplotlib numpy
python "SELF LEARNING _ LAB PROGRAM 2.py"
```

Runs in Google Colab or locally. CIFAR-10 is downloaded from the Hugging Face Hub on first run (no manual download needed).

## Part 1 — Hugging Face Hub, dataset loading, and model cards

The Hugging Face Hub (huggingface.co) is a central repository for datasets, pretrained models, and code.

- A **model card** is the README of a model repo: architecture, training data, intended use, limitations, metrics, and licence.
- A **dataset card** is the same idea for a dataset.

The program:

- lists ViT models with `HfApi().list_models(search="vit-base")`,
- reads the model card / metadata for `google/vit-base-patch16-224` with `api.model_info(...)`,
- loads CIFAR-10 with `load_dataset("cifar10")`.

CIFAR-10: 60,000 colour images, 32×32×3, 10 classes, train 50,000 / test 10,000.

Classes: 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck.

## Part 2 — Convolution and max-pooling using NumPy

`conv2d(x, kernel, stride, padding)` implements 2D cross-correlation as used in CNNs, and `maxpool2d(x, size, stride)` implements max-pooling, both with explicit loops so every step is visible. A Sobel-X kernel is also demonstrated for edge detection.

Verified demo (5×5 input, 3×3 kernel of ones):

```
Conv 3x3, stride=1, pad=0 -> (1, 3, 3)
[[ 54.  63.  72.]
 [ 99. 108. 117.]
 [144. 153. 162.]]

MaxPool 2x2, stride=2 -> (1, 2, 2)
[[ 6.  8.]
 [16. 18.]]
```

## Part 3 — Kernel size, stride, and padding

Output size:

```
O = floor((W - K + 2P) / S) + 1
```

W = input size, K = kernel, P = padding, S = stride.

For input 32×32:

| K | S | P | Output |
| --- | --- | --- | --- |
| 3 | 1 | 0 | 30×30 |
| 3 | 1 | 1 | 32×32 (same padding) |
| 5 | 1 | 0 | 28×28 |
| 5 | 1 | 2 | 32×32 (same padding) |
| 7 | 1 | 3 | 32×32 (same padding) |
| 3 | 2 | 0 | 15×15 |
| 3 | 2 | 1 | 16×16 |
| 5 | 2 | 2 | 16×16 |

Notes:

- Larger K → larger receptive field, smaller output, more parameters.
- Larger S → faster downsampling, fewer computations.
- `P = (K-1)/2` with `S=1` preserves spatial size ("same" padding).
- Stacking three 3×3 layers gives the same 7×7 receptive field as one 7×7 layer, with fewer parameters and more non-linearity — why modern CNNs prefer stacked 3×3 kernels.

## Part 4 — Basic CNN for CIFAR-10 classification

Architecture (TensorFlow / Keras):

```
Input 32x32x3
Conv2D 32, 3x3, relu, same  -> 32x32x32
MaxPooling2D 2x2            -> 16x16x32
Conv2D 64, 3x3, relu, same  -> 16x16x64
MaxPooling2D 2x2            -> 8x8x64
Conv2D 64, 3x3, relu, same  -> 8x8x64
MaxPooling2D 2x2            -> 4x4x64
Flatten                     -> 1024
Dense 64, relu
Dropout 0.5
Dense 10, softmax
```

Training: Adam, `sparse_categorical_crossentropy`, 10 epochs, batch size 64, pixels normalised to [0, 1].

**Expected result:** test accuracy typically **0.68–0.75** after 10 epochs. More epochs, data augmentation, and BatchNorm push it above 0.80. Training accuracy is higher than validation accuracy, showing mild overfitting — hence Dropout(0.5).

## Conclusion

Hugging Face Hub gives reproducible dataset/model loading with documented model cards, NumPy convolution/pooling confirms the output-size formula and the effect of K, S, and P, and a 3-block CNN with 3×3 kernels and 2×2 pooling learns CIFAR-10 to ~70% in 10 epochs.
