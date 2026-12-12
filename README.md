# 🐶🐱 Cat and Dog Image Classifier

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow 2.x">
  <img src="https://img.shields.io/badge/Keras-Sequential%20CNN-D00000?logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/Task-Binary%20Image%20Classification-4CAF50" alt="Binary image classification">
  <img src="https://img.shields.io/badge/Test%20Accuracy-84%25-blue" alt="Test accuracy 84%">
</p>

A **Convolutional Neural Network (CNN)** that looks at a picture and decides whether it shows a **cat** or a **dog**. It is built with **TensorFlow / Keras**, trained on the freeCodeCamp *Cats and Dogs* dataset with **data augmentation**, and evaluated on 50 unseen test images, where it correctly identified **84.0%** of them (the freeCodeCamp challenge requires at least 63%).

All of the code lives in a single notebook, [`fcc_cat_dog.ipynb`](fcc_cat_dog.ipynb), which was run in Google Colab on a T4 GPU. The figures in this README were extracted from that notebook's saved outputs and are stored in [`figures/`](figures/).

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Preprocessing and Data Augmentation](#-preprocessing-and-data-augmentation)
- [CNN Architecture](#-cnn-architecture)
  - [Visual diagram](#visual-diagram)
  - [Layer-by-layer table](#layer-by-layer-table)
  - [How the building blocks work](#how-the-building-blocks-work)
- [Training Setup](#-training-setup)
- [Results](#-results)
- [Installation and Usage](#-installation-and-usage)
- [Predicting on Your Own Image](#-predicting-on-your-own-image)
- [Possible Improvements](#-possible-improvements)
- [Acknowledgements](#-acknowledgements)

---

## 🔎 Overview

| Item | Detail |
| --- | --- |
| **Problem** | Binary image classification: cat vs. dog |
| **Model** | Sequential CNN with 4 convolutional blocks, dropout and 2 dense layers |
| **Framework** | TensorFlow 2.x / Keras (`Sequential`, `Conv2D`, `MaxPooling2D`, `Flatten`, `Dropout`, `Dense`, `ImageDataGenerator`) |
| **Input** | 150 × 150 RGB images |
| **Output** | A single probability between 0 and 1 (≤ 0.5 → cat, > 0.5 → dog) |
| **Parameters** | 3,453,121 (all trainable, 13.17 MB) |
| **Training** | 30 epochs, batch size 128, Adam optimizer, binary cross-entropy loss |
| **Final result** | **84.0%** of the 50 test images correctly identified, so the challenge was passed |

---

## 📁 Project Structure

```text
Cat and Dog Image Classifier/
├── fcc_cat_dog.ipynb      # The full classifier notebook (data loading → training → evaluation)
├── figures/               # Plots extracted from the notebook's saved outputs
│   ├── sample_training_images.png
│   ├── augmented_training_images.png
│   ├── cnn_architecture.png
│   ├── cnn_architecture.svg
│   ├── training_validation_curves.png
│   └── test_predictions.png
└── README.md              # This file
```

> The dataset itself is downloaded inside the notebook (`cats_and_dogs/`) and is not stored in this folder. The notebook does not save the trained model to disk.

---

## 🗂️ Dataset

The notebook downloads the dataset from freeCodeCamp:

```text
https://cdn.freecodecamp.org/project-data/cats-and-dogs/cats_and_dogs.zip
```

After unzipping, the data is organised like this:

```text
cats_and_dogs/
├── train/
│   ├── cats/
│   └── dogs/
├── validation/
│   ├── cats/
│   └── dogs/
└── test/          # 50 unlabeled images (named 1.jpg … 50.jpg)
```

| Split | Images (printed by the notebook) | Labels |
| --- | --- | --- |
| Training | **2,000** images belonging to 2 classes | Folder names (`cats`, `dogs`) |
| Validation | **1,000** images belonging to 2 classes | Folder names (`cats`, `dogs`) |
| Test | **50** images belonging to 1 class | None. The true labels are supplied separately in the notebook's `answers` list |

Because the generators use `class_mode='binary'` and Keras sorts class folders alphabetically, **cat = 0** and **dog = 1**. This matches the notebook's plotting function, which labels a prediction as "dog" when the output is greater than 0.5.

<p align="center">
  <img src="figures/sample_training_images.png" alt="Five sample training images" width="320">
</p>
<p align="center"><em>Figure 1: Five sample images from a training batch (cats and dogs), resized to 150 × 150 and rescaled.</em></p>

---

## 🧪 Preprocessing and Data Augmentation

### Preprocessing

- Every image is resized to **150 × 150** pixels (`IMG_HEIGHT = 150`, `IMG_WIDTH = 150`).
- Pixel values are **rescaled from [0, 255] to [0, 1]** with `rescale=1./255`. This is applied to the training, validation and test generators.
- Images are loaded from disk in batches with `ImageDataGenerator.flow_from_directory`.

### Data augmentation (training set only)

To help the model generalise from only 2,000 training images, the training generator is redefined with random transformations. Each time an image is loaded, a random variation of it is shown, so the network rarely sees exactly the same picture twice:

| Parameter | Value | Effect |
| --- | --- | --- |
| `rescale` | `1./255` | Normalises pixel values to [0, 1] |
| `rotation_range` | `40` | Random rotation by up to 40° |
| `width_shift_range` | `0.2` | Random horizontal shift of up to 20% of the width |
| `height_shift_range` | `0.2` | Random vertical shift of up to 20% of the height |
| `horizontal_flip` | `True` | Randomly mirrors the image left-to-right |
| `zoom_range` | `0.2` | Random zoom in/out of up to 20% |
| `shear_range` | `0.2` | Random shearing (slanting) of up to 0.2 radians |
| `fill_mode` | `'nearest'` | Fills empty pixels created by transforms with the nearest pixel value |

The validation and test generators are **not** augmented. They are only rescaled, so evaluation stays consistent.

<p align="center">
  <img src="figures/augmented_training_images.png" alt="Five augmented versions of the same training image" width="320">
</p>
<p align="center"><em>Figure 2: Five randomly augmented versions of the same training image (a dog with a person). You can see the rotations, flips, shifts, zooms and shears produced by the augmentation settings.</em></p>

---

## 🧠 CNN Architecture

The model is a Keras `Sequential` network: four **convolution + max-pooling** blocks extract visual features, and then a small **fully connected classifier** turns those features into a cat/dog probability.

```python
model = Sequential([
    tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(),
    Flatten(),
    Dropout(0.5),
    Dense(512, activation='relu'),
    Dense(1, activation='sigmoid')
])
```

All `Conv2D` layers use the Keras defaults that were not overridden in the code: 3 × 3 kernels, stride 1 and `padding='valid'` (no padding). All `MaxPooling2D` layers use the default 2 × 2 pool with stride 2.

### Visual diagram

<p align="center">
  <img src="figures/cnn_architecture.png" alt="Diagram of the CNN: convolution and pooling blocks followed by fully connected nodes" width="900">
</p>
<p align="center"><em>Architecture diagram: the four convolution + max-pooling blocks with their output shapes (top), and the fully connected classifier drawn as nodes, ending in the sigmoid Cat (0) / Dog (1) output (bottom). A scalable version is in <code>figures/cnn_architecture.svg</code>.</em></p>

The same flow as a GitHub-rendered flowchart:

```mermaid
flowchart TD
    IN["🖼️ Input image<br/>150 × 150 × 3 (RGB)"]

    subgraph FE["Feature extraction"]
        C1["Conv2D · 32 filters · 3×3 · ReLU<br/>→ 148 × 148 × 32"]
        P1["MaxPooling2D · 2×2<br/>→ 74 × 74 × 32"]
        C2["Conv2D · 64 filters · 3×3 · ReLU<br/>→ 72 × 72 × 64"]
        P2["MaxPooling2D · 2×2<br/>→ 36 × 36 × 64"]
        C3["Conv2D · 128 filters · 3×3 · ReLU<br/>→ 34 × 34 × 128"]
        P3["MaxPooling2D · 2×2<br/>→ 17 × 17 × 128"]
        C4["Conv2D · 128 filters · 3×3 · ReLU<br/>→ 15 × 15 × 128"]
        P4["MaxPooling2D · 2×2<br/>→ 7 × 7 × 128"]
    end

    subgraph CL["Classification"]
        F["Flatten<br/>→ 6,272"]
        D0["Dropout · 0.5<br/>→ 6,272"]
        D1["Dense · 512 · ReLU<br/>→ 512"]
        OUT["Dense · 1 · Sigmoid<br/>→ 1 probability"]
    end

    IN --> C1 --> P1 --> C2 --> P2 --> C3 --> P3 --> C4 --> P4
    P4 --> F --> D0 --> D1 --> OUT
    OUT --> R{"probability > 0.5 ?"}
    R -- "yes" --> DOG["🐶 Dog"]
    R -- "no" --> CAT["🐱 Cat"]
```

### Layer-by-layer table

Output shapes and parameter counts are taken from the `model.summary()` printed in the notebook.

| # | Layer | Configuration | Output shape | Parameters |
| --- | --- | --- | --- | --- |
| 0 | Input | 150 × 150 × 3 | (None, 150, 150, 3) | 0 |
| 1 | Conv2D | 32 filters, 3 × 3, ReLU | (None, 148, 148, 32) | 896 |
| 2 | MaxPooling2D | 2 × 2 | (None, 74, 74, 32) | 0 |
| 3 | Conv2D | 64 filters, 3 × 3, ReLU | (None, 72, 72, 64) | 18,496 |
| 4 | MaxPooling2D | 2 × 2 | (None, 36, 36, 64) | 0 |
| 5 | Conv2D | 128 filters, 3 × 3, ReLU | (None, 34, 34, 128) | 73,856 |
| 6 | MaxPooling2D | 2 × 2 | (None, 17, 17, 128) | 0 |
| 7 | Conv2D | 128 filters, 3 × 3, ReLU | (None, 15, 15, 128) | 147,584 |
| 8 | MaxPooling2D | 2 × 2 | (None, 7, 7, 128) | 0 |
| 9 | Flatten | – | (None, 6272) | 0 |
| 10 | Dropout | rate 0.5 | (None, 6272) | 0 |
| 11 | Dense | 512 units, ReLU | (None, 512) | 3,211,776 |
| 12 | Dense | 1 unit, Sigmoid | (None, 1) | 513 |
| | **Total** | | | **3,453,121** (all trainable) |

How the parameter counts arise:

- **Conv2D:** (kernel height × kernel width × input channels + 1 bias) × filters. For example, the first layer has (3 × 3 × 3 + 1) × 32 = 896 parameters.
- **Dense:** (inputs + 1 bias) × units. For example, (6,272 + 1) × 512 = 3,211,776. This single layer holds about 93% of the model's parameters.
- **MaxPooling, Flatten and Dropout** have no trainable parameters.

### How the building blocks work

- **Convolution (`Conv2D`)** slides small 3 × 3 filters across the image. Each filter learns to respond to a particular visual pattern, such as an edge, a texture or, in deeper layers, shapes like ears or fur. The result of each filter is a *feature map*. The number of filters grows from 32 to 128 as the network goes deeper, so later layers can combine earlier features into more complex patterns. **ReLU** (`max(0, x)`) is applied after each convolution to add non-linearity.
- **Max pooling (`MaxPooling2D`)** takes the maximum value in each 2 × 2 region, which halves the height and width of the feature maps. This reduces computation, keeps the strongest activations, and makes the features less sensitive to small shifts in the image.
- **Flatten** turns the final 7 × 7 × 128 feature volume into a single vector of 6,272 numbers.
- **Dropout (0.5)** randomly sets half of these values to zero during training. This discourages the network from relying on any single feature and helps reduce overfitting.
- **Dense layers** are fully connected layers in which every input is connected to every neuron. The 512-unit ReLU layer combines the extracted features, and the final 1-unit **sigmoid** layer squashes its output into a probability between 0 and 1. Values above 0.5 are read as "dog" and values at or below 0.5 as "cat".

---

## ⚙️ Training Setup

| Setting | Value |
| --- | --- |
| Loss function | `binary_crossentropy` |
| Optimizer | `adam` (Keras defaults; no learning rate is set in the notebook) |
| Metric | `accuracy` |
| Epochs | 30 |
| Batch size | 128 |
| Steps per epoch | `len(train_data_gen)` (16 batches) |
| Validation steps | `len(val_data_gen)` |
| Callbacks | None used |
| Environment | Google Colab, GPU accelerator (T4), Python 3.12.10 |

```python
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

history = model.fit(
    x=train_data_gen,
    steps_per_epoch=len(train_data_gen),
    epochs=epochs,
    validation_data=val_data_gen,
    validation_steps=len(val_data_gen)
)
```

---

## 📊 Results

### Test accuracy

The trained model predicted the 50 unlabeled test images, and its predictions were compared with the true labels in the notebook's `answers` list:

```text
Your model correctly identified 84.0% of the images of cats and dogs.
You passed the challenge!
```

| Metric | Value |
| --- | --- |
| Test images correctly identified | **84.0%** (42 of 50) |
| Pass threshold for the challenge | 63% |
| Final epoch (30) training accuracy / loss | 0.7305 / 0.5193 |
| Final epoch (30) validation accuracy / loss | 0.7640 / 0.5097 |
| Best validation accuracy | 0.7660 (epoch 24) |
| Lowest validation loss | 0.4847 (epoch 24) |

### Training curves

<p align="center">
  <img src="figures/training_validation_curves.png" alt="Training and validation accuracy and loss curves" width="600">
</p>
<p align="center"><em>Figure 3: Training and validation accuracy (left) and loss (right) over 30 epochs. Accuracy rises from about 0.50 to about 0.73–0.76, and loss falls from about 0.73 to about 0.51. Validation accuracy stays close to, and often above, training accuracy, which is consistent with augmentation and dropout helping to limit overfitting.</em></p>

### Epoch-by-epoch log

| Epoch | Train accuracy | Train loss | Val accuracy | Val loss |
| --- | --- | --- | --- | --- |
| 1 | 0.4950 | 0.7291 | 0.5930 | 0.6920 |
| 2 | 0.5100 | 0.6916 | 0.5010 | 0.6820 |
| 3 | 0.5505 | 0.6809 | 0.6110 | 0.6553 |
| 4 | 0.5785 | 0.6654 | 0.6130 | 0.6484 |
| 5 | 0.5990 | 0.6554 | 0.6020 | 0.6451 |
| 6 | 0.5740 | 0.6650 | 0.5910 | 0.6699 |
| 7 | 0.5990 | 0.6491 | 0.6280 | 0.6200 |
| 8 | 0.6025 | 0.6384 | 0.6630 | 0.6139 |
| 9 | 0.6490 | 0.6175 | 0.6530 | 0.6662 |
| 10 | 0.6365 | 0.6321 | 0.6740 | 0.5884 |
| 11 | 0.6385 | 0.6215 | 0.6450 | 0.6215 |
| 12 | 0.6510 | 0.6176 | 0.6660 | 0.6014 |
| 13 | 0.6615 | 0.6031 | 0.6930 | 0.5654 |
| 14 | 0.6775 | 0.5961 | 0.7060 | 0.5711 |
| 15 | 0.7040 | 0.5705 | 0.7280 | 0.5511 |
| 16 | 0.6945 | 0.5811 | 0.7090 | 0.5490 |
| 17 | 0.6910 | 0.5791 | 0.7270 | 0.5409 |
| 18 | 0.7130 | 0.5507 | 0.7330 | 0.5202 |
| 19 | 0.7155 | 0.5484 | 0.7210 | 0.5275 |
| 20 | 0.7080 | 0.5515 | 0.7070 | 0.5421 |
| 21 | 0.7200 | 0.5495 | 0.7400 | 0.5297 |
| 22 | 0.7215 | 0.5382 | 0.7310 | 0.5251 |
| 23 | 0.7220 | 0.5446 | 0.7480 | 0.5097 |
| 24 | 0.7325 | 0.5327 | **0.7660** | **0.4847** |
| 25 | 0.7375 | 0.5184 | 0.7360 | 0.5182 |
| 26 | 0.7290 | 0.5292 | 0.7180 | 0.5413 |
| 27 | 0.7340 | 0.5199 | 0.7370 | 0.5083 |
| 28 | 0.7520 | 0.5266 | 0.7550 | 0.5091 |
| 29 | 0.7465 | 0.5146 | 0.7400 | 0.5169 |
| 30 | 0.7305 | 0.5193 | 0.7640 | 0.5097 |

### Test predictions

<p align="center">
  <img src="figures/test_predictions.png" alt="Model predictions on the 50 test images" width="260">
</p>
<p align="center"><em>Figure 4: The model's predictions on all 50 test images. Each image is titled with the predicted class and the model's confidence, for example "95.45% dog" or "96.19% cat". Overall, 84.0% of these predictions were correct.</em></p>

---

## 🚀 Installation and Usage

### Option A: Google Colab (the environment the notebook was run in)

1. Upload `fcc_cat_dog.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Optionally enable a GPU: **Runtime → Change runtime type → GPU**.
3. Run all cells from top to bottom (**Runtime → Run all**). The notebook downloads and unzips the dataset itself.

### Option B: Local Jupyter

```bash
# (optional) create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install tensorflow numpy matplotlib jupyter
jupyter notebook fcc_cat_dog.ipynb
```

The dataset cell uses the shell commands `wget` and `unzip`. If they are not available on your system (for example on plain Windows), download [`cats_and_dogs.zip`](https://cdn.freecodecamp.org/project-data/cats-and-dogs/cats_and_dogs.zip) manually and extract it next to the notebook so that the `cats_and_dogs/` folder exists.

Then run the cells in order:

1. Imports
2. Download the dataset and set `batch_size`, `epochs` and image size
3. Create the data generators
4. Plot sample training images
5. and 6. Add augmentation to the training generator and plot augmented images
7. Build, compile and summarise the CNN
8. Train for 30 epochs
9. Plot the accuracy and loss curves
10. Predict the test images and plot them with their predicted probabilities
11. Compare the predictions with the true answers and print the test accuracy

---

## 🖼️ Predicting on Your Own Image

The notebook does not include a saved model or a function for predicting a custom image. After running the notebook so that `model` is trained in memory, you can classify your own picture with the same preprocessing the model was trained with (resize to 150 × 150 and rescale to [0, 1]):

```python
import numpy as np
from tensorflow.keras.preprocessing import image

def predict_image(path):
    img = image.load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    arr = image.img_to_array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)          # add batch dimension
    prob = float(model.predict(arr)[0][0])     # probability of "dog"
    if prob > 0.5:
        print(f"{prob*100:.2f}% dog")
    else:
        print(f"{(1-prob)*100:.2f}% cat")
    return prob

predict_image("my_pet.jpg")
```

To reuse the model later without retraining, save it after training:

```python
model.save("cat_dog_cnn.keras")
# later:
# model = tf.keras.models.load_model("cat_dog_cnn.keras")
```

---

## 💡 Possible Improvements

These are general ideas and have not been tried in this notebook:

- **Transfer learning:** start from a pretrained backbone such as MobileNetV2, VGG16 or EfficientNet instead of training from scratch. This usually gives a large accuracy boost on small datasets.
- **Global pooling:** replace `Flatten` with `GlobalAveragePooling2D` to shrink the 3.2M-parameter dense layer and reduce overfitting.
- **Callbacks:** use `EarlyStopping`, `ModelCheckpoint` (to keep the best epoch, e.g. epoch 24 by validation accuracy) or `ReduceLROnPlateau`.
- **Longer training:** the curves were still improving slowly at epoch 30, so more epochs with early stopping could help.
- **More evaluation:** add a confusion matrix, precision, recall and a classification report on the validation set to see whether cats or dogs are harder for the model.
- **Save the model** (`model.save(...)`) so it can be reused for predictions without retraining.

---

## 🙏 Acknowledgements

- The notebook is based on the [freeCodeCamp Cat and Dog Image Classifier project](https://www.freecodecamp.org/learn/machine-learning-with-python/machine-learning-with-python-projects/cat-and-dog-image-classifier), and the dataset is provided by freeCodeCamp.
- Built with [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/) and visualised with [Matplotlib](https://matplotlib.org/).
