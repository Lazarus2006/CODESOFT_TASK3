# Captionator 🍎

**An AI-powered image captioning and visual classification application.**

Captionator combines deep learning-based image recognition with natural language generation to understand and describe images.

It uses a pretrained **ResNet101** model to extract visual features and classify images, alongside an **Attention-based LSTM decoder** trained to generate natural-language descriptions.

The application provides two complementary perspectives of an image:

- **Image Captioning:** A generated sentence describing the contents of the image.
- **Image Classification:** The top 10 ImageNet predictions, accompanied by their scores.

The goal is to make image analysis more interpretable by presenting both a natural-language description and the underlying visual classification results.

---

## ✨ Features

- **Image Caption Generation:** Generates natural-language descriptions using an attention-based LSTM.
- **Image Classification:** Identifies objects using pretrained ResNet101 ImageNet weights.
- **Top 10 Predictions:** Displays the ten highest-scoring ImageNet categories.
- **Spatial Attention:** Uses spatial image features to help the decoder focus on relevant regions.
- **Local Inference:** Runs the trained model locally without requiring an external inference API.
- **Desktop Interface:** PyQt5-based graphical interface is under development.

## 🧠 Model Architecture

Captionator uses a combination of convolutional neural networks and recurrent neural networks.

### 1. Image Encoder: ResNet101

A pretrained ResNet101 model using `IMAGENET1K_V2` weights extracts visual features from the input image.

Instead of relying only on global average-pooled features, the encoder retains its spatial feature maps.

The resulting representation contains:

- 49 spatial regions.
- 2048 features per region.

These features are used by both the caption generator and the classification branch.

### 2. Attention Mechanism

An additive attention mechanism calculates the relevance of individual image regions at each decoding step.

This allows the decoder to use different visual regions while generating different words.

### 3. Caption Decoder: LSTM

The caption decoder combines:

- Word embeddings.
- Visual context from the attention mechanism.
- LSTM hidden and cell states.

It generates a caption one token at a time using greedy decoding.

### 4. Image Classification

The original ResNet101 classification head is retained alongside the spatial feature extractor.

It produces scores for 1,000 ImageNet categories.

The application displays the top 10 predictions in descending order.

**Architecture overview:**

```text
                 Input Image
                      |
                      v
                ResNet101
                      |
             Spatial Feature Maps
                      |
              +-------+-------+
              |               |
              v               v
        Image Attention   Image Classification
              |               |
              v               v
          LSTM Decoder     ImageNet Scores
              |               |
              v               v
       Generated Caption   Top 10 Classes
              |               |
              +-------+-------+
                      |
                      v
               Captionator
```

---

## 📚 Training

The caption generation model was trained using the **Flickr30k dataset**.

The model uses:

| Component | Configuration |
|---|---|
| Image Encoder | ResNet101 |
| Encoder Weights | ImageNet V2 |
| Feature Dimension | 2048 |
| Spatial Regions | 49 |
| Attention | Additive Attention |
| Word Embedding | 256 |
| LSTM Hidden Dimension | 512 |
| Attention Dimension | 512 |
| Decoder | LSTM |
| Vocabulary Size | 11,708 |
| Maximum Caption Length | 40 tokens |

The ResNet101 encoder was kept frozen during caption decoder training.

The exported model bundle contains the trained decoder weights, vocabulary and model configuration.

---

## 🛠️ Technology Stack

- **Python**
- **PyTorch**
- **TorchVision**
- **Pillow**
- **PyQt5**
- **uv** for Python project and dependency management

---

## 🚀 Installation

### Prerequisites

- Python 3.13 or compatible version specified in `pyproject.toml`.
- [uv](https://docs.astral.sh/uv/)
- Git

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Captionator.git

cd Captionator
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Add the trained model bundle

Place the exported model bundle inside:

```text
models/
└── captionator_v2_bundle.pth
```

The model bundle is distributed separately from the source code.

The pretrained ResNet101 ImageNet weights are downloaded and cached automatically by TorchVision the first time the encoder is initialised.

### 4. Run inference

```bash
uv run python -m captionator.infer path/to/image.jpg
```

Captionator will display:

- The generated image caption.
- The highest-scoring ImageNet classification.
- The top 10 ImageNet predictions and their scores.

---

## 📁 Project Structure

```text
Captionator/
│
├── models/
│   └── captionator_v2_bundle.pth
│
├── src/
│   └── captionator/
│       ├── __init__.py
│       ├── encoder.py
│       ├── decoder.py
│       ├── pipeline.py
│       ├── infer.py
│       └── gui.py
│
├── samples/
├── tests/
│
├── pyproject.toml
├── uv.lock
├── README.md
└── LICENSE
```

---

## ⚠️ Limitations

- Caption quality depends on the training dataset and its distribution.
- The model may produce inaccurate or incomplete descriptions for unfamiliar images.
- The ImageNet classifier is limited to its predefined 1,000 categories.
- Classification scores and generated captions are separate outputs; a high classification score does not guarantee an accurate caption.
- The model is intended as an educational and experimental computer vision project, not a substitute for reliable human verification.

---

## 🔮 Future Improvements

- Complete the PyQt5 desktop interface.
- Improve caption generation with more diverse training data.
- Explore beam search and other decoding strategies.
- Evaluate caption quality using standard image-captioning metrics.
- Improve object-centric caption generation and generalisation.

---

## 📄 License and Dataset Acknowledgements

The original source code is intended to be released under the **MIT License**.

The project uses:

- **PyTorch and TorchVision** for deep learning and pretrained image recognition.
- **ResNet101 ImageNet V2 pretrained weights** provided through TorchVision.
- **Flickr30k** for image-caption training.

Third-party model weights, datasets and associated assets are not automatically covered by this repository's MIT License. Their respective terms apply.

The original Flickr30k images are sourced from Flickr. Their use is subject to Flickr's terms and the dataset's non-commercial research and educational-use restrictions. The images are not owned by this project.

Please refer to the original [Flickr30k Entities documentation](https://github.com/BryanPlummer/flickr30k_entities) for dataset information and attribution.

---

**Built with Python, PyTorch and a considerable amount of experimentation.**