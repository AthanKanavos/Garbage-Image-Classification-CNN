# Advanced CNN Architectures for Improved Garbage Image Classification: An In-depth Evaluation

TensorFlow/Keras implementation of the convolutional neural network architectures presented in the paper:

**Advanced CNN Architectures for Improved Garbage Image Classification: An In-depth Evaluation**

This repository accompanies the associated publication and provides a TensorFlow/Keras implementation of the proposed methodology.

## Task

Twelve-class household waste image classification:

- `battery`
- `biological`
- `brown-glass`
- `cardboard`
- `clothes`
- `green-glass`
- `metal`
- `paper`
- `plastic`
- `shoes`
- `trash`
- `white-glass`

## Dataset

The paper uses the Kaggle Garbage Classification dataset:

```text
https://www.kaggle.com/datasets/mostafaabla/garbage-classification
```

The publication reports 15,150 images:

| Class | Images |
|---|---:|
| Battery | 945 |
| Biological | 985 |
| Brown Glass | 607 |
| Cardboard | 891 |
| Clothes | 5325 |
| Green Glass | 629 |
| Metal | 769 |
| Paper | 1050 |
| Plastic | 865 |
| Shoes | 1977 |
| Trash | 697 |
| White Glass | 775 |

Expected directory structure:

```text
dataset/
├── battery/
├── biological/
├── brown-glass/
├── cardboard/
├── clothes/
├── green-glass/
├── metal/
├── paper/
├── plastic/
├── shoes/
├── trash/
└── white-glass/
```

Folder matching ignores spaces, hyphens, and underscores.

## CNN Architectures

### Architecture 1

```text
(Conv2D → BatchNormalization → MaxPooling2D → Dropout) ×2
→ Flatten → Dropout → Dense(64) → Softmax
```

### Architecture 2

```text
(Conv2D → BatchNormalization → Dropout) ×2
→ Flatten → Dropout → Dense(64) → Softmax
```

### Architecture 3

```text
(Conv2D → BatchNormalization → MaxPooling2D) ×2
→ Flatten → Dropout → Dense(64) → Softmax
```

### Architecture 4

```text
(Conv2D ×2 → BatchNormalization → MaxPooling2D → Dropout) ×2
→ Flatten → Dropout → Dense(64) → Softmax
```

## Implementation Details

The implementation follows the methodology presented in the paper and uses:

- Input size: `224 × 224 × 3`
- Twelve-class softmax classification
- Kernel size: `3 × 3`
- Filter progression: `32 → 64`
- Activation: ReLU
- Optimizer: Adam
- Learning rate: `1e-3`
- Loss: Sparse categorical cross-entropy
- Dense layer: `64` units
- Block dropout: `0.25`
- Dense dropout: `0.50`
- Default epochs: `20`
- Data augmentation
- Class weighting
- Early stopping
- Model checkpointing
- Random seed: `42`

## Project Structure

```text
Garbage-Image-Classification-CNN/
├── README.md
├── LICENSE
├── requirements.txt
├── train.py
├── evaluate.py
├── predict.py
├── .gitignore
├── outputs/
└── src/
    ├── __init__.py
    ├── data.py
    ├── models.py
    └── utils.py
```

## Installation

```bash
python -m venv .venv
pip install -r requirements.txt
```

## Training

```bash
python train.py \
  --data-dir "path/to/dataset" \
  --architecture 4 \
  --batch-size 256 \
  --epochs 20
```

Batch sizes evaluated in the paper:

```text
64, 128, 256
```

## Evaluation

```bash
python evaluate.py \
  --data-dir "path/to/dataset" \
  --model-path "outputs/architecture_4/best_model.keras"
```

## Prediction

```bash
python predict.py \
  --model-path "outputs/architecture_4/best_model.keras" \
  --image-path "path/to/garbage-image.jpg"
```

## Published Results

At 20 epochs, the strongest reported result is:

| Architecture | Batch Size | Loss | Accuracy |
|---|---:|---:|---:|
| Architecture 4 | 256 | 1.698 | 77.70% |

Results may vary depending on the software environment, preprocessing pipeline, random initialization, hyperparameter configuration, and hardware platform.

## Citation

If you use this implementation in your research, please cite the original paper.

```bibtex
@inproceedings{DBLP:conf/seeda/KanavosPVMM24,
  author       = {Athanasios Kanavos and
                  Orestis Papadimitriou and
                  Gerasimos Vonitsanos and
                  Manolis Maragoudakis and
                  Phivos Mylonas},
  title        = {Advanced {CNN} Architectures for Improved Garbage Image Classification:
                  An In-depth Evaluation},
  booktitle    = {9th South-East Europe Design Automation, Computer Engineering, Computer
                  Networks and Social Media Conference, {SEEDA-CECNSM} 2024, Athens,
                  Greece, September 20-22, 2024},
  pages        = {85--90},
  publisher    = {{IEEE}},
  year         = {2024},
  url          = {https://doi.org/10.1109/SEEDA-CECNSM63478.2024.00024},
  doi          = {10.1109/SEEDA-CECNSM63478.2024.00024},
  timestamp    = {Tue, 05 Aug 2025 22:41:38 +0200},
  biburl       = {https://dblp.org/rec/conf/seeda/KanavosPVMM24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```

## License

This project is released under the MIT License.
