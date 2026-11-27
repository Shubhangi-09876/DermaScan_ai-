# DermaScan-AI 🩺
### Explainable Deep Learning for Skin Lesion Classification

DermaScan-AI is an explainable deep-learning project designed to classify dermoscopic skin-lesion images into seven diagnostic categories using the HAM10000 dataset. Built with PyTorch and EfficientNet-B0, it combines image classification, Grad-CAM visualisation and retrieval-based explanations through an interactive Gradio interface.

> **Disclaimer:** This project is intended strictly for educational and research purposes. It is not a medical diagnostic tool and should not be used for clinical decision-making.

---

## 🎯 Project Objectives

- Classify dermoscopic images into seven skin-lesion categories.
- Implement a CNN trained from scratch as a baseline.
- Apply transfer learning using ResNet50 and EfficientNet-B0.
- Address class imbalance using weighted loss and data augmentation.
- Evaluate models using accuracy, precision, recall, F1-score and ROC-AUC.
- Visualise model attention using Grad-CAM.
- Build an interactive application using Gradio.

---

## 📊 Dataset

**Dataset:** HAM10000 (Human Against Machine with 10000 training images)

- **Total images:** 10,015
- **Classes:** 7
- **Image format:** JPEG
- **Source:** [HAM10000 Dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)

| Class | Diagnosis |
|---|---|
| akiec | Actinic keratosis / Bowen's disease |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevus |
| vasc | Vascular lesions |

The dataset was split into training, validation and test sets using a 70:15:15 ratio at the lesion level to reduce data leakage.

---

## 🧠 Models Implemented

| Model | Purpose |
|---|---|
| CNN | Baseline model trained from scratch |
| ResNet50 | Transfer-learning comparison |
| EfficientNet-B0 | Final selected model |
| SVM | Classical machine-learning baseline using HOG and colour features |

### EfficientNet-B0

EfficientNet-B0 was selected as the final model because it offers a balance between performance, computational efficiency and model size.

- ImageNet pretrained weights
- Modified classifier for 7 classes
- Approximately 4 million parameters
- Fine-tuned for skin lesion classification

---

## 📈 Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| SVM | 71.9% | 0.280 |
| Baseline CNN | 49.8% | 0.300 |
| EfficientNet-B0 | 78.1% | 0.652 |
| ResNet50* | 76.6% | 0.662 |

*ResNet50 results shown are from the validation set and are not directly comparable to the test-set results of other models.*

### EfficientNet-B0 Test Results

- **Accuracy:** 78.1%
- **Macro-F1:** 0.652
- **Macro ROC-AUC:** 0.957

---

## 🔍 Explainability

### Grad-CAM
Grad-CAM generates heatmaps highlighting image regions that influence the model's predictions, providing a visual interpretation of model behaviour.

### Retrieval-Based Explanation
A class-specific knowledge base is used to retrieve relevant explanatory passages using TF-IDF similarity.

### Safety Mechanism
A safety warning is displayed for high-risk predictions and low-confidence outputs, encouraging users to consult a dermatologist.

---

## ⚙️ Tech Stack

- Python
- PyTorch
- Torchvision
- Scikit-learn
- OpenCV
- Grad-CAM
- Gradio
- NumPy
- Matplotlib

---

## 🔄 Project Workflow

1. Dataset acquisition and exploration.
2. Image preprocessing and resizing.
3. Lesion-level train-validation-test split.
4. Data augmentation and class-weighted training.
5. Baseline CNN and SVM implementation.
6. Transfer learning using EfficientNet-B0 and ResNet50.
7. Model evaluation and comparison.
8. Grad-CAM visualisation.
9. Retrieval-based explanation generation.
10. Deployment through an interactive Gradio interface.

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/dermascan-ai.git
cd dermascan-ai
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Run the Gradio application using the trained model weights:

```bash
python dermascan.py app --weights efficientnet_b0_best.pt
```

---

## 🏋️ Training

To train EfficientNet-B0:

```bash
python dermascan.py train --model efficientnet_b0 --data data
```

To evaluate the model:

```bash
python dermascan.py eval --model efficientnet_b0 --weights efficientnet_b0_best.pt --data data
```

To run the baselines:

```bash
python dermascan.py baseline --data data
python dermascan.py svm --data data
```

> Training requires the HAM10000 dataset and appropriate computational resources. GPU training is recommended.

---

## 📁 Project Structure

```text
dermascan-ai/
│
├── dermascan.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── report/
│   └── make_report.py
│
├── data/
│   └── HAM10000 dataset (not included)
│
└── efficientnet_b0_best.pt
```

---

## ⚠️ Limitations

- Trained on a single dataset with limited external validation.
- Class imbalance affects minority-class performance.
- Melanoma recall remains limited.
- Predictions may be overconfident.
- Grad-CAM visualisations are not proof of clinical correctness.
- The system is not intended for real-world diagnosis.

---

## 🔮 Future Improvements

- External validation on independent datasets.
- Probability calibration.
- Cross-validation.
- Improved melanoma sensitivity.
- Larger and more diverse skin-image datasets.
- Clinically reviewed explanatory knowledge base.

---

## 📚 References

- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset.
- Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
- He et al. (2016). Deep Residual Learning for Image Recognition.
- Tan & Le (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.

---

## 👩‍💻 Author

**Shubhangi Malik**  
B.Tech CSE (AI & ML)

---

*Built as an academic project in Neural Networks and Deep Learning.*
