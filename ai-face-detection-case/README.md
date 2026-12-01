# Reeyaall or FAKEEHH?  
### Detecting Synthetic Faces Using Convolutional Neural Networks

Because in 2025, even *people* aren’t people anymore.  
This project attempts the impossible: teaching a humble CNN to distinguish  
**real human faces** from those conjured by the AI overlords.

---

## Project Overview
This project builds and trains a Convolutional Neural Network (CNN) to classify  
whether an image of a human face is **REAL** or **FAKE** (AI-generated).  
In a world where misinformation, deepfakes, and uncanny-valley horrors roam free,  
this model serves as a small but mighty attempt at digital sanity.

---

## Motivation  
Why bother? Because:

- **Security matters** – fake identities are becoming increasingly realistic.  
- **Misinformation is evolving** – synthetic faces power fake profiles and scams.  
- **Biometric systems need protection** – AI-generated faces can exploit weak facial recognition setups.

If a model can tell “Reeyaall or FAKEEHH?”, then maybe humanity still has a chance.

---

## Dataset Description

### **Real Faces — FFHQ (Flickr-Faces-HQ)**
- 10,000 high-quality real human face images  
- Sourced from NVIDIA’s FFHQ dataset  
- Licenses include Creative Commons BY 2.0, BY-NC 2.0, Public Domain, etc.  
- Dataset itself is licensed under **CC BY-NC-SA 4.0**  
- Original FFHQ paper:
  - *A Style-Based Generator Architecture for Generative Adversarial Networks*  
    T. Karras, S. Laine, T. Aila (NVIDIA)  
    http://stylegan.xyz/paper

### **Fake Faces — thispersondoesnotexist.com**
- 10,000 artificially generated faces  
- Collected via web scraping  
- Approximately 14GB of total images (real + fake)

---

## Model Architecture  
A good old-fashioned **Convolutional Neural Network** (no fancy EfficientNet for now).

```

Input (e.g., 224x224x3)
↓
[Conv2D → ReLU]
↓
[MaxPooling]
↓
[Conv2D → ReLU]
↓
[MaxPooling]
↓
Flatten
↓
[Dense → ReLU]
↓
[Dense (2) → Softmax]

```

Simple. Clean. Surprisingly effective.

---

## Training Setup
Uses the following libraries:

- `numpy`
- `tensorflow`
- `sklearn` (classification report & confusion matrix)
- `matplotlib`

Training conducted via custom scripts:

- `model.py` – defines the CNN  
- `train.py` – full training pipeline  
- `inference.py` – make predictions on new face images  

(Model and hyperparameters follow the notebook code uploaded.)

---

## Recommended Project Structure

```

project/
├── data/
│   ├── real/
│   ├── fake/
│   └── README_data_license.md
├── src/
│   ├── model.py
│   ├── train.py
│   ├── inference.py
│   └── utils/
├── results/
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   └── classification_report.txt
├── notebooks/
│   └── exploration_and_training.ipynb
└── README.md

````

---

## 🚀 How to Run the Project

### **1. Install Dependencies**
```bash
pip install -r requirements.txt
````

### **2. Train the Model**

```bash
python src/train.py
```

### **3. Run Inference on a Single Image**

```bash
python src/inference.py --img path/to/image.jpg
```

For notebook-based usage, simply run the provided `.ipynb`.

---

## 📊 Results

### **Confusion Matrix (Balanced Validation Set)**

```
                 Predicted
              |  FAKE | REAL
---------------------------------
True   FAKE   |  1824 | 132
True   REAL   |  378  | 1578
```

### **Classification Report**

```
              precision    recall  f1-score   support
FAKE             0.83      0.93      0.88       1956
REAL             0.92      0.81      0.86       1956

accuracy                            0.87       3912
macro avg        0.88      0.87      0.87       3912
weighted avg     0.88      0.87      0.87       3912
```

### **Interpretation**

* Model is **very good** at catching fake faces (high recall).
* Real humans… not so much (thanks, GANs).
* Overall accuracy: **~87%**, which is solid for a simple CNN.

---

## 🔮 Future Improvements

* Augment data (color jitter, blur, compression artifacts).
* Try EfficientNetB0, ResNet50, or Vision Transformers.
* Train on full-resolution FFHQ images for better detail capture.
* Add adversarial robustness testing.

---

## 📄 License

**[Insert License Here]**
(Placeholder — choose MIT, Apache 2.0, or CC BY-NC-SA 4.0 depending on your needs.)

---

## 🙏 Acknowledgements

* NVIDIA for FFHQ dataset
* Creators of thispersondoesnotexist.com
* TensorFlow & Scikit-Learn teams
* And of course, your CNN for doing its best not to be deceived

---

## 🎉 Final Note

If this model misclassifies you as fake…
don’t worry.
It probably just means you’re too perfect.

```

---

If you want this exported as a downloadable `.md` file, tell me **“export as md”**.
```