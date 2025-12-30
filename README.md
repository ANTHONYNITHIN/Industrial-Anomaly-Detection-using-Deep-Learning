# Industrial Anomaly Detection using Deep Learning (MVTec)

This repository explores **industrial anomaly detection** using deep learning,
progressively improving from simple reconstruction based methods to a
**state-of-the-art PatchCore approach**.

The project is implemented on the **MVTec Anomaly Detection dataset** and focuses
on detecting and localizing defects using **only normal data for training**.

---

## Problem Overview

In real-world industrial inspection:
- Defective samples are rare
- Defect types are diverse and often unseen during training
- Supervised learning is impractical

The goal is to **learn what “normal” looks like** and detect **any deviation**
during inference.

---

## Dataset

- **Dataset:** MVTec Anomaly Detection
- **Category:** Carpet
- **Training data:** Normal (good) images only
- **Test data:** Normal + multiple defect types (cut, hole, color, etc.)

---

## Implemented Approaches

### 1️⃣ AD-1: Pixel-level Autoencoder (Baseline)

- Trained an autoencoder on normal images
- Used reconstruction error as anomaly score

**Limitation:**  
Pixel autoencoders often reconstruct defects too well, leading to missed anomalies.

---

### 2️⃣ AD-2: Deep Feature Embeddings + KNN

- Extracted global image embeddings using a pretrained **ResNet-50**
- Applied **K-Nearest Neighbors (KNN)** distance for anomaly scoring

**Improvement:**  
More robust than pixel reconstruction.

**Limitation:**  
Global embeddings may miss **small or localized defects**.

---

### 3️⃣ AD-3: PatchCore (Patch-level Anomaly Detection)

**Final approach**

Instead of representing an image as a single vector, PatchCore represents an image
as **hundreds of local patch embeddings**, enabling fine-grained anomaly detection.

**Pipeline:**
1. Extract patch-level features from intermediate ResNet layers
2. Build a memory bank of normal patch embeddings
3. Apply coreset sampling to reduce redundancy
4. Compute nearest-neighbor distances for each patch
5. Generate:
   - Image-level anomaly score
   - Pixel-level anomaly heatmap

**Advantages:**
- Detects small, localized defects
- Provides spatial localization
- No training of deep models required
- Strong performance on industrial datasets

---

## 📊 Results

- Clear separation between normal and defective samples
- Accurate localization of defect regions using anomaly heatmaps
- Thresholds estimated from normal data statistics

---

## 🛠️ Tech Stack

- Python
- PyTorch
- torchvision (ResNet-50)
- NumPy, Matplotlib
- scikit-learn

---

## 🧩 Key Learnings

- Pixel reconstruction alone is insufficient
- Global features lose spatial information
- Patch-level nearest-neighbor methods are highly effective for industrial anomaly detection
- Memory efficiency is critical  

---

## 📌 Notes

- All models use pretrained backbones
- Training is performed only on normal data
- The project focuses on unsupervised / one-class anomaly detection

---

## 🔑 Summary

This project demonstrates the evolution of anomaly detection techniques,
culminating in a robust **PatchCore-based industrial inspection pipeline**.

---

## Notes
Although this project demonstrates anomaly detection on the Carpet category, the same pipeline can be directly extended to other MVTec categories or similar industrial image datasets without architectural changes.
