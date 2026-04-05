# 🎙️ Layer Wise Self Supervised and Hybrid Feature Fusion for Speech Emotion Recognition on RAVDESS

## 📌 Overview
This repository contains a Speech Emotion Recognition (SER) pipeline built on the RAVDESS audio‑speech subset. The project compares classical handcrafted features, CNNs on Mel‑spectrograms, and self‑supervised wav2vec2 embeddings under a strict speaker‑independent evaluation protocol.

---

## ✨ Features

- ✅ End‑to‑end SER pipeline on RAVDESS with actor‑level train/validation/test splits to avoid speaker leakage.
- 🎛️ MFCC + RBF‑SVM baseline using 80‑dimensional global MFCC statistics per utterance.
- 🧠 Lightweight 2D CNN trained on 64‑band log‑Mel spectrograms.
- 🌀 Wav2Vec2‑based SSL branch with layer‑wise embeddings (layers 3, 6, 9, 11) and per‑layer MLP classifiers.
- 🔗 Learnable **LayerFusion** module that performs softmax‑weighted fusion of multiple wav2vec2 transformer layers.
- 🧩 Hybrid MFCC+SSL model (concatenated MFCC + fused wav2vec2 features) and a simple probability‑level ensemble over MFCC‑SVM, CNN‑Mel, and the hybrid model.

---

## 📊 Results

On the 8‑class RAVDESS test set (600 utterances), the best fused wav2vec2 model achieves **63.33% accuracy** and **0.6215 macro‑F1**, clearly outperforming MFCC‑SVM (**45.0%, 0.4372**) and CNN‑Mel (**44.67%, 0.3882**). Hybrid and ensemble variants demonstrate that combining classical acoustic cues with SSL features improves robustness under realistic speaker‑independent conditions.

---

## 🛠 Tech Stack

- 🐍 Python, Google Colab  
- 📊 NumPy, pandas, scikit‑learn  
- 🎵 librosa, torchaudio  
- 🔥 PyTorch  
- 🤗 Hugging Face Transformers

---

## 📂 Dataset

The code expects the RAVDESS audio‑speech subset to be available locally or in Google Drive. Please obtain the dataset from the official source and update the `DATA_DIR` path in the notebooks or config before running experiments.

- 🔗 **RAVDESS Emotional Speech Audio (Kaggle)**  
  https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
