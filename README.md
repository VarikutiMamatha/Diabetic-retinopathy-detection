# Diabetic Retinopathy Detection using EfficientNet-SVM

## 📌 Overview

This project presents a hybrid deep learning approach for the automatic detection of **Diabetic Retinopathy (DR)** from retinal fundus images. The model combines **EfficientNet** for feature extraction with a **Support Vector Machine (SVM)** classifier to improve classification performance while reducing computational complexity.

To enhance model interpretability, **Grad-CAM** is used to visualize the retinal regions that influence the model's predictions.

---

## 🎯 Objectives

- Detect Diabetic Retinopathy from retinal fundus images.
- Improve classification accuracy using a hybrid EfficientNet + SVM architecture.
- Reduce overfitting through transfer learning and data augmentation.
- Provide explainable predictions using Grad-CAM.

---

## 🩺 About Diabetic Retinopathy

Diabetic Retinopathy is a diabetes-related eye disease that damages the retina due to prolonged high blood sugar levels. Early detection is essential to prevent vision loss and blindness.

---

## 📂 Datasets

- EyePACS Dataset
- Messidor Dataset

The datasets contain retinal fundus images representing different stages of Diabetic Retinopathy.

---

## 🛠 Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Jupyter Notebook

---

## 🧠 Model Architecture

Retinal Fundus Image
↓
Image Preprocessing
↓
Data Augmentation
↓
EfficientNet (Feature Extraction)
↓
Support Vector Machine (Classification)
↓
Disease Prediction
↓
Grad-CAM Visualization

---

## 🔍 Workflow

1. Collect retinal fundus images.
2. Perform image preprocessing.
3. Apply data augmentation.
4. Extract deep features using EfficientNet.
5. Train an SVM classifier.
6. Predict the DR stage.
7. Generate Grad-CAM heatmaps.
8. Evaluate model performance.

---

## ✨ Features

- Automated Diabetic Retinopathy detection
- Transfer Learning with EfficientNet
- Hybrid EfficientNet + SVM architecture
- Explainable AI using Grad-CAM
- Image preprocessing pipeline
- Performance evaluation

---

## 📊 Performance Metrics

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score

**Overall Accuracy:** **98.81%**

---

## 📈 Results

The model successfully classifies retinal fundus images into Diabetic Retinopathy stages while highlighting important retinal regions through Grad-CAM, improving transparency and interpretability.

---

## 🚀 Future Improvements

- Multi-class severity grading
- OCT image integration
- Cloud deployment
- Real-time clinical decision support
- Larger and more diverse datasets

---

## 👩‍💻 Author

**Mamathareddy Varikuti**

B.Tech – Artificial Intelligence & Machine Learning

---

## 📄 License

This project is intended for educational and research purposes.
