# Paddy Rice Disease Classification using CNN

This project uses a Convolutional Neural Network (CNN) built with TensorFlow/Keras to classify diseases in paddy rice leaf images.

The model is trained on image data of different rice plant diseases and healthy leaves to automatically identify disease categories from plant images.

---

## Project Overview

- Problem Type: Multi-class Image Classification
- Domain: Agriculture / Computer Vision
- Framework: TensorFlow / Keras
- Dataset: Paddy rice disease image dataset
- Goal: Detect and classify rice leaf diseases from images

---

## Features of the Project

- Image preprocessing pipeline
- Dataset loading using TensorFlow utilities
- Data visualization using Matplotlib and Seaborn
- Label encoding for categorical variables
- CNN-based deep learning model
- Training and validation split
- Disease classification from plant images

---

##  Dataset Information

The dataset contains:

- Paddy rice leaf images
- Multiple disease categories
- Different rice varieties
- Metadata including:
  - image_id
  - label
  - variety
  - age

## Disease Categories
Example disease classes include:

- Normal
- Dead Heart
- Other rice plant diseases

The model learns to distinguish between healthy and diseased rice plants using image features.

## CNN architecture
The model consists of:

- Rescaling Layer
- Conv2D Layer (32 filters)
- MaxPooling Layer
- Conv2D Layer (64 filters)
- MaxPooling Layer
- Conv2D Layer (64 filters)
- MaxPooling Layer
- Flatten Layer
- Dropout Layer
- Dense Layer (128 neurons)
- Output Layer (Softmax)

# Technologies used
- Python 
- TensorFlow / Keras 
- NumPy 
- Pandas 
- Matplotlib 
- Seaborn 
- Scikit-learn

# Project Structure
paddy_disease_classification/
│
├── data/
│   ├── train_images/
│   └── test_images/
|   |__ train.csv
|   |__ sample_submission.csv
│
|__ paddy_rice_disease_classification.py
|__ rice_disease_classification.ipynb
|__ README.md
|__ requirements.txt

# Learnings
- Building CNNs for image classification
- Image preprocessing using TensorFlow
- Understanding convolution and pooling layers
- Working with real-world agricultural datasets
- Multi-class classification using deep learning

# Future improvements
- Add data augmentation
- Use transfer learning (MobileNet, EfficientNet)
- Save and reload trained model
- Add confusion matrix and classification report
- Deploy as a Streamlit web app
- Improve model accuracy with deeper architectures