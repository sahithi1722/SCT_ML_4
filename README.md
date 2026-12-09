# Hand Gesture Recognition using CNN

## Project Overview
A deep learning project that recognizes hand gestures from grayscale images using a Convolutional Neural Network (CNN).

## Dataset
LeapGestRecog - Kaggle:
https://www.kaggle.com/datasets/gti-upm/leapgestrecog

## Technologies
- Python
- TensorFlow and Keras
- CNN
- NumPy
- Matplotlib
- Scikit-learn

## Workflow
1. Load and preprocess images.
2. Resize images to 128x128 pixels.
3. Normalize pixel values.
4. Split the dataset into training and testing sets.
5. Train a CNN model.
6. Evaluate predictions and visualize results.

## Run the project
Install dependencies:
pip install -r requirements.txt

Train:
python train_model.py

Predict:
python predict.py path_to_image.png

## Generated outputs
- hand_gesture_model.keras
- class_names.json
- confusion_matrix.png
- training_history.png
