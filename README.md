# Handwritten Digit Recognition using Artificial Neural Networks (ANN)

## Objective
The objective of this project is to develop an Artificial Neural Network (ANN) to classify handwritten digits (0-9) using the MNIST dataset. This mimics a real-world application for a postal service organization wanting to automate the recognition of handwritten postal codes.

## Dataset Link
**MNIST Handwritten Digits Dataset**
* The dataset is not included in this repository due to size constraints and redistribution rules. 
* You can download the dataset from Kaggle here: [MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv).

## Libraries Used
* **Pandas:** For data loading and manipulation.
* **NumPy:** For numerical operations and array reshaping.
* **Matplotlib & Seaborn:** For data visualization (sample digits, graphs, and confusion matrix).
* **Scikit-learn:** For train-test splitting and generating evaluation metrics (Confusion Matrix, Classification Report).
* **TensorFlow / Keras:** For building, compiling, and training the Artificial Neural Network.

## Methodology
1. **Data Understanding:** Loaded the dataset, identified the 784 pixel input features and the target label, and visualized a sample digit.
2. **Data Preprocessing:** Checked for missing values, separated features and targets, and normalized the pixel values to a range of 0 to 1. The data was split into 80% training and 20% testing sets, and the target variable was converted using One-Hot Encoding.
3. **Model Development:** Built a sequential ANN using Keras. The model was compiled using the Adam optimizer and Categorical Crossentropy loss function, then trained for 10 epochs with a batch size of 32.
4. **Model Evaluation:** Evaluated the model's performance on the test set using accuracy scores, a confusion matrix, a classification report, and loss/accuracy vs. epoch graphs.

## Model Architecture
The Artificial Neural Network follows this architecture:
* **Input Layer:** 784 Neurons (accepting 28x28 flattened pixel arrays).
* **Hidden Layer 1:** 128 Neurons (ReLU activation function).
* **Hidden Layer 2:** 64 Neurons (ReLU activation function).
* **Output Layer:** 10 Neurons (Softmax activation function, representing digits 0-9).

## Results
* **Test Accuracy:** The model achieved highly robust accuracy (typically >97%) on unseen test data.
* **Learning Curves:** The Accuracy vs. Epoch and Loss vs. Epoch graphs indicate stable learning, with training and validation metrics tracking closely, signifying no severe overfitting.
* **Classification Report:** Precision, recall, and f1-scores are consistently high across all 10 digit classes.
* **Confusion Matrix:** The visualization shows that the model predicts accurately, with minor misclassifications occurring only between structurally similar digits (e.g., confusing '4' and '9').

## Conclusion
This project successfully developed an Artificial Neural Network to classify MNIST handwritten digits, achieving robust test accuracy. The key finding is that a multi-layer architecture with ReLU activations efficiently processes normalized pixel data to distinguish non-linear patterns. The hidden layers (128 and 64 neurons) were strictly essential; they act as hierarchical feature extractors, learning structural edges and distinct digit shapes. 

A major advantage of Deep Learning over traditional Machine Learning here is automatic feature engineering—the ANN learns relevant features directly from raw pixels without human intervention. However, a notable limitation of standard ANNs is the lack of spatial awareness. Because 2D images are flattened into a 1D array, the model loses the two-dimensional structural context of the pixels, an issue typically resolved by using Convolutional Neural Networks (CNNs).