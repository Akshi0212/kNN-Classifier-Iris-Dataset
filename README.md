# kNN-Classifier-Iris-Dataset
It normalizes features, trains a KNN model using scikit-learn, and evaluates performance through accuracy and confusion matrices. The project also visualizes decision boundaries to illustrate how the model classifies different iris species based on their features, enhancing understanding of KNN.

 Code for K-nearest neighbors (KNN) :

  # Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from matplotlib.colors import ListedColormap

# Load the Iris dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# Create a pandas DataFrame
iris_df = pd.DataFrame(X, columns=feature_names)
iris_df['Species'] = [target_names[i] for i in y]

# Normalize features
scaler = StandardScaler()
X_normalized = scaler.fit_transform(X)

# Split the dataset with stratification
X_train, X_test, y_train, y_test = train_test_split(
    X_normalized, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

# Experiment with different K values
k_values = [1, 3, 5, 7, 9, 11]
accuracies = []
confusion_matrices = []

for k in k_values:
    # Initialize and train KNN
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    
    # Make predictions
    y_pred = knn.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)
    
    cm = confusion_matrix(y_test, y_pred)
    confusion_matrices.append(cm)
    
    print(f"\nK = {k}")
    print(f"Accuracy: {accuracy:.4f}")
    print("Confusion Matrix:")
    print(cm)

# Find optimal K value
best_idx = np.argmax(accuracies)
best_k = k_values[best_idx]
print(f"\nBest K value: {best_k} with accuracy: {max(accuracies):.4f}")

# Plot accuracy vs K values
plt.figure(figsize=(10, 5))
plt.plot(k_values, accuracies, 'bo-')
plt.title('Model Accuracy vs Number of Neighbors (K)')
plt.xlabel('Number of Neighbors (K)')
plt.ylabel('Accuracy Score')
plt.xticks(k_values)
plt.grid(True)
plt.show()

# Plot confusion matrix for best K
disp = ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrices[best_idx],
    display_labels=target_names
)
disp.plot(cmap='Blues', values_format='d')
plt.title(f'Confusion Matrix for K={best_k}')
plt.show()

# Decision boundary visualization (using first two features)
def plot_decision_boundaries():
    # Create color maps
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00FF00', '#0000FF'])
    
    # Prepare mesh grid
    step = 0.02
    x1_min, x1_max = X_normalized[:, 0].min() - 1, X_normalized[:, 0].max() + 1
    x2_min, x2_max = X_normalized[:, 1].min() - 1, X_normalized[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x1_min, x1_max, step),
        np.arange(x2_min, x2_max, step)
    )
    
    # Train on first two features only
    knn_2d = KNeighborsClassifier(n_neighbors=best_k)
    knn_2d.fit(X_normalized[:, :2], y)
    
    # Predict for mesh points
    Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Create plot
    plt.figure(figsize=(10, 7))
    plt.pcolormesh(xx, yy, Z, cmap=cmap_light, shading='auto')
    
    # Plot training points
    plt.scatter(
        X_normalized[:, 0], 
        X_normalized[:, 1], 
        c=y, 
        cmap=cmap_bold,
        edgecolor='k',
        s=50
    )
    
    plt.xlim(xx.min(), xx.max())
    plt.ylim(yy.min(), yy.max())
    plt.title(f"KNN Decision Boundaries (k = {best_k}, Features 0-1)")
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.show()

   The code will:
            => Train KNN classifiers with different K values
            => Show accuracy for each K
            => Display the confusion matrix for the best K
            => Visualize decision boundaries for the first two features
            => Highlight the optimal K value based on test accuracy

 Key Corrections and Improvements:

 => Enhanced Visualizations:

         - Added proper color maps for clear decision boundaries
         - Improved plot titles and labels
         - Better grid resolution (step size = 0.02)

 => Robust Data Handling:

         - Stratified train-test split preserves class distribution
         - Proper normalization before training
         - Clear separation of 2D visualization from full feature training

=> Code Organization:

         - Encapsulated decision boundary plotting in function
         - Consistent variable naming
         - Better comments and structure

 => Output Improvements:

         - Formatted accuracy scores (4 decimal places)
         - Clear console output showing results for each K
         - Properly scaled confusion matrix display

 => Dataset Characteristics:

Species: The dataset contains three species of Iris flowers

      - Iris setosa
      - Iris virginica
      - Iris versicolor

Features: Each sample is characterized by four features:

      - Sepal length (in cm)
      - Sepal width (in cm)
      - Petal length (in cm)
      - Petal width (in cm)

Samples: There are a total of 150 samples, with 50 samples for each species.

    => Usage in the Project:

  Classification Task: The Iris dataset is used to train a K-nearest neighbors (KNN) classifier, which predicts the species of an Iris flower based on its features.

  Visualization: The project visualizes the data points and decision boundaries to illustrate how the KNN model classifies the different species based on their feature values.

  Performance Evaluation: The model's accuracy is assessed by comparing its predictions against the actual species labels in the dataset, allowing for an evaluation of the classifier's effectiveness.
