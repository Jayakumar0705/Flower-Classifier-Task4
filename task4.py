# Task 4: Prepare the Data (Split into Train/Test)

# Import required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

# Step 1: Load the Iris dataset
iris = load_iris()

# Step 2: Separate features and labels
X = iris.data
y = iris.target

# Step 3: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=1
)

# Step 4: Display the number of samples
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}")
