# Import pandas so we can load and work with the dataset as tables
import pandas as pd

# Import LabelEncoder to convert text categories into numbers
from sklearn.preprocessing import LabelEncoder

# Import the Decision Tree model
from sklearn.tree import DecisionTreeClassifier

# Import the Random Forest model
from sklearn.ensemble import RandomForestClassifier

# Import evaluation tools:
# accuracy_score -> overall percentage of correct predictions
# confusion_matrix -> shows correct and incorrect predictions in matrix form
# classification_report -> shows precision, recall, F1-score, and support
# ConfusionMatrixDisplay -> displays confusion matrix as a plot
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Import matplotlib so we can display plots
import matplotlib.pyplot as plt


# =========================
# 1. LOAD DATA
# =========================

# Create a list of column names for the NSL-KDD dataset
# These names describe each feature in the dataset
columns = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

# Load the training dataset from the file
# names=columns tells pandas to use the column names defined above
train = pd.read_csv("KDDTrain+.txt", names=columns)

# Load the testing dataset from the file
test = pd.read_csv("KDDTest+.txt", names=columns)

# Print the size of the training dataset
# Format is (number of rows, number of columns)
print("Train shape:", train.shape)

# Print the size of the testing dataset
print("Test shape:", test.shape)


# =========================
# 2. ENCODE CATEGORICAL DATA
# =========================

# These columns contain text values, such as tcp, udp, http, SF, etc.
# Machine learning models cannot work directly with text,
# so we convert them into numbers using label encoding
for col in ["protocol_type", "service", "flag"]:

    # Create a LabelEncoder object for the current column
    le = LabelEncoder()

    # Combine train and test values for this column
    # This ensures both datasets use the same number mapping
    combined = pd.concat([train[col], test[col]], axis=0)

    # Learn all unique text values in the combined data
    le.fit(combined)

    # Convert training column values from text to numbers
    train[col] = le.transform(train[col])

    # Convert testing column values from text to numbers
    test[col] = le.transform(test[col])


# =========================
# 3. CONVERT LABELS TO BINARY
# 0 = normal, 1 = attack
# =========================

# Convert training labels:
# If label is "normal", change it to 0
# Otherwise, change it to 1 (attack)
train["label"] = train["label"].apply(lambda x: 0 if x == "normal" else 1)

# Do the same conversion for testing labels
test["label"] = test["label"].apply(lambda x: 0 if x == "normal" else 1)


# =========================
# 4. SPLIT FEATURES AND LABELS
# =========================

# X_train contains only the input features for training
# We remove "label" because that is what we want to predict
# We also remove "difficulty" because it is not needed for the model
X_train = train.drop(["label", "difficulty"], axis=1)

# y_train contains the correct training labels
y_train = train["label"]

# X_test contains only the input features for testing
X_test = test.drop(["label", "difficulty"], axis=1)

# y_test contains the true labels for the test data
# We will compare model predictions against these values
y_test = test["label"]


# =========================
# 5. TRAIN DECISION TREE MODEL
# =========================

# Create the Decision Tree model
# random_state=42 makes the results reproducible
dt = DecisionTreeClassifier(random_state=42)

# Train the Decision Tree using the training data
dt.fit(X_train, y_train)

# Use the trained Decision Tree to predict the test data
y_pred_dt = dt.predict(X_test)


# =========================
# 6. TRAIN RANDOM FOREST MODEL
# =========================

# Create the Random Forest model
# n_estimators=100 means build 100 decision trees
# random_state=42 makes the results reproducible
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the Random Forest using the training data
rf.fit(X_train, y_train)

# Use the trained Random Forest to predict the test data
y_pred_rf = rf.predict(X_test)


# =========================
# 7. SHOW EXAMPLE PREDICTIONS FIRST
# =========================

# Create a small table showing the first 10 actual labels
# and the first 10 predictions from both models
examples = pd.DataFrame({
    "Actual Label": y_test.values[:10],
    "Predicted Label (Decision Tree)": y_pred_dt[:10],
    "Predicted Label (Random Forest)": y_pred_rf[:10]
})

# Create a dictionary so the labels look more readable
# 0 becomes "Normal"
# 1 becomes "Attack"
label_map = {0: "Normal", 1: "Attack"}

# Go through each column in the examples table
for col in examples.columns:
    # Replace numeric labels with readable text labels
    examples[col] = examples[col].map(label_map)

# Print a heading before the prediction examples
print("\n=== Example Predictions ===")

# Print the first 10 example predictions
print(examples)


# =========================
# 8. DECISION TREE FINAL RESULTS
# =========================

# Print a heading for the Decision Tree results
print("\n=== Decision Tree Results ===")

# Print the overall accuracy of the Decision Tree
print("Accuracy:", accuracy_score(y_test, y_pred_dt))

# Print the confusion matrix for the Decision Tree
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_dt))

# Print the classification report for the Decision Tree
# This includes precision, recall, F1-score, and support
print("Classification Report:")
print(classification_report(y_test, y_pred_dt))

# Display the Decision Tree confusion matrix as a plot
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_dt)

# Add a title to the plot
plt.title("Decision Tree Confusion Matrix")

# Show the plot without stopping the program completely
plt.show(block=False)

# Keep the plot visible for 2 seconds
plt.pause(2)

# Close the plot window
plt.close()


# =========================
# 9. RANDOM FOREST FINAL RESULTS
# =========================

# Print a heading for the Random Forest results
print("\n=== Random Forest Results ===")

# Print the overall accuracy of the Random Forest
print("Accuracy:", accuracy_score(y_test, y_pred_rf))

# Print the confusion matrix for the Random Forest
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

# Print the classification report for the Random Forest
print("Classification Report:")
print(classification_report(y_test, y_pred_rf))

# Display the Random Forest confusion matrix as a plot
ConfusionMatrixDisplay.from_predictions(y_test, y_pred_rf)

# Add a title to the plot
plt.title("Random Forest Confusion Matrix")

# Show the plot without stopping the program completely
plt.show(block=False)

# Keep the plot visible for 2 seconds
plt.pause(2)

# Close the plot window
plt.close()

# =========================
# MODEL DIFFERENCE (IMPORTANT CONCEPT)
# =========================

# Decision Tree:
# - Uses a single tree structure to make decisions
# - Splits the data step-by-step based on feature values (like a flowchart)
# - Easy to understand and fast to train
# - Can overfit the data (become too specific to training data)

# Random Forest:
# - Uses multiple decision trees instead of just one
# - Each tree is trained on a random subset of the data (bootstrap sampling)
# - Final prediction is made by majority voting across all trees
# - Reduces overfitting and improves generalisation compared to a single tree

# Key Difference:
# - Decision Tree = one model making decisions
# - Random Forest = many models voting together for a more reliable result

# =========================
# RESULTS ANALYSIS (IMPORTANT)
# =========================

# Decision Tree Results:
# - Accuracy ≈ 78.87%
# - Correctly identifies many normal and attack instances
# - However, it misses 4473 attacks (false negatives)

# Random Forest Results:
# - Accuracy ≈ 77.07%
# - Slightly lower performance than Decision Tree
# - Misses even more attacks (4893 false negatives)

# Key Insight:
# - Both models perform well in identifying normal traffic
# - However, they struggle to detect all attack instances

# Critical Issue (False Negatives):
# - False negative = Attack predicted as Normal
# - This is dangerous because malicious activity goes undetected
# - In intrusion detection, missing attacks is worse than false alarms

# Comparison:
# - Random Forest usually performs better than Decision Tree
# - But in this project, it did NOT outperform the Decision Tree
# - Likely due to dataset limitations and lack of tuning

# Final Conclusion:
# - Both models achieve reasonable accuracy
# - But high number of missed attacks makes them unreliable for real-world use
# - Recall is more important than accuracy in this context

