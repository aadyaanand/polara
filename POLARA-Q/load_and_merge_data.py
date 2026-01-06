import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Step 1: Load gene expression data
# Skip first 70 rows which contain metadata (lines starting with !)
genes_df = pd.read_csv("gene_expression.tsv", sep="\t", skiprows=70)

# Step 2: Set gene IDs (ID_REF) as the index
genes_df = genes_df.set_index("ID_REF")

# Step 3: Convert all values to numeric, handling any non-numeric values
genes_df = genes_df.apply(pd.to_numeric, errors="coerce")

# Step 4: Transpose so samples are rows and genes are columns
genes_df = genes_df.T

# Step 5: Drop any gene columns that are entirely NaN
genes_df = genes_df.dropna(axis=1, how="all")

# Step 6: Fill remaining NaN values with column means (mean imputation per gene)
genes_df = genes_df.fillna(genes_df.mean())

# Step 7: Load labels data
labels_df = pd.read_csv("labels.csv")

# Step 8: Clean up column names (remove trailing spaces)
labels_df.columns = labels_df.columns.str.strip()

# Step 9: Ensure sample_id column name is consistent (handle "sample id" vs "sample_id")
if "sample id" in labels_df.columns:
    labels_df = labels_df.rename(columns={"sample id": "sample_id"})
if "label binary" in labels_df.columns:
    labels_df = labels_df.rename(columns={"label binary": "label"})

# Step 10: Set sample_id as index in genes_df for merging
genes_df.index.name = "sample_id"
genes_df = genes_df.reset_index()

# Step 11: Merge gene expression data with labels using sample_id
data_df = genes_df.merge(labels_df[["sample_id", "label"]], on="sample_id", how="inner")

# Step 12: Separate features (X) and target (y)
# X contains all gene expression columns (everything except sample_id and label)
X = data_df.drop(columns=["sample_id", "label"])
y = data_df["label"]

# Step 13: Print shapes and label counts
print("Shape of X (features):", X.shape)
print("Shape of y (target):", y.shape)
print("\nLabel counts:")
print(y.value_counts().sort_index())
print(f"\nLabel distribution:")
print(f"  Healthy (0): {y.value_counts().get(0, 0)} samples")
print(f"  Breast Cancer (1): {y.value_counts().get(1, 0)} samples")

# Step 14: Split data into training and testing sets
# Why split the data?
# - Training set: Used to train/learn the model's parameters
# - Test set: Used to evaluate model performance on unseen data (prevents overfitting)
# - Stratification: Ensures both train and test sets have the same class distribution as the original data
# - random_state: Ensures reproducibility (same split every time)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,          # 20% of data for testing, 80% for training
    random_state=42,        # Fixed seed for reproducibility
    stratify=y              # Maintain class balance in both sets
)

# Step 15: Print shapes of train/test splits
print("\n" + "="*50)
print("Train/Test Split Results:")
print("="*50)
print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train shape: {y_train.shape}")
print(f"y_test shape: {y_test.shape}")
print("\nTraining set label distribution:")
print(y_train.value_counts().sort_index())
print("\nTest set label distribution:")
print(y_test.value_counts().sort_index())

# Step 16: Feature selection using ANOVA F-test
# Why feature selection is necessary in genomic data:
# - High dimensionality curse: We have 54,675 genes but only ~20 samples (p >> n problem)
# - Most genes are noise: Only a small subset of genes are biologically relevant for classification
# - Reduces overfitting: Fewer features mean simpler models that generalize better
# - Improves interpretability: Focuses on genes with significant differential expression
# - Computational efficiency: Smaller feature space speeds up model training
# - Statistical power: Reduces multiple testing burden and improves signal-to-noise ratio
# ANOVA F-test measures how well each gene separates the two classes (healthy vs cancer)
selector = SelectKBest(score_func=f_classif, k=50)  # Select top 50 most informative genes

# Fit the selector on training data only (to prevent data leakage)
selector.fit(X_train, y_train)

# Transform both training and test sets using the fitted selector
# Important: We use the same selector (fitted on train) to transform both sets
X_train_selected = selector.transform(X_train)
X_test_selected = selector.transform(X_test)

# Step 17: Print shapes after feature selection
print("\n" + "="*50)
print("Feature Selection Results:")
print("="*50)
print(f"X_train_selected shape: {X_train_selected.shape}")
print(f"X_test_selected shape: {X_test_selected.shape}")
print(f"\nReduced from {X_train.shape[1]} features to {X_train_selected.shape[1]} features")

# Step 18: Train Logistic Regression model
# What is Logistic Regression doing biologically?
# - It learns a weighted combination of gene expression levels to predict cancer probability
# - Each selected gene gets a coefficient: positive = higher expression → cancer risk, negative = lower expression → cancer risk
# - Biologically, this models how dysregulated gene expression patterns (signatures) distinguish 
#   cancer cells from healthy cells - certain genes may be overexpressed (oncogenes) or 
#   underexpressed (tumor suppressors) in cancer
# - The model learns which combinations of these 50 selected genes create the strongest 
#   "cancer signature" vs "healthy signature"
# - Outputs probabilities (0-1) representing confidence in cancer diagnosis based on 
#   the learned gene expression pattern
model = LogisticRegression(max_iter=1000, solver="liblinear")

# Train the model on the selected features
print("\n" + "="*50)
print("Training Logistic Regression Model...")
print("="*50)
model.fit(X_train_selected, y_train)
print("Model trained successfully!")

# Step 19: Make predictions on test set
# Predict class labels (0 = healthy, 1 = cancer)
y_pred = model.predict(X_test_selected)

# Predict probabilities for each class (probability of being healthy vs cancer)
y_pred_proba = model.predict_proba(X_test_selected)

# Step 20: Print prediction results
print("\n" + "="*50)
print("Prediction Results on Test Set:")
print("="*50)
print("\nTrue labels (y_test):")
print(y_test.values)
print("\nPredicted labels (y_pred):")
print(y_pred)
print("\nPredicted probabilities:")
print("Format: [Probability of Healthy (0), Probability of Cancer (1)]")
print(y_pred_proba)
print("\nDetailed prediction breakdown:")
for i in range(len(y_test)):
    true_label = "Healthy" if y_test.iloc[i] == 0 else "Cancer"
    pred_label = "Healthy" if y_pred[i] == 0 else "Cancer"
    prob_healthy = y_pred_proba[i][0]
    prob_cancer = y_pred_proba[i][1]
    print(f"  Sample {i+1}: True={true_label}, Predicted={pred_label}, "
          f"P(Healthy)={prob_healthy:.3f}, P(Cancer)={prob_cancer:.3f}")

# Step 21: Model Evaluation
# Why sensitivity (recall) is critical for cancer screening:
# - False negatives are catastrophic: Missing a cancer diagnosis means delayed treatment
# - Early detection saves lives: High sensitivity ensures we catch true cancer cases
# - Better to have false positives (further testing) than false negatives (missed cancer)
# - In clinical practice, sensitivity is often prioritized over specificity for cancer screening
#
# Why ROC-AUC is more reliable than accuracy for small datasets:
# - Accuracy can be misleading with imbalanced classes or small sample sizes
# - ROC-AUC evaluates model performance across all possible classification thresholds
# - It's threshold-independent: Shows how well the model separates classes regardless of cut-off
# - More robust to small test sets: Provides a summary of model performance at all thresholds
# - Better for probabilistic outputs: Uses probability scores rather than binary predictions
print("\n" + "="*50)
print("Model Evaluation Metrics:")
print("="*50)

# Compute classification metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)  # Also called sensitivity
conf_matrix = confusion_matrix(y_test, y_pred)

# Print basic metrics
print(f"\nAccuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall (Sensitivity): {recall:.4f}")

# Print confusion matrix
print("\nConfusion Matrix:")
print("                Predicted")
print("              Healthy  Cancer")
print(f"Actual Healthy   {conf_matrix[0,0]:3d}      {conf_matrix[0,1]:3d}")
print(f"       Cancer    {conf_matrix[1,0]:3d}      {conf_matrix[1,1]:3d}")
print("\nExplanation:")
print(f"  True Negatives (TN): {conf_matrix[0,0]} - Correctly identified healthy samples")
print(f"  False Positives (FP): {conf_matrix[0,1]} - Healthy samples misclassified as cancer")
print(f"  False Negatives (FN): {conf_matrix[1,0]} - Cancer samples misclassified as healthy")
print(f"  True Positives (TP): {conf_matrix[1,1]} - Correctly identified cancer samples")

# Compute ROC-AUC using predicted probabilities for the positive class (cancer)
# y_pred_proba[:, 1] extracts probabilities for class 1 (cancer)
roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
print(f"\nROC-AUC Score: {roc_auc:.4f}")

# Generate ROC curve values
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba[:, 1])

# Step 22: Plot ROC curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random classifier (AUC = 0.50)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('ROC Curve: Breast Cancer Detection', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
print("\nROC curve saved as 'roc_curve.png'")
plt.close()  # Close the figure to free memory
