import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn

# Load the wine quality datasets with proper separator
red_wine = pd.read_csv("data/winequality-red.csv", sep=";")
white_wine = pd.read_csv("data/winequality-white.csv", sep=";")

# Add wine type feature
red_wine["wine_type"] = "red"
white_wine["wine_type"] = "white"

# Combine both datasets into a single DataFrame
wine_data = pd.concat([red_wine, white_wine], ignore_index=True)

print(f"Dataset shape: {wine_data.shape}")
print(f"Red wines: {len(red_wine)}")
print(f"White wines: {len(white_wine)}")
print(f"Total wines: {len(wine_data)}")

# Explore the dataset structure
print("Dataset Info:")
print(f"Shape: {wine_data.shape}")
print(f"\nColumn names:")
print(wine_data.columns.tolist())
print(f"\nData types:")
print(wine_data.dtypes)
print(f"\nFirst few rows:")
print(wine_data.head())
print(f"\nBasic statistics:")
print(wine_data.describe())

# 1. Target Variable Analysis
# Quality Distribution Analysis
plt.figure(figsize=(15, 5))

# Overall quality distribution
plt.subplot(1, 3, 1)
sns.countplot(data=wine_data, x="quality", hue="quality", legend=False, palette="viridis")
plt.title("Overall Wine Quality Distribution")
plt.xlabel("Quality Score")
plt.ylabel("Count")

# Quality distribution by wine type
plt.subplot(1, 3, 2)
sns.countplot(data=wine_data, x="quality", hue="wine_type", legend=False, palette=["darkred", "gold"])
plt.title("Quality Distribution by Wine Type")
plt.xlabel("Quality Score")
plt.ylabel("Count")
plt.legend(title="Wine Type")

# Quality statistics by wine type
plt.subplot(1, 3, 3)
sns.boxplot(data=wine_data, hue="wine_type", legend=False, y="quality", palette=["darkred", "gold"])
plt.title("Quality Score Distribution by Wine Type")
plt.xlabel("Wine Type")
plt.ylabel("Quality Score")

plt.tight_layout()
plt.show()

# Print quality statistics
print("Quality Statistics:")
print(wine_data["quality"].value_counts().sort_index())
print(f"\nQuality by Wine Type:")
print(wine_data.groupby("wine_type")["quality"].describe())
# 2. Feature Distributions
# Chemical Properties Distributions
numerical_features = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density", "pH", "sulphates", "alcohol"]

# Create histograms for all numerical features
plt.figure(figsize=(20, 15))
for i, feature in enumerate(numerical_features, 1):
    plt.subplot(3, 4, i)
    sns.histplot(data=wine_data, x=feature, kde=True, alpha=0.7)
    plt.title(f"Distribution of {feature.title()}")
    plt.xlabel(feature.title())
    plt.ylabel("Frequency")

plt.tight_layout()
plt.show()
# Red vs White Wine Comparison
fig, axes = plt.subplots(3, 4, figsize=(20, 15))
axes = axes.ravel()

for i, feature in enumerate(numerical_features):
    sns.boxplot(data=wine_data, hue="wine_type", y=feature, legend=False, palette=["darkred", "gold"], ax=axes[i])
    axes[i].set_title(f"{feature.title()} by Wine Type")
    axes[i].set_xlabel("Wine Type")
    axes[i].set_ylabel(feature.title())

plt.tight_layout()
plt.show()
# 3. Correlation Analysis
# Correlation Analysis
plt.figure(figsize=(18, 6))

# Correlation heatmap
plt.subplot(1, 2, 1)
correlation_matrix = wine_data[numerical_features + ["quality"]].corr()
sns.heatmap(correlation_matrix, annot=True, cmap="RdBu_r", center=0, square=True, fmt=".2f", cbar_kws={"shrink": 0.8})
plt.title("Feature Correlation Heatmap")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

# Quality correlation bar plot
plt.subplot(1, 2, 2)
quality_corr = correlation_matrix["quality"].drop("quality").sort_values(key=abs, ascending=False)
colors = ["darkred" if x < 0 else "darkgreen" for x in quality_corr.values]
bars = plt.bar(range(len(quality_corr)), quality_corr.values, color=colors, alpha=0.7)
plt.title("Features Correlation with Quality")
plt.xlabel("Features")
plt.ylabel("Correlation with Quality")
plt.xticks(range(len(quality_corr)), quality_corr.index, rotation=45, ha="right")
plt.axhline(y=0, color="black", linestyle="-", alpha=0.3)

# Add value labels on bars
for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2.0, height + (0.01 if height >= 0 else -0.03), f"{height:.2f}", ha="center", va="bottom" if height >= 0 else "top")

plt.tight_layout()
plt.show()

# Print top correlations with quality
print("Features most correlated with quality:")
print(quality_corr)
# 4. Feature Relationships
# Quality vs Key Features (top correlations)
top_features = ["alcohol", "density", "volatile acidity", "chlorides"]

plt.figure(figsize=(20, 5))
for i, feature in enumerate(top_features, 1):
    plt.subplot(1, 4, i)
    scatter = sns.scatterplot(data=wine_data, x=feature, y="quality", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
    plt.title(f"Quality vs {feature.title()}")
    plt.xlabel(feature.title())
    plt.ylabel("Quality Score")

    # Add trend line
    z = np.polyfit(wine_data[feature], wine_data["quality"], 1)
    p = np.poly1d(z)
    plt.plot(wine_data[feature], p(wine_data[feature]), "r--", alpha=0.8, linewidth=2)

plt.tight_layout()
plt.show()
# Chemical Property Relationships
plt.figure(figsize=(15, 10))

# Acidity relationships
plt.subplot(2, 3, 1)
sns.scatterplot(data=wine_data, x="fixed acidity", y="volatile acidity", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("Fixed vs Volatile Acidity")

plt.subplot(2, 3, 2)
sns.scatterplot(data=wine_data, x="fixed acidity", y="citric acid", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("Fixed Acidity vs Citric Acid")

# Sulfur dioxide relationships
plt.subplot(2, 3, 3)
sns.scatterplot(data=wine_data, x="free sulfur dioxide", y="total sulfur dioxide", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("Free vs Total Sulfur Dioxide")

# Alcohol vs density
plt.subplot(2, 3, 4)
sns.scatterplot(data=wine_data, x="alcohol", y="density", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("Alcohol vs Density")

# Sugar vs density
plt.subplot(2, 3, 5)
sns.scatterplot(data=wine_data, x="residual sugar", y="density", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("Residual Sugar vs Density")

# pH vs acidity
plt.subplot(2, 3, 6)
sns.scatterplot(data=wine_data, x="pH", y="fixed acidity", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("pH vs Fixed Acidity")

plt.tight_layout()
plt.show()
# 5. Advanced Visualizations
# Pair Plot for key features
key_features = ["alcohol", "volatile acidity", "citric acid", "residual sugar", "quality"]
wine_sample = wine_data[key_features + ["wine_type"]].sample(n=1000, random_state=42)  # Sample for performance

plt.figure(figsize=(12, 10))
pair_plot = sns.pairplot(wine_sample, hue="wine_type", palette=["darkred", "gold"], diag_kind="hist", plot_kws={"alpha": 0.6})
pair_plot.fig.suptitle("Pair Plot of Key Wine Features", y=1.02, size=16)
plt.show()
# Box Plots by Quality Level
top_4_features = ["alcohol", "volatile acidity", "density", "chlorides"]

plt.figure(figsize=(20, 5))
for i, feature in enumerate(top_4_features, 1):
    plt.subplot(1, 4, i)
    sns.boxplot(data=wine_data, hue="quality", legend=False, y=feature, palette="viridis")
    plt.title(f"{feature.title()} by Quality Level")
    plt.xlabel("Quality Score")
    plt.ylabel(feature.title())

plt.tight_layout()
plt.show()
# PCA Visualization
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Prepare data for PCA
X = wine_data[numerical_features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Perform PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create PCA DataFrame
pca_df = pd.DataFrame(data=X_pca, columns=["PC1", "PC2"])
pca_df["quality"] = wine_data["quality"].values
pca_df["wine_type"] = wine_data["wine_type"].values

# Plot PCA results
plt.figure(figsize=(18, 6))

# PCA by wine type
plt.subplot(1, 3, 1)
scatter = sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="wine_type", palette=["darkred", "gold"], alpha=0.6)
plt.title("PCA: Wine Type Clustering")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")

# PCA by quality
plt.subplot(1, 3, 2)
scatter = sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="quality", palette="viridis", alpha=0.6)
plt.title("PCA: Quality Distribution")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")

# PCA explained variance
plt.subplot(1, 3, 3)
explained_var = pca.explained_variance_ratio_
plt.bar(["PC1", "PC2"], explained_var, color=["steelblue", "lightcoral"])
plt.title("PCA Explained Variance")
plt.ylabel("Explained Variance Ratio")
for i, v in enumerate(explained_var):
    plt.text(i, v + 0.01, f"{v:.1%}", ha="center", va="bottom")

plt.tight_layout()
plt.show()

print(f"Total variance explained by PC1 and PC2: {sum(explained_var):.1%}")
print(f"\nPC1 explains {explained_var[0]:.1%} of variance")
print(f"PC2 explains {explained_var[1]:.1%} of variance")

# Data Preprocessing
# Feature Selection: Keep features with |correlation| >= 0.25
from sklearn.model_selection import train_test_split

quality_corr = correlation_matrix["quality"].drop("quality").sort_values(key=abs, ascending=False)
features_to_keep = quality_corr[abs(quality_corr) >= 0.25].index.tolist()
selected_features = features_to_keep + ["wine_type", "quality"]
wine_data_filtered = wine_data[selected_features].copy()

print(f"Features kept: {features_to_keep}")
print(f"Dataset shape: {wine_data.shape} → {wine_data_filtered.shape}")
# Train/Test Split
X = wine_data_filtered.drop(["quality"], axis=1)
y = wine_data_filtered["quality"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

train_data = pd.concat([X_train, y_train], axis=1)
test_data = pd.concat([X_test, y_test], axis=1)

print(f"Training set: {len(train_data)} samples")
print(f"Test set: {len(test_data)} samples")


# Outlier Removal (Training Set Only)
def detect_outliers_iqr(df, features):
    outlier_indices = set()
    for feature in features:
        Q1, Q3 = df[feature].quantile(0.25), df[feature].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound, upper_bound = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        feature_outliers = df[(df[feature] < lower_bound) | (df[feature] > upper_bound)].index
        outlier_indices.update(feature_outliers)
    return list(outlier_indices)


numerical_features_filtered = ["alcohol", "density", "volatile acidity"]
train_outlier_indices = detect_outliers_iqr(train_data, numerical_features_filtered)

train_data_clean = train_data.drop(train_outlier_indices).copy()
test_data_realistic = test_data.copy()

print(f"Training outliers removed: {len(train_outlier_indices)} ({len(train_outlier_indices) / len(train_data) * 100:.1f}%)")
print(f"Final training set: {len(train_data_clean)} samples")
print(f"Final test set: {len(test_data_realistic)} samples")
# Preprocessing Summary
print("=" * 50)
print("PREPROCESSING COMPLETE")
print("=" * 50)
print(f"Features selected: {numerical_features_filtered}")
print(f"Training set (clean): {train_data_clean.shape}")
print(f"Test set (realistic): {test_data_realistic.shape}")
print("Ready for machine learning!")

# Machine Learning
# 1. Feature Normalization
from sklearn.preprocessing import MinMaxScaler

# Prepare features
feature_cols = ["alcohol", "density", "volatile acidity"]
X_train = train_data_clean[feature_cols]
X_test = test_data_realistic[feature_cols]
y_train = train_data_clean["quality"]
y_test = test_data_realistic["quality"]

# Train MinMax scaler on training data
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Features normalized: {feature_cols}")
print(f"Training set: {X_train_scaled.shape}")
print(f"Test set: {X_test_scaled.shape}")
import numpy as np
# 2. Train Multiple Classifiers with Distance-Based Metrics
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Define classifiers
classifiers = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM": SVC(random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

# Train and evaluate models
results = {}
for name, clf in classifiers.items():
    # Train
    clf.fit(X_train_scaled, y_train)

    # Predict
    y_pred = clf.predict(X_test_scaled)

    # Evaluate with distance-based metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    results[name] = {"model": clf, "mae": mae, "rmse": rmse, "predictions": y_pred}

    print(f"{name}: MAE={mae:.3f}, RMSE={rmse:.3f}")

print(f"\nBest model (lowest MAE): {min(results.keys(), key=lambda x: results[x]['mae'])}")
# 3. Summary
import pandas as pd

# Create results summary
summary_df = pd.DataFrame({"Model": list(results.keys()), "MAE": [results[name]["mae"] for name in results.keys()], "RMSE": [results[name]["rmse"] for name in results.keys()]}).sort_values("MAE", ascending=True)  # Lower is better

print("=" * 50)
print("MACHINE LEARNING RESULTS")
print("=" * 50)
print(f"Dataset: {len(y_train)} training, {len(y_test)} test samples")
print(f"Features: {feature_cols}")
print(f"Classes: {sorted(y_test.unique())}")
print("\nModel Performance (Lower is Better):")
print(summary_df.to_string(index=False))

best_model_name = summary_df.iloc[0]["Model"]
best_mae = summary_df.iloc[0]["MAE"]

print(f"\nBest Model: {best_model_name} (MAE={best_mae:.3f})")
print(f"MAE=0.5 means predictions are off by ~0.5 quality points on average")
print(f"Scaler available for new predictions: scaler.transform(new_data)")
print("=" * 50)
