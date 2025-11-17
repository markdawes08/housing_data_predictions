from collections import Counter
import math
import numpy as np
import pandas as pd

RANDOM_SEED = 42
LOW_HOA_THRESHOLD = 60.0  # up to $60 is "low", above that is "high"


def load_data(csv_path):
    """
    Load cleaned housing data and build features + HOA band labels.

    Target classes:
        0 = no HOA
        1 = low HOA (0 < hoa <= 60)
        2 = high HOA (hoa > 60)
    """
    df = pd.read_csv(csv_path)

    # Convert HOA column to numeric, turn "unknown" into NaN first
    hoa_numeric = pd.to_numeric(
        df["hoa"].replace("unknown", np.nan),
        errors="coerce"
    )
    df["hoa_num"] = hoa_numeric

    # Drop rows where we still do not know the HOA amount
    df = df.dropna(subset=["hoa_num"])

    # Create class labels based on HOA amount
    def make_hoa_band(value):
        if value == 0:
            return 0
        elif value <= LOW_HOA_THRESHOLD:
            return 1
        else:
            return 2

    df["hoa_band"] = df["hoa_num"].apply(make_hoa_band).astype(int)

    # Select a simple set of numeric features
    feature_cols = [
        "bedrooms",
        "bathrooms",
        "sqft",
        "year_built",
        "lot_acres",
        "garage",
        "fireplaces",
        "zipcode",
    ]

    X = df[feature_cols].values.astype(float)
    y = df["hoa_band"].values.astype(int)

    return X, y, feature_cols


def train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED):
    """
    Simple train/test split without scikit learn.
    """
    np.random.seed(random_state)
    n_samples = X.shape[0]
    indices = np.random.permutation(n_samples)

    test_count = int(n_samples * test_size)
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    X_train = X[train_idx]
    X_test = X[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    return X_train, X_test, y_train, y_test


def compute_standardization(X):
    """
    Compute column wise mean and std for scaling.
    """
    means = X.mean(axis=0)
    stds = X.std(axis=0)

    # Avoid division by zero
    stds[stds == 0] = 1.0
    return means, stds


def apply_standardization(X, means, stds):
    """
    Apply z score scaling based on given means and stds.
    """
    return (X - means) / stds


class GaussianNB:
    """
    Very simple Gaussian Naive Bayes for multi class classification.
    """

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_features = X.shape[1]

        # Store per class mean, variance, and prior
        self.means_ = {}
        self.vars_ = {}
        self.priors_ = {}

        for c in self.classes_:
            X_c = X[y == c]
            self.means_[c] = X_c.mean(axis=0)
            # Add tiny value to variance to avoid divide by zero
            self.vars_[c] = X_c.var(axis=0) + 1e-6
            self.priors_[c] = float(X_c.shape[0]) / float(X.shape[0])

    def _log_likelihood(self, X, c):
        """
        Compute log P(X | class=c) for all rows in X.
        Uses multivariate Gaussian with diagonal covariance.
        """
        mean = self.means_[c]
        var = self.vars_[c]

        # Gaussian log pdf per feature, summed across features
        part1 = -0.5 * np.sum(np.log(2.0 * np.pi * var))
        part2 = -0.5 * np.sum(((X - mean) ** 2) / var, axis=1)
        return part1 + part2

    def predict(self, X):
        """
        Predict class labels for rows in X.
        """
        all_log_probs = []

        for c in self.classes_:
            log_prior = math.log(self.priors_[c])
            log_likelihood = self._log_likelihood(X, c)
            all_log_probs.append(log_prior + log_likelihood)

        # Shape: (n_classes, n_samples) -> transpose to (n_samples, n_classes)
        all_log_probs = np.vstack(all_log_probs).T

        class_indices = np.argmax(all_log_probs, axis=1)
        preds = self.classes_[class_indices]
        return preds


class KNNClassifier:
    """
    Basic k nearest neighbors classifier using Euclidean distance.
    """

    def __init__(self, n_neighbors=5):
        self.k = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = []
        for x in X:
            # Compute distance from x to all training points
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
            # Indices of k closest neighbors
            neighbor_idx = np.argsort(distances)[: self.k]
            neighbor_labels = self.y_train[neighbor_idx]

            # Majority vote among neighbor labels
            values, counts = np.unique(neighbor_labels, return_counts=True)
            majority_label = values[np.argmax(counts)]
            predictions.append(majority_label)

        return np.array(predictions)


def accuracy_score(y_true, y_pred):
    return float((y_true == y_pred).sum()) / float(len(y_true))


def main():
    # 1. Load data
    X, y, feature_cols = load_data("clean_house_data.csv")

    print("Total rows used:", X.shape[0])
    print("Feature columns:", feature_cols)

    # Show basic class counts
    unique, counts = np.unique(y, return_counts=True)
    print("\nHOA band class distribution:")
    for label, count in zip(unique, counts):
        if label == 0:
            name = "no HOA"
        elif label == 1:
            name = "low HOA (<= $60)"
        else:
            name = "high HOA (> $60)"
        print(f"  Class {label} ({name}): {count} rows")

    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Baseline: always predict the most common class in the training data
    train_counts = Counter(y_train)
    majority_class = max(train_counts, key=train_counts.get)
    baseline_acc = np.mean(y_test == majority_class)
    print("\nBaseline performance:")
    print("  Always predicting class {} gives accuracy: {:.3f}".format(
        majority_class, baseline_acc
    ))

    # 3. Standardize features based on training data
    means, stds = compute_standardization(X_train)
    X_train_scaled = apply_standardization(X_train, means, stds)
    X_test_scaled = apply_standardization(X_test, means, stds)

    # 4. Gaussian Naive Bayes
    nb = GaussianNB()
    nb.fit(X_train_scaled, y_train)
    y_pred_nb = nb.predict(X_test_scaled)
    nb_acc = accuracy_score(y_test, y_pred_nb)

    # 5. k nearest neighbors (you can tweak k if you want)
    knn = KNNClassifier(n_neighbors=7)
    knn.fit(X_train_scaled, y_train)
    y_pred_knn = knn.predict(X_test_scaled)
    knn_acc = accuracy_score(y_test, y_pred_knn)

    # 6. Print results
    print("\nModel performance on test set:")
    print("  Gaussian Naive Bayes accuracy: {:.3f}".format(nb_acc))
    print("  KNN (k = 7) accuracy: {:.3f}".format(knn_acc))


if __name__ == "__main__":
    main()
