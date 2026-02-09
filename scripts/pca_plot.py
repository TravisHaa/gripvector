import argparse
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main(csv_path: str):
    # Load data
    df = pd.read_csv(csv_path)

    # Separate features and labels
    feature_cols = [c for c in df.columns if c.startswith("Channel_")]
    X = df[feature_cols].values
    y = df["label"].values

    # Standardize
    X_scaled = StandardScaler().fit_transform(X)

    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # Plot
    plt.figure(figsize=(8, 6))

    for label in sorted(df["label"].unique()):
        mask = y == label
        plt.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=10,
            alpha=0.6,
            label=label,
        )

    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title(f"Myo EMG PCA — {csv_path}")
    plt.legend(markerscale=2)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PCA scatterplot of Myo EMG data")
    parser.add_argument(
        "csv",
        type=str,
        help="Path to labeled Myo EMG CSV file",
    )
    args = parser.parse_args()

    main(args.csv)

