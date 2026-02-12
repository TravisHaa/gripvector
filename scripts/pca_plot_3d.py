import argparse

import matplotlib.pyplot as plt
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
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

    # PCA (3 components)
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    # Plot
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    for label in sorted(df["label"].unique()):
        mask = y == label
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            X_pca[mask, 2],
            s=8,
            alpha=0.6,
            label=label,
        )

    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_zlabel("PC 3")
    ax.set_title(f"Myo EMG PCA (3D) — {csv_path}")

    ax.legend(markerscale=2)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D PCA plot of Myo EMG data")
    parser.add_argument(
        "csv",
        type=str,
        help="Path to labeled Myo EMG CSV file",
    )
    args = parser.parse_args()

    main(args.csv)
