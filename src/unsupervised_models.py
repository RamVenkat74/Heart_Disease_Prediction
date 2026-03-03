from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


def kmeans_clustering(X):
    kmeans = KMeans(n_clusters=2, random_state=42)
    clusters = kmeans.fit_predict(X)
    score = silhouette_score(X, clusters)
    print("Silhouette Score:", score)
    return clusters


def plot_pca(X, clusters):
    pca = PCA(n_components=2)
    components = pca.fit_transform(X)

    plt.scatter(components[:, 0], components[:, 1], c=clusters)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA Cluster Visualization")
    plt.show()
