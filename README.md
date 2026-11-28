# K-Means Clustering

Academic exercise demonstrating unsupervised learning on synthetic two-dimensional data.

## Method
The script generates 300 observations with four centers using scikit-learn's make_blobs (standard deviation 0.60, seed 0). K-Means fits four clusters with seed 0. Matplotlib displays assigned clusters and learned centroids.

## Reproduce
```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install numpy matplotlib scikit-learn
python kmeans_clustering.py
```
A graphical environment is needed for the plot.

## Business relevance
Clustering can support exploratory customer segmentation. This example uses generated points, not customer records, and does not establish commercial outcomes.

## Limitations and next steps
The number of clusters is known in advance. The example does not evaluate cluster quality. Future work could compare silhouette scores, feature scaling, initialization stability and alternative clustering methods.

Part of the AI academic portfolio. Original implementation preserved.
