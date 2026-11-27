import matplotlib

matplotlib.use("Agg")  # Necesario en servidores sin entorno gráfico (como EC2)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# 1. Generar datos de prueba de clientes (3 grupos + puntos atípicos)
rng = np.random.default_rng(42)
X_clientes, _ = make_blobs(
    n_samples=150,
    centers=[[30, 40], [50, 80], [22, 15]],
    cluster_std=[4.0, 6.0, 3.0],
    random_state=42,
)
outliers = rng.uniform(low=[5, 5], high=[80, 120], size=(10, 2))
X_clientes = np.vstack([X_clientes, outliers])

# 2. Escalado estandarizado
scaler_db = StandardScaler()
X_scaled = scaler_db.fit_transform(X_clientes)

# 3. DBSCAN
dbscan = DBSCAN(eps=0.4, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

n_clusters_db = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
n_noise = list(labels_dbscan).count(-1)

print("=== DBSCAN (DENSITY-BASED CLUSTERING) ===")
print(f"Número de Clusters Detectados automáticamente: {n_clusters_db}")
print(f"Número de Puntos Ruidosos (Outliers / -1):     {n_noise}")
print(
    "Conteo por etiqueta de grupo:",
    dict(zip(*np.unique(labels_dbscan, return_counts=True))),
)

# 4. Generar y guardar gráfica en .png
fig, ax = plt.subplots(figsize=(8, 6))

unique_labels = sorted(set(labels_dbscan))
cmap = plt.get_cmap("tab10")

for label in unique_labels:
  mask = labels_dbscan == label
  if label == -1:
    ax.scatter(
        X_scaled[mask, 0],
        X_scaled[mask, 1],
        c="red",
        marker="x",
        s=70,
        linewidths=1.8,
        label=f"Ruido (-1): {np.sum(mask)}",
    )
  else:
    ax.scatter(
        X_scaled[mask, 0],
        X_scaled[mask, 1],
        c=[cmap(label % 10)],
        marker="o",
        s=45,
        alpha=0.8,
        edgecolors="k",
        linewidths=0.4,
        label=f"Cluster {label}: {np.sum(mask)}",
    )

ax.set_title(
    f"DBSCAN en datos escalados (eps=0.4, min_samples=5) — {n_clusters_db}"
    " clusters"
)
ax.set_xlabel("Feature 1 (escalada)")
ax.set_ylabel("Feature 2 (escalada)")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.4)

output_path = "dbscan_clusters.png"
plt.tight_layout()
plt.savefig(output_path, dpi=150)
plt.close(fig)
print(f"Gráfica guardada exitosamente en: {output_path}")