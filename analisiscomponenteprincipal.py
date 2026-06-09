import numpy as np
import matplotlib.pyplot as plt

# ============================
# MATRIZ DE INPUT (modifícala aquí)
# Cada fila es un punto [x, y]
# ============================
X = np.array([
    [1, 1, 1, 1, 1],
    [2, 2, 2, 2, 2],
    [3, 3, 3, 3, 3],
    [4, 4, 4, 4, 4],
    [5, 5, 5, 5, 5],
    [7, 7, 7, 7, 7],
    [8, 8, 8, 8, 8],
    [9, 9, 9, 9, 9],
    [10, 10, 10, 10, 10]

    
], dtype=float)

# --- PCA ---
# 1. Centrar los datos
X_mean = X - X.mean(axis=0)

# 2. Matriz de covarianza
C = np.cov(X_mean.T)

# 3. Autovalores y autovectores
eigvals, eigvecs = np.linalg.eig(C)

# 4. Ordenar de mayor a menor
idx = eigvals.argsort()[::-1]
eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]

# --- Visualización ---
plt.figure(figsize=(6,6))
plt.scatter(X_mean[:,0], X_mean[:,1], alpha=0.8, c="blue", label="Datos centrados")

# Dibujar las componentes principales como flechas
for i in range(2):
    vec = eigvecs[:, i] * np.sqrt(eigvals[i]) * 2  # escalar para visualización
    plt.arrow(0, 0, vec[0], vec[1],
              head_width=0.2, head_length=0.3,
              color=['red','green'][i], label=f"PC{i+1}")

plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.title("PCA en matriz de entrada")
plt.legend()
plt.axis("equal")
plt.show()

# --- Info ---
print("Autovalores (varianza explicada):", eigvals)
print("Autovectores (direcciones principales):\n", eigvecs)
