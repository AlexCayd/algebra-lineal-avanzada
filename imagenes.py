import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def svd_approx(M, k):
    """Reconstrucción con los k mayores valores singulares."""
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    k = min(k, len(S))
    Mk = (U[:, :k] * S[:k]) @ Vt[:k, :]
    return np.clip(Mk, 0, 1)

imagen = "tux.jpg"   # ruta de tu imagen
k = 5                # número de valores singulares a conservar
salida = "foto_svd.png"

# Leer imagen
arr = mpimg.imread(imagen)

# Normalizar si está en rango 0–255
if arr.max() > 1.0:
    arr = arr / 255.0

# Reconstruir
if arr.ndim == 3:   # Imagen a color
    rec = np.zeros_like(arr)
    for c in range(arr.shape[2]):
        rec[:, :, c] = svd_approx(arr[:, :, c], k)
else:               # Imagen en escala de grises
    rec = svd_approx(arr, k)

# Guardar resultado
plt.imsave(salida, rec)
print(f"Imagen reconstruida con k={k} guardada en {salida}")
