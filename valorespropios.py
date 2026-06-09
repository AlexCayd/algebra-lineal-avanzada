import numpy as np

# Definimos la matriz como constante (puedes cambiarla aquí)
A = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print("Matriz A:")
print(A)

# Valores propios (solo si es cuadrada)
if A.shape[0] == A.shape[1]:
    valores_propios = np.linalg.eigvals(A)
    print("\nValores propios:")
    print(valores_propios)
else:
    print("\nLa matriz no es cuadrada, no se calculan valores propios.")

# Valores singulares (siempre existen)
valores_singulares = np.linalg.svd(A, compute_uv=False)
print("\nValores singulares:")
print(valores_singulares)
