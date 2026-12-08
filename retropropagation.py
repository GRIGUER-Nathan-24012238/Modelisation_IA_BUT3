import numpy as np


def derive_sigmoid(a):
    """Dérivée de la sigmoïde.

    Args:
        a (float | np.ndarray): valeur déjà passée dans la sigmoïde.

    Returns:
        float | np.ndarray: a * (1 - a).
    """
    return a * (1 - a)


def error_function(Y, A):
    """Erreur moyenne entre la cible et la prédiction.

    Args:
        Y (np.ndarray): sorties cibles.
        A (np.ndarray): sorties prédites.

    Returns:
        float: moyenne de ½ (y − a)².
    """
    return np.mean(0.5 * (Y - A) ** 2)


def retropagation(A_full, Y_full, W, B, pas):
    """Fait un pas de descente de gradient sur les poids et les biais.

    A_full[0] est l'entrée, W[j] et B[j] sont ceux de la couche l = j + 1.
    n = nombre d'exemples, η = pas.

    Args:
        A_full (list[np.ndarray]): activations de chaque couche (1 ligne = 1 exemple).
        Y_full (np.ndarray): sorties cibles (1 ligne = 1 exemple).
        W (list): poids de chaque couche.
        B (list): biais de chaque couche.
        pas (float): taux d'apprentissage η.

    Returns:
        tuple: (W, B) mis à jour.
    """
    # Un gradient par couche, de même forme que W et B, qui part de 0
    grad_acc_W = []
    grad_acc_B = []
    for j in range(len(W)):
        grad_acc_W.append(np.zeros((len(W[j]), len(W[j][0]))))
        grad_acc_B.append(np.zeros(len(B[j])))

    # Erreur de la sortie : écart avec la cible × pente de la sigmoïde
    # δᴸ = (aᴸ − y) ⊙ aᴸ(1 − aᴸ)
    grad = (A_full[-1] - Y_full) * derive_sigmoid(A_full[-1])

    # On remonte de la sortie vers l'entrée
    for j in range(len(W) - 1, -1, -1):
        # Poids : erreur de la couche × activation d'avant
        # gWˡ += δˡ (aˡ⁻¹)ᵀ
        grad_acc_W[j] += np.dot(np.transpose(grad),A_full[j])

        # Biais : somme des erreurs sur les exemples
        # gbˡ += δˡ
        grad_acc_B[j] += np.sum(grad, axis=0)

        # Erreur de la couche d'avant : on renvoie l'erreur en arrière à travers les poids
        # δˡ⁻¹ = (Wˡ)ᵀ δˡ ⊙ aˡ⁻¹(1 − aˡ⁻¹)
        grad = np.dot(grad,np.array(W[j])) * derive_sigmoid(A_full[j])

    # Descente de gradients : Wˡ −= η · gWˡ / n ;  bˡ −= η · gbˡ / n 
    for j in range(len(W)):
        # Wˡ −= η · gWˡ / n
        W[j] = np.array(W[j]) - pas * grad_acc_W[j] / len(Y_full)
        # bˡ −= η · gbˡ / n
        B[j] = np.array(B[j]) - pas * grad_acc_B[j] / len(Y_full)

    return W, B

"""
  gWˡ = 0 ;  gbˡ = 0

  pour chaque exemple (x, y) :
    1. avant   : a⁰ = x ;  zˡ = Wˡ aˡ⁻¹ + bˡ ;  aˡ = σ(zˡ)       l = 1 … L
    2. sortie  : δᴸ = (aᴸ − y) ⊙ aᴸ(1 − aᴸ)
    3. arrière : δˡ = (Wˡ⁺¹)ᵀ δˡ⁺¹ ⊙ aˡ(1 − aˡ)                  l = L−1 … 1
    4. cumul   : gWˡ += δˡ (aˡ⁻¹)ᵀ ;  gbˡ += δˡ

  5. maj : Wˡ −= η · gWˡ / n ;  bˡ −= η · gbˡ / n
"""