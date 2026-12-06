import numpy as np


def derive_sigmoid(a):
    """
    Calculate the derivative of the sigmoid function.

    Parameters:
        a (float): The value after the sigmoid, a = sigmoid(z).
            The derivative is then sigmoid(z) * (1 - sigmoid(z)) = a * (1 - a).
    """
    # return np.exp(z) / ((1 + np.exp(z)) ** 2)
    return a * (1 - a)

def error_function(Y, Z):
    """
    Calculate the error between the target output and the predicted output.

    Parameters:
        Y (numpy): The target output values.
        Z (numpy): The predicted output values.
    """
    return np.mean(0.5 * (Y - Z) ** 2)

        
def retropagation(A_full, Y_full, W, B, pas):
    """
    Calculate the right Weight and Bias for the network using retropropagation.

    Parameters:
        A_full (numpy): The activation values for all examples.
        Y_full (numpy): The target output values of the network with all exemples and with the hidden layers.
            Y = [Y1, Y2, ..., Yn] where Yi is the target output of the i-th layer.
        W (numpy): The weights of the network. W = [W1, W2, ..., Wn] where Wi (a list) is the weights of the i-th layer.
        B (numpy): The biases of the network.
        pas (float): The learning rate for the retropropagation algorithm.

    Returns:
        W (numpy): The updated weights of the network after retropropagation.
        B (numpy): The updated biases of the network after retropropagation.
    """

    # Error cost used 1/2 * (Y - Z)^2

    
    # accumulation gradient W 
    # pour ensuite faire la moyenne sur les exemples
    grad_acc_W = []

    # accumulation gradient B
    grad_acc_B = []
    for j in range(len(W)):
        grad_acc_W.append(np.zeros((len(W[j]), len(W[j][0]))))
        grad_acc_B.append(np.zeros(len(B[j])))    

    # tous les exemples d'un coup (1 ligne = 1 exemple)

    # vecteur de gradient pour la couche de sortie actuel mais evolue et devient pour chaque couche caché
    grad = (A_full[-1]  - Y_full) * derive_sigmoid(A_full[-1])

    for j in range(len(W) - 1, -1, -1):
        grad_acc_W[j] += np.transpose(grad) @ A_full[j] # le @ additionne deja tous les exemples
        grad_acc_B[j] += np.sum(grad, axis=0)

        grad = (grad @ np.array(W[j])) * derive_sigmoid(A_full[j]) # dérivé partiel * dérivé sigmoid



    # Maj weights and biais
    for j in range(len(W)):
        W[j] = np.array(W[j]) - pas * grad_acc_W[j] / len(Y_full) # len(Y_full) = nombre d'exemples
        B[j] = np.array(B[j]) - pas * grad_acc_B[j] / len(Y_full)

    return W, B

"""
pour chaque époque :
  gWˡ = 0 ;  gbˡ = 0

  pour chaque exemple (x, y) :
    1. avant   : a⁰ = x ;  zˡ = Wˡ aˡ⁻¹ + bˡ ;  aˡ = σ(zˡ)       l = 1 … L
    2. sortie  : δᴸ = (aᴸ − y) ⊙ aᴸ(1 − aᴸ)
    3. arrière : δˡ = (Wˡ⁺¹)ᵀ δˡ⁺¹ ⊙ aˡ(1 − aˡ)                  l = L−1 … 1
    4. cumul   : gWˡ += δˡ (aˡ⁻¹)ᵀ ;  gbˡ += δˡ

  5. maj : Wˡ −= η · gWˡ / n ;  bˡ −= η · gbˡ / n
"""