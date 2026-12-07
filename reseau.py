import numpy as np

"""Classe representative d'un seul réseau de neurone"""
"""Arguments : poids (W,B)"""
class Reseau:
    def __init__(self,W,B):
        self.W=W
        self.B=B

    """Fonction d'activation sigmoid"""
    def sigmoid(self,z):
        return (1 / (1 + np.exp(-z)))

    """Calcul de la prédiction pour chaque donnée"""
    def calcul_A(self, X):
        A = [np.array(X)]
        for i in range(len(self.W)):
            # z = A(i-1)*W[i]+B[i] : marche pour 1 exemple ou pour tous les exemples d'un coup (1 ligne = 1 exemple)
            z = A[-1] @ np.transpose(self.W[i]) + self.B[i]
            A.append(self.sigmoid(z))
        return A
    
    """Calcul des erreurs pour chaque prédiction en fonction de la cible"""
    def calcul_E(self, Z, L_cible):
        e = 0.5 * (L_cible - Z) ** 2
        return e