import numpy as np

"""Classe representative d'un seul réseau de neurone"""
"""Arguments : poids (W,B)"""
class Reseau:
    def __init__(self,W,B):
        self.W=W
        self.B=B

    """Fonction d'activation sigmoid (à ne pas utiliser pour l'instant)"""
    def sigmoid(self,z):
        return (1 / (1 + np.exp(-z)))

    """Calcul de la prédiction pour chaque donnée"""
    def calcul_Z(self, X):
        A = [np.array(X)]
        for i in range(len(self.W)):
            # z = A(i-1)*W[i]+B[i] : marche pour 1 exemple ou pour tous les exemples d'un coup (1 ligne = 1 exemple)
            z = A[-1] @ np.transpose(self.W[i]) + self.B[i]
            A.append(self.sigmoid(z))
        return A
    
    """Calcul des erreurs pour chaque prédiction en fonction de la cible"""
    def calcul_E(self, Z, L_cible):
        e = (L_cible - Z) ** 2
        return e

    """Execution des fonctions essentiels du neurone (Calcul de la prédiction et de l'erreur)"""
    def exec(self, X):
        Z = self.calcul_Z(X)
        return Z

if __name__=="__main__":

    """Initilisation des données du neurone (Données d'entrainement, poids, cibles,)"""
    """Données d'entrainements"""
    X_full = np.array(
    [[0,1,0,1,0,1,0,1,0],
     [0,0,1,0,1,1,1,0,0],
     [0,1,0,0,1,0,0,0,0],
     [1,1,1,1,0,0,0,1,0],
     [0,1,0,1,0,1,0,0,1]])

    """Poids"""
    W = np.array([0.5] * len(X_full[0]))
    B=0.1

    """Cibles"""
    L_cible = np.array([6,4,3,7,7])

    """Création du 1er neurone."""
    n1 = Reseau(W,B)
    print(n1.exec(X_full))