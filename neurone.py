import math
import numpy as np

"""Classe representative d'un seul neurone"""
"""Arguments : données d'entrainements (X), poids (W,B), prédiction (Z), cibles (L_cible), somme des erreurs (E)"""
class Neurone:
    def __init__(self,X,W,B,L_cible,Z=np.array([]),E=0):
        self.X=X
        self.W=W
        self.B=B
        self.Z=Z
        self.L_cible=L_cible
        self.E=E

    """Fonction d'activation sigmoid (à ne pas utiliser pour l'instant)"""
    def sigmoid(self,z):
        return (1 / (1 + math.exp(-z)))

    """Calcul de la prédiction pour chaque donnée"""
    def calcul_Z(self):
        for i in range(len(self.X)):
            print(self.X[i],self.W)
            z=(self.X[i].dot(self.W)+self.B) # Produit scalaire z=X[i]*W+B
            #z=self.sigmoid(z)
            self.Z=np.append(self.Z,z)
    
    """Calcul des erreurs pour chaque prédiction en fonction de la cible"""
    def calcul_E(self):
        for i in range(len(self.Z)):
            e=(self.L_cible[i]-self.Z[i])**2
            self.E+=e

    """Execution des fonctions essentiels du neurone (Calcul de la prédiction et de l'erreur)"""
    def exec(self):
        self.calcul_Z()
        self.calcul_E()
        return self.Z,self.E

if __name__=="__main__":

    """Initilisation des données du neurone (Données d'entrainement, poids, cibles,)"""
    """Données d'entrainements"""
    L = np.array(
    [[0,1,0,1,0,1,0,1,0],
     [0,0,1,0,1,1,1,0,0],
     [0,1,0,0,1,0,0,0,0],
     [1,1,1,1,0,0,0,1,0],
     [0,1,0,1,0,1,0,0,1]])

    """Poids"""
    W = np.array([0.5] * len(L[0]))
    B=0.1

    """Cibles"""
    L_cible = np.array([6,4,3,7,7])

    """Création du 1er neurone."""
    n1 = Neurone(L,W,B,L_cible)
    print(n1.exec())