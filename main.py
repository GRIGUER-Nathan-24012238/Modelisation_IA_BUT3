from neurone import Neurone
import numpy as np

"""Indique la disposition du reseau (3 neurone pour la 1er couche, 3 pour la 2e, 1 pour la 3e)"""
reseau = [3,3,1]

"""Données d'entrée"""
L = np.array(
    [[0,1,0,1,0,1,0,1,0],
     [0,0,1,0,1,1,1,0,0],
     [0,1,0,0,1,0,0,0,0],
     [1,1,1,1,0,0,0,1,0],
     [0,1,0,1,0,1,0,0,1]])

"""Cibles"""
L_cible = np.array([6,4,3,7,7])

"""
Initialisation des Poids :
Pour la 1er couche on fait en fonction de la taille des données d'entrée.
(le nombre de poids pour un neurone correspond aux nombres de neurones de la couche précédente)
"""
all_W=[]
all_B=[]

size=len(L[0])
for i in range(len(reseau)):
    W_couche = np.array([[0.5]*size for _ in range(reseau[i])])
    B_couche = np.array([0.1]*reseau[i])
    size=len(W_couche)
    all_W.append(W_couche)
    all_B.append(B_couche)

print(all_W)
"""
all_W -> retourne une liste:
- x : indice couche
- y : indice neurone
"""

"""
all_B -> retourne un nombre :
- x : indice couche
- y : indice neurone
"""


print(all_B)

"""Calculs pour la 1er couche avec les données d'entrainements (i: indice neurone, j: indice pour les données d'entrée)"""
for i in range(reseau[0]):
    for j in range(len(L)):
        print(f"{j+1}e Donnée : ",L[j])
        print(f"Poids {i+1}e neurone : ",all_W[0][i])
        #L[j]*all_W[0][i]

"""
Exemple : 9 données * 9 poids = 1 prédiction -> sortie d'un neurone
nbr neurone couche precedente = nbr de poid pour la couche courante

"""

