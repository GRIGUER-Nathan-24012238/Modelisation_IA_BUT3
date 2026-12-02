from reseau import Reseau
import numpy as np
import retropropagation as rp
from random import randint
import pandas as pd

"""Indique la disposition du reseau (3 neurone pour la 1er couche, 3 pour la 2e, 1 pour la 3e)"""
reseau = [3, 3, 3, 10]

"""Données d'entrée"""
X_full = pd.read_csv("dataset.csv")



"""Cibles"""
L_cible = pd.read_csv("dataset.csv")

"""
Initialisation des Poids :
Pour la 1er couche on fait en fonction de la taille des données d'entrée.
(le nombre de poids pour un neurone correspond aux nombres de neurones de la couche précédente)
"""
W=[]
B=[]

size=len(X_full[0])
for i in range(len(reseau)):
    W_couche=[]
    B_couche=[]
    for j in range(reseau[i]):
        W_neuronne=[]
        for k in range(size):
            W_neuronne.append(randint(-10, 10)/10)
        W_couche.append(W_neuronne)
        B_couche.append(0)
    size=reseau[i]
    W.append(W_couche)
    B.append(B_couche)

print("W:", W)
print("B:", B)
"""
W -> retourne une liste:
- x : indice couche
- y : indice neurone
"""

"""
B -> retourne un nombre :
- x : indice couche
- y : indice neurone
"""


R = Reseau(W,B)

pas = 0.5
count = 0
while True:
    
  A_full = []

  for i in range(len(X_full)):
    A = R.exec(X_full[i])
    A_full.append(A)

  W, B = rp.retropagation(A_full, L_cible, W, B, pas) # copie par reference donc pas besoin de faire R = Reseau(W,B)

  erreur = rp.error_function(L_cible, [ligne[-1] for ligne in A_full])
  if erreur < 0.000001:
    break

  count += 1
  if count % 5000 == 0:
    print("avance : ", erreur)
    pas = pas * 0.99

print("Poids finaux :")
for w in W:
    print(np.round(w, 2))

print("\nBiais finaux :")
for b in B:
    print(np.round(b, 2))


# test avec ces données d'entrainement
for i in range(len(X_full)):
    A = R.exec(X_full[i])
    print("Entrée :", X_full[i],
          "Sortie :", np.round(A[-1], 2),
          "Cible :", L_cible[i])


for i in range(10):
    X = np.array([randint(0, 1) for _ in range(9)])
    A = R.exec(X)
    print("Entrée :", X,
          "Sortie :", np.round(A[-1], 2))

