from reseau import Reseau
import numpy as np
import retropropagation as rp
from random import randint

NOMBRE_ENTREES = 12
"""Indique la disposition du reseau"""
reseau = [12, 10, 10, 12]

"""Données d'entrée"""
X_full = np.loadtxt("training_data.csv", delimiter=",")[:, :NOMBRE_ENTREES]


"""Cibles"""
L_cible = np.loadtxt("training_data.csv", delimiter=",")[:, NOMBRE_ENTREES:2*NOMBRE_ENTREES]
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




pas = 1
count = 0
erreur_precedente = 1000*1000

try:
  while True:

    R = Reseau(W,B)

    # tous les exemples d'un coup : A[-1] contient la sortie du réseau pour chaque exemple (1 ligne = 1 exemple)
    A = R.exec(X_full)

    erreur = rp.error_function(L_cible, A[-1])
    if erreur < 0.0000001:
      break

    if erreur > erreur_precedente:
      W = list(W_avant)
      B = list(B_avant)
      pas = pas * 0.75
      continue

    erreur_precedente = erreur
    W_avant = list(W)
    B_avant = list(B)


    W, B = rp.retropagation(A, L_cible, W, B, pas) # copie par reference donc pas besoin de faire R = Reseau(W,B)

    count += 1
    if count % 100 == 0:
      print(f"tour {count} | erreur {erreur:.8f} | pas {pas:.4f}", end="\r")
except KeyboardInterrupt:
  print("\nArrêt avec Ctrl+C : on affiche les poids calculés jusqu'ici")

print("\n\nPoids finaux :")
for w in W:
    print(np.round(w, 2))

print("\nBiais finaux :")
for b in B:
    print(np.round(b, 2))


# test sur les données jamais vues pendant l'entrainement :
#for i in range(len(X_full)):
#    A = R.exec(X_full[i])
#    print("Entrée :", X_full[i],
#          "Sortie :", np.round(A[-1], 2),
#          "Cible :", L_cible[i])
test = np.loadtxt("test_data.csv", delimiter=",")
R = Reseau(W, B)
bonnes_reponses = 0
for i in range(len(test)):
    A = R.exec(test[i, :NOMBRE_ENTREES])
    #print("Entrée :", test[i, :NOMBRE_ENTREES],
    #      "Sortie :", np.round(A[-1], 2),
    #      "Cible :", test[i, NOMBRE_ENTREES:2*NOMBRE_ENTREES])

    # bonne réponse si la plus grande sortie du réseau est au même endroit que le 1 de la cible
    sortie = list(A[-1])
    cible = list(test[i, NOMBRE_ENTREES:2*NOMBRE_ENTREES])
    if sortie.index(max(sortie)) == cible.index(1):
        bonnes_reponses += 1

print("Pourcentage de bonnes réponses :", bonnes_reponses * 100 / len(test), "%")
