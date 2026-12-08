from reseau import Reseau
import numpy as np
import retropropagation as rp
import random 
import time
import math

NOMBRE_ENTREES = 10
PAS_DEPART = 5
ERREUR_CIBLE = 0.00001  # on s'arrête quand l'erreur passe sous cette valeur
MAX_TOURS = 1000     # nombre maximum de tours d'entraînement par réseau
NB_EXEMPLES = 10          # nombre d'exemples affichés à la fin
AFFICHER_POIDS = False  


"""Indique la disposition des reseaux"""
RESEAUX = [[8], [20], [10, 10], [16, 16], [12, 12, 12]]


def charger(fichier):
    """Charge un fichier CSV et sépare les entrées des cibles.

    Args:
        fichier (str): chemin du fichier CSV.

    Returns:
        tuple: (X, Y), entrées et cibles (1 ligne = 1 exemple).
    """
    donnees = np.loadtxt(fichier, delimiter=",")
    return donnees[:, :NOMBRE_ENTREES], donnees[:, NOMBRE_ENTREES:2*NOMBRE_ENTREES]


"""
Initialisation des Poids :
Pour la 1er couche on fait en fonction de la taille des données d'entrée.
(le nombre de poids pour un neurone correspond aux nombres de neurones de la couche précédente)
"""
def creer_reseau(couches):
    """Crée des poids au hasard entre -1 et 1 et des biais à 0.

    Args:
        couches (list[int]): nombre de neurones de chaque couche (l'entrée n'est pas comptée).

    Returns:
        tuple: (W, B), avec W[couche][neurone][poids] et B[couche][neurone].
    """
    W = []
    B = []
    size = NOMBRE_ENTREES  # nombre de neurones de la couche d'avant
    for nb_neurones in couches:
        W_couche = []
        B_couche = []
        for _ in range(nb_neurones):
            W_neuronne = []
            for _ in range(size):
                W_neuronne.append(random.randint(-10, 10) / 10)
            W_couche.append(W_neuronne)
            B_couche.append(0)
        size = nb_neurones
        W.append(W_couche)
        B.append(B_couche)
    return W, B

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


def entrainer(W, B, X, Y, nom):
    """Entraîne le réseau par descente de gradient.

    On s'arrête quand l'erreur est assez petite, après MAX_TOURS ou avec Ctrl+C.
    Si l'erreur augmente, on revient en arrière avec un pas plus petit.

    Args:
        W (list): poids de chaque couche.
        B (list): biais de chaque couche.
        X (np.ndarray): entrées d'entraînement.
        Y (np.ndarray): cibles d'entraînement.
        nom (str): nom du réseau, pour l'affichage.

    Returns:
        tuple: (W, B, tours, interrompu), interrompu vaut True si on a fait Ctrl+C.
    """
    pas = PAS_DEPART
    tours = 0
    erreur_precedente = 1000 * 1000
    interrompu = False
    print(f"Entrainement du réseau : {nom}")

    try:
        while tours < MAX_TOURS:
            # Sortie du réseau pour tous les exemples (A[-1], 1 ligne = 1 exemple)
            reseau = Reseau(W, B)
            A = [reseau.calcul_A(x) for x in X]            # A[i] = couches de l'exemple i
            sorties = np.array([a[-1] for a in A])

            erreur = rp.error_function(Y, sorties)

            if erreur < ERREUR_CIBLE:
                break

            # L'erreur a augmenté : on revient en arrière avec un pas plus petit
            if erreur > erreur_precedente:
                W = list(W_avant)
                B = list(B_avant)
                pas = pas * 0.75
                continue

            # On garde les poids actuels pour pouvoir revenir en arrière
            erreur_precedente = erreur
            W_avant = list(W)
            B_avant = list(B)

            # Un pas de descente de gradient
            W, B = rp.retropagation(A, Y, W, B, pas)

            tours += 1
            nbr_chiffres = math.log10(MAX_TOURS) - 1
            affiche_tour = 10**nbr_chiffres *5
            
            if tours % affiche_tour == 0:
                print(f"tour {tours} | erreur {erreur:.4f} | pas {pas}", end="\n")

    except KeyboardInterrupt:
        interrompu = True

    return W, B, tours, interrompu


def evaluer(W, B, X, Y):
    """Fait passer les exemples dans le réseau et compare avec les cibles.

    Args:
        W (list): poids de chaque couche.
        B (list): biais de chaque couche.
        X (np.ndarray): entrées.
        Y (np.ndarray): cibles.

    Returns:
        tuple: (erreur, pourcentage de bonnes réponses, positions prédites).
    """
    reseau = Reseau(W, B)
    sortie = np.array([reseau.calcul_A(x)[-1] for x in X])
    erreur = rp.error_function(Y, sortie)
    bonnes_reponses = 0
    for i in range(len(sortie)):
        if np.argmax(sortie[i]) == np.argmax(Y[i]):
            bonnes_reponses += 1
    pourcentage = bonnes_reponses * 100 / len(sortie)
    return erreur, pourcentage, sortie


def afficher_poids(nom, W, B):
    """Affiche les poids et les biais d'un réseau.

    Args:
        nom (str): nom du réseau.
        W (list): poids de chaque couche.
        B (list): biais de chaque couche.
    """
    print(f"\nPoids de {nom} :")
    for w in W:
        print(np.round(w, 2))
    print(f"\nBiais de {nom} :")
    for b in B:
        print(np.round(b, 2))


def afficher_exemples(resultat, X, Y, nombre):
    """Affiche quelques exemples avec l'entrée, la position attendue et la position prédite.

    Args:
        resultat (dict): résultat du réseau à utiliser.
        X (np.ndarray): entrées.
        Y (np.ndarray): cibles.
        nombre (int): nombre d'exemples à afficher.
    """
    _, _, sortie = evaluer(resultat["W"], resultat["B"], X[:nombre], Y[:nombre])
    print()
    print("-"*50)
    print()
    print(f"Meilleur réseau : {resultat['nom']} avec {resultat['test']:.2f} % de réussite")

    print(f"\n{nombre} exemples avec le réseau {resultat['nom']} :")
    for i in range(nombre):
        position = np.argmax(sortie[i])
        cible = np.argmax(Y[i])
        verdict = "Correct" if position == cible else "Incorrect"

        entree = "".join(str(int(b)) for b in X[i])
        print(f"entrée {entree} | cible {cible} | prédiction {position}, {verdict}")


def choisit_meilleur_reseau(resultats):
    meilleur = resultats[0]
    for r in resultats:
        if r["test"] > meilleur["test"]:
            meilleur = r
    return meilleur

def main():
    X_train, Y_train = charger("training_data.csv")
    X_test, Y_test = charger("test_data.csv")
    
    resultats = []
    for cachees in RESEAUX:
        couches = cachees + [NOMBRE_ENTREES]
        nom = "-".join(str(n) for n in [NOMBRE_ENTREES] + couches)

        W, B = creer_reseau(couches)
        debut = time.time()
        W, B, tours, interrompu = entrainer(W, B, X_train, Y_train, nom)
        temps = time.time() - debut

        erreur, reussite_train, _ = evaluer(W, B, X_train, Y_train)
        _, reussite_test, predictions = evaluer(W, B, X_test, Y_test)

        resultats.append({"nom": nom, "W": W, "B": B, "tours": tours, "erreur": erreur,
                          "train": reussite_train, "test": reussite_test,
                          "temps": temps, "interrompu": interrompu})

        print(f"  terminé en {temps:.3f} s")
        print(f"  réussite entraînement : {reussite_train:.2f} %")
        print(f"  réussite test         : {reussite_test:.2f} %")
        print()

        if AFFICHER_POIDS:
            afficher_poids(nom, W, B)



        # Ctrl+C : on n'entraîne pas les réseaux suivants
        if interrompu:
            break

    meilleur = choisit_meilleur_reseau(resultats)
    
    afficher_exemples(meilleur, X_test, Y_test, NB_EXEMPLES)


if __name__ == "__main__":
    main()
