import random
import time

import numpy as np

from reseau import Reseau
import retropropagation as rp

NOMBRE_ENTREES = 12
PAS_DEPART = 5
ERREUR_CIBLE = 0.0000001  # on s'arrête quand l'erreur passe sous cette valeur
MAX_TOURS = 20000         # nombre maximum de tours d'entraînement par réseau
GRAINE = 42               # None pour avoir des poids différents à chaque lancement
NB_EXEMPLES = 10          # nombre d'exemples affichés à la fin
AFFICHER_POIDS = False    # True pour afficher les poids et biais de chaque réseau

# Réseaux à comparer : neurones des couches cachées (la couche de sortie est ajoutée toute seule)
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

    try:
        while tours < MAX_TOURS:
            # Sortie du réseau pour tous les exemples (A[-1], 1 ligne = 1 exemple)
            A = Reseau(W, B).calcul_A(X)

            erreur = rp.error_function(Y, A[-1])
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
            if tours % 100 == 0:
                print(f"{nom:<18} tour {tours:>6} | erreur {erreur:.8f} | pas {pas:.4f}", end="\r")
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
    sortie = Reseau(W, B).calcul_A(X)[-1]
    erreur = rp.error_function(Y, sortie)

    # Position du 1 prédit = neurone de sortie le plus actif
    predictions = np.argmax(sortie, axis=1)
    pourcentage = np.mean(predictions == np.argmax(Y, axis=1)) * 100
    return erreur, pourcentage, predictions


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


def afficher_tableau(resultats):
    """Affiche un tableau qui compare les réseaux.

    Args:
        resultats (list[dict]): résultat de chaque réseau.
    """
    meilleur = max(r["test"] for r in resultats)
    largeur = 74

    print("\n" + "=" * largeur)
    print(f"{'Réseau':<18}{'Tours':>8}{'Erreur':>12}{'Train':>9}{'Test':>9}{'Temps':>9}")
    print("-" * largeur)
    for r in resultats:
        note = "  <- meilleur" if r["test"] == meilleur else ""
        if r["interrompu"]:
            note += "  (interrompu)"
        print(f"{r['nom']:<18}{r['tours']:>8}{r['erreur']:>12.6f}"
              f"{r['train']:>8.1f}%{r['test']:>8.1f}%{r['temps']:>8.1f}s{note}")
    print("=" * largeur)


def afficher_exemples(resultat, X, Y, nombre):
    """Affiche quelques exemples avec l'entrée, la position prédite et la position attendue.

    Args:
        resultat (dict): résultat du réseau à utiliser.
        X (np.ndarray): entrées.
        Y (np.ndarray): cibles.
        nombre (int): nombre d'exemples à afficher.
    """
    _, _, predictions = evaluer(resultat["W"], resultat["B"], X[:nombre], Y[:nombre])
    cibles = np.argmax(Y[:nombre], axis=1)

    print(f"\n{nombre} exemples de test avec le réseau {resultat['nom']} :")
    print(f"{'X':<14}{'Prédiction':>12}{'Cible':>8}")
    for x, prediction, cible in zip(X[:nombre], predictions, cibles):
        bits = "".join(str(int(b)) for b in x)
        resultat_ok = "✓" if prediction == cible else "✗"
        print(f"{bits:<14}{prediction:>12}{cible:>8}  {resultat_ok}")


def main():
    random.seed(GRAINE)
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
        _, reussite_test, _ = evaluer(W, B, X_test, Y_test)
        resultats.append({"nom": nom, "W": W, "B": B, "tours": tours, "erreur": erreur,
                          "train": reussite_train, "test": reussite_test,
                          "temps": temps, "interrompu": interrompu})

        # Les espaces à la fin effacent la ligne de progression
        print(f"{nom:<18} terminé en {temps:.1f} s" + " " * 40)
        if AFFICHER_POIDS:
            afficher_poids(nom, W, B)

        # Ctrl+C : on n'entraîne pas les réseaux suivants
        if interrompu:
            break

    afficher_tableau(resultats)
    meilleur = max(resultats, key=lambda r: r["test"])
    afficher_exemples(meilleur, X_test, Y_test, NB_EXEMPLES)


if __name__ == "__main__":
    main()