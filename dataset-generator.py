import csv
import itertools


NOMBRE_ENTREES = 10

def calculer_sortie(liste):
    if liste.count(1) <= 1:
        sol = [0] * NOMBRE_ENTREES
        sol[0] = 1
        return sol  # Cas limite : aucun 1 dans la liste


    taille = len(liste)
    # Index du premier 1
    premier_index = liste.index(1)
    # Index du dernier 1
    dernier_index = taille - 1 - liste[::-1].index(1)

    x = taille - premier_index
    y = taille - dernier_index

    sol = [0] * NOMBRE_ENTREES
    sol[x-y] = 1

    return sol


# Génération des 256 combinaisons possibles de taille 8
dataset = []
for comb in itertools.product([0, 1], repeat=NOMBRE_ENTREES):
    entree = list(comb)
    sortie = calculer_sortie(entree)
    dataset.append((entree, sortie))

# Exportation en fichier CSV
with open("dataset.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["entree", "sortie"])
    for entree, sortie in dataset:
        writer.writerow([entree, sortie])

print(f"Jeu de données généré avec succès : {len(dataset)} lignes.")