import numpy as np

dataset = np.loadtxt("./dataset.csv", delimiter=",")

# Mélange les données
np.random.seed(42)
dataset_melange = np.random.permutation(dataset)


# Fonction qui prend en paramètre le pourcentage de données que l'on veut utiliser pour l'entrainement et renvoie le nombre de ligne qu'il faut pour cela 
def training_data_(pourcentage_de_donnee_entrainement_souhaite):
    pourcentage_donnee_entrainement = pourcentage_de_donnee_entrainement_souhaite * len(dataset_melange) // 100
    return dataset_melange[:pourcentage_donnee_entrainement]


# Mets les données dans deux fichier csv différent 
# Le premier prend le pourcentage de données d'entrainement qui a été entré en paramètre
# Le deuxième pren le reste (ce sont les données qui serviront de test)
def pars_data(pourcentage_de_donnee_entrainement_souhaite):
    training_data = training_data_(pourcentage_de_donnee_entrainement_souhaite)
    test_data = dataset_melange[len(training_data):]
    np.savetxt("./training_data.csv", training_data, delimiter=",", fmt="%d")
    np.savetxt("./test_data.csv", test_data, delimiter=",", fmt="%d")

pars_data(50)

