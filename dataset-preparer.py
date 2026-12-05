import pandas as pd 

dataset = pd.read_csv("./dataset.csv")

# Mélange les données 
dataset_melange = dataset.sample(frac=1, random_state=42).reset_index(drop=True)


# Fonction qui prend en paramètre le pourcentage de données que l'on veut utiliser pour l'entrainement et renvoie le nombre de ligne qu'il faut pour cela 
def training_data_(pourcentage_de_donnee_entrainement_souhaite):
    pourcentage_donnee_entrainement = pourcentage_de_donnee_entrainement_souhaite * len(dataset_melange) // 100
    return dataset_melange.head(pourcentage_donnee_entrainement)


# Mets les données dans deux fichier csv différent 
# Le premier prend le pourcentage de données d'entrainement qui a été entré en paramètre
# Le deuxième pren le reste (ce sont les données qui serviront de test)
def pars_data(pourcentage_de_donnee_entrainement_souhaite):
    training_data = training_data_(pourcentage_de_donnee_entrainement_souhaite)
    test_data = dataset_melange.tail(len(dataset_melange) - len(training_data))
    training_data.to_csv("./training_data.csv", index=False)
    test_data.to_csv("./test_data.csv", index=False)

pars_data(70)

