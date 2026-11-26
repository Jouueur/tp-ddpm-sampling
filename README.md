# DDPM – Échantillonnage par diffusion

TP 3.1 du cours *Introduction to Deep Generative Models* : implémentation de l'**échantillonnage d'un modèle de diffusion (DDPM)** en **PyTorch**, qui génère des sprites 16 × 16 à partir de bruit pur.

📓 Notebook : [`Brosset_TP3_1_DDPM_Sampling.ipynb`](Brosset_TP3_1_DDPM_Sampling.ipynb)

## Idée

- **Bruitage (forward)** : on ajoute du bruit gaussien à une image, petit à petit, pendant T = 500 étapes, jusqu'à obtenir du bruit pur.
- **Débruitage (reverse)** : un **U-Net** apprend à prédire le bruit présent dans l'image à l'étape t. Pour générer, on part de bruit pur et on retire le bruit prédit, étape par étape.
- À chaque étape, on **rajoute un peu de bruit neuf** : sans ça, le modèle ne garde que la moyenne et les images deviennent floues et toutes pareilles.

## Modèle

- **Planning du bruit** : linéaire, β de 1e-4 à 0.02, T = 500
- **U-Net** (`ContextUnet`) : 2 niveaux de descente / montée, skip connections, embeddings du temps t et du contexte
- Poids pré-entraînés fournis (`models/model_trained.pth`)

## Résultats

**Échantillonnage correct** (avec bruit ajouté) : sprites nets et variés (personnages, objets).

![DDPM sampling](images/ddpm_correct.png)

**Sans le bruit ajouté** : images floues qui se ressemblent toutes.

![DDPM without extra noise](images/ddpm_without_noise.png)

## Lancer le notebook

Ouvrir `Brosset_TP3_1_DDPM_Sampling.ipynb` dans [Google Colab](https://colab.research.google.com/). Il faut ajouter le fichier `diffusion_utilities.py` et le dossier `models/` fournis avec le TP.
