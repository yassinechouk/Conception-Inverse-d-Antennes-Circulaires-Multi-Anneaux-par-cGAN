# **README - Projet cGAN  pour Conception d'Antennes**



#### **Description du Projet**



Ce projet implémente un cGAN (Conditional Generative Adversarial Network)  pour résoudre le problème inverse de conception d'antennes circulaires multi-anneaux. Le modèle prédit la configuration géométrique (nombre d'éléments par anneau) à partir du diagramme de rayonnement électromagnétique.



**Innovation clé** : Fusion multimodale de 3 sources d'information :

\- 🖼️ \*\*Image polaire\*\* du diagramme (128×128 pixels)

\- 🔢 \*\*50 features physiques\*\* (HPBW, SLL, directivité, FFT, etc.)

\- 🎲 \*\*Vecteur de bruit\*\* stochastique (gestion de l'ambiguïté)



**Performance** : 92.87% accuracy



#### **Structure du Projet**

cGAN/

│

├── 📂 data/                    # Données d'entraînement/validation/test

│   ├── dataset.pt              # Dataset complet (100K échantillons)

│   ├── dataset\_images.npy      # Images seules (format NumPy)

│   ├── dataset\_labels.npy      # Labels seuls

│   ├── dataset\_physics.npy     # Features physiques seules

│   ├── dataset\_info.json       # Métadonnées du dataset

│   ├── train.pt                # Train set (80K échantillons)

│   ├── val.pt                  # Validation set (10K)

│   └── test.pt                 # Test set (10K)

│

├── 📂 images/                  # Images d'exemple (1000 premières)

│   ├── sample\_000000.png       # Diagramme polaire échantillon 0

│   ├── sample\_000001.png       # Diagramme polaire échantillon 1

│   └── ...

│

├── 📂 output/                  # Modèles entraînés et historiques

│   ├── best\_model\_hybrid.pt    # Meilleur modèle (checkpoint complet)

│

├── 📂 test\_results/            # Résultats de test détaillés

│   ├── test\_report.json        # Rapport JSON complet (métriques)

│   ├── confusion\_matrices.png  # 5 matrices de confusion (une/anneau)

│   └── performance\_summary.png # Résumé visuel de performance

│

├── 📂 manual\_tests/            # Résultats des tests manuels interactifs

│   ├── manual\_test\_001.png     # Test manuel #1 (comparaison vrai vs prédit)

│   ├── manual\_test\_002.png     # Test manuel #2

│   └── ...

│

├── 📄 dataset.py               # Génération du dataset (100K échantillons)

├── 📄 split.py                 # Split train/val/test (80/10/10)

├── 📄 train.py                 # Entraînement du cGAN

├── 📄 test.py                  # Test automatisé (10K échantillons)

├── 📄 testmanual.py            # Test interactif (saisie utilisateur)

│

└── 📄 README.TXT               # Ce fichier





#### **Guide d'Utilisation Rapide**



 	**Installation des Dépendances**

 		bash / pip install torch torchvision numpy scipy matplotlib seaborn scikit-learn Pillow tqdm



**Pipeline Complet (De Zéro)**

bash

\# 1. Générer le dataset (100K échantillons)

python dataset.py



\# 2. Split train/val/test (80/10/10)

python split.py



\# 3. Entraîner le modèle (4-8h sur GPU)

python train.py



\# 4. Tester le modèle (10K échantillons)

python test.py



\# 5. Test interactif (optionnel)

python testmanual.py

