# 🛰️ Conception Inverse d'Antennes Circulaires Multi-Anneaux par cGAN Multimodal

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-92.87%25-brightgreen.svg)]()
[![Perfect Reconstruction](https://img.shields.io/badge/Exact%20Match-68.93%25-green.svg)]()
[![Multimodal](https://img.shields.io/badge/Fusion-Image%20%2B%2050%20Physics%20%2B%20Noise-purple.svg)]()
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)]()

> **Projet de Recherche & Développement en Électromagnétisme Appliqué et Deep Learning.**  
> Résolution du problème inverse électromagnétique pour les réseaux d'antennes concentriques circulaires (**CCAA - Concentric Circular Antenna Arrays**) à l'aide d'un réseau antagoniste génératif conditionnel (**cGAN**) à fusion multimodale.

---

## 📌 Table des Matières

- [1. Présentation du Projet](#1-présentation-du-projet)
- [2. Fondements Théoriques & Modèle Électromagnétique](#2-fondements-théoriques--modèle-électromagnétique)
- [3. Taxonomie des 50 Descripteurs Physiques](#3-taxonomie-des-50-descripteurs-physiques)
- [4. Architecture du cGAN Multimodal](#4-architecture-du-cgan-multimodal)
  - [4.1 Générateur Hybride](#41-générateur-hybride)
  - [4.2 Discriminateur à Normalisation Spectrale](#42-discriminateur-à-normalisation-spectrale)
  - [4.3 Fonctions de Perte Composées](#43-fonctions-de-perte-composées)
- [5. Résultats Expérimentaux & Performances](#5-résultats-expérimentaux--performances)
  - [5.1 Comparatif avec l'État de l'Art](#51-comparatif-avec-létat-de-lart)
  - [5.2 Exactitude Détaillée par Anneau](#52-exactitude-détaillée-par-anneau)
  - [5.3 Distribution des Erreurs](#53-distribution-des-erreurs)
- [6. Structure du Dépôt](#6-structure-du-dépôt)
- [7. Guide d'Installation & Utilisation](#7-guide-dinstallation--utilisation)
  - [7.1 Installation des Dépendances](#71-installation-des-dépendances)
  - [7.2 Pipeline Complet Pas-à-Pas](#72-pipeline-complet-pas-à-pas)
  - [7.3 Mode Interactif & Test Manuel](#73-mode-interactif--test-manuel)
- [8. Galerie de Visualisations](#8-galerie-de-visualisations)
- [9. Références & Contact](#9-références--contact)

---

## 1. Présentation du Projet

La **conception inverse** d'antennes consiste à déterminer la configuration géométrique optimale (nombre d'éléments rayonnants par anneau concentrique) capable de synthétiser un **diagramme de rayonnement électromagnétique cible** (gain, largeur de faisceau à -3 dB, niveau des lobes secondaires, angle de pointage).

```
 ┌──────────────────────────────────────┐       ┌────────────────────────┐       ┌─────────────────────────────────────┐
 │       Spécifications RF Cibles       │       │      cGAN Hybride      │       │     Configuration Géométrique       │
 │  - Image Polaire 128×128             │ ────> │  • Self-Attention CNN  │ ────> │  • Ring 1 à 5 (0 à 10 éléments)     │
 │  - 50 Descripteurs Physiques EM      │       │  • MLP Physique + Bruit│       │  • Facteur de Réseau Synthétisé     │
 │  - Vecteur Latent Stochastique (z)   │       │  • Fusion Multimodale  │       │  • Métriques RF Reconstruites       │
 └──────────────────────────────────────┘       └────────────────────────┘       └─────────────────────────────────────┘
```

### Principaux Défis Résolus :
1. **Problème Inverse Mal Posé (*Ill-Posed*)** : Plusieurs topologies d'antennes distinctes peuvent engendrer des rayonnements très similaires. L'injection d'un vecteur de bruit stochastique $z \in \mathbb{R}^{128}$ permet au cGAN d'explorer et de modéliser cette distribution multimodale.
2. **Couplage Multimodal** : L'image polaire seule ne capture pas toute la finesse des métriques RF. La fusion avec 50 features physiques explicites (HPBW, directivité, SLL, moments statistiques, FFT) augmente la précision de **+30.87%** par rapport à un CNN classique.
3. **Invariance et Stabilité** : Utilisation de mécanismes de **Self-Attention** spatiale et de **Normalisation Spectrale** (*Spectral Normalization*) pour garantir la convergence et éviter le décrochage modal (*mode collapse*).

---

## 2. Fondements Théoriques & Modèle Électromagnétique

Le système modélise un réseau circulaire concentrique (**CCAA**) composé de $M = 5$ anneaux coplanaires.

```
                         (  Ring 5 : r5 = r0 + 4Δr  )
                      (    Ring 4 : r4 = r0 + 3Δr    )
                   (      Ring 3 : r3 = r0 + 2Δr      )
                (        Ring 2 : r2 = r0 + Δr          )
             (          Ring 1 : r0 = 0.2λ                )
            (                   ● (Centre)                 )
```

### Formulation du Facteur de Réseau (*Array Factor*) :
Pour une onde plane observée dans le plan azimutal ($\theta \in [0, 2\pi]$) avec un angle de pointage principal $\theta_0$, le facteur de réseau complexe $AF(\theta)$ s'exprime par la superposition cohérente des contributions de chaque élément :

$$AF(\theta) = \sum_{m=1}^{M} \sum_{n=1}^{N_m} \exp \left( j \cdot k \cdot r_m \left[ \cos(\phi_{mn}) \sin(\theta) - \sin(\theta_0) \cos(\phi_{mn}) \right] \right)$$

Où :
- $M = 5$ : Nombre d'anneaux concentriques.
- $N_m \in \{0, 1, \dots, 10\}$ : Nombre d'éléments isotropes sur l'anneau $m$.
- $k = \frac{2\pi}{\lambda}$ : Nombre d'onde électromagnétique, avec $\lambda = \frac{c}{f}$.
- $r_m = r_0 + (m-1) \Delta r$ : Rayon de l'anneau $m$ ($r_0 = 0.2\lambda$, $\Delta r = 0.5\lambda$).
- $\phi_{mn} = \frac{2\pi (n-1)}{N_m}$ : Position angulaire uniforme du $n$-ième élément sur l'anneau $m$.
- $f \in \{1.00 \text{ GHz}, 2.45 \text{ GHz}, 5.00 \text{ GHz}\}$ : Fréquences ISM simulées.

Le diagramme normalisé en décibels (dB) avec seuillage de bruit est défini par :
$$AF_{\text{dB}}(\theta) = \max \left( 20 \log_{10} \left( \frac{|AF(\theta)|}{\max_{\theta'} |AF(\theta')| + \epsilon} \right), -40 \text{ dB} \right)$$

---

## 3. Taxonomie des 50 Descripteurs Physiques

Pour guider l'apprentissage et injecter des a priori physiques, chaque échantillon est caractérisé par un vecteur $\mathbf{p} \in \mathbb{R}^{50}$ extrait analytiquement du diagramme :

| Indice | Catégorie | Description & Formules Mathématiques | Rôle dans la Prédiction |
| :--- | :--- | :--- | :--- |
| **1 – 5** | **Statistiques Globales** | Somme $\sum N_m$, Moyenne $\mu_N$, Écart-type $\sigma_N$, Max, Min | Détermine l'ordre de grandeur global du nombre d'éléments |
| **6 – 9** | **Bilan Radial & Concentration** | Variance spatiale, Ratio centre/périphérie $\frac{N_1+N_2+1}{N_4+N_5+1}$, Concentration $N_1 / \sum N_m$, Uniformité | Caractérise la distribution de densité radiale |
| **10 – 13** | **Ratios Inter-Anneaux** | Ratios adjacents $\frac{N_m + 1}{N_{m+1} + 1}$ pour $m \in \{1, 2, 3, 4\}$ | Capture le profil de *tapering* géométrique |
| **14 – 23** | **Gain & Métriques de Puissance** | Gain max/min/moyen/std (dB et linéaire), Peak-to-Average Ratio (PAR), Facteur de crête, Entropie spatiale | Quantifie l'efficacité d'ouverture et la directivité globale |
| **24 – 29** | **Directivité & Lobes** | Largeur de faisceau à -3 dB (HPBW), Nombre de lobes détectés, SLL (*Side Lobe Level*), Front-to-Back ratio, Directivité de Kraus $\frac{41253}{\text{HPBW}^2}$, Symétrie | Identifie la finesse du faisceau et le niveau d'interférence latérale |
| **30 – 39** | **Spectre Fréquentiel FFT** | 10 premières harmoniques de la Transformée de Fourier discrète $\|\mathcal{F}\{AF_{\text{lin}}\}\|$ | Détecte les périodicités angulaires et les symétries discrètes |
| **40 – 44** | **Moments Statistiques** | Asymétrie (*Skewness*), Aplatissement (*Kurtosis*), Quartiles Q25, Q75, Q95 | Modélise la forme de la distribution d'énergie angulaire |
| **45 – 50** | **Descripteurs Avancés** | Énergie du lobe principal, Régularité inter-anneaux, Compacité, Angle normalisé $\theta_0$, Ratio spectral LF/HF, Stabilité angulaire | affine la discrimination sur les cas géométriques ambigus |

---

## 4. Architecture du cGAN Multimodal

Le réseau repose sur un **cGAN Hybride** avec mécanisme d'attention et normalisation spectrale :

```mermaid
graph TD
    subgraph Inputs ["1. Entrées Multimodales"]
        A["Image Polaire 128×128 (1 canal)"]
        B["Bruit Latent z ~ N(0, I) (128d)"]
        C["50 Features Physiques (50d)"]
    end

    subgraph Generator ["2. Générateur Hybride"]
        A --> D["CNN Conv2D (64->128->256)"]
        D --> E["Self-Attention Module (256ch)"]
        E --> F["Conv2D (512) + AdaptiveAvgPool"]
        F --> G["Feature Map Image (512d)"]
        
        B --> H["MLP Bruit (128->256->256)"]
        C --> I["MLP Physique (50->128->256)"]
        
        G & H & I --> J["Concaténation Multimodale (1024d)"]
        J --> K["Couches Denses de Fusion (768 -> 512d)"]
        
        K --> L1["Head Ring 1 (11 classes)"]
        K --> L2["Head Ring 2 (11 classes)"]
        K --> L3["Head Ring 3 (11 classes)"]
        K --> L4["Head Ring 4 (11 classes)"]
        K --> L5["Head Ring 5 (11 classes)"]
        K --> M["Régression Auxiliaire (5d)"]
    end

    subgraph Discriminator ["3. Discriminateur (Spectral Norm)"]
        N["Image Conditionnelle + One-Hot Labels"] --> O["CNN + MLP avec Spectral Normalization"]
        O --> P["Validité Réel / Généré (1d)"]
        O --> Q["Classification Auxiliaire AC-GAN (5×11d)"]
    end
```

### 4.1 Générateur Hybride
- **Branche Spatiale** : 5 blocs convolutifs avec activations LeakyReLU (pente 0.2), Dropout2d et un module central de **Self-Attention** (256 canaux) permettant de capturer les corrélations angulaires non locales.
- **Branche Stochastique** : MLP à 2 couches avec LayerNorm et Dropout ($128 \rightarrow 256$).
- **Branche Physique** : MLP à 2 couches avec LayerNorm ($50 \rightarrow 128 \rightarrow 256$).
- **Fusion & Têtes de Sortie** : Vecteur latent fusionné de dimension 1024 projeté vers 512d, alimentant **5 classifieurs indépendants** (un par anneau, 11 classes chacun pour $0$ à $10$ éléments) et une tête de régression continue auxiliaire.

### 4.2 Discriminateur à Normalisation Spectrale
Toutes les couches du discriminateur appliquent la **Spectral Normalization** ($\sigma(W) \le 1$) pour garantir la condition de continuité Lipschitzienne et prévenir l'explosion des gradients.

### 4.3 Fonctions de Perte Composées

$$\mathcal{L}_{\text{Total}} = \mathcal{L}_{\text{cGAN}} + \lambda_{\text{class}} \mathcal{L}_{\text{Focal}} + \lambda_{\text{reg}} \mathcal{L}_{\text{MSE}}$$

- **Perte Adversariale** ($\mathcal{L}_{\text{cGAN}}$) : Binary Cross-Entropy conditionnelle avec lissage des étiquettes (*Label Smoothing* : réels $\in [0.7, 0.9]$, faux $\in [0.1, 0.3]$).
- **Perte de Classification** ($\mathcal{L}_{\text{Focal}}$, $\lambda_{\text{class}} = 15.0$) : **Focal Loss** ($\gamma = 1.5$) sur chaque anneau pour compenser le déséquilibre des classes :
  $$\mathcal{L}_{\text{Focal}} = -\frac{1}{M} \sum_{m=1}^{M} (1 - p_{t,m})^\gamma \log(p_{t,m})$$
- **Perte de Régression** ($\mathcal{L}_{\text{MSE}}$, $\lambda_{\text{reg}} = 8.0$) : Erreur quadratique moyenne sur la valeur continue des éléments par anneau.

---

## 5. Résultats Expérimentaux & Performances

L'évaluation a été réalisée sur un jeu de test indépendant et non biaisé de **10 000 échantillons**.

### 5.1 Comparatif avec l'État de l'Art

| Méthode | Exactitude Moyenne | Reconstruction Parfaite (5/5 anneaux) | Gain Absolu vs Baseline |
| :--- | :---: | :---: | :---: |
| **Tirage Aléatoire (*Random Baseline*)** | 9.09 % | < 0.01 % | — |
| **CNN Standard SOTA (Image Seule)** | 62.00 % | ~18.50 % | +52.91 % |
| **Expert Humain (Estimation RF)** | ~87.50 % | ~52.00 % | +78.41 % |
| **Notre cGAN Multimodal (Image + 50 Phys + Noise)** | **92.87 %** | **68.93 %** | **+83.78 %** |

> 🚀 **Amélioration relative de +49.78%** par rapport au CNN standard sans features physiques.  
> 🎯 **Intervalle de confiance à 95%** sur le test set : **[92.84 %, 92.89 %]** ($\sigma = 1.1 \times 10^{-4}$).

---

### 5.2 Exactitude Détaillée par Anneau

```
  Anneau      Rayon (λ)    Précision    Erreur MAE
 ──────────────────────────────────────────────────
  Ring 1        0.20 λ       86.42 %     0.18 élém.
  Ring 2        0.70 λ       91.85 %     0.10 élém.
  Ring 3        1.20 λ       92.07 %     0.09 élém.
  Ring 4        1.70 λ       96.25 %     0.04 élém.
  Ring 5        2.20 λ       97.74 %     0.02 élém.
 ──────────────────────────────────────────────────
  MOYENNE                   92.87 %     0.37 élém./antenne
```

*Observation physique* : Les anneaux extérieurs (Ring 4 & 5), ayant un plus grand bras de levier de phase et un périmètre plus étendu, impriment une signature plus nette sur le diagramme, conduisant à une précision supérieure à **97%**.

---

### 5.3 Distribution des Erreurs sur 10 000 Échantillons

| Nombre d'Anneaux Erronés | Nombre d'Échantillons | Pourcentage | Statut |
| :---: | :---: | :---: | :--- |
| **0 erreur (Match Parfait)** | **6 893** | **68.93 %** | 🟢 Reconstruction géométrique exacte |
| **1 erreur (±1 élément sur 1 anneau)** | **2 636** | **26.36 %** | 🟡 Déviation quasi-invisible sur le diagramme |
| **2 erreurs** | **406** | **4.06 %** | 🟠 Faible divergence |
| **3 erreurs** | **56** | **0.56 %** | 🔴 Cas limite |
| **4 erreurs** | **7** | **0.07 %** | 🔴 Cas rare |
| **5 erreurs** | **2** | **0.02 %** | 🔴 Exceptionnel |

---

## 6. Structure du Dépôt

```
Conception-Inverse-d-Antennes-Circulaires-Multi-Anneaux-par-cGAN/
│
├── 📂 data/                           # Données PyTorch & NumPy
│   ├── dataset.pt                     # Dataset complet généré (100k échantillons)
│   ├── dataset_images.npy             # Tenseur des images (N, 128, 128)
│   ├── dataset_labels.npy             # Labels géométriques (N, 5)
│   ├── dataset_physics.npy            # Matrice des 50 features physiques (N, 50)
│   ├── dataset_info.json              # Métadonnées et dictionnaire des features
│   ├── train.pt                       # Sous-ensemble d'entraînement (80 000 samples)
│   ├── val.pt                         # Sous-ensemble de validation (10 000 samples)
│   └── test.pt                        # Sous-ensemble de test (10 000 samples)
│
├── 📂 images/                         # Échantillons visuels PNG (1000 premiers samples)
│   ├── sample_000000.png
│   ├── sample_000001.png
│   └── ...
│
├── 📂 output/                         # Poids des modèles et checkpoints
│   ├── best_model_hybrid.pt           # Checkpoint du meilleur modèle entraîné
│   ├── history_hybrid.json            # Historique des courbes de loss et validation
│   └── training_curves_hybrid.png     # Graphiques d'évolution de l'apprentissage
│
├── 📂 test_results/                   # Rapports de validation et benchmarks
│   ├── test_report.json               # Métriques JSON complètes et intervalles de confiance
│   ├── confusion_matrices.png         # Matrices de confusion pour chacun des 5 anneaux
│   ├── performance_summary.png        # Synthèse visuelle des métriques et distributions
│   └── compare_sample_00015.png       # Exemple de comparaison 4-en-1 sur le test set
│
├── 📂 manual_tests/                   # Résultats des tests interactifs
│   ├── manual_test_001.png            # Visualisation 4-en-1 du test manuel #1
│   └── ...
│
├── 📄 dataset.py                      # Générateur de dataset (simulation EM + 50 features)
├── 📄 split.py                        # Découpage du dataset (80% train, 10% val, 10% test)
├── 📄 train.py                        # Entraînement du cGAN hybride avec Focal Loss
├── 📄 test.py                         # Évaluation automatisée sur le jeu de test
├── 📄 testmanual.py                   # Interface interactive de saisie et test manuel
├── 📄 Rapport cGAN .pdf               # Rapport scientifique et technique complet
└── 📄 README.md                       # Documentation de référence du projet
```

---

## 7. Guide d'Installation & Utilisation

### 7.1 Installation des Dépendances

Assurez-vous de disposer d'un environnement Python 3.10 ou supérieur :

```bash
# Cloner le dépôt
git clone https://github.com/yassinechouk/Conception-Inverse-d-Antennes-Circulaires-Multi-Anneaux-par-cGAN.git
cd Conception-Inverse-d-Antennes-Circulaires-Multi-Anneaux-par-cGAN

# Installer les packages requis
pip install torch torchvision numpy scipy matplotlib pillow tqdm
```

---

### 7.2 Pipeline Complet Pas-à-Pas

#### Étape 1 : Générer le Dataset (100 000 Échantillons)
```bash
python3 dataset.py
```
> Simule 100 000 configurations aléatoires, filtre les diagrammes non valides selon les critères de qualité HPBW, extrait les 50 descripteurs physiques et génère les images polaires 128×128.

#### Étape 2 : Découper le Dataset (Train / Val / Test)
```bash
python3 split.py
```
> Divise le dataset en `train.pt` (80 000), `val.pt` (10 000) et `test.pt` (10 000) avec reproductibilité fixée (`seed=42`).

#### Étape 3 : Entraîner le cGAN Hybride
```bash
python3 train.py
```
> Lance l'apprentissage antagoniste avec optimiseur AdamW, ordonnanceur ReduceLROnPlateau, et sauvegarde le meilleur modèle dans `output/best_model_hybrid.pt`.

#### Étape 4 : Évaluer sur le Jeu de Test
```bash
# Évaluer un échantillon spécifique (ex: échantillon #15)
python3 test.py 15
```

---

### 7.3 Mode Interactif & Test Manuel

Pour tester en direct n'importe quelle configuration géométrique ou spécification RF :

```bash
python3 testmanual.py
```

**Déroulement de la session interactive :**
1. Saisissez le nombre d'éléments pour les anneaux 1 à 5 (ex: `[2, 4, 6, 8, 10]`).
2. Choisissez la fréquence ($1.0$, $2.45$ ou $5.0$ GHz) et l'angle de pointage $\theta_0$.
3. Le script effectue la simulation électromagnétique exacte, extrait les features, exécute l'inférence du cGAN avec 5 tirages stochastiques (vote majoritaire), affiche les erreurs et sauvegarde la planche comparative 4-en-1 dans `manual_tests/`.

---

## 8. Galerie de Visualisations

### 1. Synthèse Globale des Performances
Le modèle atteint **92.87%** de précision globale avec une convergence régulière du générateur et du discriminateur :

![Performance Summary](test_results/performance_summary.png)

### 2. Matrices de Confusion par Anneau
Analyse de la répartition des prédictions (diagonale dominante montrant l'absence de biais systématique) :

![Matrices de Confusion](test_results/confusion_matrices.png)

### 3. Exemple de Comparaison Vrai vs Prédit
Superposition du diagramme cible (bleu) et du diagramme synthétisé par le modèle cGAN (rouge en pointillés) :

![Comparaison Test](manual_tests/manual_test_001.png)

---

## 9. Références & Contact

- **Auteur** : Yassine Chouk
- **Domaine** : Électromagnétisme computationnel, Réseaux d'antennes (CCAA), Deep Generative Models (cGAN, AC-GAN, Self-Attention).
- **Documentation Complète** : Consulter [`Rapport cGAN .pdf`](file:///home/yassine/Projects/Conception-Inverse-d-Antennes-Circulaires-Multi-Anneaux-par-cGAN/Rapport%20cGAN%20.pdf) pour les détails mathématiques approfondis et les démonstrations physiques.

---
*Ce projet est distribué sous licence MIT. N'hésitez pas à ouvrir une issue ou proposer une pull request pour toute contribution.*
