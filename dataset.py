#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
1_generate_dataset.py
Génération du dataset AVEC physics features 
Ce script génère un dataset complet pour l'entraînement du cGAN. 
Il crée 100,000 échantillons contenant :
- Images polaires du diagramme de rayonnement (128×128 pixels)
- 50 features physiques extraites du pattern EM
- Labels (configuration des 5 anneaux)
"""

import os
import json
import math
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
from PIL import Image as PILImage
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis
from tqdm import tqdm
import torch
import matplotlib
matplotlib.use('Agg')  # Backend sans interface graphique (pour serveur)
import matplotlib.pyplot as plt

# ============================================================================
# ✅ CONFIGURATION GLOBALE
# ============================================================================

# Chemins des dossiers (automatique depuis l'emplacement du script)
OUTPUT_DIR = Path(__file__).parent.resolve()
DATA_DIR = OUTPUT_DIR / "data"          # Données PyTorch (.pt)
IMAGES_DIR = OUTPUT_DIR / "images"      # Images PNG (optionnel, 1000 premiers)

# Créer les dossiers s'ils n'existent pas
DATA_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Paramètres du dataset
N_SAMPLES = 100000              # Nombre total d'échantillons à générer (100k)
SEED = 42                       # Seed pour reproductibilité
SAVE_PNG = True                 # Sauvegarder les 1000 premières images en PNG

# ============================================================================
# ✅ PARAMÈTRES PHYSIQUES DE L'ANTENNE
# ============================================================================

# Fréquences porteuses ISM (Industrial, Scientific, Medical)
CARRIER_FREQS = (1e9, 2.45e9, 5e9)  # 1 GHz, 2.45 GHz (WiFi), 5 GHz

# Constantes physiques
C = 3e8                         # Vitesse de la lumière (m/s)
MAX_RINGS = 5                   # Nombre d'anneaux concentriques
R0_LAMBDA = 0.2                 # Rayon initial en fonction de λ
DELTA_R_LAMBDA = 0.5            # Espacement entre anneaux en fonction de λ
MAX_ELEMENTS = 10               # Nombre maximum d'éléments par anneau
THETA_RES = 1000                # Résolution angulaire (nombre de points)

# ============================================================================
# ✅ PARAMÈTRES DE RENDU IMAGE
# ============================================================================

IMG_SIZE = 128                  # Taille de l'image (128×128 pixels)
DB_MIN = -40.0                  # Niveau minimum en dB (seuil de bruit)
DB_MAX = 0.0                    # Niveau maximum en dB (gain normalisé)

# ============================================================================
# ✅ PARAMÈTRES DE CONTRÔLE QUALITÉ
# ============================================================================

MIN_HPBW = 5.0                  # Largeur de faisceau minimum (degrés)
MAX_HPBW = 180.0                # Largeur de faisceau maximum (degrés)

# Nombre de features physiques extraites par échantillon
NUM_PHYSICS_FEATURES = 50


# ============================================================================
# ✅ FONCTION 1 : SIMULATION ÉLECTROMAGNÉTIQUE
# ============================================================================

def simulate_antenna(elements: List[int], freq: float, theta0_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule le diagramme de rayonnement d'une antenne circulaire multi-anneaux.
    
    Principe :
    - Chaque anneau contient N éléments rayonnants espacés uniformément
    - Le facteur de réseau (Array Factor) est calculé par superposition cohérente
    - Utilise la formulation complexe pour prendre en compte les phases
    
    Args:
        elements: Liste de 5 entiers (nombre d'éléments par anneau)
        freq: Fréquence porteuse en Hz
        theta0_deg: Angle de pointage principal en degrés (0-180°)
    
    Returns:
        theta: Angles d'observation (0 à 2π radians), shape (1000,)
        AF_dB: Facteur de réseau en dB, shape (1000,)
    
    Formule utilisée :
        AF = Σ exp(j·k·r·(cos(phi)·sin(theta) - sin(theta0)·cos(phi)))
    où :
        - k = 2π/λ (nombre d'onde)
        - r = rayon de l'anneau
        - phi = position angulaire de chaque élément
        - theta = angle d'observation
    """
    
    # Calcul de la longueur d'onde
    lam = C / freq
    
    # Nombre d'onde (rad/m)
    k = 2.0 * np.pi / lam
    
    # Grille angulaire d'observation (0 à 360°)
    theta = np.linspace(0.0, 2.0 * np.pi, THETA_RES, endpoint=False)
    
    # Initialisation du facteur de réseau (complexe)
    AF = np.zeros(theta.shape, dtype=np.complex128)
    
    # Conversion angle de pointage en radians
    theta0 = math.radians(theta0_deg)
    
    # Calcul des rayons des anneaux
    r0 = R0_LAMBDA * lam                    # Rayon du premier anneau
    delta_r = DELTA_R_LAMBDA * lam          # Espacement entre anneaux
    radii = [r0 + delta_r * i for i in range(MAX_RINGS)]  # Liste des 5 rayons
    
    # Boucle sur chaque anneau
    for r, n_elem in zip(radii, elements):
        n = int(n_elem)
        
        # Si l'anneau est vide, passer au suivant
        if n <= 0:
            continue
        
        # Positions angulaires des éléments (répartition uniforme)
        phis = 2.0 * np.pi * np.arange(n) / n
        
        # Calcul des contributions de phase
        # cos_diff = cos(-phi) pour chaque élément
        cos_diff = np.cos(-phis)
        sin_theta = np.sin(theta)
        
        # Terme de phase : k·r·(cos(phi)·sin(theta) - sin(theta0)·cos(phi))
        # Matrice (n_elements, n_angles)
        term = k * r * (np.outer(cos_diff, sin_theta) - np.sin(theta0) * cos_diff[:, None])
        
        # Somme cohérente des contributions de tous les éléments de l'anneau
        AF += np.sum(np.exp(1j * term), axis=0)
    
    # Conversion en amplitude absolue
    AF_abs = np.abs(AF)
    
    # Normalisation (maximum = 1)
    AF_norm = AF_abs / (AF_abs.max() + 1e-12)  # +1e-12 pour éviter division par zéro
    
    # Conversion en dB : 20·log10(amplitude_normalisée)
    AF_dB = 20.0 * np.log10(AF_norm + 1e-12)
    
    # Clipping pour éviter les valeurs extrêmes
    AF_dB = np.clip(AF_dB, DB_MIN, DB_MAX)
    
    return theta, AF_dB.astype(np.float32)


# ============================================================================
# ✅ FONCTION 2 : CONTRÔLE QUALITÉ
# ============================================================================

def check_quality(elements: List[int], theta: np.ndarray, AF_dB: np.ndarray) -> bool:
    """
    Vérifie la qualité du diagramme de rayonnement généré.
    
    Rejette les échantillons ayant :
    - Aucun élément (antenne vide)
    - Largeur de faisceau hors limites (trop étroit ou trop large)
    - Absence de lobe principal (pattern dégénéré)
    
    Args:
        elements: Configuration de l'antenne
        theta: Angles d'observation
        AF_dB: Facteur de réseau en dB
    
    Returns:
        True si l'échantillon est valide, False sinon
    
    Métrique HPBW (Half-Power Beamwidth) :
        Largeur du faisceau à -3 dB du maximum
    """
    
    # Rejet si antenne vide
    if sum(elements) < 1:
        return False
    
    # Conversion en degrés pour HPBW
    theta_deg = np.degrees(theta)
    
    # Trouver le maximum du diagramme
    max_idx = int(np.argmax(AF_dB))
    max_val = float(AF_dB[max_idx])
    
    # Seuil à -3 dB (half-power)
    half_power = max_val - 3.0
    
    # Extension périodique pour gérer les cas au bord (0° = 360°)
    AF_ext = np.concatenate([AF_dB, AF_dB, AF_dB])
    th_ext = np.concatenate([theta_deg - 360, theta_deg, theta_deg + 360])
    center = max_idx + len(theta_deg)
    
    # Recherche des points à -3 dB à gauche du maximum
    left = np.where(AF_ext[:center] <= half_power)[0]
    left = left[-1] if left.size > 0 else 0
    
    # Recherche des points à -3 dB à droite du maximum
    right = np.where(AF_ext[center:] <= half_power)[0]
    right = (right[0] + center) if right.size > 0 else len(th_ext) - 1
    
    # Calcul de la largeur de faisceau (HPBW)
    HPBW = float(th_ext[right] - th_ext[left])
    
    # Rejet si HPBW hors limites
    if HPBW < MIN_HPBW or HPBW > MAX_HPBW:
        return False
    
    # Vérification de la présence d'au moins un lobe
    AF_lin = 10.0 ** (AF_dB / 20.0)  # Conversion dB → linéaire
    peaks, _ = find_peaks(AF_lin, distance=3)  # Détection des pics
    
    # Rejet si aucun lobe détecté
    return len(peaks) >= 1


# ============================================================================
# ✅ FONCTION 3 : GÉNÉRATION D'IMAGE
# ============================================================================

def render_image(theta: np.ndarray, AF_dB: np.ndarray) -> np.ndarray:
    """
    Génère une image polaire du diagramme de rayonnement.
    
    Pipeline :
    1. Normalisation des valeurs dB → [0, 1]
    2. Création d'un plot polaire avec matplotlib
    3. Capture du rendu en mémoire (buffer RGBA)
    4. Conversion en niveaux de gris
    5. Redimensionnement à 128×128 si nécessaire
    
    Args:
        theta: Angles (radians)
        AF_dB: Facteur de réseau en dB
    
    Returns:
        Image en niveaux de gris, shape (128, 128), valeurs dans [0, 1]
    
    Note :
        Le niveau minimum est clippé à 0.05 pour éviter le bruit de fond
    """
    
    # Normalisation : DB_MIN → 0, DB_MAX → 1
    r_norm = (AF_dB - DB_MIN) / (DB_MAX - DB_MIN)
    
    # Clipping pour éviter les artefacts
    r_norm = np.clip(r_norm, 0.05, 1.0)
    
    # Configuration de la figure (taille exacte pour 128×128 pixels)
    dpi = 100
    fig_size = IMG_SIZE / dpi
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    
    # Axes polaires sans marges
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), polar=True)
    
    # Tracé de la courbe
    ax.plot(theta, r_norm, color='black', linewidth=2.0)
    
    # Suppression des labels et grilles pour une image propre
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines['polar'].set_visible(False)
    
    # Fond blanc
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.set_ylim(0, 1)
    
    # Capture du rendu en buffer RGBA
    fig.canvas.draw()
    # Convert canvas to RGB array using modern matplotlib API
    width, height = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.renderer.buffer_rgba(), dtype=np.uint8) # type: ignore
    buf = buf.reshape((height, width, 4))
    plt.close(fig)
    # Conversion en niveaux de gris (moyenne des canaux RGB, ignorer alpha)
    img_gray = np.mean(buf[:, :, :3], axis=2).astype(np.float32) / 255.0
    
    # Redimensionnement si nécessaire (sécurité)
    if img_gray.shape[0] != IMG_SIZE:
        pil = PILImage.fromarray((img_gray * 255).astype(np.uint8))
        pil = pil.resize((IMG_SIZE, IMG_SIZE), PILImage.Resampling.LANCZOS)
        img_gray = np.array(pil).astype(np.float32) / 255.0
    
    return img_gray


# ============================================================================
# ✅ FONCTION 4 : EXTRACTION DES FEATURES PHYSIQUES (50 FEATURES)
# ============================================================================

def extract_physics_features_from_pattern(theta: np.ndarray, AF_dB: np.ndarray, 
                                         elements: List[int]) -> np.ndarray:
    """
    Extrait EXACTEMENT 50 features physiques du diagramme et de la configuration.
    
    Ces features capturent :
    - La géométrie de l'antenne (configuration des anneaux)
    - Les propriétés du diagramme de rayonnement (gain, lobes, directivité)
    - Les caractéristiques fréquentielles (FFT)
    - Les statistiques (moments, symétrie)
    
    Organisation des 50 features :
        [1-5]   : Configuration de base (sum, mean, std, max, min)
        [6-9]   : Balance radiale et distribution
        [10-13] : Ratios inter-anneaux
        [14-23] : Métriques de gain et pattern
        [24-29] : Largeur de faisceau et lobes
        [30-39] : Features FFT (spectre fréquentiel)
        [40-44] : Moments statistiques
        [45-50] : Features additionnels (concentration, régularité, etc.)
    
    Args:
        theta: Angles d'observation
        AF_dB: Facteur de réseau en dB
        elements: Configuration des anneaux
    
    Returns:
        Vecteur de 50 features (numpy array float32)
    
    Note :
        Toutes les valeurs NaN/Inf sont remplacées par des valeurs sûres
    """
    
    features = []
    
    # ========== GROUPE 1 : FEATURES DE CONFIGURATION (5) ==========
    # Statistiques de base sur le nombre d'éléments
    
    features.append(float(np.sum(elements)))         # Feature 1: Total d'éléments
    features.append(float(np.mean(elements)))        # Feature 2: Moyenne par anneau
    features.append(float(np.std(elements)))         # Feature 3: Écart-type
    features.append(float(np.max(elements)))         # Feature 4: Maximum
    features.append(float(np.min(elements)))         # Feature 5: Minimum
    
    # ========== GROUPE 2 : VARIANCE ET BALANCE RADIALE (4) ==========
    # Mesure de la distribution des éléments entre anneaux
    
    element_variance = np.var(elements)
    features.append(float(element_variance))         # Feature 6: Variance
    
    # Balance centre vs périphérie
    inner_weight = elements[0] + elements[1]         # Anneaux internes (1-2)
    outer_weight = elements[3] + elements[4]         # Anneaux externes (4-5)
    radial_balance = (inner_weight + 1.0) / (outer_weight + 1.0)
    features.append(float(radial_balance))           # Feature 7: Ratio inner/outer
    
    # Concentration au centre
    center_concentration = elements[0] / (np.sum(elements) + 1.0)
    features.append(float(center_concentration))     # Feature 8: % au centre
    
    # Uniformité de la distribution
    uniformity = 1.0 - np.std(elements) / (np.mean(elements) + 1.0)
    features.append(float(uniformity))               # Feature 9: Score d'uniformité
    
    # ========== GROUPE 3 : RATIOS ENTRE ANNEAUX (4) ==========
    # Rapports entre anneaux adjacents (caractérise le tapering)
    
    for i in range(4):  # Ratios ring[i] / ring[i+1]
        ratio = (elements[i] + 1.0) / (elements[i+1] + 1.0)
        features.append(float(ratio))                # Features 10-13
    
    # ========== GROUPE 4 : GAIN ET PATTERN (10) ==========
    # Métriques sur le diagramme de rayonnement
    
    # Conversion dB → linéaire pour certains calculs
    AF_lin = 10.0 ** (AF_dB / 20.0)
    
    # Statistiques de base sur le pattern
    features.append(float(AF_dB.max()))              # Feature 14: Gain max (dB)
    features.append(float(AF_dB.min()))              # Feature 15: Niveau min (dB)
    features.append(float(AF_dB.mean()))             # Feature 16: Gain moyen (dB)
    features.append(float(AF_dB.std()))              # Feature 17: Écart-type (dB)
    
    # Statistiques en linéaire
    features.append(float(AF_lin.max()))             # Feature 18: Amplitude max
    features.append(float(AF_lin.mean()))            # Feature 19: Amplitude moyenne
    features.append(float(AF_lin.std()))             # Feature 20: Écart-type amplitude
    
    # PAR (Peak-to-Average Ratio) : qualité du lobe principal
    par = AF_lin.max() / (AF_lin.mean() + 1e-10)
    features.append(float(par))                      # Feature 21: PAR
    
    # Crest Factor : ratio pic / RMS
    crest = AF_lin.max() / (np.sqrt(np.mean(AF_lin**2)) + 1e-10)
    features.append(float(crest))                    # Feature 22: Crest factor
    
    # Entropie : mesure de la concentration d'énergie
    AF_norm = AF_lin / (AF_lin.sum() + 1e-10)
    entropy = -np.sum(AF_norm * np.log(AF_norm + 1e-10))
    features.append(float(entropy))                  # Feature 23: Entropie
    
    # ========== GROUPE 5 : BEAMWIDTH ET LOBES (6) ==========
    # Analyse de la directivité et des lobes secondaires
    
    # Calcul de la largeur de faisceau à -3 dB (HPBW)
    max_idx = int(np.argmax(AF_dB))
    max_val = float(AF_dB[max_idx])
    
    half_power = max_val - 3.0
    above_half = AF_dB > half_power
    
    if np.any(above_half):
        indices = np.where(above_half)[0]
        beamwidth = (indices.max() - indices.min()) / THETA_RES * 360.0
    else:
        beamwidth = 360.0  # Pattern omnidirectionnel
    features.append(float(beamwidth))                # Feature 24: HPBW (degrés)
    
    # Nombre de lobes (pics détectés)
    peaks, _ = find_peaks(AF_lin, distance=5)
    features.append(float(len(peaks)))               # Feature 25: Nombre de lobes
    
    # SLL (Sidelobe Level) : niveau du lobe secondaire max
    if len(peaks) > 1:
        peak_vals = AF_dB[peaks]
        main_lobe = peak_vals.max()
        side_lobes = peak_vals[peak_vals < main_lobe]
        sll = main_lobe - side_lobes.max() if len(side_lobes) > 0 else 40.0
    else:
        sll = 40.0  # Pas de lobes secondaires
    features.append(float(sll))                      # Feature 26: SLL (dB)
    
    # Ratio Front-to-Back (avant vs arrière)
    front = AF_lin[0]                                # 0°
    back = AF_lin[len(AF_lin)//2]                    # 180°
    fb_ratio = 20.0 * np.log10((front + 1e-10) / (back + 1e-10))
    features.append(float(fb_ratio))                 # Feature 27: F/B ratio (dB)
    
    # Directivité approximée (formule empirique de Kraus)
    if beamwidth > 0:
        directivity_approx = 41253.0 / (beamwidth ** 2)
        directivity_db = 10.0 * np.log10(directivity_approx + 1e-10)
    else:
        directivity_db = 0.0
    features.append(float(directivity_db))           # Feature 28: Directivité (dBi)
    
    # Symétrie du pattern (avant/arrière)
    half_len = len(AF_lin) // 2
    symmetry = 1.0 - np.mean(np.abs(AF_lin[:half_len] - AF_lin[half_len:][::-1]))
    features.append(float(symmetry))                 # Feature 29: Score de symétrie
    
    # ========== GROUPE 6 : FFT FEATURES (10) ==========
    # Analyse spectrale du pattern (détecte les périodicités)
    
    fft = np.fft.fft(AF_lin)
    fft_mag = np.abs(fft[:10])  # 10 premières composantes
    for f in fft_mag:
        features.append(float(f))                    # Features 30-39: FFT bins
    
    # ========== GROUPE 7 : STATISTICAL MOMENTS (5) ==========
    # Moments statistiques d'ordre supérieur
    
    features.append(float(skew(AF_lin)))             # Feature 40: Skewness (asymétrie)
    features.append(float(kurtosis(AF_lin)))         # Feature 41: Kurtosis (aplatissement)
    features.append(float(np.percentile(AF_lin, 25)))  # Feature 42: 1er quartile
    features.append(float(np.percentile(AF_lin, 75)))  # Feature 43: 3e quartile
    features.append(float(np.percentile(AF_lin, 95)))  # Feature 44: 95e percentile
    
    # ========== GROUPE 8 : FEATURES ADDITIONNELS (6) ==========
    # Features avancés pour améliorer la discrimination
    
    # Énergie du lobe principal (proportion de l'énergie totale)
    peaks_high, _ = find_peaks(AF_lin, height=0.5*AF_lin.max(), distance=10)
    if len(peaks_high) > 0:
        main_lobe_energy = np.sum(AF_lin[peaks_high]) / (np.sum(AF_lin) + 1e-10)
    else:
        main_lobe_energy = 0.0
    features.append(float(main_lobe_energy))         # Feature 45: Énergie lobe principal
    
    # Régularité de la configuration (variation entre anneaux)
    if len(elements) > 1:
        element_diffs = np.diff(elements)
        regularity = 1.0 - np.std(element_diffs) / (np.mean(elements) + 1.0)
    else:
        regularity = 1.0
    features.append(float(regularity))               # Feature 46: Régularité
    
    # Compacité (ratio inner/outer)
    inner_sum = sum(elements[:2])
    outer_sum = sum(elements[3:])
    compactness = (inner_sum + 1.0) / (outer_sum + 1.0)
    features.append(float(compactness))              # Feature 47: Compacité
    
    # Angle du lobe principal (position normalisée)
    main_lobe_angle = theta[np.argmax(AF_dB)] / (2.0 * np.pi)
    features.append(float(main_lobe_angle))          # Feature 48: Angle normalisé
    
    # Ratio énergie basse/haute fréquence (FFT)
    fft_full = np.fft.fft(AF_lin)
    fft_mag_full = np.abs(fft_full)
    cutoff = len(fft_mag_full) // 10
    low_freq_energy = np.sum(fft_mag_full[:cutoff])
    high_freq_energy = np.sum(fft_mag_full[cutoff:])
    freq_ratio = low_freq_energy / (high_freq_energy + 1e-10)
    features.append(float(freq_ratio))               # Feature 49: Ratio freq LF/HF
    
    # Stabilité angulaire (variation du pattern)
    angular_stability = 1.0 - (np.std(AF_dB) / (np.abs(np.mean(AF_dB)) + 1e-10))
    features.append(float(angular_stability))        # Feature 50: Stabilité
    
    # ========== VÉRIFICATION FINALE ==========
    # S'assurer qu'on a exactement 50 features
    assert len(features) == NUM_PHYSICS_FEATURES, \
        f"Expected {NUM_PHYSICS_FEATURES} features, got {len(features)}"
    
    # Conversion en array NumPy et nettoyage
    features = np.array(features, dtype=np.float32)
    
    # Remplacement des valeurs invalides (NaN, Inf)
    # NaN → 0, +Inf → 1, -Inf → -1
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
    
    return features


# ============================================================================
# ✅ FONCTION 5 : GÉNÉRATION DU DATASET COMPLET
# ============================================================================

def generate_dataset(num_samples: int = N_SAMPLES):
    """
    Génère le dataset complet de 100,000 échantillons. 
    
    Pipeline :
    1. Génération aléatoire de configurations
    2. Simulation du diagramme EM
    3. Contrôle qualité (rejet des patterns invalides)
    4. Extraction des features physiques
    5. Génération de l'image polaire
    6. Sauvegarde (PyTorch, NumPy, JSON)
    
    Sortie :
        - data/dataset.pt : Dataset PyTorch complet
        - data/dataset_*.npy : Arrays NumPy séparés
        - data/dataset_info.json : Métadonnées
        - images/*.png : 1000 premières images (optionnel)
    """
    
    print("=" * 70)
    print("🔧 GENERATION DU DATASET")
    print("=" * 70)
    print(f"Dossier: {OUTPUT_DIR}")
    print(f"Data: {DATA_DIR}")
    print(f"Samples: {num_samples}")
    print(f"Image: {IMG_SIZE}x{IMG_SIZE}")
    print(f"Physics Features: {NUM_PHYSICS_FEATURES}")
    print("=" * 70)
    
    # Générateur de nombres aléatoires (reproductible avec SEED)
    rng = np.random.default_rng(SEED)
    
    # Listes pour accumuler les données
    all_images = []
    all_labels = []
    all_physics = []
    all_metadata = []
    
    # Compteurs
    valid_count = 0      # Échantillons acceptés
    rejected_count = 0   # Échantillons rejetés
    
    # Barre de progression
    pbar = tqdm(total=num_samples, desc="Generation")
    
    # Limite de tentatives (éviter boucle infinie)
    attempt = 0
    max_attempts = num_samples * 5  # 5× plus de tentatives que d'échantillons
    
    # Boucle de génération
    while valid_count < num_samples and attempt < max_attempts:
        attempt += 1
        
        # ========== ÉTAPE 1 : GÉNÉRATION CONFIGURATION ALÉATOIRE ==========
        # Tirage aléatoire de 0 à 10 éléments pour chaque anneau
        elements = rng.integers(0, MAX_ELEMENTS + 1, size=MAX_RINGS).tolist()
        
        # Si tous les anneaux sont vides, en forcer au moins un
        if sum(elements) == 0:
            ring_idx = rng.integers(0, MAX_RINGS)
            elements[ring_idx] = int(rng.integers(1, MAX_ELEMENTS + 1))
        
        # Tirage aléatoire de la fréquence (parmi les 3 bandes ISM)
        freq = float(rng.choice(CARRIER_FREQS))
        
        # Tirage aléatoire de l'angle de pointage (0-180°)
        theta0 = float(rng.uniform(0.0, 180.0))
        
        # ========== ÉTAPE 2 : SIMULATION DU PATTERN ==========
        theta, AF_dB = simulate_antenna(elements, freq, theta0)
        
        # ========== ÉTAPE 3 : CONTRÔLE QUALITÉ ==========
        if not check_quality(elements, theta, AF_dB):
            rejected_count += 1
            continue  # Rejeter cet échantillon
        
        # ========== ÉTAPE 4 : GÉNÉRATION DE L'IMAGE ==========
        img = render_image(theta, AF_dB)
        
        # ========== ÉTAPE 5 : EXTRACTION FEATURES PHYSIQUES ==========
        physics = extract_physics_features_from_pattern(theta, AF_dB, elements)
        
        # ========== ÉTAPE 6 : SAUVEGARDE PNG (optionnel, 1000 premiers) ==========
        if SAVE_PNG and valid_count < 1000:
            img_filename = f"sample_{valid_count:06d}.png"
            img_path = IMAGES_DIR / img_filename
            pil_img = PILImage.fromarray((img * 255).astype(np.uint8))
            pil_img.save(img_path)
        
        # ========== ÉTAPE 7 : STOCKAGE ==========
        all_images.append(img)
        all_labels.append(elements)
        all_physics.append(physics)
        
        # Métadonnées pour traçabilité
        all_metadata.append({
            "index": valid_count,
            "elements_per_ring": elements,
            "total_elements": sum(elements),
            "frequency_ghz": round(freq / 1e9, 2),
            "theta0_deg": round(theta0, 2)
        })
        
        # Mise à jour des compteurs
        valid_count += 1
        pbar.update(1)
        pbar.set_postfix({"valid": valid_count, "rejected": rejected_count})
    
    pbar.close()
    
    print(f"\n{'='*70}")
    print("💾 SAUVEGARDE DES FICHIERS")
    print(f"{'='*70}")
    
    # ========== CONVERSION EN NUMPY ARRAYS ==========
    images_np = np.array(all_images, dtype=np.float32)      # (N, 128, 128)
    labels_np = np.array(all_labels, dtype=np.int32)        # (N, 5)
    physics_np = np.array(all_physics, dtype=np.float32)    # (N, 50)
    
    # ========== VÉRIFICATION DES PHYSICS FEATURES ==========
    print(f"\n📊 Vérification physics features:")
    print(f"  Shape: {physics_np.shape}")
    print(f"  Range: [{physics_np.min():.3f}, {physics_np.max():.3f}]")
    print(f"  Mean: {physics_np.mean():.3f}")
    print(f"  Std: {physics_np.std():.3f}")
    print(f"  NaN: {np.isnan(physics_np).sum()}")
    print(f"  Inf: {np.isinf(physics_np).sum()}")
    
    # ========== AJOUT DIMENSION CHANNEL POUR PYTORCH ==========
    # PyTorch attend (N, C, H, W), où C=1 pour niveaux de gris
    images_np_with_channel = images_np[:, np.newaxis, :, :]  # (N, 1, 128, 128)
    
    # ========== CONVERSION EN TENSORS PYTORCH ==========
    images_tensor = torch.from_numpy(images_np_with_channel).float()
    labels_tensor = torch.from_numpy(labels_np).long()
    physics_tensor = torch.from_numpy(physics_np).float()
    
    # ========== CRÉATION DU DATASET PYTORCH ==========
    dataset_pt = {
        "images": images_tensor,
        "labels": labels_tensor,
        "physics": physics_tensor,
        "metadata": all_metadata,
        "config": {
            "num_samples": valid_count,
            "rejected_samples": rejected_count,
            "image_size": IMG_SIZE,
            "num_rings": MAX_RINGS,
            "num_classes": MAX_ELEMENTS + 1,
            "num_physics_features": NUM_PHYSICS_FEATURES,
            "seed": SEED,
            "version": "corrected_v3"
        }
    }
    
    # ========== SAUVEGARDE PYTORCH (.pt) ==========
    pt_path = DATA_DIR / "dataset.pt"
    torch.save(dataset_pt, pt_path)
    print(f"\n  ✅ [PyTorch] {pt_path.name} ({pt_path.stat().st_size / 1e6:.1f} MB)")
    
    # ========== SAUVEGARDE NUMPY (.npy) ==========
    np.save(DATA_DIR / "dataset_images.npy", images_np)
    np.save(DATA_DIR / "dataset_labels.npy", labels_np)
    np.save(DATA_DIR / "dataset_physics.npy", physics_np)
    print(f"  ✅ [NumPy]   dataset_*.npy")
    
    # ========== SAUVEGARDE JSON (métadonnées) ==========
    json_path = DATA_DIR / "dataset_info.json"
    with open(json_path, "w") as f:
        json.dump({
            "config": dataset_pt["config"],
            "samples": all_metadata[:100],  # 100 premiers pour documentation
            "physics_features_description": {
                "1-5": "Configuration stats (sum, mean, std, max, min)",
                "6-9": "Radial balance and distribution",
                "10-13": "Inter-ring ratios",
                "14-23": "Gain and pattern metrics",
                "24-29": "Beamwidth and lobes",
                "30-39": "FFT features",
                "40-44": "Statistical moments",
                "45-50": "Advanced features (concentration, regularity, etc.)"
            }
        }, f, indent=2)
    print(f"  ✅ [JSON]    {json_path.name}")
    
    # ========== RÉSUMÉ FINAL ==========
    print(f"\n{'='*70}")
    print("✅ GENERATION TERMINEE")
    print(f"{'='*70}")
    print(f"Samples générés: {valid_count}")
    print(f"Samples rejetés: {rejected_count}")
    print(f"Physics features: {NUM_PHYSICS_FEATURES} (tous réels)")
    print(f"Version: corrected_v3")
    print(f"Formats: PyTorch (.pt) + NumPy (.npy) + JSON")
    print(f"{'='*70}\n")
    
    return pt_path


# ============================================================================
# ✅ POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    generate_dataset()