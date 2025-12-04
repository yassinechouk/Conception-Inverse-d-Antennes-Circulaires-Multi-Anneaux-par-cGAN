
"""
test_manual_interactive.py
Test manuel interactif : Saisie config → Génération diagramme → Prédiction → Comparaison

VERSION MODIFIÉE :
- Utilisateur saisit UNIQUEMENT l'architecture (5 anneaux)
- Fréquence et angle sont générés ALÉATOIREMENT
- Permet de tester la robustesse du modèle sur configurations variées

Pipeline :
1. Saisie manuelle de la configuration (nombre d'éléments par anneau)
2.  Génération aléatoire de fréquence (1/2. 45/5 GHz) et angle (0-180°)
3. Simulation du diagramme de rayonnement (Array Factor)
4. Extraction des 50 features physiques
5. Génération de l'image polaire 128×128
6. Prédiction avec le modèle (5 runs avec vote majoritaire)
7. Visualisation comparative (vrai vs prédit)
8. Sauvegarde résultat PNG

Usage :
- Mode démo : Montrer capacités du modèle
- Mode debug : Tester cas spécifiques
- Mode validation : Vérifier cohérence physique
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ============================================================================
# ✅ CONFIGURATION GLOBALE
# ============================================================================

# Chemins des dossiers
BASE_DIR = Path(r"C:\Users\yassi\OneDrive\Bureau\cGANv4")
OUTPUT_DIR = BASE_DIR / "output"          # Modèles entraînés
RESULTS_DIR = BASE_DIR / "manual_tests"   # Résultats tests manuels

# Créer dossier résultats s'il n'existe pas
RESULTS_DIR.mkdir(exist_ok=True)

# Configuration hardware
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparamètres (doivent matcher training)
NUM_PHYSICS_FEATURES = 50   # Nombre de features physiques
MAX_RINGS = 5               # Nombre d'anneaux
NUM_CLASSES = 11            # Classes par anneau (0-10 éléments)
NOISE_DIM = 128             # Dimension du vecteur de bruit

# ========== CONSTANTES PHYSIQUES ==========
C = 3e8  # Vitesse de la lumière (m/s)

# Fréquences ISM (Industrial, Scientific, Medical)
# Utilisées pour génération aléatoire
CARRIER_FREQS = [1e9, 2.45e9, 5e9]  # 1 GHz, 2.45 GHz (WiFi), 5 GHz

# Affichage configuration
print("=" * 80)
print("🔬 TEST MANUEL INTERACTIF - cGAN HYBRIDE")
print("=" * 80)
print(f"Device: {DEVICE}")
print("=" * 80)


# ============================================================================
# ✅ ARCHITECTURE DU MODÈLE (IDENTIQUE AU TRAINING)
# ============================================================================

class SelfAttention(nn.Module):
    """
    Module Self-Attention pour capturer dépendances spatiales longue distance.
    
    Permet au CNN de "regarder" simultanément différentes parties de l'image
    pour capturer structures globales (lobes principaux, symétries, lobes secondaires).
    
    Formule : Attention(X) = γ·softmax(Q·K^T)·V + X
    """
    def __init__(self, channels):
        super().__init__()
        # Projections Query, Key, Value (dimension réduite pour efficacité)
        self.q = nn.Conv2d(channels, channels // 8, 1)
        self.k = nn. Conv2d(channels, channels // 8, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        
        # Paramètre appris : force de l'attention (initialisé à 0)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        Args:
            x: Feature map (B, C, H, W)
        
        Returns:
            Feature map avec attention (B, C, H, W)
        """
        B, C, H, W = x.size()
        
        # Calcul matrices attention
        q = self.q(x).view(B, -1, H * W). permute(0, 2, 1)  # (B, H*W, C//8)
        k = self. k(x).view(B, -1, H * W)                   # (B, C//8, H*W)
        attn = F.softmax(torch.bmm(q, k), dim=-1)          # (B, H*W, H*W)
        
        # Application attention
        v = self.v(x).view(B, -1, H * W)                   # (B, C, H*W)
        out = torch.bmm(v, attn. permute(0, 2, 1)). view(B, C, H, W)
        
        # Connexion résiduelle pondérée
        return self.gamma * out + x


class Generator(nn.Module):
    """
    Générateur cGAN Hybride - Architecture multimodale.
    
    Fusionne 3 sources d'information :
    1. IMAGE : Features visuelles du diagramme polaire (CNN + Attention)
    2. NOISE : Vecteur aléatoire (gère ambiguïté du problème inverse)
    3. PHYSICS : 50 features physiques (HPBW, SLL, directivité, etc.)
    
    Sorties :
    - logits : (B, 5, 11) - Prédictions discrètes (classification)
    - reg_out : (B, 5) - Prédictions continues (régression)
    
    ⚠️ CRITIQUE : Architecture doit être EXACTEMENT identique au training
    """
    def __init__(self, noise_dim=128, phys_dim=50, num_classes=11, num_rings=5):
        super().__init__()
        
        # ========== IMAGE ENCODER - PARTIE 1 (CNN) ==========
        # Convolutions progressives : (1, 128, 128) → (256, 16, 16)
        self.enc = nn.Sequential(
            # Conv1: Réduction spatiale 128→64
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn. Dropout2d(0.1),
            
            # Conv2: 64→32
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.1),
            
            # Conv3: 32→16
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn. LeakyReLU(0.2),
        )
        
        # Module d'attention (après Conv3)
        self.attn = SelfAttention(256)
        
        # ========== IMAGE ENCODER - PARTIE 2 (CNN PROFOND) ==========
        # Extraction features profondes : (256, 16, 16) → (512,)
        self.enc2 = nn.Sequential(
            # Conv4: 16→8
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.2),
            
            # Conv5: 8→4
            nn.Conv2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            
            # Global Average Pooling: 4×4 → 1×1
            nn.AdaptiveAvgPool2d(1),
        )
        
        # ========== NOISE ENCODER (MLP) ==========
        # Transforme bruit aléatoire : (128,) → (256,)
        self.noise_fc = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn. ReLU(),
        )
        
        # ========== PHYSICS ENCODER (MLP) ==========
        # Encode features physiques : (50,) → (256,)
        self.physics_fc = nn.Sequential(
            nn.Linear(phys_dim, 128),
            nn.LayerNorm(128),
            nn. ReLU(),
            nn. Dropout(0.3),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn. ReLU(),
            nn.Dropout(0.3),
        )
        
        # ========== FUSION LAYER ==========
        # Combine les 3 modalités : (512+256+256=1024) → (512,)
        self.fusion = nn. Sequential(
            nn.Linear(512 + 256 + 256, 768),
            nn.LayerNorm(768),
            nn. ReLU(),
            nn. Dropout(0.5),
            nn.Linear(768, 512),
            nn. LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        
        # ========== CLASSIFICATION HEADS ==========
        # 5 têtes indépendantes (une par anneau)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn. Dropout(0.4),
                nn.Linear(256, num_classes)  # 11 logits (classes 0-10)
            ) for _ in range(num_rings)
        ])
        
        # ========== REGRESSION HEAD ==========
        # Prédictions continues (complément à la classification)
        self.reg = nn.Sequential(
            nn.Linear(512, 256),
            nn. ReLU(),
            nn. Dropout(0.3),
            nn.Linear(256, num_rings)  # 5 valeurs (une par anneau)
        )

    def forward(self, img, noise, phys):
        """
        Forward pass du générateur.
        
        Args:
            img: (B, 1, 128, 128) - Images polaires
            noise: (B, 128) - Vecteurs de bruit
            phys: (B, 50) - Features physiques
        
        Returns:
            logits: (B, 5, 11) - Logits de classification
            reg_out: (B, 5) - Sorties de régression
        """
        # Encodage image avec attention
        x = self.enc(img)
        x = self.attn(x)
        x = self.enc2(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Encodage noise et physics
        n = self.noise_fc(noise)
        p = self.physics_fc(phys)
        
        # Fusion des 3 sources
        combined = torch.cat([x, n, p], dim=1)
        fused = self.fusion(combined)
        
        # Prédictions
        logits = [head(fused) for head in self.heads]
        logits = torch.stack(logits, dim=1)
        reg_out = self.reg(fused)
        
        return logits, reg_out


# ============================================================================
# ✅ SIMULATION ÉLECTROMAGNÉTIQUE
# ============================================================================

def simulate_antenna(elements, freq, theta0_deg):
    """
    Simule le diagramme de rayonnement d'une antenne circulaire multi-anneaux.
    
    Args:
        elements: Liste [n1, n2, n3, n4, n5] - Nombre d'éléments par anneau
        freq: Fréquence porteuse (Hz)
        theta0_deg: Angle de pointage principal (degrés, 0-180°)
    
    Returns:
        theta: Array (1000,) - Angles d'observation (radians, 0 à 2π)
        AF_dB: Array (1000,) - Facteur de réseau en dB (normalisé [-40, 0])
    
    Principe physique :
    - Array Factor = Superposition cohérente des contributions de tous les éléments
    - Phase dépend de : position angulaire, rayon, angle d'observation
    - Formule : AF = Σ exp(j·k·r·(cos(φ)·sin(θ) - sin(θ0)·cos(φ)))
    
    Paramètres géométriques :
    - Rayon initial : r0 = 0.2λ
    - Espacement anneaux : Δr = 0.5λ
    - Répartition uniforme des éléments sur chaque anneau
    """
    # Calcul longueur d'onde
    lam = C / freq
    
    # Nombre d'onde (rad/m)
    k = 2.0 * np.pi / lam
    
    # Grille angulaire d'observation (360°, résolution 1000 points)
    theta = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    
    # Initialisation Array Factor (complexe pour phases)
    AF = np.zeros(theta.shape, dtype=np.complex128)
    
    # Conversion angle de pointage en radians
    theta0 = np.radians(theta0_deg)
    
    # ========== CALCUL DES RAYONS DES ANNEAUX ==========
    # r_i = r0 + i·Δr (i=0,1,2,3,4)
    r0 = 0.2 * lam
    delta_r = 0.5 * lam
    radii = [r0 + delta_r * i for i in range(MAX_RINGS)]
    
    # ========== BOUCLE SUR LES ANNEAUX ==========
    for r, n_elem in zip(radii, elements):
        n = int(n_elem)
        
        # Si anneau vide, passer au suivant
        if n <= 0:
            continue
        
        # Positions angulaires des éléments (répartition uniforme)
        # φ_i = 2π·i/n (i=0,1,... ,n-1)
        phis = 2.0 * np.pi * np.arange(n) / n
        
        # ========== CALCUL DES PHASES ==========
        # Pour chaque élément : contribution de phase dépend de θ (observation)
        cos_diff = np.cos(-phis)  # cos(φ) pour chaque élément
        sin_theta = np.sin(theta)  # sin(θ) pour chaque angle d'observation
        
        # Terme de phase : k·r·(cos(φ)·sin(θ) - sin(θ0)·cos(φ))
        # Matrice (n_elements, n_angles)
        term = k * r * (np.outer(cos_diff, sin_theta) - np.sin(theta0) * cos_diff[:, None])
        
        # Somme cohérente des contributions (superposition complexe)
        AF += np. sum(np.exp(1j * term), axis=0)
    
    # ========== CONVERSION EN dB NORMALISÉ ==========
    # Amplitude absolue
    AF_abs = np.abs(AF)
    
    # Normalisation (maximum = 1)
    AF_norm = AF_abs / (AF_abs.max() + 1e-12)  # +ε pour éviter division par zéro
    
    # Conversion en décibels : 20·log10(amplitude)
    AF_dB = 20.0 * np.log10(AF_norm + 1e-12)
    
    # Clipping pour éviter valeurs extrêmes
    AF_dB = np.clip(AF_dB, -40.0, 0.0)
    
    return theta, AF_dB. astype(np.float32)


def extract_physics_features(theta, AF_dB, elements):
    """
    Extrait les 50 features physiques du diagramme et de la configuration.
    
    Args:
        theta: Angles d'observation (radians)
        AF_dB: Facteur de réseau en dB
        elements: Configuration des anneaux
    
    Returns:
        features: Array (50,) float32 - Vecteur de features
    
    Organisation des 50 features :
        [1-5]   : Configuration (sum, mean, std, max, min)
        [6-9]   : Balance radiale (variance, ratio inner/outer, etc.)
        [10-13] : Ratios inter-anneaux (tapering)
        [14-23] : Gain et pattern (max, mean, PAR, crest, entropy, etc.)
        [24-29] : Beamwidth et lobes (HPBW, SLL, F/B, directivité, symétrie)
        [30-39] : FFT (10 premiers bins du spectre)
        [40-44] : Moments statistiques (skewness, kurtosis, percentiles)
        [45-50] : Features avancés (concentration, régularité, angle lobe, etc.)
    
    ⚠️ CRITIQUE : Extraction doit être IDENTIQUE à dataset. py
    """
    from scipy.signal import find_peaks
    from scipy.stats import skew, kurtosis
    
    features = []
    
    # ========== GROUPE 1 : CONFIGURATION DE BASE (5) ==========
    features.append(float(np.sum(elements)))         # Total d'éléments
    features. append(float(np.mean(elements)))        # Moyenne par anneau
    features.append(float(np.std(elements)))         # Écart-type
    features.append(float(np.max(elements)))         # Maximum
    features.append(float(np.min(elements)))         # Minimum
    
    # ========== GROUPE 2 : VARIANCE ET BALANCE RADIALE (4) ==========
    features.append(float(np.var(elements)))         # Variance
    
    # Balance centre vs périphérie
    inner = elements[0] + elements[1]                # Anneaux internes (1-2)
    outer = elements[3] + elements[4]                # Anneaux externes (4-5)
    features.append(float((inner + 1.0) / (outer + 1.0)))  # Ratio inner/outer
    
    # Concentration au centre
    features.append(float(elements[0] / (np.sum(elements) + 1.0)))  # % au centre
    
    # Uniformité
    features.append(float(1.0 - np.std(elements) / (np.mean(elements) + 1.0)))
    
    # ========== GROUPE 3 : RATIOS INTER-ANNEAUX (4) ==========
    # Caractérise le tapering (diminution progressive)
    for i in range(4):
        ratio = (elements[i] + 1.0) / (elements[i+1] + 1.0)
        features.append(float(ratio))
    
    # ========== GROUPE 4 : GAIN ET PATTERN (10) ==========
    # Conversion dB → linéaire pour certains calculs
    AF_lin = 10.0 ** (AF_dB / 20.0)
    
    # Statistiques de base
    features.append(float(AF_dB.max()))              # Gain max (dB)
    features.append(float(AF_dB. min()))              # Niveau min (dB)
    features.append(float(AF_dB.mean()))             # Gain moyen (dB)
    features.append(float(AF_dB.std()))              # Écart-type (dB)
    features.append(float(AF_lin.max()))             # Amplitude max
    features.append(float(AF_lin.mean()))            # Amplitude moyenne
    features.append(float(AF_lin.std()))             # Écart-type amplitude
    
    # PAR (Peak-to-Average Ratio) : Qualité du lobe principal
    features.append(float(AF_lin.max() / (AF_lin.mean() + 1e-10)))
    
    # Crest Factor : Ratio pic / RMS
    features.append(float(AF_lin.max() / (np.sqrt(np.mean(AF_lin**2)) + 1e-10)))
    
    # Entropie : Mesure de la concentration d'énergie
    AF_norm = AF_lin / (AF_lin.sum() + 1e-10)
    entropy = -np.sum(AF_norm * np.log(AF_norm + 1e-10))
    features.append(float(entropy))
    
    # ========== GROUPE 5 : BEAMWIDTH ET LOBES (6) ==========
    # HPBW (Half-Power Beamwidth) : Largeur à -3 dB
    max_idx = int(np.argmax(AF_dB))
    max_val = float(AF_dB[max_idx])
    half_power = max_val - 3.0
    above = AF_dB > half_power
    
    if np.any(above):
        indices = np.where(above)[0]
        beamwidth = (indices. max() - indices.min()) / 1000 * 360.0
    else:
        beamwidth = 360.0  # Pattern omnidirectionnel
    features.append(float(beamwidth))
    
    # Nombre de lobes (détection de pics)
    peaks, _ = find_peaks(AF_lin, distance=5)
    features.append(float(len(peaks)))
    
    # SLL (Sidelobe Level) : Niveau du lobe secondaire max
    if len(peaks) > 1:
        peak_vals = AF_dB[peaks]
        main = peak_vals.max()
        sides = peak_vals[peak_vals < main]
        sll = main - sides. max() if len(sides) > 0 else 40.0
    else:
        sll = 40.0
    features.append(float(sll))
    
    # Ratio Front-to-Back (avant vs arrière)
    front = AF_lin[0]                                # 0°
    back = AF_lin[len(AF_lin)//2]                    # 180°
    features. append(float(20.0 * np.log10((front + 1e-10) / (back + 1e-10))))
    
    # Directivité approximée (formule de Kraus)
    if beamwidth > 0:
        dir_db = 10.0 * np.log10(41253.0 / (beamwidth ** 2) + 1e-10)
    else:
        dir_db = 0.0
    features.append(float(dir_db))
    
    # Symétrie du pattern (avant/arrière)
    half = len(AF_lin) // 2
    symmetry = 1.0 - np.mean(np.abs(AF_lin[:half] - AF_lin[half:][::-1]))
    features.append(float(symmetry))
    
    # ========== GROUPE 6 : FFT FEATURES (10) ==========
    # Analyse spectrale (détecte périodicités angulaires)
    fft = np.fft.fft(AF_lin)
    fft_mag = np.abs(fft[:10])  # 10 premières composantes
    for f in fft_mag:
        features. append(float(f))
    
    # ========== GROUPE 7 : MOMENTS STATISTIQUES (5) ==========
    features.append(float(skew(AF_lin)))             # Skewness (asymétrie)
    features.append(float(kurtosis(AF_lin)))         # Kurtosis (aplatissement)
    features.append(float(np. percentile(AF_lin, 25)))  # 1er quartile
    features.append(float(np.percentile(AF_lin, 75)))  # 3e quartile
    features.append(float(np.percentile(AF_lin, 95)))  # 95e percentile
    
    # ========== GROUPE 8 : FEATURES ADDITIONNELS (6) ==========
    # Énergie du lobe principal
    peaks_high, _ = find_peaks(AF_lin, height=0.5*AF_lin.max(), distance=10)
    if len(peaks_high) > 0:
        features.append(float(np.sum(AF_lin[peaks_high]) / (np.sum(AF_lin) + 1e-10)))
    else:
        features.append(0.0)
    
    # Régularité de la configuration
    if len(elements) > 1:
        diffs = np.diff(elements)
        features.append(float(1.0 - np.std(diffs) / (np.mean(elements) + 1.0)))
    else:
        features.append(1.0)
    
    # Compacité
    features.append(float((sum(elements[:2]) + 1.0) / (sum(elements[3:]) + 1.0)))
    
    # Angle du lobe principal (normalisé 0-1)
    features.append(float(theta[np.argmax(AF_dB)] / (2.0 * np.pi)))
    
    # Ratio énergie basse/haute fréquence
    fft_full = np.fft.fft(AF_lin)
    fft_mag_full = np.abs(fft_full)
    cutoff = len(fft_mag_full) // 10
    low = np.sum(fft_mag_full[:cutoff])
    high = np.sum(fft_mag_full[cutoff:])
    features.append(float(low / (high + 1e-10)))
    
    # Stabilité angulaire
    features.append(float(1.0 - (np.std(AF_dB) / (np.abs(np.mean(AF_dB)) + 1e-10))))
    
    # ========== NETTOYAGE FINAL ==========
    features = np.array(features, dtype=np.float32)
    
    # Remplacement valeurs invalides : NaN→0, +Inf→1, -Inf→-1
    features = np.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0)
    
    return features


def render_image(theta, AF_dB):
    """
    Génère l'image polaire du diagramme de rayonnement.
    
    Args:
        theta: Angles (radians)
        AF_dB: Facteur de réseau en dB
    
    Returns:
        img_gray: Array (128, 128) float32 - Image niveaux de gris [0, 1]
    
    Pipeline :
    1. Normalisation dB → [0, 1] (avec clipping à 0. 05 pour éviter bruit)
    2. Création plot polaire matplotlib (128×128 pixels)
    3. Capture rendu en buffer RGBA
    4. Conversion en niveaux de gris (moyenne RGB)
    5. Resize si nécessaire (LANCZOS interpolation)
    
    ⚠️ CRITIQUE : Rendu doit être IDENTIQUE à dataset.py
    """
    from PIL import Image as PILImage
    
    # ========== NORMALISATION ==========
    # [-40, 0]dB → [0, 1]
    r_norm = (AF_dB - (-40.0)) / (0.0 - (-40.0))
    
    # Clipping minimum à 0.05 (évite artefacts de bruit)
    r_norm = np.clip(r_norm, 0.05, 1.0)
    
    # ========== CRÉATION PLOT MATPLOTLIB ==========
    # Configuration pour obtenir exactement 128×128 pixels
    dpi = 100
    fig_size = 128 / dpi  # 1. 28 inches
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    
    # Axes polaires sans marges
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), polar=True)
    
    # Tracé du pattern
    ax.plot(theta, r_norm, color='black', linewidth=2.0)
    
    # ========== SUPPRESSION ÉLÉMENTS VISUELS ==========
    # Supprimer tous les labels, grilles, ticks pour image propre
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
    
    # ========== CAPTURE DU RENDU ==========
    # Forcer le rendu et capturer le buffer RGBA
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.renderer.buffer_rgba(), dtype=np.uint8) # type: ignore
    buf = buf. reshape(fig.canvas.get_width_height()[::-1] + (4,))
    plt.close(fig)
    
    # ========== CONVERSION NIVEAUX DE GRIS ==========
    # Moyenne des canaux RGB (ignorer canal alpha)
    img_gray = np.mean(buf[:, :, :3], axis=2). astype(np.float32) / 255.0
    
    # ========== RESIZE SI NÉCESSAIRE ==========
    # Sécurité : S'assurer qu'on a bien 128×128
    if img_gray.shape[0] != 128:
        pil = PILImage.fromarray((img_gray * 255).astype(np.uint8))
        pil = pil.resize((128, 128), PILImage. Resampling.LANCZOS)
        img_gray = np.array(pil). astype(np.float32) / 255.0
    
    return img_gray


# ============================================================================
# ✅ CHARGEMENT MODÈLE
# ============================================================================

def load_model():
    """
    Charge le modèle entraîné depuis le checkpoint.
    
    Returns:
        G: Générateur en mode évaluation
    
    Raises:
        FileNotFoundError: Si best_model_hybrid. pt n'existe pas
    
    Note : Le générateur est mis en mode eval() pour désactiver dropout/batchnorm
    """
    print("\n📦 Chargement du modèle...")
    
    model_path = OUTPUT_DIR / "best_model_hybrid.pt"
    
    # Vérification existence
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle non trouvé: {model_path}")
    
    # Initialisation générateur
    G = Generator(
        noise_dim=NOISE_DIM,
        phys_dim=NUM_PHYSICS_FEATURES,
        num_classes=NUM_CLASSES,
        num_rings=MAX_RINGS
    ).to(DEVICE)
    
    # Chargement checkpoint
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    G.load_state_dict(checkpoint['generator'])
    
    # Mode évaluation
    G.eval()
    
    # Affichage infos
    epoch = checkpoint. get('epoch', 'N/A')
    val_acc = checkpoint.get('best_val_acc', 'N/A')
    
    print(f"✅ Modèle chargé (Epoch {epoch})")
    if isinstance(val_acc, float):
        print(f"   Val Accuracy: {val_acc*100:.2f}%")
    
    return G


# ============================================================================
# ✅ PRÉDICTION
# ============================================================================

def predict_configuration(G, img, physics, num_runs=5):
    """
    Prédit la configuration avec plusieurs runs (vote majoritaire).
    
    Args:
        G: Générateur en mode eval
        img: Image (128, 128) float32
        physics: Features physiques (50,) float32
        num_runs: Nombre de runs avec bruits différents (défaut: 5)
    
    Returns:
        final_pred: Array (5,) - Prédiction finale (vote majoritaire)
        final_probs: Liste de 5 arrays (11,) - Probabilités moyennes par anneau
        all_preds: Array (5, 5) - Toutes les prédictions (pour analyse variance)
    
    Principe :
    - Le modèle est stochastique (bruit aléatoire en entrée)
    - 5 runs permettent de mesurer confiance et cohérence
    - Vote majoritaire : Classe la plus fréquente pour chaque anneau
    - Probabilités moyennes : Moyenne des softmax sur les 5 runs
    
    Pourquoi 5 runs (vs 10 dans test. py) ? 
    - Compromis rapidité/robustesse pour usage interactif
    - 5 runs suffisent pour vote majoritaire stable
    """
    predictions = []     # Prédictions de chaque run
    probabilities = []   # Probabilités de chaque run
    
    # Désactiver gradients
    with torch.no_grad():
        # Boucle sur les runs
        for run in range(num_runs):
            # Seed différent pour chaque run
            torch.manual_seed(run * 42)
            
            # ========== PRÉPARATION TENSORS ==========
            # Ajout dimensions batch (B=1)
            img_tensor = torch.from_numpy(img[np.newaxis, np.newaxis, :, :]).float().to(DEVICE)
            phys_tensor = torch.from_numpy(physics[np.newaxis, :]). float().to(DEVICE)
            
            # Génération bruit aléatoire (différent chaque run)
            noise = torch.randn(1, NOISE_DIM, device=DEVICE)
            
            # ========== FORWARD PASS ==========
            logits, _ = G(img_tensor, noise, phys_tensor)
            
            # Calcul probabilités (softmax)
            probs = torch.softmax(logits, dim=2)  # (1, 5, 11)
            
            # Prédiction discrète (argmax)
            preds = torch.argmax(logits, dim=2)   # (1, 5)
            
            # Stockage (conversion CPU)
            predictions.append(preds[0].cpu().numpy())
            probabilities. append(probs[0].cpu().numpy())
    
    # ========== AGRÉGATION DES RUNS ==========
    predictions = np.array(predictions)  # (num_runs, 5)
    
    final_pred = []
    final_probs = []
    
    # Pour chaque anneau
    for ring in range(MAX_RINGS):
        # ========== VOTE MAJORITAIRE ==========
        # Trouver la classe la plus fréquente
        values, counts = np.unique(predictions[:, ring], return_counts=True)
        majority = values[np.argmax(counts)]
        final_pred.append(majority)
        
        # ========== PROBABILITÉS MOYENNES ==========
        # Moyenne des softmax sur tous les runs
        avg_prob = np.mean([p[ring] for p in probabilities], axis=0)  # (11,)
        final_probs.append(avg_prob)
    
    return np.array(final_pred), final_probs, predictions


# ============================================================================
# ✅ VISUALISATION
# ============================================================================

def visualize_comparison(theta, AF_dB, true_config, pred_config, probs, all_preds, freq, theta0, save_path):
    """
    Génère visualisation comparative complète.
    
    Args:
        theta: Angles d'observation
        AF_dB: Facteur de réseau en dB
        true_config: Configuration réelle (saisie utilisateur)
        pred_config: Configuration prédite (vote majoritaire)
        probs: Probabilités moyennes par anneau
        all_preds: Toutes les prédictions (5 runs)
        freq: Fréquence (Hz)
        theta0: Angle de pointage (degrés)
        save_path: Chemin de sauvegarde (Path object)
    
    Sortie:
        Figure 3×3 avec :
          [0,:2] Diagramme polaire
          [0,2]  Configuration (texte)
          [1,:]  Comparaison bar plot (vrai vs prédit)
          [2,:2] Probabilités de prédiction
          [2,2]  Résultats (texte)
    
    Couleur adaptative (subplot [2,2]) :
    - Vert : 100% accuracy (parfait)
    - Jaune : 60-99% accuracy (bon)
    - Rouge : <60% accuracy (mauvais)
    """
    # Figure 3 lignes × 3 colonnes
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # ========== SUBPLOT 1 : DIAGRAMME DE RAYONNEMENT ==========
    ax1 = fig.add_subplot(gs[0, :2], polar=True)
    
    # Normalisation pour affichage
    r_norm = (AF_dB - (-40)) / (0 - (-40))
    r_norm = np.clip(r_norm, 0.05, 1.0)
    
    # Tracé avec remplissage
    ax1. plot(theta, r_norm, 'b-', linewidth=2.5, label='Pattern')
    ax1.fill_between(theta, 0, r_norm, alpha=0.3)
    
    ax1.set_title('Diagramme de Rayonnement Généré', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right', fontsize=12)
    
    # ========== SUBPLOT 2 : CONFIGURATION (TEXTE) ==========
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    
    # Tableau ASCII formaté
    config_text = f"""
╔═══════════════════════════════════╗
║        CONFIGURATION              ║
╠═══════════════════════════════════╣
║                                   ║
║  Fréquence:  {freq/1e9:.2f} GHz           ║
║  Angle:      {theta0:.1f}°                ║
║  Total:      {sum(true_config)} éléments        ║
║                                   ║
║  VRAIE CONFIG:                    ║
║    Ring 1: {true_config[0]:2d} éléments         ║
║    Ring 2: {true_config[1]:2d} éléments         ║
║    Ring 3: {true_config[2]:2d} éléments         ║
║    Ring 4: {true_config[3]:2d} éléments         ║
║    Ring 5: {true_config[4]:2d} éléments         ║
║                                   ║
╚═══════════════════════════════════╝
    """
    
    ax2. text(0.5, 0.5, config_text, fontsize=11, family='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5, pad=1))
    
    # ========== SUBPLOT 3 : COMPARAISON BAR PLOT ==========
    ax3 = fig.add_subplot(gs[1, :])
    
    x = np.arange(MAX_RINGS)
    width = 0.35
    
    # Barres juxtaposées
    bars1 = ax3.bar(x - width/2, true_config, width, label='Vraie Config', 
                    color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax3.bar(x + width/2, pred_config, width, label='Prédiction', 
                    color='coral', alpha=0.8, edgecolor='black', linewidth=1.5)
    
    ax3.set_xlabel('Ring', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Nombre d\'éléments', fontsize=14, fontweight='bold')
    ax3.set_title('Comparaison Vraie Config vs Prédiction', fontsize=16, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'Ring {i+1}' for i in range(MAX_RINGS)])
    ax3. legend(fontsize=12)
    ax3.grid(axis='y', alpha=0.3)
    ax3.set_ylim(0, 10.5)
    
    # ========== ANNOTATIONS ==========
    for i, (bar1, bar2, true, pred) in enumerate(zip(bars1, bars2, true_config, pred_config)):
        # Valeur vraie
        ax3.text(bar1.get_x() + bar1.get_width()/2, bar1.get_height() + 0.2,
                f'{true}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Valeur prédite
        ax3.text(bar2.get_x() + bar2.get_width()/2, bar2.get_height() + 0.2,
                f'{pred}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Indicateur visuel : ✅ si correct, ❌ si erreur
        if true == pred:
            ax3. plot(i, 10, 'g*', markersize=20, label='Correct' if i == 0 else '')
        else:
            ax3.plot(i, 10, 'rx', markersize=15, markeredgewidth=3, label='Erreur' if i == 0 else '')
    
    # ========== SUBPLOT 4 : PROBABILITÉS DE PRÉDICTION ==========
    ax4 = fig.add_subplot(gs[2, :2])
    
    # Pour chaque anneau
    for ring in range(MAX_RINGS):
        prob = probs[ring]          # Probabilités (11,)
        pred_val = pred_config[ring]  # Classe prédite
        true_val = true_config[ring]  # Classe vraie
        
        # Positions x (espacées par groupe)
        x_pos = np.arange(NUM_CLASSES)
        
        # Couleur : Vert pour classe prédite, gris pour autres
        colors = ['green' if i == pred_val else 'lightgray' for i in range(NUM_CLASSES)]
        
        # Bar plot (offset par anneau)
        ax4.bar(x_pos + ring * (NUM_CLASSES + 1), prob, color=colors, alpha=0.7, 
               edgecolor='black', linewidth=0.5)
        
        # Marquer vraie valeur si différente de prédiction
        if true_val != pred_val:
            ax4.axvline(true_val + ring * (NUM_CLASSES + 1), color='red', 
                       linestyle='--', linewidth=2, alpha=0.7)
        
        # Label du groupe
        ax4.text(5.5 + ring * (NUM_CLASSES + 1), 0.9, f'Ring {ring+1}', 
                ha='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax4.set_xlabel('Nombre d\'éléments (par ring)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Probabilité', fontsize=12, fontweight='bold')
    ax4.set_title('Probabilités de Prédiction par Ring', fontsize=14, fontweight='bold')
    ax4.set_ylim(0, 1)
    ax4.grid(axis='y', alpha=0.3)
    
    # ========== SUBPLOT 5 : RÉSULTATS (TEXTE) ==========
    ax5 = fig.add_subplot(gs[2, 2])
    ax5.axis('off')
    
    # Calcul accuracy
    correct = (true_config == pred_config).sum()
    accuracy = correct / MAX_RINGS * 100
    
    # Analyse variance des prédictions (sur les 5 runs)
    variance_text = []
    for ring in range(MAX_RINGS):
        unique = len(np.unique(all_preds[:, ring]))
        variance_text.append(f"Ring {ring+1}: {unique} valeurs")
    
    # Tableau récapitulatif
    results_text = f"""
╔═══════════════════════════════════╗
║          RÉSULTATS                ║
╠═══════════════════════════════════╣
║                                   ║
║  Correct:    {correct} / {MAX_RINGS}                  ║
║  Accuracy:   {accuracy:.2f}%                 ║
║                                   ║
║  ERREURS:                         ║
"""
    
    # Liste des erreurs
    for ring in range(MAX_RINGS):
        if true_config[ring] != pred_config[ring]:
            results_text += f"║    Ring {ring+1}: {true_config[ring]} → {pred_config[ring]} (❌)       ║\n"
    
    if correct == MAX_RINGS:
        results_text += "║    Aucune erreur !  ✅             ║\n"
    
    # Variance des runs
    results_text += f"""║                                   ║
║  VARIANCE (5 runs):               ║
"""
    
    for vtext in variance_text:
        results_text += f"║    {vtext:30s}║\n"
    
    results_text += """║                                   ║
╚═══════════════════════════════════╝
    """
    
    # Couleur adaptative selon accuracy
    color = 'lightgreen' if accuracy == 100 else 'lightyellow' if accuracy >= 60 else 'lightcoral'
    
    ax5.text(0.5, 0.5, results_text, fontsize=10, family='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor=color, alpha=0.5, pad=1))
    
    # Titre global
    plt.suptitle('TEST MANUEL - COMPARAISON VRAIE CONFIG vs PRÉDICTION', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Sauvegarde
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✅ Sauvegardé: {save_path. name}")
    plt.close()


# ============================================================================
# ✅ INTERFACE UTILISATEUR (MODIFIÉE)
# ============================================================================

def get_user_input():
    """
    Interface de saisie utilisateur (VERSION SIMPLIFIÉE). 
    
    Returns:
        elements: Liste [n1, n2, n3, n4, n5] - Saisie manuelle
        freq: Fréquence (Hz) - GÉNÉRÉE ALÉATOIREMENT
        theta0: Angle (degrés) - GÉNÉRÉ ALÉATOIREMENT
    
    MODIFICATION : Utilisateur saisit UNIQUEMENT l'architecture
    - Fréquence tirée aléatoirement parmi [1, 2. 45, 5] GHz
    - Angle tiré aléatoirement entre 0 et 180°
    
    Avantages :
    - Simplification de l'interface
    - Test sur configurations variées (robustesse)
    - Focus sur l'architecture (cœur du problème)
    """
    print("\n" + "=" * 80)
    print("📝 SAISIE DE LA CONFIGURATION")
    print("=" * 80)
    
    # ========== SAISIE ARCHITECTURE (MANUELLE) ==========
    print(f"\nSaisissez le nombre d'éléments par ring (0-10):")
    elements = []
    for i in range(MAX_RINGS):
        while True:
            try:
                n = int(input(f"  Ring {i+1}: "))
                if 0 <= n <= 10:
                    elements.append(n)
                    break
                else:
                    print(f"    ❌ Doit être entre 0 et 10")
            except ValueError:
                print(f"    ❌ Entrez un nombre entier")
    
    # ========== GÉNÉRATION FRÉQUENCE (ALÉATOIRE) ==========
    freq = np.random. choice(CARRIER_FREQS)
    print(f"\n🎲 Fréquence générée aléatoirement : {freq/1e9:.2f} GHz")
    
    # ========== GÉNÉRATION ANGLE (ALÉATOIRE) ==========
    theta0 = np.random.uniform(0.0, 180.0)
    print(f"🎲 Angle généré aléatoirement : {theta0:.1f}°")
    
    return elements, freq, theta0


def print_summary(elements, freq, theta0):
    """
    Affiche résumé de la configuration complète.
    
    Args:
        elements: Configuration des anneaux
        freq: Fréquence (Hz)
        theta0: Angle de pointage (degrés)
    
    Format : Tableau ASCII avec toutes les infos
    """
    print("\n" + "=" * 80)
    print("📋 RÉSUMÉ DE LA CONFIGURATION")
    print("=" * 80)
    print(f"  Fréquence:     {freq/1e9:.2f} GHz (générée aléatoirement)")
    print(f"  Angle:         {theta0:.1f}° (généré aléatoirement)")
    print(f"  Configuration: {elements} (saisie manuelle)")
    print(f"  Total:         {sum(elements)} éléments")
    print("=" * 80)


# ============================================================================
# ✅ FONCTION PRINCIPALE
# ============================================================================

def main():
    """
    Pipeline interactif de test manuel.
    
    Boucle infinie permettant de tester plusieurs configurations :
    1. Saisie architecture (manuelle)
    2.  Génération fréquence et angle (aléatoire)
    3. Simulation pattern EM
    4. Extraction features physiques
    5. Génération image polaire
    6. Prédiction (5 runs avec vote majoritaire)
    7. Affichage résultats console
    8. Génération visualisation complète
    9. Sauvegarde PNG
    10. Demande continuation (o/n)
    
    Gestion erreurs :
    - KeyboardInterrupt : Arrêt propre (Ctrl+C)
    - Exception : Traceback complet
    
    Sorties :
    - manual_test_001.png, manual_test_002.png, etc.
    - Affichage console détaillé
    """
    
    # ========== CHARGEMENT MODÈLE (UNE SEULE FOIS) ==========
    G = load_model()
    
    # Compteur de tests
    test_num = 1
    
    # ========== BOUCLE INTERACTIVE ==========
    while True:
        # ========== ÉTAPE 1 : SAISIE UTILISATEUR ==========
        elements, freq, theta0 = get_user_input()
        print_summary(elements, freq, theta0)
        
        # ========== ÉTAPE 2 : SIMULATION PATTERN EM ==========
        print("\n🔄 Génération du diagramme de rayonnement...")
        theta, AF_dB = simulate_antenna(elements, freq, theta0)
        print("  ✅ Diagramme généré")
        
        # ========== ÉTAPE 3 : EXTRACTION FEATURES ==========
        print("\n🔄 Extraction des features physiques...")
        physics = extract_physics_features(theta, AF_dB, elements)
        print(f"  ✅ {len(physics)} features extraites")
        
        # ========== ÉTAPE 4 : GÉNÉRATION IMAGE ==========
        print("\n🔄 Génération de l'image...")
        img = render_image(theta, AF_dB)
        print("  ✅ Image générée (128×128)")
        
        # ========== ÉTAPE 5 : PRÉDICTION ==========
        print("\n🔄 Prédiction avec le modèle (5 runs)...")
        pred_config, probs, all_preds = predict_configuration(G, img, physics, num_runs=5)
        print("  ✅ Prédiction terminée")
        
        # ========== ÉTAPE 6 : AFFICHAGE RÉSULTATS ==========
        print("\n" + "=" * 80)
        print("📊 RÉSULTATS")
        print("=" * 80)
        print(f"  Configuration vraie: {elements}")
        print(f"  Configuration prédite: {list(pred_config)}")
        
        # Calcul accuracy
        correct = (np.array(elements) == pred_config).sum()
        accuracy = correct / MAX_RINGS * 100
        
        print(f"\n  Correct: {correct} / {MAX_RINGS}")
        print(f"  Accuracy: {accuracy:.2f}%")
        
        # Liste des erreurs
        if correct == MAX_RINGS:
            print("\n  ✅ PRÉDICTION PARFAITE !")
        else:
            print("\n  Erreurs:")
            for i in range(MAX_RINGS):
                if elements[i] != pred_config[i]:
                    print(f"    ❌ Ring {i+1}: {elements[i]} → {pred_config[i]}")
        
        # ========== ÉTAPE 7 : VISUALISATION ==========
        print("\n🎨 Génération de la visualisation...")
        save_path = RESULTS_DIR / f"manual_test_{test_num:03d}.png"
        visualize_comparison(theta, AF_dB, elements, pred_config, probs, all_preds, freq, theta0, save_path)
        
        print(f"\n📁 Résultat sauvegardé: {save_path}")
        
        # ========== ÉTAPE 8 : CONTINUATION ?  ==========
        print("\n" + "=" * 80)
        cont = input("Nouveau test ? (o/n): ").strip().lower()
        if cont not in ['o', 'oui', 'y', 'yes']:
            break
        
        test_num += 1
        print("\n\n")
    
    # ========== CONFIRMATION FINALE ==========
    print("\n" + "=" * 80)
    print("🎉 TESTS MANUELS TERMINÉS")
    print("=" * 80)
    print(f"Résultats sauvegardés dans: {RESULTS_DIR}")


# ============================================================================
# ✅ POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Arrêt propre si Ctrl+C
        print("\n\n⚠️ Arrêt par l'utilisateur")
    except Exception as e:
        # Affichage erreur complète
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()