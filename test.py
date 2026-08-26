#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_compare_single.py
Test interactif : Compare architecture réelle vs prédite pour un échantillon

Fonctionnalités:  
- Choisir l'index de l'échantillon test
- Afficher architecture réelle vs prédite
- Comparer les 2 diagrammes de rayonnement sur le même graphique
- Afficher les métriques : Gain max, True SSL, HPBW, MAE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import find_peaks

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
RESULTS_DIR = BASE_DIR / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_PHYSICS_FEATURES = 50
NUM_CLASSES = 11
MAX_RINGS = 5
NOISE_DIM = 128

# ============================================================================
# INDEX DE L'ÉCHANTILLON À TESTER (MODIFIER ICI OU PAR CLI)
# ============================================================================
SAMPLE_INDEX = 15  # <-- Changez cette valeur pour tester un autre échantillon (0 à 9999)

# Constantes physiques
C = 3e8
R0_LAMBDA = 0.2
DELTA_R_LAMBDA = 0.5


# ============================================================================
# ARCHITECTURE DU MODÈLE
# ============================================================================

class SelfAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.q = nn.Conv2d(channels, channels // 8, 1)
        self.k = nn.Conv2d(channels, channels // 8, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        q = self.q(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.k(x).view(B, -1, H * W)
        attn = F.softmax(torch.bmm(q, k), dim=-1)
        v = self.v(x).view(B, -1, H * W)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.enc = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout2d(0.1),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Dropout2d(0.1),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
        )
        
        self.attn = SelfAttention(256)
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2), nn.Dropout2d(0.2),
            nn.Conv2d(512, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
        )
        
        self.noise_fc = nn.Sequential(
            nn.Linear(NOISE_DIM, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(),
        )
        
        self.physics_fc = nn.Sequential(
            nn.Linear(NUM_PHYSICS_FEATURES, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3),
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(1024, 768), nn.LayerNorm(768), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(768, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.5),
        )
        
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, NUM_CLASSES))
            for _ in range(MAX_RINGS)
        ])
        
        self.reg = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, MAX_RINGS)
        )

    def forward(self, img, noise, phys):
        x = self.enc(img)
        x = self.attn(x)
        x = self.enc2(x)
        x = x.view(x.size(0), -1)
        
        n = self.noise_fc(noise)
        p = self.physics_fc(phys)
        
        fused = self.fusion(torch.cat([x, n, p], dim=1))
        
        logits = torch.stack([head(fused) for head in self.heads], dim=1)
        reg_out = self.reg(fused)
        
        return logits, reg_out


# ============================================================================
# SIMULATION ÉLECTROMAGNÉTIQUE
# ============================================================================

def simulate_antenna(elements, freq, theta0_deg):
    """
    Simule le diagramme de rayonnement.
    Utilise la MÊME formule que dataset.py pour cohérence.
    Retourne : theta, AF_complex, AF_dB
    """
    lam = C / freq
    k = 2.0 * np.pi / lam
    theta = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    AF = np.zeros(theta.shape, dtype=np.complex128)
    theta0 = np.radians(theta0_deg)
    
    r0 = R0_LAMBDA * lam
    delta_r = DELTA_R_LAMBDA * lam
    radii = [r0 + delta_r * i for i in range(MAX_RINGS)]
    
    # Boucle sur chaque anneau (FORMULE IDENTIQUE À dataset.py)
    for r, n_elem in zip(radii, elements):
        n = int(n_elem)
        if n <= 0:
            continue
        
        # Positions angulaires des éléments (répartition uniforme)
        phis = 2.0 * np.pi * np.arange(n) / n
        
        # Calcul des contributions de phase (MÊME FORMULE QUE dataset.py)
        cos_diff = np.cos(-phis)
        sin_theta = np.sin(theta)
        
        # Terme de phase : k·r·(cos(-phi)·sin(theta) - sin(theta0)·cos(-phi))
        term = k * r * (np.outer(cos_diff, sin_theta) - np.sin(theta0) * cos_diff[:, None])
        
        # Somme cohérente des contributions
        AF += np.sum(np.exp(1j * term), axis=0)
    
    # Conversion en dB (normalisé pour affichage)
    AF_abs = np.abs(AF)
    AF_norm = AF_abs / (AF_abs.max() + np.finfo(float).eps)
    AF_dB = 20.0 * np.log10(AF_norm + np.finfo(float).eps)
    AF_dB = np.clip(AF_dB, -40.0, 0.0)
    
    return theta, AF, AF_dB


# ============================================================================
# EXTRACTION MÉTRIQUES
# ============================================================================

def extract_metrics(theta, AF_complex, AF_dB):
    """
    Extrait les métriques clés selon les spécifications : 
    - Gain du lobe principal (NON NORMALISÉ)
    - True Side Lobe Gain (SLL)
    - HPBW
    """
    theta_deg = np.degrees(theta)
    
    # ========== 1. GAIN MAX NON NORMALISÉ ==========
    AF_abs = np.abs(AF_complex)
    maxVal = np.max(AF_abs)
    gain_main_lobe = 20 * np.log10(maxVal + np.finfo(float).eps)
    
    # ========== 2. HPBW (Half-Power Beamwidth) ==========
    maxVal_dB = np.max(AF_dB)
    maxIdx = np.argmax(AF_dB)
    halfPower = maxVal_dB - 3.0
    
    # Extension périodique
    AF_dB_ext = np.concatenate([AF_dB, AF_dB, AF_dB])
    theta_deg_ext = np.concatenate([theta_deg - 360, theta_deg, theta_deg + 360])
    maxIdx_ext = maxIdx + len(theta_deg)
    
    # Chercher limites à -3dB
    leftIdx_ext = np.where(AF_dB_ext[:maxIdx_ext] <= halfPower)[0]
    leftIdx_ext = leftIdx_ext[-1] if len(leftIdx_ext) > 0 else None
    
    rightIdx_ext = np.where(AF_dB_ext[maxIdx_ext:] <= halfPower)[0]
    rightIdx_ext = (rightIdx_ext[0] + maxIdx_ext) if len(rightIdx_ext) > 0 else None
    
    if leftIdx_ext is None or rightIdx_ext is None:
        HPBW = 180.0
    else:
        HPBW = theta_deg_ext[rightIdx_ext] - theta_deg_ext[leftIdx_ext]
    
    # ========== 3. TRUE SIDE LOBE LEVEL (SSL) ==========
    # Normalisation linéaire pour détection pics
    AF_norm = AF_abs / (maxVal + np.finfo(float).eps)
    peaks, _ = find_peaks(AF_norm, distance=5)
    
    if len(peaks) == 0:
        true_SSL_gain = 0.0
    else:
        pk = AF_norm[peaks]
        sorted_idx = np.argsort(pk)[::-1]
        sorted_pk = pk[sorted_idx]
        
        # Séparer lobe principal des lobes secondaires (threshold = 1 dB)
        threshold_dB = 1.0
        main_lobes_idx = np.where(
            20 * np.log10(sorted_pk + np.finfo(float).eps) >= 
            20 * np.log10(sorted_pk[0] + np.finfo(float).eps) - threshold_dB
        )[0]
        
        side_lobe_idx = np.setdiff1d(np.arange(len(sorted_pk)), main_lobes_idx)
        
        if len(side_lobe_idx) > 0:
            # Gain absolu (non relatif) du premier lobe secondaire
            true_SSL_gain = 20 * np.log10(sorted_pk[side_lobe_idx[0]] + np.finfo(float).eps)
        else:
            true_SSL_gain = 0.0
    
    return {
        'gain_main_lobe': gain_main_lobe,
        'hpbw': HPBW,
        'true_SSL_gain': true_SSL_gain
    }


# ============================================================================
# CHARGEMENT
# ============================================================================

def load_model():
    """Charge le modèle entraîné."""
    model_path = OUTPUT_DIR / "best_model_hybrid.pt"
    
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle non trouvé: {model_path}")
    
    G = Generator().to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    G.load_state_dict(checkpoint['generator'])
    G.eval()
    
    return G


def load_test_data():
    """Charge le test set complet."""
    test_path = DATA_DIR / "test.pt"
    
    if not test_path.exists():
        raise FileNotFoundError(f"Test set non trouvé: {test_path}")
    
    data = torch.load(test_path, weights_only=False)
    
    return data['images'], data['physics'], data['labels'], data.get('metadata', None)


# ============================================================================
# PRÉDICTION
# ============================================================================

def predict_configuration(G, img, physics, num_runs=5):
    """Prédit la configuration avec vote majoritaire."""
    predictions = []
    
    with torch.no_grad():
        for run in range(num_runs):
            torch.manual_seed(run * 42)
            
            img_tensor = img.unsqueeze(0).to(DEVICE)
            phys_tensor = physics.unsqueeze(0).to(DEVICE)
            noise = torch.randn(1, NOISE_DIM, device=DEVICE)
            
            logits, _ = G(img_tensor, noise, phys_tensor)
            preds = torch.argmax(logits, dim=2)
            predictions.append(preds[0].cpu().numpy())
    
    predictions = np.array(predictions)
    final_pred = []
    
    for ring in range(MAX_RINGS):
        values, counts = np.unique(predictions[:, ring], return_counts=True)
        majority = values[np.argmax(counts)]
        final_pred.append(majority)
    
    return np.array(final_pred)


# ============================================================================
# FONCTION PRINCIPALE DE TEST ET VISUALISATION
# ============================================================================

def test_and_compare_sample(sample_idx, G, images, physics, labels, metadata=None, show_plot=False):
    """
    Fonction principale de test et comparaison pour un échantillon.
    """
    
    print("\n" + "="*80)
    print(f"TEST ET COMPARAISON - ÉCHANTILLON #{sample_idx}")
    print("="*80)
    
    # ========== CHARGEMENT DONNÉES ==========
    img = images[sample_idx]
    phys = physics[sample_idx]
    true_config = labels[sample_idx].numpy() if isinstance(labels[sample_idx], torch.Tensor) else np.array(labels[sample_idx])
    
    # Récupérer métadonnées si disponibles
    if metadata and sample_idx < len(metadata):
        meta = metadata[sample_idx]
        freq = meta.get('frequency_ghz', 2.45) * 1e9
        theta0 = meta.get('theta0_deg', 90.0)
    else:
        freq = 2.45e9
        theta0 = 90.0
    
    # ========== PRÉDICTION ==========
    pred_config = predict_configuration(G, img, phys, num_runs=5)
    
    # ========== SIMULATION DES DIAGRAMMES ==========
    print("📡 Simulation des diagrammes de rayonnement...")
    theta_true, AF_complex_true, AF_dB_true = simulate_antenna(true_config.tolist(), freq, theta0)
    theta_pred, AF_complex_pred, AF_dB_pred = simulate_antenna(pred_config.tolist(), freq, theta0)
    
    # ========== EXTRACTION MÉTRIQUES ==========
    metrics_true = extract_metrics(theta_true, AF_complex_true, AF_dB_true)
    metrics_pred = extract_metrics(theta_pred, AF_complex_pred, AF_dB_pred)
    
    # ========== CALCUL ERREURS ABSOLUES (MAE) ==========
    mae_config = np.abs(true_config - pred_config).mean()
    mae_gain = abs(metrics_true['gain_main_lobe'] - metrics_pred['gain_main_lobe'])
    mae_hpbw = abs(metrics_true['hpbw'] - metrics_pred['hpbw'])
    mae_ssl = abs(metrics_true['true_SSL_gain'] - metrics_pred['true_SSL_gain'])
    
    # ========== CALCUL ERREURS RELATIVES (%) ==========
    max_main_lobe_gain = 40.40  # Gain max typique en dB
    max_true_SSL_gain = 30.0   # SSL max typique en dB
    
    # Poids pour l'erreur globale
    w1 = 0.33  # Poids gain lobe principal
    w2 = 0.33  # Poids True SSL
    w3 = 0.34  # Poids HPBW
    
    # Calcul des erreurs relatives
    err_rel_main_lobe_gain = 100 * (abs(metrics_pred['gain_main_lobe'] - metrics_true['gain_main_lobe']) / (abs(max_main_lobe_gain) + 1e-8))
    err_rel_true_SSL_gain  = 100 * (abs(metrics_pred['true_SSL_gain'] - metrics_true['true_SSL_gain']) / (abs(max_true_SSL_gain) + 1e-8))
    err_rel_HPBW           = 100 * (abs(metrics_pred['hpbw'] - metrics_true['hpbw']) / (180 + 1e-8))
    
    # Erreur globale pondérée
    error_pred_global = (w1 * err_rel_main_lobe_gain + w2 * err_rel_true_SSL_gain + w3 * err_rel_HPBW)
    
    # ========== AFFICHAGE CONSOLE ==========
    print("\n" + "="*80)
    print(" ARCHITECTURES")
    print("="*80)
    
    print("\n  Architecture RÉELLE:")
    for i in range(MAX_RINGS):
        print(f"    Ring {i+1}: {true_config[i]:2d} éléments")
    print(f"    Total:    {true_config.sum():2d} éléments")
    
    print("\n  Architecture PRÉDITE:")
    for i in range(MAX_RINGS):
        status = "✅" if true_config[i] == pred_config[i] else "❌"
        print(f"    Ring {i+1}: {pred_config[i]:2d} éléments {status}")
    print(f"    Total:    {pred_config.sum():2d} éléments")
    
    correct = (true_config == pred_config).sum()
    print(f"\n  Anneaux corrects: {correct}/{MAX_RINGS} ({correct/MAX_RINGS*100:.1f}%)")
    
    # ========== AFFICHAGE MÉTRIQUES ==========
    print(f"\ntheta0deg                 : {theta0:.2f}°")
    print(f"Fréquence                 : {freq/1e9:.2f} GHz")

    print("\n--- Performances Référence ---")
    print(f"Gain du lobe principal : {metrics_true['gain_main_lobe']:>.2f} dB")
    print(f"True Side Lobe Gain   : {metrics_true['true_SSL_gain']:>.2f} dB")
    print(f"HPBW                  : {metrics_true['hpbw']:>.2f}°")
    
    print("\n--- Performances Prédiction ---")
    print(f"Gain du lobe principal : {metrics_pred['gain_main_lobe']:>.2f} dB")
    print(f"True Side Lobe Gain   : {metrics_pred['true_SSL_gain']:>.2f} dB")
    print(f"HPBW                  : {metrics_pred['hpbw']:>.2f}°")
    
    print("\n=== Erreurs absolues (MAE) entre prédiction et référence ===")
    print(f"Erreur Gain Lobe Principal : {mae_gain:.2f} dB")
    print(f"Erreur True SSL Gain      : {mae_ssl:.2f} dB")
    print(f"Erreur HPBW               : {mae_hpbw:.2f} degrés")
    
    print("\n=== Erreurs relatives de prédiction (%) ===")
    print(f"Erreur relative Gain Lobe Principal : {err_rel_main_lobe_gain:.2f} %")
    print(f"Erreur relative True SSL Gain      : {err_rel_true_SSL_gain:.2f} %")
    print(f"Erreur relative HPBW               : {err_rel_HPBW:.2f} %")
    
    print(f"\nErreur globale de prédiction pondérée : {error_pred_global:.2f} %")
    
    # ========== VISUALISATION ==========
    print("\n🎨 Génération de la visualisation...")
    
    fig = plt.figure(figsize=(16, 10))
    
    # Conversion angles en degrés pour affichage
    theta_deg_true = np.degrees(theta_true)
    theta_deg_pred = np.degrees(theta_pred)
    
    # ========== SUBPLOT 1: DIAGRAMME POLAIRE ==========
    ax1 = plt.subplot(2, 2, 1, projection='polar')
    
    # Normalisation pour affichage polaire [0, 1]
    AF_norm_true = (AF_dB_true - (-40)) / 40
    AF_norm_pred = (AF_dB_pred - (-40)) / 40
    AF_norm_true = np.clip(AF_norm_true, 0, 1)
    AF_norm_pred = np.clip(AF_norm_pred, 0, 1)
    
    ax1.plot(theta_true, AF_norm_true, 'b-', linewidth=2.5, label='Réel', alpha=0.8)
    ax1.plot(theta_pred, AF_norm_pred, 'r--', linewidth=2.5, label='Prédit', alpha=0.8)
    
    ax1.set_ylim(0, 1)
    ax1.set_title('Diagramme Polaire Normalisé', fontsize=14, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # ========== SUBPLOT 2: DIAGRAMME CARTÉSIEN (dB) ==========
    ax2 = plt.subplot(2, 2, 2)
    
    ax2.plot(theta_deg_true, AF_dB_true, 'b-', linewidth=2.5, label='Réel', alpha=0.8)
    ax2.plot(theta_deg_pred, AF_dB_pred, 'r--', linewidth=2.5, label='Prédit', alpha=0.8)
    
    ax2.axhline(metrics_true['gain_main_lobe'] - 3, color='gray', linestyle=':', alpha=0.5, label='-3dB')
    
    ax2.set_xlabel('Angle (degrés)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Gain (dB)', fontsize=12, fontweight='bold')
    ax2.set_title('Diagramme de Rayonnement (dB)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)
    ax2.set_xlim(0, 360)
    ax2.set_ylim(-40, 5)
    
    # ========== SUBPLOT 3: COMPARAISON ARCHITECTURES ==========
    ax3 = plt.subplot(2, 2, 3)
    
    x_pos = np.arange(MAX_RINGS)
    width = 0.35
    
    bars1 = ax3.bar(x_pos - width/2, true_config, width, label='Réel', 
                    color='blue', alpha=0.7, edgecolor='black', linewidth=1.5)
    bars2 = ax3.bar(x_pos + width/2, pred_config, width, label='Prédit', 
                    color='red', alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Annotations
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        h1 = bar1.get_height()
        h2 = bar2.get_height()
        ax3.text(bar1.get_x() + bar1.get_width()/2, h1 + 0.3, f'{int(h1)}', 
                ha='center', fontsize=10, fontweight='bold')
        ax3.text(bar2.get_x() + bar2.get_width()/2, h2 + 0.3, f'{int(h2)}', 
                ha='center', fontsize=10, fontweight='bold')
        
        # Marquer différences
        if true_config[i] != pred_config[i]:
            ax3.text(i, max(h1, h2) + 1, '❌', ha='center', fontsize=12, color='red')
        else:
            ax3.text(i, max(h1, h2) + 1, '✅', ha='center', fontsize=12, color='green')
    
    ax3.set_xlabel('Anneau', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Nombre d\'éléments', fontsize=12, fontweight='bold')
    ax3.set_title('Comparaison Architectures', fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'Ring {i+1}' for i in range(MAX_RINGS)])
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_ylim(0, 12)
    
    # ========== SUBPLOT 4: IMAGE D'ENTRÉE BRUTE ==========
    ax4 = plt.subplot(2, 2, 4)
    
    # Afficher l'image brute
    img_display = img.squeeze().cpu().numpy() if isinstance(img, torch.Tensor) else np.array(img).squeeze()
    
    ax4.imshow(img_display, cmap='gray', aspect='auto', vmin=0, vmax=1)
    ax4.set_title("Image d'Entrée (Diagramme Brut)", fontsize=14, fontweight='bold')
    ax4.set_xlabel('Index', fontsize=12)
    ax4.set_ylabel('Index', fontsize=12)
    
    # ========== TITRE GLOBAL ==========
    fig.suptitle(f'Comparaison Réel vs Prédit - Échantillon #{sample_idx}', 
                fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    
    # ========== SAUVEGARDE ==========
    save_path = RESULTS_DIR / f"compare_sample_{sample_idx:05d}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure sauvegardée: {save_path.name}")
    
    if show_plot:
        plt.show()
    plt.close(fig)
    
    print("\n" + "="*80)
    print("TEST TERMINÉ")
    print("="*80)
    return pred_config, metrics_true, metrics_pred


# ============================================================================
# INTERFACE UTILISATEUR
# ============================================================================

def main():
    """Point d'entrée principal - utilise la variable SAMPLE_INDEX définie en haut du fichier."""
    import sys
    
    idx = SAMPLE_INDEX
    if len(sys.argv) > 1:
        try:
            idx = int(sys.argv[1])
        except ValueError:
            pass
    
    print("\n" + "="*80)
    print(" TEST - COMPARAISON RÉEL VS PRÉDIT")
    print("="*80)
    
    try:
        # Chargement modèle
        print("\n Chargement du modèle...")
        G = load_model()
        print(" Modèle chargé avec succès")
        
        # Chargement données test
        print("\n Chargement des données test...")
        images, physics, labels, metadata = load_test_data()
        print(f" {len(images):,} échantillons disponibles")
        
        # Validation de l'index
        if not 0 <= idx < len(images):
            print(f"\n ERREUR: SAMPLE_INDEX={idx} invalide. Doit être entre 0 et {len(images)-1}")
            return
        
        print(f"\n>>> Test de l'échantillon #{idx}")
        
        # Lancer le test
        test_and_compare_sample(idx, G, images, physics, labels, metadata)
            
    except KeyboardInterrupt:
        print("\n\n Arrêt par l'utilisateur")
    except Exception as e: 
        print(f"\n ERREUR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()