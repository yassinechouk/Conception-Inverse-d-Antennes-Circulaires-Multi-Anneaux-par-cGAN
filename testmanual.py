#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
testmanual.py
Interface interactive de test manuel pour la conception inverse d'antennes circulaires multi-anneaux.

Fonctionnalités :
1. Saisie manuelle de la configuration de l'antenne (5 anneaux, 0-10 éléments)
2. Sélection ou tirage aléatoire de la fréquence (1, 2.45, 5 GHz) et de l'angle theta0
3. Simulation électromagnétique du facteur de réseau AF(theta)
4. Extraction exacte des 50 descripteurs physiques
5. Génération du rendu polaire 128x128
6. Prédiction cGAN avec vote majoritaire (multi-run stochastique)
7. Calcul des métriques RF (Gain max, HPBW, SLL, erreurs relatives et globales)
8. Visualisation comparative haute résolution sauvegardée dans manual_tests/
"""

import math
import time
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
from PIL import Image as PILImage
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION GLOBALE
# ============================================================================

BASE_DIR = Path(__file__).parent.resolve()
OUTPUT_DIR = BASE_DIR / "output"
RESULTS_DIR = BASE_DIR / "manual_tests"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paramètres du modèle
NUM_PHYSICS_FEATURES = 50
NUM_CLASSES = 11
MAX_RINGS = 5
MAX_ELEMENTS = 10
NOISE_DIM = 128
IMG_SIZE = 128
DB_MIN = -40.0
DB_MAX = 0.0
THETA_RES = 1000

# Paramètres physiques de l'antenne
CARRIER_FREQS = (1e9, 2.45e9, 5e9)  # 1 GHz, 2.45 GHz, 5 GHz
C = 3e8                             # Vitesse de la lumière (m/s)
R0_LAMBDA = 0.2                     # Rayon du 1er anneau (en longueurs d'onde)
DELTA_R_LAMBDA = 0.5                # Espacement inter-anneaux (en longueurs d'onde)


# ============================================================================
# ARCHITECTURE DU MODÈLE (GÉNÉRATEUR HYBRIDE)
# ============================================================================

class Attention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.q = nn.Conv2d(ch, ch // 8, 1)
        self.k = nn.Conv2d(ch, ch // 8, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).view(B, -1, H * W).permute(0, 2, 1)
        k = self.k(x).view(B, -1, H * W)
        v = self.v(x).view(B, -1, H * W)
        
        attn = F.softmax(torch.bmm(q, k), dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        
        return self.gamma * out + x


class HybridGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 1. Encodeur Image (CNN + Attention)
        self.enc = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout2d(0.1),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2), nn.Dropout2d(0.1),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
        )
        self.attn = Attention(256)
        self.enc2 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2), nn.Dropout2d(0.2),
            nn.Conv2d(512, 512, 4, 2, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        
        # 2. Encodeur de Bruit Stochastique (MLP)
        self.noise_fc = nn.Sequential(
            nn.Linear(NOISE_DIM, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU()
        )
        
        # 3. Encodeur des 50 Features Physiques (MLP)
        self.physics_fc = nn.Sequential(
            nn.Linear(NUM_PHYSICS_FEATURES, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.3)
        )
        
        # 4. Bloc de Fusion Multimodale
        self.fusion = nn.Sequential(
            nn.Linear(1024, 768), nn.LayerNorm(768), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(768, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.5),
        )
        
        # 5. Têtes de Classification pour chaque anneau
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
                nn.Linear(256, NUM_CLASSES)
            ) for _ in range(MAX_RINGS)
        ])
        
        # 6. Tête de Régression Auxiliaire
        self.reg = nn.Sequential(
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, MAX_RINGS), nn.Sigmoid()
        )
    
    def forward(self, img, noise, physics):
        e = self.attn(self.enc(img))
        img_feat = self.enc2(e)
        noise_feat = self.noise_fc(noise)
        physics_feat = self.physics_fc(physics)
        
        combined = torch.cat([img_feat, noise_feat, physics_feat], dim=1)
        f = self.fusion(combined)
        
        logits = torch.stack([h(f) for h in self.heads], 1)
        probs = F.softmax(logits, dim=2)
        reg = self.reg(f) * 10
        
        return probs, logits, reg


# ============================================================================
# SIMULATION ÉLECTROMAGNÉTIQUE & EXTRACTION DES FEATURES
# ============================================================================

def simulate_antenna(elements: List[int], freq: float, theta0_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simule le diagramme de rayonnement complexe et normalisé en dB.
    """
    lam = C / freq
    k = 2.0 * np.pi / lam
    theta = np.linspace(0.0, 2.0 * np.pi, THETA_RES, endpoint=False)
    AF = np.zeros(theta.shape, dtype=np.complex128)
    theta0 = math.radians(theta0_deg)
    
    r0 = R0_LAMBDA * lam
    delta_r = DELTA_R_LAMBDA * lam
    radii = [r0 + delta_r * i for i in range(MAX_RINGS)]
    
    for r, n_elem in zip(radii, elements):
        n = int(n_elem)
        if n <= 0:
            continue
        phis = 2.0 * np.pi * np.arange(n) / n
        cos_diff = np.cos(-phis)
        sin_theta = np.sin(theta)
        term = k * r * (np.outer(cos_diff, sin_theta) - np.sin(theta0) * cos_diff[:, None])
        AF += np.sum(np.exp(1j * term), axis=0)
    
    AF_abs = np.abs(AF)
    AF_norm = AF_abs / (AF_abs.max() + 1e-12)
    AF_dB = 20.0 * np.log10(AF_norm + 1e-12)
    AF_dB = np.clip(AF_dB, DB_MIN, DB_MAX)
    
    return theta, AF, AF_dB.astype(np.float32)


def render_image(theta: np.ndarray, AF_dB: np.ndarray) -> np.ndarray:
    """Génère l'image polaire 128x128 du diagramme de rayonnement."""
    r_norm = (AF_dB - DB_MIN) / (DB_MAX - DB_MIN)
    r_norm = np.clip(r_norm, 0.05, 1.0)
    
    dpi = 100
    fig_size = IMG_SIZE / dpi
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0), polar=True)
    ax.plot(theta, r_norm, color='black', linewidth=2.0)
    
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    ax.spines['polar'].set_visible(False)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.set_ylim(0, 1)
    
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.renderer.buffer_rgba(), dtype=np.uint8)  # type: ignore
    buf = buf.reshape((height, width, 4))
    plt.close(fig)
    
    img_gray = np.mean(buf[:, :, :3], axis=2).astype(np.float32) / 255.0
    if img_gray.shape[0] != IMG_SIZE:
        pil = PILImage.fromarray((img_gray * 255).astype(np.uint8))
        pil = pil.resize((IMG_SIZE, IMG_SIZE), PILImage.Resampling.LANCZOS)
        img_gray = np.array(pil).astype(np.float32) / 255.0
    
    return img_gray


def extract_physics_features(theta: np.ndarray, AF_dB: np.ndarray, elements: List[int]) -> np.ndarray:
    """Extrait les 50 descripteurs physiques normalisés."""
    features = []
    
    # 1. Config stats (5)
    features.append(float(np.sum(elements)))
    features.append(float(np.mean(elements)))
    features.append(float(np.std(elements)))
    features.append(float(np.max(elements)))
    features.append(float(np.min(elements)))
    
    # 2. Balance radiale (4)
    element_variance = np.var(elements)
    features.append(float(element_variance))
    inner_weight = elements[0] + elements[1]
    outer_weight = elements[3] + elements[4]
    features.append(float((inner_weight + 1.0) / (outer_weight + 1.0)))
    features.append(float(elements[0] / (np.sum(elements) + 1.0)))
    features.append(float(1.0 - np.std(elements) / (np.mean(elements) + 1.0)))
    
    # 3. Ratios inter-anneaux (4)
    for i in range(4):
        features.append(float((elements[i] + 1.0) / (elements[i+1] + 1.0)))
    
    # 4. Gain et pattern (10)
    AF_lin = 10.0 ** (AF_dB / 20.0)
    features.append(float(AF_dB.max()))
    features.append(float(AF_dB.min()))
    features.append(float(AF_dB.mean()))
    features.append(float(AF_dB.std()))
    features.append(float(AF_lin.max()))
    features.append(float(AF_lin.mean()))
    features.append(float(AF_lin.std()))
    par = AF_lin.max() / (AF_lin.mean() + 1e-10)
    features.append(float(par))
    crest = AF_lin.max() / (np.sqrt(np.mean(AF_lin**2)) + 1e-10)
    features.append(float(crest))
    AF_norm_e = AF_lin / (AF_lin.sum() + 1e-10)
    entropy = -np.sum(AF_norm_e * np.log(AF_norm_e + 1e-10))
    features.append(float(entropy))
    
    # 5. Largeur de faisceau & lobes (6)
    max_val = float(AF_dB.max())
    half_power = max_val - 3.0
    above_half = AF_dB > half_power
    if np.any(above_half):
        indices = np.where(above_half)[0]
        beamwidth = (indices.max() - indices.min()) / THETA_RES * 360.0
    else:
        beamwidth = 360.0
    features.append(float(beamwidth))
    
    peaks, _ = find_peaks(AF_lin, distance=5)
    features.append(float(len(peaks)))
    if len(peaks) > 1:
        peak_vals = AF_dB[peaks]
        main_lobe = peak_vals.max()
        side_lobes = peak_vals[peak_vals < main_lobe]
        sll = main_lobe - side_lobes.max() if len(side_lobes) > 0 else 40.0
    else:
        sll = 40.0
    features.append(float(sll))
    
    front = AF_lin[0]
    back = AF_lin[len(AF_lin)//2]
    fb_ratio = 20.0 * np.log10((front + 1e-10) / (back + 1e-10))
    features.append(float(fb_ratio))
    
    directivity_approx = (41253.0 / (beamwidth ** 2)) if beamwidth > 0 else 1.0
    features.append(float(10.0 * np.log10(directivity_approx + 1e-10)))
    
    half_len = len(AF_lin) // 2
    symmetry = 1.0 - np.mean(np.abs(AF_lin[:half_len] - AF_lin[half_len:][::-1]))
    features.append(float(symmetry))
    
    # 6. FFT Features (10)
    fft = np.fft.fft(AF_lin)
    for f in np.abs(fft[:10]):
        features.append(float(f))
    
    # 7. Moments statistiques (5)
    features.append(float(skew(AF_lin)))
    features.append(float(kurtosis(AF_lin)))
    features.append(float(np.percentile(AF_lin, 25)))
    features.append(float(np.percentile(AF_lin, 75)))
    features.append(float(np.percentile(AF_lin, 95)))
    
    # 8. Features additionnels (6)
    peaks_high, _ = find_peaks(AF_lin, height=0.5*AF_lin.max(), distance=10)
    main_lobe_energy = (np.sum(AF_lin[peaks_high]) / (np.sum(AF_lin) + 1e-10)) if len(peaks_high) > 0 else 0.0
    features.append(float(main_lobe_energy))
    
    if len(elements) > 1:
        element_diffs = np.diff(elements)
        regularity = 1.0 - np.std(element_diffs) / (np.mean(elements) + 1.0)
    else:
        regularity = 1.0
    features.append(float(regularity))
    
    compactness = (inner_weight + 1.0) / (outer_weight + 1.0)
    features.append(float(compactness))
    features.append(float(theta[np.argmax(AF_dB)] / (2.0 * np.pi)))
    
    fft_mag_full = np.abs(fft)
    cutoff = len(fft_mag_full) // 10
    features.append(float(np.sum(fft_mag_full[:cutoff]) / (np.sum(fft_mag_full[cutoff:]) + 1e-10)))
    features.append(float(1.0 - (np.std(AF_dB) / (np.abs(np.mean(AF_dB)) + 1e-10))))
    
    assert len(features) == NUM_PHYSICS_FEATURES, f"Attendu {NUM_PHYSICS_FEATURES} features, obtenu {len(features)}"
    features_arr = np.array(features, dtype=np.float32)
    return np.nan_to_num(features_arr, nan=0.0, posinf=1.0, neginf=-1.0)


def extract_rf_metrics(theta, AF_complex, AF_dB):
    """Calcule Gain non normalisé, HPBW et True SLL."""
    theta_deg = np.degrees(theta)
    AF_abs = np.abs(AF_complex)
    maxVal = np.max(AF_abs)
    gain_main_lobe = 20 * np.log10(maxVal + 1e-12)
    
    maxVal_dB = np.max(AF_dB)
    maxIdx = np.argmax(AF_dB)
    halfPower = maxVal_dB - 3.0
    
    AF_dB_ext = np.concatenate([AF_dB, AF_dB, AF_dB])
    theta_deg_ext = np.concatenate([theta_deg - 360, theta_deg, theta_deg + 360])
    maxIdx_ext = maxIdx + len(theta_deg)
    
    leftIdx_ext = np.where(AF_dB_ext[:maxIdx_ext] <= halfPower)[0]
    leftIdx_ext = leftIdx_ext[-1] if len(leftIdx_ext) > 0 else None
    rightIdx_ext = np.where(AF_dB_ext[maxIdx_ext:] <= halfPower)[0]
    rightIdx_ext = (rightIdx_ext[0] + maxIdx_ext) if len(rightIdx_ext) > 0 else None
    
    if leftIdx_ext is None or rightIdx_ext is None:
        HPBW = 180.0
    else:
        HPBW = float(theta_deg_ext[rightIdx_ext] - theta_deg_ext[leftIdx_ext])
    
    AF_norm = AF_abs / (maxVal + 1e-12)
    peaks, _ = find_peaks(AF_norm, distance=5)
    if len(peaks) == 0:
        true_SSL_gain = 0.0
    else:
        pk = AF_norm[peaks]
        sorted_pk = pk[np.argsort(pk)[::-1]]
        main_lobes_idx = np.where(20 * np.log10(sorted_pk + 1e-12) >= 20 * np.log10(sorted_pk[0] + 1e-12) - 1.0)[0]
        side_lobe_idx = np.setdiff1d(np.arange(len(sorted_pk)), main_lobes_idx)
        true_SSL_gain = 20 * np.log10(sorted_pk[side_lobe_idx[0]] + 1e-12) if len(side_lobe_idx) > 0 else 0.0
    
    return {
        'gain_main_lobe': gain_main_lobe,
        'hpbw': HPBW,
        'true_SSL_gain': true_SSL_gain
    }


# ============================================================================
# CHARGEMENT DU MODÈLE & INFÉRENCE
# ============================================================================

def load_model():
    """Charge le générateur cGAN entraîné."""
    model_path = OUTPUT_DIR / "best_model_hybrid.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint non trouvé : {model_path}\nVeuillez d'abord entraîner le modèle ou vérifier le chemin.")
    
    G = HybridGenerator().to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    G.load_state_dict(checkpoint["generator"])
    G.eval()
    print(f"✅ Modèle chargé depuis {model_path.name} (Epoch {checkpoint.get('epoch', 'N/A')}, Val Acc {checkpoint.get('best_acc', 0.0):.2%})")
    return G


def predict_configuration(G, img, physics, num_runs=5):
    """Effectue la prédiction multi-run avec vote majoritaire."""
    predictions = []
    
    img_tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(DEVICE)  # (1, 1, 128, 128)
    phys_tensor = torch.from_numpy(physics).float().unsqueeze(0).to(DEVICE)          # (1, 50)
    
    with torch.no_grad():
        for run in range(num_runs):
            torch.manual_seed(run * 42 + 7)
            noise = torch.randn(1, NOISE_DIM, device=DEVICE)
            probs, logits, _ = G(img_tensor, noise, phys_tensor)
            preds = torch.argmax(logits, dim=2).cpu().numpy()[0]
            predictions.append(preds)
    
    predictions = np.array(predictions)
    final_pred = []
    for ring in range(MAX_RINGS):
        vals, counts = np.unique(predictions[:, ring], return_counts=True)
        final_pred.append(vals[np.argmax(counts)])
    
    return np.array(final_pred), predictions


# ============================================================================
# VISUALISATION MULTI-PANEL HAUTE RÉSOLUTION
# ============================================================================

def visualize_comparison(theta, AF_dB_true, AF_dB_pred, true_config, pred_config,
                         metrics_true, metrics_pred, img_gray, freq, theta0, save_path):
    """Génère la figure 4-en-1 avec comparaison complète et sauvegarde en PNG."""
    fig = plt.figure(figsize=(16, 11), dpi=150)
    
    theta_deg = np.degrees(theta)
    
    # 1. Diagramme Polaire
    ax1 = plt.subplot(2, 2, 1, projection='polar')
    norm_true = np.clip((AF_dB_true - DB_MIN) / (DB_MAX - DB_MIN), 0, 1)
    norm_pred = np.clip((AF_dB_pred - DB_MIN) / (DB_MAX - DB_MIN), 0, 1)
    ax1.plot(theta, norm_true, 'b-', linewidth=2.5, label='Vrai Diagramme', alpha=0.85)
    ax1.plot(theta, norm_pred, 'r--', linewidth=2.5, label='Prédit par cGAN', alpha=0.85)
    ax1.set_ylim(0, 1)
    ax1.set_title('Diagramme Polaire Normalisé', fontsize=13, fontweight='bold', pad=18)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Diagramme Cartésien (dB)
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(theta_deg, AF_dB_true, 'b-', linewidth=2.5, label='Vrai Pattern', alpha=0.85)
    ax2.plot(theta_deg, AF_dB_pred, 'r--', linewidth=2.5, label='Pattern Prédit', alpha=0.85)
    ax2.axhline(-3, color='gray', linestyle=':', alpha=0.6, label='Seuil -3 dB')
    ax2.set_xlabel('Angle θ (degrés)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Gain Relatif (dB)', fontsize=11, fontweight='bold')
    ax2.set_title('Facteur de Réseau AF(θ) en dB', fontsize=13, fontweight='bold')
    ax2.set_xlim(0, 360)
    ax2.set_ylim(-40, 5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    # 3. Comparaison Architectures (Histogramme par anneau)
    ax3 = plt.subplot(2, 2, 3)
    x_pos = np.arange(MAX_RINGS)
    width = 0.35
    bars1 = ax3.bar(x_pos - width/2, true_config, width, label='Vraie Config', color='#2b5c8f', alpha=0.8, edgecolor='black')
    bars2 = ax3.bar(x_pos + width/2, pred_config, width, label='Config Prédite', color='#e74c3c', alpha=0.8, edgecolor='black')
    
    for i, (b1, b2) in enumerate(zip(bars1, bars2)):
        h1 = b1.get_height()
        h2 = b2.get_height()
        ax3.text(b1.get_x() + b1.get_width()/2, h1 + 0.3, f'{int(h1)}', ha='center', fontsize=10, fontweight='bold')
        ax3.text(b2.get_x() + b2.get_width()/2, h2 + 0.3, f'{int(h2)}', ha='center', fontsize=10, fontweight='bold')
        icon = '✅' if true_config[i] == pred_config[i] else '❌'
        ax3.text(i, max(h1, h2) + 1.2, icon, ha='center', fontsize=12)
    
    ax3.set_xlabel('Anneau Concentrique', fontsize=11, fontweight='bold')
    ax3.set_ylabel("Nombre d'éléments rayonnants", fontsize=11, fontweight='bold')
    ax3.set_title('Configuration Géométrique des Anneaux', fontsize=13, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'Ring {i+1}' for i in range(MAX_RINGS)])
    ax3.set_ylim(0, 13)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.legend(fontsize=10)
    
    # 4. Panneau Récapitulatif & Métriques
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    correct = (np.array(true_config) == pred_config).sum()
    acc = correct / MAX_RINGS * 100
    mae_cfg = np.abs(np.array(true_config) - pred_config).mean()
    mae_gain = abs(metrics_true['gain_main_lobe'] - metrics_pred['gain_main_lobe'])
    mae_hpbw = abs(metrics_true['hpbw'] - metrics_pred['hpbw'])
    mae_ssl = abs(metrics_true['true_SSL_gain'] - metrics_pred['true_SSL_gain'])
    
    card_text = f"""
    ═════════════════════════════════════════════════════════════
                      RÉSUMÉ DES PERFORMANCES cGAN
    ═════════════════════════════════════════════════════════════
    Paramètres d'Entrée :
      • Fréquence porteuse    : {freq/1e9:.2f} GHz
      • Angle de pointage θ₀  : {theta0:.1f}°
      • Vraie configuration   : {true_config} (Total: {sum(true_config)} éléments)
      • Configuration prédite : {list(pred_config)} (Total: {sum(pred_config)} éléments)

    Exactitude Géométrique :
      • Anneaux corrects      : {correct} / {MAX_RINGS} ({acc:.1f}%)
      • Erreur moyenne (MAE)  : {mae_cfg:.2f} éléments / anneau

    Métriques Électromagnétiques :
      • Gain Lobe Principal   : Réel = {metrics_true['gain_main_lobe']:.2f} dB | Prédit = {metrics_pred['gain_main_lobe']:.2f} dB (Δ = {mae_gain:.2f} dB)
      • Largeur Faisceau HPBW : Réel = {metrics_true['hpbw']:.2f}°  | Prédit = {metrics_pred['hpbw']:.2f}°  (Δ = {mae_hpbw:.2f}°)
      • True Side Lobe Gain   : Réel = {metrics_true['true_SSL_gain']:.2f} dB | Prédit = {metrics_pred['true_SSL_gain']:.2f} dB (Δ = {mae_ssl:.2f} dB)
    ═════════════════════════════════════════════════════════════
    """
    box_color = '#d4edda' if acc == 100 else '#fff3cd' if acc >= 60 else '#f8d7da'
    ax4.text(0.5, 0.5, card_text, fontsize=9.5, family='monospace', verticalalignment='center',
             horizontalalignment='center', bbox=dict(boxstyle='round,pad=1', facecolor=box_color, alpha=0.7, edgecolor='gray'))
    
    plt.suptitle('TEST MANUEL - CONCEPTION INVERSE PAR cGAN MULTIMODAL', fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  💾 Visualisation sauvegardée : {save_path.name}")


# ============================================================================
# INTERFACE CLI
# ============================================================================

def get_user_config() -> Tuple[List[int], float, float]:
    """Saisie interactive de la configuration par l'utilisateur."""
    print("\n" + "=" * 75)
    print("📝 SAISIE DE LA GÉOMÉTRIE DE L'ANTENNE")
    print("=" * 75)
    print("Entrez le nombre d'éléments rayonnants par anneau (0 à 10) :")
    
    elements = []
    for i in range(MAX_RINGS):
        while True:
            try:
                val = input(f"  Ring {i+1} (0-10) [Défaut: {i*2}]: ").strip()
                if not val:
                    n = min(10, i * 2)
                else:
                    n = int(val)
                if 0 <= n <= MAX_ELEMENTS:
                    elements.append(n)
                    break
                print("    ❌ Valeur hors limites (doit être entre 0 et 10)")
            except ValueError:
                print("    ❌ Veuillez entrer un entier valide.")
    
    if sum(elements) == 0:
        print("  ⚠️ Configuration vide détectée, ajout d'un élément au Ring 1")
        elements[0] = 1
    
    print("\nChoix de la fréquence :")
    print("  [1] 1.00 GHz")
    print("  [2] 2.45 GHz (WiFi ISM)")
    print("  [3] 5.00 GHz")
    print("  [4] Aléatoire")
    choice = input("Option (1-4) [Défaut: 4]: ").strip()
    if choice == '1':
        freq = 1e9
    elif choice == '2':
        freq = 2.45e9
    elif choice == '3':
        freq = 5e9
    else:
        freq = float(np.random.choice(CARRIER_FREQS))
    
    ang_in = input("\nAngle de pointage principal θ₀ en degrés (0-180) [Entrée pour aléatoire] : ").strip()
    if ang_in:
        try:
            theta0 = float(ang_in)
        except ValueError:
            theta0 = float(np.random.uniform(0.0, 180.0))
    else:
        theta0 = float(np.random.uniform(0.0, 180.0))
    
    print(f"\nConfiguration retenue :")
    print(f"  • Anneaux    : {elements}")
    print(f"  • Fréquence  : {freq/1e9:.2f} GHz")
    print(f"  • Angle θ₀   : {theta0:.1f}°")
    return elements, freq, theta0


def run_single_test(G, test_num, elements, freq, theta0):
    """Exécute la simulation, l'inférence cGAN et la génération du rapport."""
    print("\n🔄 1. Simulation électromagnétique du diagramme...")
    theta, AF_complex_true, AF_dB_true = simulate_antenna(elements, freq, theta0)
    
    print("🔄 2. Extraction des 50 features physiques...")
    physics = extract_physics_features(theta, AF_dB_true, elements)
    
    print("🔄 3. Rendu polaire 128×128...")
    img_gray = render_image(theta, AF_dB_true)
    
    print("🔄 4. Prédiction inverse par cGAN (vote majoritaire multi-run)...")
    pred_config, all_runs = predict_configuration(G, img_gray, physics, num_runs=5)
    
    print("🔄 5. Simulation du diagramme prédit & calcul des métriques...")
    _, AF_complex_pred, AF_dB_pred = simulate_antenna(pred_config.tolist(), freq, theta0)
    metrics_true = extract_rf_metrics(theta, AF_complex_true, AF_dB_true)
    metrics_pred = extract_rf_metrics(theta, AF_complex_pred, AF_dB_pred)
    
    correct = (np.array(elements) == pred_config).sum()
    print("\n" + "=" * 75)
    print("📊 RÉSULTATS DU TEST")
    print("=" * 75)
    print(f"  Vraie configuration   : {elements}")
    print(f"  Configuration prédite : {list(pred_config)}")
    print(f"  Anneaux corrects      : {correct}/{MAX_RINGS} ({correct/MAX_RINGS*100:.1f}%)")
    
    for i in range(MAX_RINGS):
        status = "✅ Exact" if elements[i] == pred_config[i] else f"❌ Différence ({elements[i]} -> {pred_config[i]})"
        print(f"    Ring {i+1} : {elements[i]:2d} vs {pred_config[i]:2d} | {status}")
    
    save_path = RESULTS_DIR / f"manual_test_{test_num:03d}.png"
    visualize_comparison(theta, AF_dB_true, AF_dB_pred, elements, pred_config,
                         metrics_true, metrics_pred, img_gray, freq, theta0, save_path)
    return save_path


def main():
    print("=" * 75)
    print("🛰️  TEST INTERACTIF - CONCEPTION INVERSE D'ANTENNES PAR cGAN")
    print("=" * 75)
    
    G = load_model()
    test_num = 1
    
    while True:
        elements, freq, theta0 = get_user_config()
        run_single_test(G, test_num, elements, freq, theta0)
        
        print("\n" + "=" * 75)
        cont = input("Voulez-vous effectuer un autre test ? (o/n) [Défaut: o]: ").strip().lower()
        if cont in ['n', 'non', 'no', 'q']:
            break
        test_num += 1
    
    print("\n🎉 Fin des tests. Tous les graphiques sont disponibles dans le dossier `manual_tests/`.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Arrêt par l'utilisateur.")
    except Exception as e:
        print(f"\n❌ ERREUR : {e}")
        import traceback
        traceback.print_exc()
