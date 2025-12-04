#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_final. py
Script de test complet sur le test set (10,000 échantillons)

Ce script évalue rigoureusement le modèle cGAN hybride entraîné :
- Charge le meilleur modèle sauvegardé
- Évalue sur 10,000 échantillons test avec 10 runs (robustesse)
- Calcule métriques détaillées (accuracy par anneau, perfect samples, etc.)
- Génère visualisations (matrices confusion, résumé performance)
- Sauvegarde rapport JSON complet

Sorties dans test_results/ :
- test_report.json : Métriques complètes
- confusion_matrices.png : 5 matrices (une par anneau)
- performance_summary.png : Résumé visuel
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn. metrics import confusion_matrix

# Configuration style graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ✅ CONFIGURATION GLOBALE
# ============================================================================

# Chemins des dossiers
BASE_DIR = Path(r"C:\Users\yassi\OneDrive\Bureau\cGANv4")
DATA_DIR = BASE_DIR / "data"              # Données test
OUTPUT_DIR = BASE_DIR / "output"          # Modèles entraînés
RESULTS_DIR = BASE_DIR / "test_results"   # Résultats de test

# Créer dossier résultats s'il n'existe pas
RESULTS_DIR.mkdir(exist_ok=True)

# Configuration hardware
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hyperparamètres (doivent matcher training)
NUM_PHYSICS_FEATURES = 50   # Nombre de features physiques
MAX_RINGS = 5               # Nombre d'anneaux
NUM_CLASSES = 11            # Classes par anneau (0-10 éléments)
NOISE_DIM = 128             # Dimension du vecteur de bruit

# Affichage configuration
print("=" * 80)
print("🔬 TEST COMPLET DU MODÈLE cGAN HYBRIDE")
print("=" * 80)
print(f"Device: {DEVICE}")
print(f"Base Directory: {BASE_DIR}")
print(f"Results Directory: {RESULTS_DIR}")
print("=" * 80)


# ============================================================================
# ✅ ARCHITECTURE DU MODÈLE (IDENTIQUE AU TRAINING)
# ============================================================================

class SelfAttention(nn.Module):
    """
    Module Self-Attention pour capturer dépendances spatiales. 
    
    Principe : Chaque position de la feature map "attend" aux autres positions
    pertinentes, permettant de capturer des relations globales (lobes, symétries).
    
    Formule : Attention(X) = γ·softmax(Q·K^T)·V + X
    """
    def __init__(self, channels):
        """
        Args:
            channels: Nombre de channels d'entrée
        """
        super().__init__()
        # Projections Query, Key, Value (dimension réduite C//8 pour efficacité)
        self.q = nn.Conv2d(channels, channels // 8, 1)
        self.k = nn. Conv2d(channels, channels // 8, 1)
        self.v = nn. Conv2d(channels, channels, 1)
        
        # Paramètre appris : force de l'attention (initialisé à 0)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """
        Args:
            x: Feature map (B, C, H, W)
        
        Returns:
            Feature map avec attention appliquée (B, C, H, W)
        """
        B, C, H, W = x.size()
        
        # Calcul Query, Key, Value
        q = self.q(x).view(B, -1, H * W). permute(0, 2, 1)  # (B, H*W, C//8)
        k = self. k(x).view(B, -1, H * W)                   # (B, C//8, H*W)
        
        # Matrice d'attention : chaque position attend à toutes les autres
        attn = F.softmax(torch.bmm(q, k), dim=-1)  # (B, H*W, H*W)
        
        # Application attention
        v = self.v(x).view(B, -1, H * W)  # (B, C, H*W)
        out = torch.bmm(v, attn. permute(0, 2, 1)). view(B, C, H, W)
        
        # Connexion résiduelle avec pondération apprise
        return self.gamma * out + x


class Generator(nn.Module):
    """
    Générateur cGAN Hybride - Fusion multimodale. 
    
    Pipeline :
    1. IMAGE ENCODER (CNN + Attention) : Image → (512,)
    2. NOISE ENCODER (MLP) : Bruit → (256,)
    3. PHYSICS ENCODER (MLP) : Features physiques → (256,)
    4. FUSION : Concat (512+256+256) → (512,)
    5. PRÉDICTION : Classification (5 anneaux × 11 classes) + Régression
    
    ⚠️ CRITIQUE : Architecture doit être EXACTEMENT identique au training
    """
    def __init__(self, noise_dim=128, phys_dim=50, num_classes=11, num_rings=5):
        super().__init__()
        
        # ========== IMAGE ENCODER - PARTIE 1 ==========
        # CNN progressif : (1, 128, 128) → (256, 16, 16)
        self.enc = nn.Sequential(
            # Conv1: (1, 128, 128) → (64, 64, 64)
            nn. Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn. Dropout2d(0.1),
            
            # Conv2: (64, 64, 64) → (128, 32, 32)
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.1),
            
            # Conv3: (128, 32, 32) → (256, 16, 16)
            nn. Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
        )
        
        # Module d'attention (capture dépendances globales)
        self.attn = SelfAttention(256)
        
        # ========== IMAGE ENCODER - PARTIE 2 ==========
        # CNN profond : (256, 16, 16) → (512,)
        self.enc2 = nn.Sequential(
            # Conv4: (256, 16, 16) → (512, 8, 8)
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.2),
            
            # Conv5: (512, 8, 8) → (512, 4, 4)
            nn.Conv2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            
            # Global Average Pooling : (512, 4, 4) → (512, 1, 1) → (512,)
            nn.AdaptiveAvgPool2d(1),
        )
        
        # ========== NOISE ENCODER ==========
        # Transforme bruit aléatoire en features : (128,) → (256,)
        self.noise_fc = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )
        
        # ========== PHYSICS ENCODER ==========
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
        # Fusionne les 3 modalités : (512+256+256=1024) → (512,)
        # NOM : "fusion" (PAS "fc", doit matcher checkpoint)
        self.fusion = nn.Sequential(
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
        # 5 têtes indépendantes (une par anneau) : (512,) → (11,) logits
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn. Dropout(0.4),
                nn.Linear(256, num_classes)
            ) for _ in range(num_rings)
        ])
        
        # ========== REGRESSION HEAD ==========
        # Valeurs continues : (512,) → (5,)
        self.reg = nn.Sequential(
            nn. Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_rings)
        )

    def forward(self, img, noise, phys):
        """
        Forward pass du générateur. 
        
        Args:
            img: (B, 1, 128, 128) - Images polaires
            noise: (B, 128) - Vecteurs de bruit aléatoire
            phys: (B, 50) - Features physiques
        
        Returns:
            logits: (B, 5, 11) - Logits de classification
            reg_out: (B, 5) - Sorties de régression
        """
        # Encodage image avec attention
        x = self.enc(img)
        x = self.attn(x)
        x = self.enc2(x)
        x = x.view(x.size(0), -1)  # Flatten : (B, 512, 1, 1) → (B, 512)
        
        # Encodage noise et physics
        n = self.noise_fc(noise)
        p = self.physics_fc(phys)
        
        # Fusion des 3 modalités
        combined = torch.cat([x, n, p], dim=1)  # (B, 1024)
        fused = self.fusion(combined)           # (B, 512)
        
        # Prédictions
        logits = [head(fused) for head in self.heads]  # Liste de 5 × (B, 11)
        logits = torch.stack(logits, dim=1)            # (B, 5, 11)
        reg_out = self.reg(fused)                      # (B, 5)
        
        return logits, reg_out


# ============================================================================
# ✅ FONCTIONS UTILITAIRES
# ============================================================================

def load_model(checkpoint_path):
    """
    Charge le meilleur modèle depuis le checkpoint.
    
    Args:
        checkpoint_path: Chemin vers best_model_hybrid.pt
    
    Returns:
        G: Générateur en mode évaluation
        checkpoint: Dictionnaire avec métadonnées (epoch, accuracy, etc.)
    
    Note : L'architecture du Generator doit être EXACTEMENT identique
           au training, sinon load_state_dict() échouera. 
    """
    print(f"\nChargement du modèle depuis {checkpoint_path}...")
    
    # Initialiser générateur avec même architecture que training
    G = Generator(
        noise_dim=NOISE_DIM,
        phys_dim=NUM_PHYSICS_FEATURES,
        num_classes=NUM_CLASSES,
        num_rings=MAX_RINGS
    ). to(DEVICE)
    
    # Charger checkpoint (weights_only=False pour métadonnées)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    
    # Charger poids du générateur
    G.load_state_dict(checkpoint['generator'])
    
    # Mode évaluation (désactive dropout, batchnorm en mode inference)
    G.eval()
    
    # Extraire métadonnées
    epoch = checkpoint. get('epoch', 'N/A')
    val_acc = checkpoint.get('best_acc', checkpoint. get('best_val_acc', 'N/A'))
    
    # Affichage confirmation
    print(f"✅ Modèle chargé avec succès")
    print(f"   Epoch: {epoch}")
    if isinstance(val_acc, float):
        print(f"   Val Accuracy: {val_acc*100:.4f}%")
    else:
        print(f"   Val Accuracy: {val_acc}")
    
    return G, checkpoint


def load_test_data():
    """
    Charge le test set depuis test. pt. 
    
    Returns:
        images: Tensor (10000, 1, 128, 128) - Images polaires
        physics: Tensor (10000, 50) - Features physiques
        labels: Tensor (10000, 5) - Configurations réelles
    
    Raises:
        FileNotFoundError: Si test.pt n'existe pas
    
    Note : Le test set doit avoir été généré par split. py
    """
    print("\n📦 Chargement du test set...")
    
    test_path = DATA_DIR / "test.pt"
    
    # Vérification existence
    if not test_path. exists():
        raise FileNotFoundError(f"Test set non trouvé: {test_path}")
    
    # Chargement
    test_data = torch.load(test_path, weights_only=False)
    
    # Extraction composants
    images = test_data['images']    # (N, 1, 128, 128)
    physics = test_data['physics']  # (N, 50)
    labels = test_data['labels']    # (N, 5)
    
    # Affichage infos
    print(f"  Images:  {images.shape}")
    print(f"  Physics: {physics.shape}")
    print(f"  Labels:  {labels.shape}")
    print(f"✅ Test set chargé : {len(images):,} samples")
    
    return images, physics, labels


def evaluate_model(G, images, physics, labels, num_runs=10):
    """
    Évalue le modèle avec plusieurs runs (différents bruits aléatoires).
    
    Args:
        G: Générateur en mode eval
        images: Tensor (N, 1, 128, 128)
        physics: Tensor (N, 50)
        labels: Tensor (N, 5)
        num_runs: Nombre d'évaluations avec bruits différents (défaut: 10)
    
    Returns:
        mean_acc: Accuracy moyenne sur les runs
        std_acc: Écart-type de l'accuracy
        best_predictions: Prédictions du run médian (les plus représentatives)
        all_accuracies: Liste des accuracies de chaque run
    
    Principe :
    - Le modèle est stochastique (noise aléatoire en entrée)
    - 10 runs permettent de mesurer robustesse et variance
    - Run médian = prédictions les plus typiques (pour matrices confusion)
    
    Métrique :
    - Accuracy élément-wise : % d'éléments corrects (sur N×5 prédictions)
    """
    print(f"\n{'='*80}")
    print(f"🔄 ÉVALUATION DU MODÈLE ({num_runs} runs)")
    print(f"{'='*80}")
    
    # Stockage résultats de chaque run
    all_accuracies = []    # Accuracies
    all_predictions = []   # Prédictions
    
    # Désactiver calcul gradients (économie mémoire + vitesse)
    with torch.no_grad():
        # Boucle sur les runs
        for run in range(num_runs):
            print(f"\n🔄 Run {run+1}/{num_runs}...")
            
            # Seed différent pour chaque run (bruit aléatoire différent)
            torch.manual_seed(run * 42)
            
            # Accumulateurs pour ce run
            predictions = []  # Prédictions par batch
            correct = 0       # Nombre d'éléments corrects
            total = 0         # Nombre total d'éléments
            
            # Traitement par batch (64 échantillons)
            batch_size = 64
            num_batches = (len(images) + batch_size - 1) // batch_size
            
            # Barre de progression
            pbar = tqdm(range(num_batches), desc=f"  Évaluation", ncols=100)
            for i in pbar:
                # Indices du batch
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(images))
                
                # Extraction batch
                batch_img = images[start_idx:end_idx]. to(DEVICE)
                batch_phys = physics[start_idx:end_idx].to(DEVICE)
                batch_labels = labels[start_idx:end_idx].to(DEVICE)
                
                # Génération bruit aléatoire (différent pour chaque run)
                noise = torch.randn(len(batch_img), NOISE_DIM, device=DEVICE)
                
                # Forward pass
                logits, _ = G(batch_img, noise, batch_phys)
                
                # Prédiction : argmax des logits (classe avec score max)
                preds = torch.argmax(logits, dim=2)  # (B, 5)
                
                # Comptage correct
                correct += (preds == batch_labels).sum().item()  # Somme booléens
                total += batch_labels.numel()  # B × 5
                
                # Stockage prédictions
                predictions. append(preds. cpu())
                
                # Update barre progression
                acc = correct / total
                pbar.set_postfix({'Acc': f'{acc*100:.2f}%'})
            
            # Accuracy de ce run
            accuracy = correct / total
            all_accuracies.append(accuracy)
            
            # Concaténer prédictions du run
            all_predictions.append(torch.cat(predictions, dim=0))
            
            print(f"  ✅ Accuracy Run {run+1}: {accuracy*100:.4f}%")
    
    # ========== STATISTIQUES MULTI-RUNS ==========
    mean_acc = np.mean(all_accuracies)
    std_acc = np.std(all_accuracies)
    min_acc = np.min(all_accuracies)
    max_acc = np.max(all_accuracies)
    
    print(f"\n{'='*80}")
    print(f"📊 RÉSULTATS MULTI-RUNS")
    print(f"{'='*80}")
    print(f"  Mean Accuracy:  {mean_acc*100:.4f}%")
    print(f"  Std Dev:        {std_acc*100:.4f}%")
    print(f"  Min:            {min_acc*100:.4f}%")
    print(f"  Max:            {max_acc*100:.4f}%")
    print(f"  95% CI:         [{(mean_acc-1.96*std_acc)*100:.4f}%, {(mean_acc+1.96*std_acc)*100:.4f}%]")
    
    # ========== SÉLECTION RUN MÉDIAN ==========
    # Prédictions les plus représentatives (pour matrices confusion)
    median_idx = np.argsort(all_accuracies)[len(all_accuracies)//2]
    best_predictions = all_predictions[median_idx]
    
    return mean_acc, std_acc, best_predictions, all_accuracies


def compute_detailed_metrics(predictions, labels):
    """
    Calcule métriques détaillées sur les prédictions.
    
    Args:
        predictions: Tensor (N, 5) - Prédictions du run médian
        labels: Tensor (N, 5) - Labels réels
    
    Returns:
        results: Dictionnaire avec :
            - 'ring_accuracies' : Liste accuracies par anneau
            - 'perfect_samples' : Taux d'échantillons parfaits (5/5 correct)
            - 'mean_error_per_sample' : Erreur moyenne (nb éléments incorrects)
            - 'error_distribution' : Histogramme des erreurs (0-5)
            - 'confusion_matrices' : Liste de 5 matrices (11×11 chacune)
    
    Métriques calculées :
    1. Accuracy par anneau : Performance individuelle
    2. Perfect samples : % échantillons avec 5/5 prédictions correctes
    3.  Erreur moyenne : Combien d'éléments incorrects en moyenne
    4. Distribution erreurs : Combien d'échantillons ont 0,1,2,3,4,5 erreurs
    5. Matrices confusion : Confusions détaillées par anneau
    """
    print(f"\n{'='*80}")
    print("📈 MÉTRIQUES DÉTAILLÉES")
    print(f"{'='*80}")
    
    # Conversion en NumPy (plus pratique pour certains calculs)
    predictions = predictions.numpy()
    labels = labels.numpy()
    
    results = {}
    
    # ========== 1. ACCURACY PAR ANNEAU ==========
    # Mesure performance individuelle de chaque anneau
    print("\n1️⃣ ACCURACY PAR ANNEAU")
    print("-" * 80)
    ring_accs = []
    for ring in range(MAX_RINGS):
        # Comparaison élément par élément pour cet anneau
        acc = (predictions[:, ring] == labels[:, ring]).mean()
        ring_accs.append(acc)
        print(f"  Ring {ring+1}: {acc*100:.4f}%")
    results['ring_accuracies'] = ring_accs
    
    # ========== 2.  PERFECT SAMPLES ==========
    # Échantillons avec 5/5 prédictions correctes
    print(f"\n2️⃣ PERFECT SAMPLES (5/5 correct)")
    print("-" * 80)
    # all(axis=1) : Toutes les prédictions d'un sample sont correctes
    perfect = (predictions == labels).all(axis=1). sum()
    perfect_rate = perfect / len(labels)
    print(f"  Count: {perfect:,} / {len(labels):,}")
    print(f"  Rate:  {perfect_rate*100:.4f}%")
    results['perfect_samples'] = perfect_rate
    
    # ========== 3. ERREUR MOYENNE ==========
    # Nombre moyen d'éléments incorrects par échantillon
    print(f"\n3️⃣ ERREUR MOYENNE PAR SAMPLE")
    print("-" * 80)
    # Valeur absolue (inutile ici car prédictions discrètes) + somme par ligne
    errors = np.abs(predictions - labels). sum(axis=1)  # (N,) - erreurs par sample
    mean_error = errors.mean()
    std_error = errors.std()
    print(f"  Mean: {mean_error:.4f} éléments")
    print(f"  Std:  {std_error:.4f}")
    print(f"  Max:  {errors.max()}")
    results['mean_error_per_sample'] = mean_error
    
    # ========== 4.  DISTRIBUTION DES ERREURS ==========
    # Histogramme : Combien d'échantillons ont 0,1,2,3,4,5 erreurs
    print(f"\n4️⃣ DISTRIBUTION DES ERREURS")
    print("-" * 80)
    # bincount : Compte occurrences de chaque valeur (0 à 5)
    error_dist = np.bincount(errors, minlength=MAX_RINGS+1)
    for i, count in enumerate(error_dist):
        if count > 0:
            print(f"  {i} erreur(s): {count:5,} samples ({count/len(labels)*100:6.2f}%)")
    results['error_distribution'] = error_dist
    
    # ========== 5. MATRICES DE CONFUSION ==========
    # Une matrice 11×11 pour chaque anneau
    print(f"\n5️⃣ MATRICES DE CONFUSION")
    print("-" * 80)
    results['confusion_matrices'] = []
    for ring in range(MAX_RINGS):
        # sklearn.metrics.confusion_matrix : Lignes=True, Colonnes=Pred
        cm = confusion_matrix(
            labels[:, ring],
            predictions[:, ring],
            labels=range(NUM_CLASSES)  # Force toutes les classes (0-10)
        )
        results['confusion_matrices'].append(cm)
        
        # Diagonal accuracy : Somme diagonale / total
        diag_acc = np.diag(cm). sum() / cm.sum()
        print(f"  Ring {ring+1} - Diagonal accuracy: {diag_acc*100:.2f}%")
    
    return results


def plot_confusion_matrices(confusion_matrices, save_dir):
    """
    Génère et sauvegarde les 5 matrices de confusion (une par anneau).
    
    Args:
        confusion_matrices: Liste de 5 matrices NumPy (11×11 chacune)
        save_dir: Dossier de sauvegarde (Path object)
    
    Sortie:
        confusion_matrices. png : Figure 2×3 (subplot [5] vide)
    
    Visualisation :
    - Normalisation par lignes : Probabilités conditionnelles P(pred|true)
    - Colormap 'Blues' : Intensité = fréquence
    - Annotations : Nombres bruts dans chaque cellule
    - Colorbar : Échelle de couleurs
    """
    print(f"\n🎨 Génération des matrices de confusion...")
    
    # Figure 2 lignes × 3 colonnes
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    axes = axes.flatten()  # Convertir en array 1D pour itération
    
    # Boucle sur les 5 anneaux
    for ring in range(MAX_RINGS):
        cm = confusion_matrices[ring]  # Matrice (11, 11)
        ax = axes[ring]
        
        # ========== NORMALISATION ==========
        # Diviser par somme de chaque ligne (distribution conditionnelle)
        # +1e-10 pour éviter division par zéro
        cm_norm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-10)
        
        # ========== HEATMAP ==========
        im = ax.imshow(cm_norm, cmap='Blues', aspect='auto', vmin=0, vmax=1)
        
        # Titres et labels
        ax.set_title(f'Ring {ring+1}', fontsize=16, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=13)
        ax.set_ylabel('True', fontsize=13)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        
        # ========== ANNOTATIONS ==========
        # Afficher nombre brut dans chaque cellule
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                if cm[i, j] > 0:  # Seulement si non-zéro
                    # Couleur texte : blanc si fond foncé, noir si fond clair
                    text_color = 'white' if cm_norm[i, j] > 0.5 else 'black'
                    ax.text(j, i, f'{cm[i, j]}', ha='center', va='center',
                           color=text_color, fontsize=8)
        
        # Colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # Supprimer subplot vide (position [5])
    fig.delaxes(axes[5])
    
    # Sauvegarde
    plt.tight_layout()
    save_path = save_dir / "confusion_matrices.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✅ Sauvegardé: {save_path. name}")
    plt.close()


def plot_performance_summary(results, save_dir):
    """
    Génère graphique récapitulatif de la performance.
    
    Args:
        results: Dictionnaire des métriques (retour de compute_detailed_metrics)
        save_dir: Dossier de sauvegarde
    
    Sortie:
        performance_summary.png : Figure 1×3 avec :
          1. Bar plot accuracy par anneau
          2. Distribution des erreurs (histogramme)
          3.  Tableau récapitulatif (texte ASCII)
    """
    print(f"\n🎨 Génération du résumé de performance...")
    
    fig = plt.figure(figsize=(20, 6))
    
    # ========== SUBPLOT 1 : ACCURACY PAR ANNEAU ==========
    ax1 = plt.subplot(1, 3, 1)
    
    # Conversion en pourcentages
    ring_accs = [acc*100 for acc in results['ring_accuracies']]
    
    # Couleurs gradient (viridis)
    colors = plt.get_cmap('viridis')(np.linspace(0.3, 0.9, 5))
    
    # Bar plot
    bars = ax1. bar(range(1, 6), ring_accs, color=colors, alpha=0.8,
                   edgecolor='black', linewidth=2)
    
    # Ligne moyenne
    mean_ring_acc = float(np.mean(ring_accs))
    ax1.axhline(mean_ring_acc, color='red', linestyle='--', linewidth=2.5,
                label=f'Mean: {mean_ring_acc:.2f}%')
    
    # Labels et titre
    ax1.set_xlabel('Ring', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax1.set_title('Accuracy by Ring', fontsize=16, fontweight='bold')
    ax1.set_ylim((85, 100))  # Zoom sur plage intéressante
    ax1. legend(fontsize=12)
    ax1.grid(alpha=0.3, axis='y')
    
    # Annotations sur barres
    for bar, acc in zip(bars, ring_accs):
        height = bar. get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{acc:.2f}%', ha='center', va='bottom',
                fontsize=11, fontweight='bold')
    
    # ========== SUBPLOT 2 : DISTRIBUTION DES ERREURS ==========
    ax2 = plt.subplot(1, 3, 2)
    
    error_dist = results['error_distribution']
    x = range(len(error_dist))
    
    # Couleurs conditionnelles : vert (0), orange (1-2), rouge (3+)
    colors_err = ['green' if i == 0 else 'orange' if i <= 2 else 'red' for i in x]
    
    # Bar plot
    bars = ax2.bar(x, error_dist, color=colors_err, alpha=0.8,
                   edgecolor='black', linewidth=1.5)
    
    # Labels et titre
    ax2.set_xlabel('Number of Errors', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=14, fontweight='bold')
    ax2.set_title('Error Distribution per Sample', fontsize=16, fontweight='bold')
    ax2.grid(alpha=0.3, axis='y')
    
    # Annotations sur barres (count + pourcentage)
    for bar, count in zip(bars, error_dist):
        if count > 0:
            height = bar.get_height()
            ax2.text(bar. get_x() + bar.get_width()/2., height,
                    f'{count:,}\n({count/error_dist. sum()*100:.1f}%)',
                    ha='center', va='bottom', fontsize=10)
    
    # ========== SUBPLOT 3 : MÉTRIQUES CLÉS (TEXTE) ==========
    ax3 = plt.subplot(1, 3, 3)
    ax3.axis('off')  # Pas d'axes (juste texte)
    
    # Tableau ASCII formaté
    metrics_text = f"""
╔══════════════════════════════════════╗
║     RÉSULTATS GLOBAUX                ║
╠══════════════════════════════════════╣
║                                      ║
║  Test Accuracy                       ║
║    {np.mean(results['ring_accuracies'])*100:>6.4f}%                       ║
║                                      ║
║  Perfect Samples (5/5)               ║
║    {results['perfect_samples']*100:>6.2f}%                          ║
║                                      ║
║  Mean Error/Sample                   ║
║    {results['mean_error_per_sample']:>6.4f} elements                  ║
║                                      ║
║  Best Ring                           ║
║    Ring {np.argmax(results['ring_accuracies'])+1} ({max(results['ring_accuracies'])*100:.2f}%)             ║
║                                      ║
║  Worst Ring                          ║
║    Ring {np.argmin(results['ring_accuracies'])+1} ({min(results['ring_accuracies'])*100:.2f}%)             ║
║                                      ║
║  Variance (rings)                    ║
║    {np.std(results['ring_accuracies'])*100:>6.4f}%                        ║
║                                      ║
╚══════════════════════════════════════╝
    """
    
    # Affichage texte centré avec fond coloré
    ax3.text(0.5, 0.5, metrics_text, fontsize=13, family='monospace',
            verticalalignment='center', horizontalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3, pad=1))
    
    # Sauvegarde
    plt.tight_layout()
    save_path = save_dir / "performance_summary.png"
    plt. savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"  ✅ Sauvegardé: {save_path.name}")
    plt. close()


def generate_report(results, test_accuracy, std_accuracy, checkpoint, save_dir):
    """
    Génère rapport JSON complet avec toutes les métriques. 
    
    Args:
        results: Dictionnaire métriques détaillées
        test_accuracy: Accuracy moyenne (float)
        std_accuracy: Écart-type accuracy (float)
        checkpoint: Dictionnaire du checkpoint (epoch, val_acc, etc.)
        save_dir: Dossier de sauvegarde
    
    Sortie:
        test_report.json : Rapport structuré avec :
          - model_info : Infos modèle (epoch, validation accuracy)
          - test_results : Résultats test (mean, std, IC95%)
          - detailed_metrics : Métriques par anneau, perfect samples, erreurs
          - comparison : Amélioration vs baselines (random, SOTA, humain)
    
    Format JSON : Facile à parser programmatiquement, lisible humain
    """
    print(f"\n💾 Génération du rapport JSON...")
    
    # Extraire val_acc avec fallback
    val_acc = checkpoint.get('best_acc', checkpoint.get('best_val_acc', 0))
    
    report = {
        # ========== INFOS MODÈLE ==========
        "model_info": {
            "checkpoint": str(OUTPUT_DIR / "best_model_hybrid.pt"),
            "epoch": checkpoint. get('epoch', 'N/A'),
            "validation_accuracy": float(val_acc),
            "validation_accuracy_percent": float(val_acc * 100),
            "architecture": "cGAN Hybrid (Image + Physics + Noise)"
        },
        
        # ========== RÉSULTATS TEST ==========
        "test_results": {
            "test_accuracy_mean": float(test_accuracy),
            "test_accuracy_std": float(std_accuracy),
            "test_accuracy_percent": float(test_accuracy * 100),
            # Intervalle de confiance 95% : mean ± 1.96×std
            "confidence_interval_95": [
                float((test_accuracy - 1.96 * std_accuracy) * 100),
                float((test_accuracy + 1.96 * std_accuracy) * 100)
            ]
        },
        
        # ========== MÉTRIQUES DÉTAILLÉES ==========
        "detailed_metrics": {
            "perfect_samples_rate": float(results['perfect_samples']),
            "perfect_samples_percent": float(results['perfect_samples'] * 100),
            "mean_error_per_sample": float(results['mean_error_per_sample']),
            "ring_accuracies": [float(acc) for acc in results['ring_accuracies']],
            "ring_accuracies_percent": [float(acc*100) for acc in results['ring_accuracies']],
            "error_distribution": results['error_distribution']. tolist()
        },
        
        # ========== COMPARAISON BASELINES ==========
        "comparison": {
            # vs Random baseline (1/11 chance par anneau)
            "vs_random_baseline": {
                "baseline": 9.09,
                "ours": float(test_accuracy * 100),
                "improvement_absolute": float(test_accuracy * 100 - 9.09),
                "improvement_ratio": float(test_accuracy * 100 / 9.09)
            },
            # vs État de l'art (CNN ResNet-18)
            "vs_sota_cnn": {
                "sota": 62.0,
                "ours": float(test_accuracy * 100),
                "improvement_absolute": float(test_accuracy * 100 - 62.0),
                "improvement_relative_percent": float((test_accuracy * 100 - 62.0) / 62.0 * 100)
            },
            # vs Humain expert (estimé)
            "vs_human_expert": {
                "human_estimated": 87.5,
                "ours": float(test_accuracy * 100),
                "difference": float(test_accuracy * 100 - 87.5)
            }
        }
    }
    
    # Sauvegarde JSON (indent=2 pour lisibilité)
    save_path = save_dir / "test_report.json"
    with open(save_path, 'w', encoding='utf-8') as f:
        json. dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"  ✅ Sauvegardé: {save_path.name}")
    return report


def print_final_summary(report):
    """
    Affiche résumé final formaté dans la console.
    
    Args:
        report: Dictionnaire du rapport JSON
    
    Affiche :
    - Performance globale (accuracy + IC)
    - Métriques détaillées (perfect samples, erreur moyenne)
    - Comparaison avec baselines (amélioration absolue/relative)
    - Accuracy par anneau
    
    Format : Avec emojis et séparateurs pour lisibilité
    """
    print(f"\n{'='*80}")
    print("🏆 RÉSUMÉ FINAL DES TESTS")
    print(f"{'='*80}")
    
    # ========== PERFORMANCE GLOBALE ==========
    print(f"\n1️⃣ PERFORMANCE GLOBALE")
    print(f"   Test Accuracy: {report['test_results']['test_accuracy_percent']:.4f}%")
    print(f"   Std Dev:{report['test_results']['test_accuracy_std']*100:.4f}%")
    
    ci = report['test_results']['confidence_interval_95']
    print(f"   95% CI:        [{ci[0]:.4f}%, {ci[1]:.4f}%]")
    
    # ========== MÉTRIQUES DÉTAILLÉES ==========
    print(f"\n2️⃣ MÉTRIQUES DÉTAILLÉES")
    print(f"   Perfect Samples: {report['detailed_metrics']['perfect_samples_percent']:.2f}%")
    print(f"   Mean Error:      {report['detailed_metrics']['mean_error_per_sample']:.4f} éléments/sample")
    
    # ========== COMPARAISON BASELINES ==========
    print(f"\n3️⃣ COMPARAISON AVEC BASELINES")
    print(f"   vs Random (9.09%):")
    print(f"      Amélioration: +{report['comparison']['vs_random_baseline']['improvement_absolute']:.2f}%")
    print(f"      Ratio:        {report['comparison']['vs_random_baseline']['improvement_ratio']:.2f}×")
    
    print(f"\n   vs SOTA CNN (62%):")
    print(f"      Amélioration: +{report['comparison']['vs_sota_cnn']['improvement_absolute']:.2f}%")
    print(f"      Amélioration relative: +{report['comparison']['vs_sota_cnn']['improvement_relative_percent']:.2f}%")
    
    print(f"\n   vs Human Expert (87.5%):")
    diff = report['comparison']['vs_human_expert']['difference']
    if diff > 0:
        print(f"      ✅ SURPASSE L'HUMAIN de +{diff:.2f}%")
    else:
        print(f"      Différence: {diff:.2f}%")
    
    # ========== ACCURACY PAR ANNEAU ==========
    print(f"\n4️⃣ ACCURACY PAR ANNEAU")
    for i, acc in enumerate(report['detailed_metrics']['ring_accuracies_percent']):
        print(f"   Ring {i+1}: {acc:.4f}%")
    
    print(f"\n{'='*80}")
    print("✅ TESTS TERMINÉS AVEC SUCCÈS")
    print(f"{'='*80}")


# ============================================================================
# ✅ FONCTION PRINCIPALE
# ============================================================================

def main():
    """
    Pipeline complet de test du modèle. 
    
    Étapes :
    1. Charge le meilleur modèle (best_model_hybrid.pt)
    2. Charge le test set (10,000 échantillons)
    3.  Évalue avec 10 runs (mesure robustesse)
    4. Calcule métriques détaillées (par anneau, perfect samples, etc.)
    5. Génère visualisations (matrices confusion, résumé performance)
    6. Génère rapport JSON
    7. Affiche résumé console
    
    Sorties dans test_results/ :
    - test_report.json
    - confusion_matrices. png
    - performance_summary. png
    
    Gestion erreurs : Try/except avec traceback complet
    """
    
    try:
        # ========== 1. CHARGER MODÈLE ==========
        model_path = OUTPUT_DIR / "best_model_hybrid.pt"
        G, checkpoint = load_model(model_path)
        
        # ========== 2.  CHARGER DONNÉES ==========
        images, physics, labels = load_test_data()
        
        # ========== 3. ÉVALUER (10 RUNS) ==========
        mean_acc, std_acc, predictions, all_accs = evaluate_model(
            G, images, physics, labels, num_runs=10
        )
        
        # ========== 4. MÉTRIQUES DÉTAILLÉES ==========
        results = compute_detailed_metrics(predictions, labels)
        
        # ========== 5. VISUALISATIONS ==========
        print(f"\n{'='*80}")
        print("🎨 GÉNÉRATION DES VISUALISATIONS")
        print(f"{'='*80}")
        
        plot_confusion_matrices(results['confusion_matrices'], RESULTS_DIR)
        plot_performance_summary(results, RESULTS_DIR)
        
        # ========== 6.  RAPPORT JSON ==========
        report = generate_report(results, mean_acc, std_acc, checkpoint, RESULTS_DIR)
        
        # ========== 7. RÉSUMÉ CONSOLE ==========
        print_final_summary(report)
        
        # ========== CONFIRMATION FINALE ==========
        print(f"\n{'='*80}")
        print("🎉 TEST COMPLET TERMINÉ")
        print(f"{'='*80}")
        print(f"\n📁 Résultats sauvegardés dans: {RESULTS_DIR}")
        print(f"\nFichiers générés:")
        print(f"  📄 test_report.json            - Rapport complet JSON")
        print(f"  📊 confusion_matrices.png      - Matrices de confusion (5 anneaux)")
        print(f"  📊 performance_summary.png     - Résumé de performance")
        
    except Exception as e:
        # Gestion erreurs avec traceback complet
        print(f"\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()


# ============================================================================
# ✅ POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    main()