#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2_split.py
Split SIMPLE (sans stratification) pour 100K dataset

Ce script divise le dataset complet en trois sous-ensembles :
- Train (80%) : Entraînement du modèle
- Validation (10%) : Tuning des hyperparamètres et early stopping
- Test (10%) : Évaluation finale non biaisée

Affichage : Minimal (nombre d'échantillons et confirmation)
"""

import torch
import numpy as np
from pathlib import Path
import gc  # Garbage collector pour libérer la mémoire

# ============================================================================
# ✅ CONFIGURATION GLOBALE
# ============================================================================
# Chemins des dossiers (automatique depuis l'emplacement du script)
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"

# ========== RATIOS DE SPLIT ==========
TRAIN_RATIO = 0.80  # 80,000 échantillons
VAL_RATIO = 0.10    # 10,000 échantillons
TEST_RATIO = 0.10   # 10,000 échantillons

# Vérification cohérence
assert round(TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 5) == 1.0, "Les ratios doivent sommer à 1.0"

# Nombre de features physiques (doit matcher dataset.py)
NUM_PHYSICS_FEATURES = 50

print(f"\n{'='*70}")
print("SPLIT TRAIN/VAL/TEST")
print(f"{'='*70}")


# =============================================================================
# ✅ CHARGEMENT DU DATASET
# =============================================================================

dataset_path = DATA_DIR / "dataset.pt"

# Vérification existence
if not dataset_path.exists():
    print(f"❌ ERREUR: {dataset_path} non trouvé")
    print(f"Lancez d'abord: python dataset.py")
    exit(1)

print(f"Chargement du dataset...")

# Chargement PyTorch
dataset = torch.load(dataset_path, weights_only=False)

# Extraction des composants
images = dataset['images']    # (N, 1, 128, 128)
labels = dataset['labels']    # (N, 5)
physics = dataset['physics']  # (N, 50)
metadata = dataset.get('metadata', None) # Liste de dicts
config = dataset.get('config', {})

N = len(images)  # Nombre total d'échantillons

print(f"  ✅ {N:,} échantillons chargés")
if metadata:
    print(f"  ✅ Métadonnées disponibles")
else:
    print(f"  ⚠️ ATTENTION: Pas de métadonnées trouvées")


# =============================================================================
# ✅ SPLIT ALÉATOIRE
# =============================================================================

# Génération d'indices aléatoires (reproductible avec seed=42)
np.random.seed(42)
indices = np.random.permutation(N)

# Calcul des tailles
n_train = int(N * TRAIN_RATIO)
n_val = int(N * VAL_RATIO)

# Découpe des indices
train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]
test_idx = indices[n_train+n_val:]


# =============================================================================
# ✅ SAUVEGARDE DES SOUS-ENSEMBLES
# =============================================================================

print(f"\nSauvegarde des fichiers...")

# Helper pour découper les métadonnées (qui sont une liste, pas un tenseur/array)
def slice_metadata(meta_list, indices):
    if meta_list is None:
        return None
    return [meta_list[i] for i in indices]

# ========== TRAIN SET ==========
train_data = {
    'images': images[train_idx],
    'physics': physics[train_idx],
    'labels': labels[train_idx],
    'metadata': slice_metadata(metadata, train_idx),
    'config': config
}
train_path = DATA_DIR / "train.pt"
torch.save(train_data, train_path)
train_size = train_path.stat().st_size / 1e6

del train_data
gc.collect()

# ========== VALIDATION SET ==========
val_data = {
    'images': images[val_idx],
    'physics': physics[val_idx],
    'labels': labels[val_idx],
    'metadata': slice_metadata(metadata, val_idx),
    'config': config
}
val_path = DATA_DIR / "val.pt"
torch.save(val_data, val_path)
val_size = val_path.stat().st_size / 1e6

del val_data
gc.collect()

# ========== TEST SET ==========
test_data = {
    'images': images[test_idx],
    'physics': physics[test_idx],
    'labels': labels[test_idx],
    'metadata': slice_metadata(metadata, test_idx),
    'config': config
}
test_path = DATA_DIR / "test.pt"
torch.save(test_data, test_path)
test_size = test_path.stat().st_size / 1e6


# =============================================================================
# ✅ RÉSUMÉ
# =============================================================================

print(f"\n{'='*70}")
print("✅ SPLIT TERMINÉ AVEC SUCCÈS")
print(f"{'='*70}")

print(f"\nFichiers créés dans {DATA_DIR}:")
print(f"  ✅ train.pt  ({train_size:.1f} MB) - {len(train_idx):,} échantillons")
print(f"  ✅ val.pt    ({val_size:.1f} MB) - {len(val_idx):,} échantillons")
print(f"  ✅ test.pt   ({test_size:.1f} MB) - {len(test_idx):,} échantillons")

print(f"\nTaille totale: {train_size + val_size + test_size:.1f} MB")

print(f"\n{'='*70}\n")