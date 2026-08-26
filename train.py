#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3_train_cgan_hybrid.py
cGAN HYBRIDE : Image + Physics Features (VERSION CORRIGÉE)
"""

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt

# ========== CONFIGURATION ==========
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

# Créer le dossier output
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 64
EPOCHS = 200
LR_G = 5e-5
LR_D = 2.5e-5

NOISE_DIM = 128
NUM_RINGS = 5
NUM_CLASSES = 11
NUM_PHYSICS_FEATURES = 50  

LAMBDA_CLASS = 15.0
LAMBDA_REG = 8.0
D_STEPS = 1

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*70}")
print("cGAN HYBRIDE : IMAGE + PHYSICS FEATURES (v2)")
print(f"{'='*70}")
print(f"Device:           {DEVICE}")
print(f"Base Directory:   {BASE_DIR}")
print(f"Data Directory:   {DATA_DIR}")
print(f"Output Directory: {OUTPUT_DIR}")
print(f"Physics Features: {NUM_PHYSICS_FEATURES}")
print(f"{'='*70}\n")


# =============================================================================
# DATASET HYBRIDE
# =============================================================================

class HybridRadiationDataset(Dataset):
    """Dataset AVEC physics features"""
    
    def __init__(self, path: Path, augment: bool = True):
        data = torch.load(path, weights_only=False)
        self.images = data["images"]
        self.labels = data["labels"]
        self.physics = data.get("physics", None)
        
        if self.physics is None:
            raise ValueError(f"Physics features not found in {path}!")
        
        # ✅ Vérification compatibilité
        if self.physics.shape[1] != NUM_PHYSICS_FEATURES:
            raise ValueError(
                f"Physics features mismatch!  "
                f"Dataset has {self.physics.shape[1]} features, "
                f"but NUM_PHYSICS_FEATURES={NUM_PHYSICS_FEATURES}"
            )
        
        self.augment = augment
        
        if augment:
            self.aug = transforms.Compose([
                transforms.RandomRotation(5),
                transforms.RandomAffine(0, translate=(0.02, 0.02), scale=(0.98, 1.02)),
            ])
        else:
            self.aug = None
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        lbl = self.labels[idx]
        phys = self.physics[idx]
        
        if self.augment and self.aug and torch.rand(1) > 0.7:
            img = self.aug(img)
        
        return img, phys, lbl


# =============================================================================
# ATTENTION MODULE
# =============================================================================

class Attention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.q = nn.Conv2d(ch, ch // 8, 1)
        self.k = nn.Conv2d(ch, ch // 8, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).view(B, -1, H*W).permute(0, 2, 1)
        k = self.k(x).view(B, -1, H*W)
        v = self.v(x).view(B, -1, H*W)
        
        attn = F.softmax(torch.bmm(q, k), dim=-1)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(B, C, H, W)
        
        return self.gamma * out + x


# =============================================================================
# GENERATOR HYBRIDE
# =============================================================================

class HybridGenerator(nn.Module):
    """
    Generator qui fusionne :
    - Features d'image (CNN)
    - Noise (MLP)
    - Physics features (MLP)
    """
    
    def __init__(self):
        super().__init__()
        
        # ========== IMAGE ENCODER ==========
        self.enc = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
        )
        
        self.attn = Attention(256)
        
        self.enc2 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.2),
            
            nn.Conv2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        # ========== NOISE ENCODER ==========
        self.noise_fc = nn.Sequential(
            nn.Linear(NOISE_DIM, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        # ========== PHYSICS ENCODER ==========
        self.physics_fc = nn.Sequential(
            nn.Linear(NUM_PHYSICS_FEATURES, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # ========== FUSION (512 + 256 + 256 = 1024) ==========
        self.fusion = nn.Sequential(
            nn.Linear(1024, 768),
            nn.LayerNorm(768),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        
        # ========== CLASSIFICATION HEADS ==========
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(256, NUM_CLASSES)
            )
            for _ in range(NUM_RINGS)
        ])
        
        self.reg = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, NUM_RINGS),
            nn.Sigmoid()
        )
    
    def forward(self, img, noise, physics):
        # Image features
        e = self.attn(self.enc(img))
        img_feat = self.enc2(e)
        
        # Noise features
        noise_feat = self.noise_fc(noise)
        
        # Physics features
        physics_feat = self.physics_fc(physics)
        
        # Fusion des 3 sources
        combined = torch.cat([img_feat, noise_feat, physics_feat], dim=1)
        f = self.fusion(combined)
        
        # Predictions
        logits = torch.stack([h(f) for h in self.heads], 1)
        probs = F.softmax(logits, dim=2)
        reg = self.reg(f) * 10
        
        return probs, logits, reg


# =============================================================================
# DISCRIMINATOR
# =============================================================================

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.img_enc = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(1, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.2),
            
            nn.utils.spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.2),
            
            nn.utils.spectral_norm(nn.Conv2d(128, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(0.2),
            
            nn.utils.spectral_norm(nn.Conv2d(256, 512, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        self.cfg_enc = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(NUM_RINGS * NUM_CLASSES, 256)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.utils.spectral_norm(nn.Linear(256, 256)),
            nn.LeakyReLU(0.2)
        )
        
        self.disc = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(768, 512)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.utils.spectral_norm(nn.Linear(512, 256)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
        
        self.cls = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(512, 256)),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_RINGS * NUM_CLASSES)
        )
    
    def forward(self, img, cfg):
        img_f = self.img_enc(img)
        cfg_f = self.cfg_enc(cfg.view(cfg.size(0), -1))
        
        valid = self.disc(torch.cat([img_f, cfg_f], 1))
        aux = self.cls(img_f).view(-1, NUM_RINGS, NUM_CLASSES)
        
        return valid, aux


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5):
        super().__init__()
        self.gamma = gamma
    
    def forward(self, pred, target):
        ce = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


def class_loss(logits, labels):
    focal = FocalLoss()
    losses = [focal(logits[:, r], labels[:, r]) for r in range(NUM_RINGS)]
    return sum(losses) / NUM_RINGS


def reg_loss(pred, true):
    return F.mse_loss(pred, true.float())


def to_onehot(labels, device):
    B, R = labels.shape
    oh = torch.zeros(B, R, NUM_CLASSES, device=device)
    for i in range(R):
        oh[:, i].scatter_(1, labels[:, i:i+1], 1)
    return oh


# =============================================================================
# EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate(G, loader):
    G.eval()
    correct = 0
    total = 0
    
    for imgs, phys, lbls in loader:
        imgs, phys, lbls = imgs.to(DEVICE), phys.to(DEVICE), lbls.to(DEVICE)
        B = imgs.size(0)
        
        noise = torch.randn(B, NOISE_DIM, device=DEVICE)
        _, logits, _ = G(imgs, noise, phys)
        
        preds = logits.argmax(dim=2)
        correct += (preds == lbls).sum().item()
        total += B * NUM_RINGS
    
    G.train()
    return correct / total


# =============================================================================
# TRAINING
# =============================================================================

def train():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    
    print(f"\n{'='*70}")
    print("CONFIGURATION cGAN HYBRIDE")
    print(f"{'='*70}")
    print(f"Device:           {DEVICE}")
    print(f"Batch Size:       {BATCH_SIZE}")
    print(f"Epochs:           {EPOCHS}")
    print(f"LR_G:             {LR_G:.0e}")
    print(f"LR_D:             {LR_D:.0e}")
    print(f"Physics Features: {NUM_PHYSICS_FEATURES}")
    print(f"LAMBDA_CLASS:     {LAMBDA_CLASS}")
    print(f"LAMBDA_REG:       {LAMBDA_REG}")
    print(f"{'='*70}\n")
    
    # Data
    print("Chargement des données...")
    train_ds = HybridRadiationDataset(DATA_DIR / "train.pt", augment=True)
    val_ds = HybridRadiationDataset(DATA_DIR / "val.pt", augment=False)
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=BATCH_SIZE, 
        shuffle=True,
        num_workers=0,
        pin_memory=True, 
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=BATCH_SIZE,
        num_workers=0
    )
    
    print(f"Train: {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"Val:   {len(val_ds)} samples\n")
    
    # Models
    print("Initialisation des modèles...")
    G = HybridGenerator().to(DEVICE)
    D = Discriminator().to(DEVICE)
    
    # Optimizers
    opt_G = torch.optim.AdamW(G.parameters(), lr=LR_G, betas=(0.5, 0.999), weight_decay=5e-5)
    opt_D = torch.optim.AdamW(D.parameters(), lr=LR_D, betas=(0.5, 0.999), weight_decay=5e-5)
    
    # Schedulers
    sched_G = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_G, mode='max', factor=0.5, patience=5)
    sched_D = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_D, mode='max', factor=0.5, patience=5)
    
    bce = nn.BCEWithLogitsLoss()
    
    history = {"d_loss": [], "g_loss": [], "val_acc": []}
    best_acc = 0.0
    no_improve = 0
    start_time = time.time()
    
    print("Démarrage de l'entraînement...\n")
    
    for epoch in range(1, EPOCHS + 1):
        G.train()
        D.train()
        
        d_loss_sum = 0.0
        g_loss_sum = 0.0
        
        pbar = tqdm(train_loader, desc=f"E{epoch:03d}/{EPOCHS}")
        
        for imgs, phys, lbls in pbar:
            B = imgs.size(0)
            imgs, phys, lbls = imgs.to(DEVICE), phys.to(DEVICE), lbls.to(DEVICE)
            lbls_oh = to_onehot(lbls, DEVICE)
            
            real_lbl = torch.FloatTensor(B, 1).uniform_(0.7, 0.9).to(DEVICE)
            fake_lbl = torch.FloatTensor(B, 1).uniform_(0.1, 0.3).to(DEVICE)
            
            # Train Discriminator
            d_loss = torch.tensor(0.0, device=DEVICE)
            for _ in range(D_STEPS):
                opt_D.zero_grad()
                
                v_real, aux = D(imgs, lbls_oh)
                d_real_loss = bce(v_real, real_lbl)
                d_aux_loss = LAMBDA_CLASS * class_loss(aux, lbls)
                
                noise = torch.randn(B, NOISE_DIM, device=DEVICE)
                fake_probs, _, _ = G(imgs, noise, phys)
                v_fake, _ = D(imgs, fake_probs.detach())
                d_fake_loss = bce(v_fake, fake_lbl)
                
                d_loss = d_real_loss + d_fake_loss + d_aux_loss
                d_loss.backward()
                torch.nn.utils.clip_grad_norm_(D.parameters(), max_norm=0.5)
                opt_D.step()
            
            # Train Generator
            opt_G.zero_grad()
            
            noise = torch.randn(B, NOISE_DIM, device=DEVICE)
            probs, logits, reg = G(imgs, noise, phys)
            
            v_fake, _ = D(imgs, probs)
            
            g_adv_loss = bce(v_fake, torch.ones_like(v_fake))
            g_cls_loss = LAMBDA_CLASS * class_loss(logits, lbls)
            g_reg_loss = LAMBDA_REG * reg_loss(reg, lbls)
            
            g_loss = g_adv_loss + g_cls_loss + g_reg_loss
            
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), max_norm=0.5)
            opt_G.step()
            
            d_loss_sum += d_loss.item()
            g_loss_sum += g_loss.item()
            
            pbar.set_postfix({
                "D": f"{d_loss.item():.1f}",
                "G": f"{g_loss.item():.1f}"
            })
        
        # Validation
        val_acc = evaluate(G, val_loader)
        
        d_avg = d_loss_sum / len(train_loader)
        g_avg = g_loss_sum / len(train_loader)
        
        history["d_loss"].append(d_avg)
        history["g_loss"].append(g_avg)
        history["val_acc"].append(val_acc)
        
        sched_G.step(val_acc)
        sched_D.step(val_acc)
        
        lr_g = opt_G.param_groups[0]['lr']
        print(f"[E{epoch:03d}] D={d_avg:6.1f} G={g_avg:6.1f} | Val={val_acc:.4f} | LR={lr_g:.2e}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            no_improve = 0
            torch.save({
                "generator": G.state_dict(),
                "discriminator": D.state_dict(),
                "epoch": epoch,
                "best_acc": best_acc,
                "history": history,
                "model_type": "hybrid",
                "num_physics_features": NUM_PHYSICS_FEATURES
            }, OUTPUT_DIR / "best_model_hybrid.pt")
            print(f"          >>> Nouveau meilleur modèle: {best_acc:.4f}")
        else:
            no_improve += 1
        
        if no_improve >= 20:
            print(f"\nEarly stopping après {epoch} epochs")
            break
    
    elapsed = time.time() - start_time
    
    print(f"\n{'='*70}")
    print("ENTRAÎNEMENT TERMINÉ")
    print(f"{'='*70}")
    print(f"Temps total:       {elapsed/60:.1f} minutes")
    print(f"Meilleure Val Acc: {best_acc:.4f}")
    print(f"Modèle sauvegardé: {OUTPUT_DIR / 'best_model_hybrid.pt'}")
    print(f"{'='*70}\n")
    
    # Sauvegarder history
    with open(OUTPUT_DIR / "history_hybrid.json", "w") as f:
        json.dump(history, f, indent=2)
    
    # Tracer courbes
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history["d_loss"], label="D Loss", linewidth=2, color='blue')
    axes[0].plot(history["g_loss"], label="G Loss", linewidth=2, color='orange')
    axes[0].set_title("Losses (Hybrid cGAN)", fontsize=14, fontweight='bold')
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("Loss", fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history["val_acc"], linewidth=2, color='green', marker='o', markersize=3)
    axes[1].set_title("Validation Accuracy (Hybrid)", fontsize=14, fontweight='bold')
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("Accuracy", fontsize=12)
    axes[1].axhline(y=0.0909, color='r', linestyle='--', linewidth=2, label='Random (9.09%)')
    axes[1].axhline(y=best_acc, color='g', linestyle=':', linewidth=2, label=f'Best ({best_acc:.1%})')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_curves_hybrid.png", dpi=150, bbox_inches='tight')
    print(f"Graphiques sauvegardés: {OUTPUT_DIR / 'training_curves_hybrid.png'}")
    
    return G


if __name__ == "__main__":
    train()