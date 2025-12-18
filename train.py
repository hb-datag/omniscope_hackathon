import os
import glob
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from model import OmniScope5090Pro

# --- CONFIG ---
EPOCHS = 1000          # 1000 epochs on 64 images is super fast & effective
BATCH_SIZE = 8         # Larger batch since images are small
LEARNING_RATE = 1e-4  
SAVE_PATH = "omniscope_v1.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_LIMIT = 64      # <--- STRICT LIMIT AS REQUESTED

print(f"🚀 Initializing Training on {DEVICE}...")

# --- DATASET ---
class MicroscopyDataset(Dataset):
    def __init__(self, folder_path):
        # Find all images
        all_files = glob.glob(os.path.join(folder_path, "*.*"))
        
        # Filter 1: Valid Extensions
        valid_exts = ('.png', '.jpg', '.jpeg', '.tif')
        self.files = [f for f in all_files if f.lower().endswith(valid_exts)]
        
        # Filter 2: EXCLUDE Test files (Don't train on the test data!)
        self.files = [f for f in self.files if "TEST_SAMPLE" not in os.path.basename(f)]
        
        # Filter 3: CAP at 64 samples
        if len(self.files) > SAMPLE_LIMIT:
            print(f"✂️  Limiting dataset from {len(self.files)} to {SAMPLE_LIMIT} samples.")
            self.files = self.files[:SAMPLE_LIMIT]
            
        print(f"📂 Training on {len(self.files)} images.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        img = Image.open(path).convert('RGB')
        img_np = np.array(img)

        # Reflective Padding & Resizing logic (Standardized)
        h, w = img_np.shape[:2]
        max_dim = max(h, w)
        pad_h = (max_dim - h) // 2
        pad_w = (max_dim - w) // 2
        pad_h_extra = (max_dim - h) % 2
        pad_w_extra = (max_dim - w) % 2

        img_padded = np.pad(
            img_np, 
            ((pad_h, pad_h + pad_h_extra), (pad_w, pad_w + pad_w_extra), (0, 0)), 
            mode='reflect'
        )
        
        img_pil = Image.fromarray(img_padded)
        img_resized = img_pil.resize((770, 770), Image.Resampling.LANCZOS)
        
        final_np = np.array(img_resized).transpose(2, 0, 1) / 255.0
        return torch.tensor(final_np, dtype=torch.float32)

# --- TRAINING LOOP ---
def train():
    dataset = MicroscopyDataset("train_data")
    if len(dataset) == 0:
        print("❌ ERROR: No images found!")
        return
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 64 Dim for SOTA results
    model = OmniScope5090Pro(use_atomai=False, latent_dim=64).to(DEVICE)
    model.train()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"🔥 Starting Training ({EPOCHS} Epochs on {SAMPLE_LIMIT} images)...")
    for epoch in range(EPOCHS):
        total_loss = 0
        for imgs in loader:
            imgs = imgs.to(DEVICE)
            
            recon, z, _ = model(imgs)
            
            # Grayscale loss target
            imgs_gray = imgs.mean(dim=1, keepdim=True)
            recon_loss = F.mse_loss(recon, imgs_gray)
            kld_loss = torch.mean(z ** 2) * 0.001
            
            loss = recon_loss + kld_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch+1) % 100 == 0:
            print(f"   Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.6f}")

    torch.save(model.state_dict(), SAVE_PATH)
    print(f"✅ Training Complete! Model saved.")

if __name__ == "__main__":
    train()