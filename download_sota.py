import os
import requests
import numpy as np
from PIL import Image
import io
import random

# --- CONFIG ---
DATA_DIR = "train_data"
TILE_SIZE = 64  # Smaller tiles = More training samples from limited data!

# THE DEFINITIVE SOTA URLS (Direct from maximizing their tutorial uptime)
# These are the specific files used in the "Im2Spec" and "AtomAI" papers.
DATASETS = {
    "Graphene_Real": "https://github.com/pycroscopy/atomai/blob/master/examples/data/graphene_img.npy?raw=true",
    "Silicon_Real": "https://github.com/pycroscopy/atomai/blob/master/examples/data/si_img.npy?raw=true"
}

def create_dataset():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        
    all_patches = []
    
    print("🔬 Fetching Real SOTA Data (ORNL/AtomAI)...")
    
    for name, url in DATASETS.items():
        try:
            print(f"   ⬇️  Downloading {name}...")
            r = requests.get(url)
            r.raise_for_status()
            
            # Load numpy array
            img_array = np.load(io.BytesIO(r.content))
            
            # Normalize to 0-255
            img_norm = (img_array - img_array.min()) / (img_array.max() - img_array.min())
            img_uint8 = (img_norm * 255).astype(np.uint8)
            
            # Slice into tiles
            h, w = img_uint8.shape
            print(f"   🔪 Slicing {name} ({h}x{w}) into {TILE_SIZE}x{TILE_SIZE} patches...")
            
            # 50% Overlap Slicing to multiply data count
            step = TILE_SIZE // 2 
            for y in range(0, h - TILE_SIZE, step):
                for x in range(0, w - TILE_SIZE, step):
                    patch = img_uint8[y:y+TILE_SIZE, x:x+TILE_SIZE]
                    # Only keep patches with "action" (variance) to avoid empty black corners
                    if patch.var() > 100: 
                        all_patches.append(patch)
                    
        except Exception as e:
            print(f"   ❌ Error processing {name}: {e}")

    # Safety check: If download fails, DO NOT use fake data. Warn user.
    if len(all_patches) == 0:
        print("❌ CRITICAL FAILURE: Could not download real data.")
        return

    # Shuffle and Split
    print(f"   📊 Total Scientific Patches Extracted: {len(all_patches)}")
    random.shuffle(all_patches)
    
    # Extract 5 for testing
    test_set = all_patches[:5]
    train_set = all_patches[5:]
    
    print("\n💾 Saving Scientific Test & Train files...")
    
    # Save Test Files
    for i, patch in enumerate(test_set):
        p_img = Image.fromarray(patch)
        p_img.save(os.path.join(DATA_DIR, f"TEST_SAMPLE_{i+1}.png"))
        print(f"   ✅ Saved Test File: TEST_SAMPLE_{i+1}.png")
        
    # Save Training Files
    for i, patch in enumerate(train_set):
        p_img = Image.fromarray(patch)
        p_img.save(os.path.join(DATA_DIR, f"train_sample_{i}.png"))

    print(f"\n🚀 Done! {len(train_set)} Real Graphene/Silicon images ready.")

if __name__ == "__main__":
    create_dataset()