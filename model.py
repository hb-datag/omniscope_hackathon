import torch
import torch.nn as nn
import torch.nn.functional as F

# --- COMPONENT 1: ROBUST PHYSICS CONSTRAINTS ---
class PhysicsConstraintLayer(nn.Module):
    def __init__(self, latent_dim=6, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        self.types = {
            0: "positive",   # Grain Size
            1: "positive",   # Defect Density
            2: "circular",   # Orientation
            3: "positive",   # Wall Thickness
            4: "sigmoid",    # Sharpness
            5: "unbounded"   # Contrast
        }

    def forward(self, z):
        z_out = z.clone()
        for dim, type_ in self.types.items():
            if dim >= z.shape[1]: break
            val = z[:, dim]
            if type_ == "positive":
                z_out[:, dim] = F.softplus(val / self.temperature) * self.temperature + 1e-6
            elif type_ == "circular":
                z_out[:, dim] = torch.tanh(val) * 3.14159
            elif type_ == "sigmoid":
                z_out[:, dim] = torch.sigmoid(val)
        return z_out

# --- COMPONENT 2: FALLBACKS ---
class FallbackEncoder(nn.Module):
    def __init__(self, in_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), 
            nn.Flatten()
        )
    def forward(self, x): return self.net(x)

class FallbackDecoder(nn.Module):
    def __init__(self, latent_dim=6, out_channels=64):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 4 * 4)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1), nn.GELU(),
        )
    def forward(self, z):
        h = self.fc(z).view(-1, 512, 4, 4)
        return self.net(h)

# --- COMPONENT 3: MAIN ENGINE ---
class OmniScope5090Pro(nn.Module):
    def __init__(self, latent_dim=6, use_atomai=True):
        super().__init__()
        self.latent_dim = latent_dim
        
        print("Loading OmniEM (DINOv2) backbone...")
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
        self.backbone.requires_grad_(False)
        
        self.bridge_projector = nn.Sequential(
            nn.Linear(1024, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )
        
        self.use_atomai = use_atomai
        if self.use_atomai:
            try:
                import atomai
                self.rvae = atomai.models.rVAE(in_dim=(64, 73, 73), latent_dim=latent_dim)
                print("✅ AtomAI loaded successfully.")
            except:
                print("⚠️ AtomAI not found. Switching to Fallback Mode.")
                self.use_atomai = False
        
        if not self.use_atomai:
            self.encoder = FallbackEncoder(64)
            self.decoder = FallbackDecoder(latent_dim, 64)

        self.to_params = nn.LazyLinear(latent_dim * 2)
        self.constraints = PhysicsConstraintLayer(latent_dim)
        self.final_upsample = nn.Conv2d(64, 1, kernel_size=1)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def encode_wrapper(self, x):
        if self.use_atomai:
            if hasattr(self.rvae, 'encoder_net'): return self.rvae.encoder_net(x)
            return self.rvae.encode(x) 
        return self.encoder(x)

    def decode_wrapper(self, z):
        if self.use_atomai:
            if hasattr(self.rvae, 'decoder_net'): return self.rvae.decoder_net(z)
            return self.rvae.decode(z)
        return self.decoder(z)

    def forward(self, x, labels=None):
        B, C, H, W = x.shape
        with torch.no_grad():
            features = self.backbone.forward_features(x)
            patch_tokens = features['x_norm_patchtokens']
            
        with torch.set_grad_enabled(True):
            x_bridged = self.bridge_projector(patch_tokens)
            grid_size = int(x_bridged.shape[1]**0.5)
            x_spatial = x_bridged.permute(0, 2, 1).view(B, 64, grid_size, grid_size)
            
            enc_features = self.encode_wrapper(x_spatial)
            if len(enc_features.shape) > 2: 
                enc_features = enc_features.view(B, -1)
                
            params = self.to_params(enc_features)
            mu, logvar = params.chunk(2, dim=-1)
            z = self.reparameterize(mu, logvar)
            z_constrained = self.constraints(z)
            
            feat_recon = self.decode_wrapper(z_constrained)
            if feat_recon.shape[-1] != grid_size:
                 feat_recon = F.interpolate(feat_recon, size=(grid_size, grid_size), mode='bilinear')
                 
            pixel_recon = self.final_upsample(feat_recon)
            pixel_recon = F.interpolate(pixel_recon, size=(H, W), mode='bilinear')
            
            return pixel_recon, z_constrained, {}

# --- COMPONENT 4: DEMO MANIPULATOR ---
class RealTimeManipulator:
    def __init__(self, model, initial_z, original_hw):
        self.model = model
        self.model.eval() 
        self.base_z = initial_z
        self.original_hw = original_hw
        
    def update(self, modifiers):
        with torch.no_grad():
            z_mod = self.base_z.clone()
            z_mod[:, 0] *= modifiers[0]
            z_mod[:, 1] *= modifiers[1]
            z_mod[:, 2] += modifiers[2]
            z_safe = self.model.constraints(z_mod)
            feat = self.model.decode_wrapper(z_safe)
            pixel = self.model.final_upsample(feat)
            pixel = F.interpolate(pixel, size=self.original_hw, mode='bilinear')
            return pixel