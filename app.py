import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, Callable

import numpy as np
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional (only needed for nicer affine)
try:
    from torchvision.transforms.functional import affine as tv_affine
    _HAS_TV_AFFINE = True
except Exception:
    _HAS_TV_AFFINE = False

# Optional (Pyro + HDF5)
try:
    import Pyro5.api as pyro
    _HAS_PYRO = True
except Exception:
    _HAS_PYRO = False

try:
    import h5py
    _HAS_H5 = True
except Exception:
    _HAS_H5 = False


# ----------------------------
# Config
# ----------------------------
TARGET_SIZE = 770
LATENT_DIM = 64


# ----------------------------
# Utils: preprocessing
# ----------------------------
def _to_float32(img: np.ndarray) -> np.ndarray:
    x = np.asarray(img)
    if x.dtype == np.uint16:
        x = x.astype(np.float32) / 65535.0
    elif x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    else:
        x = x.astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def robust_normalize(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Median/IQR normalize -> clamp -> [0,1]."""
    x = _to_float32(x)
    med = np.median(x)
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    iqr = max(q3 - q1, eps)
    z = (x - med) / iqr
    z = np.clip(z, -5.0, 5.0)
    z = (z + 5.0) / 10.0
    return z.astype(np.float32)


def resize_keep_aspect(x: torch.Tensor, max_side: int) -> torch.Tensor:
    """x: [1,1,H,W] float. If any side > max_side, downscale to fit."""
    _, _, h, w = x.shape
    if max(h, w) <= max_side:
        return x
    scale = max_side / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    return F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)


def reflective_pad_to_square(x: torch.Tensor, size: int) -> torch.Tensor:
    """x: [1,1,H,W]. Pads reflect to [1,1,size,size] centered."""
    _, _, h, w = x.shape
    if h > size or w > size:
        # Center-crop if still too big (should be rare if resize_keep_aspect is used)
        top = max(0, (h - size) // 2)
        left = max(0, (w - size) // 2)
        x = x[:, :, top:top + min(size, h), left:left + min(size, w)]
        _, _, h, w = x.shape

    pad_h = size - h
    pad_w = size - w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    # F.pad expects (left,right,top,bottom)
    x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")
    return x


def preprocess_image_np(img: np.ndarray, size: int = TARGET_SIZE) -> torch.Tensor:
    """Returns torch tensor [1,1,size,size] in [0,1]."""
    x = robust_normalize(img)
    t = torch.from_numpy(x)[None, None, :, :]  # [1,1,H,W]
    t = resize_keep_aspect(t, max_side=size)
    t = reflective_pad_to_square(t, size=size)
    return t.clamp(0, 1)


# ----------------------------
# Pyro5 Client (robust)
# ----------------------------
@dataclass
class PyroConfig:
    host: str = "localhost"
    port: int = 9091
    object_name: str = "mic_server"   # if direct uri uses this as object id
    uri: Optional[str] = None         # set to override: e.g., PYRO:mic_server@localhost:9091


class MicroscopeClient:
    def __init__(self, cfg: PyroConfig):
        if not _HAS_PYRO:
            raise RuntimeError("Pyro5 not installed. pip install Pyro5")
        self.cfg = cfg
        self.proxy = None

    def connect(self):
        uri = self.cfg.uri or f"PYRO:{self.cfg.object_name}@{self.cfg.host}:{self.cfg.port}"
        self.proxy = pyro.Proxy(uri)
        # quick ping / introspection
        _ = self.proxy._pyroMethods  # triggers metadata fetch
        return uri

    def _pick_method(self) -> Callable[..., Any]:
        methods = set(getattr(self.proxy, "_pyroMethods", []) or [])
        candidates = [
            "get_scan", "get_frame", "get_data", "get_image", "get_latest",
            "read_scan", "pull_scan"
        ]
        for m in candidates:
            if m in methods and hasattr(self.proxy, m):
                return getattr(self.proxy, m)
        # fallback: try attribute existence
        for m in candidates:
            if hasattr(self.proxy, m):
                return getattr(self.proxy, m)
        raise AttributeError(f"No known scan method found. Methods: {sorted(list(methods))[:50]}")

    def get_scan(self, **kwargs) -> Dict[str, Any]:
        """
        Returns dict with at least {'image': np.ndarray}. Also passes through any metadata.
        Tries to handle common server return shapes.
        """
        if self.proxy is None:
            self.connect()

        fn = self._pick_method()
        out = fn(**kwargs)

        # Normalize output to dict
        if isinstance(out, dict):
            d = out
        elif isinstance(out, (list, tuple)) and len(out) >= 1:
            d = {"image": out[0], "raw": out}
        else:
            d = {"image": out}

        img = d.get("image", None)
        if img is None:
            raise ValueError("Pyro response did not include an image-like payload.")

        img = np.asarray(img)
        # If multi-channel, take first unless specified upstream
        if img.ndim == 3:
            img = img[..., 0]
        d["image"] = img
        return d


# ----------------------------
# HDF5 loader (simple)
# ----------------------------
def list_h5_datasets(f: "h5py.File") -> list:
    items = []

    def _walk(name, obj):
        if isinstance(obj, h5py.Dataset):
            items.append(name)

    f.visititems(_walk)
    return items


def load_h5_dataset(file_bytes: bytes, dataset_path: str) -> np.ndarray:
    if not _HAS_H5:
        raise RuntimeError("h5py not installed. pip install h5py")
    import io
    bio = io.BytesIO(file_bytes)
    with h5py.File(bio, "r") as f:
        ds = f[dataset_path][()]
    ds = np.asarray(ds)
    if ds.ndim > 2:
        # best-effort: squeeze singleton dims
        ds = np.squeeze(ds)
        if ds.ndim > 2:
            ds = ds[..., 0]
    return ds


# ----------------------------
# Model: MVP stub (swap for DINOv2 + rVAE later)
# ----------------------------
class TinyEncoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(64, latent_dim)

    def forward(self, x):
        h = self.net(x).flatten(1)
        z = self.fc(h)
        return z


class TinyDecoder(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, out_size=TARGET_SIZE):
        super().__init__()
        self.out_size = out_size
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 24 * 24),
            nn.GELU(),
        )
        self.conv = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, 256, 24, 24)
        h = F.interpolate(h, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
        y = self.conv(h)
        return torch.sigmoid(y)


class OmniScopeMVP(nn.Module):
    def __init__(self, latent_dim=LATENT_DIM, out_size=TARGET_SIZE):
        super().__init__()
        self.enc = TinyEncoder(latent_dim)
        self.dec = TinyDecoder(latent_dim, out_size)

    @torch.no_grad()
    def encode(self, x):
        return self.enc(x)

    @torch.no_grad()
    def decode(self, z):
        return self.dec(z)


def manipulate_latent(
    z: torch.Tensor,
    defect_gain: float,
    noise_gain: float,
) -> torch.Tensor:
    """
    Matches your partition idea:
      1-16 geometry (leave)
      17-48 topology/defects (scale)
      49-64 noise/artifacts (scale)
    """
    z2 = z.clone()
    # dims are 0-indexed
    z2[:, 16:48] *= defect_gain
    z2[:, 48:64] *= noise_gain
    return z2


def apply_affine_on_image(
    img01: torch.Tensor,  # [1,1,H,W] in [0,1]
    rot_deg: float,
    scale: float,
) -> torch.Tensor:
    if abs(rot_deg) < 1e-3 and abs(scale - 1.0) < 1e-3:
        return img01

    if _HAS_TV_AFFINE:
        # tv_affine expects PIL or torch tensor CHW in [0,1]; we'll do BCHW->CHW
        chw = img01[0]
        out = tv_affine(chw, angle=rot_deg, translate=[0, 0], scale=scale, shear=[0.0, 0.0])
        return out.unsqueeze(0).clamp(0, 1)

    # fallback: grid_sample
    b, c, h, w = img01.shape
    theta = torch.tensor(
        [
            [scale * np.cos(np.deg2rad(rot_deg)), -scale * np.sin(np.deg2rad(rot_deg)), 0.0],
            [scale * np.sin(np.deg2rad(rot_deg)),  scale * np.cos(np.deg2rad(rot_deg)), 0.0],
        ],
        dtype=img01.dtype,
        device=img01.device,
    ).unsqueeze(0).repeat(b, 1, 1)
    grid = F.affine_grid(theta, size=img01.size(), align_corners=False)
    out = F.grid_sample(img01, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    return out.clamp(0, 1)


def to_pil(x01: np.ndarray) -> Image.Image:
    x = (np.clip(x01, 0, 1) * 255.0).astype(np.uint8)
    return Image.fromarray(x)


# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="OmniScope 5090 Pro (MVP)", layout="wide")

st.title("OmniScope 5090 Pro — Disentanglement Dashboard (MVP)")

with st.sidebar:
    st.header("Ingest")
    ingest_mode = st.radio("Source", ["Pyro5 Live", "HDF5 Upload"], index=0)

    st.header("Latent Controls")
    rot_deg = st.slider("Orientation (deg)", -180.0, 180.0, 0.0, 1.0)
    scale = st.slider("Scale", 0.5, 2.0, 1.0, 0.01)
    defect_gain = st.slider("Defect Density Gain (dims 17–48)", 0.0, 3.0, 1.0, 0.01)
    noise_gain = st.slider("Noise/Artifact Gain (dims 49–64)", 0.0, 3.0, 1.0, 0.01)

    st.header("Runtime")
    device_pref = st.selectbox("Device", ["auto", "cuda", "cpu"], index=0)
    fps_target = st.slider("Polling (Hz)", 1, 30, 10, 1)

@st.cache_resource
def load_model(device: str) -> OmniScopeMVP:
    m = OmniScopeMVP()
    m.eval()
    m.to(device)
    return m


def pick_device(pref: str) -> str:
    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if pref == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


device = pick_device(device_pref)
model = load_model(device)

colA, colB = st.columns(2, gap="large")
status = st.empty()

img_np = None
meta: Dict[str, Any] = {}

if ingest_mode == "Pyro5 Live":
    if not _HAS_PYRO:
        st.error("Pyro5 not installed. `pip install Pyro5`")
        st.stop()

    with st.sidebar:
        st.subheader("Pyro5 Config")
        host = st.text_input("Host", os.getenv("OMNISCOPE_PYRO_HOST", "localhost"))
        port = st.number_input("Port", min_value=1, max_value=65535, value=int(os.getenv("OMNISCOPE_PYRO_PORT", "9091")))
        obj = st.text_input("Object Name", os.getenv("OMNISCOPE_PYRO_OBJECT", "mic_server"))
        uri_override = st.text_input("URI override (optional)", os.getenv("OMNISCOPE_PYRO_URI", ""))

    cfg = PyroConfig(host=host, port=int(port), object_name=obj, uri=(uri_override or None))

    @st.cache_resource
    def get_client(c: PyroConfig) -> MicroscopeClient:
        client = MicroscopeClient(c)
        client.connect()
        return client

    client = get_client(cfg)

    run = st.toggle("Run Live", value=True)
    if run:
        # Poll once per rerun (Streamlit reruns often); throttle using sleep
        t0 = time.time()
        try:
            payload = client.get_scan()
            img_np = payload["image"]
            meta = {k: v for k, v in payload.items() if k != "image"}
            status.info(f"Pyro OK • shape={img_np.shape} • device={device}")
        except Exception as e:
            st.error(f"Pyro read failed: {e}")
            st.stop()

        # throttle
        dt = time.time() - t0
        target_dt = 1.0 / float(max(1, fps_target))
        if dt < target_dt:
            time.sleep(target_dt - dt)
        st.rerun()

else:
    if not _HAS_H5:
        st.error("h5py not installed. `pip install h5py`")
        st.stop()

    up = st.file_uploader("Upload .h5 / .hdf5", type=["h5", "hdf5"])
    if up is None:
        st.stop()

    file_bytes = up.read()
    import io
    with h5py.File(io.BytesIO(file_bytes), "r") as f:
        ds_paths = list_h5_datasets(f)

    ds = st.selectbox("Dataset path", ds_paths, index=0 if ds_paths else None)
    if ds is None:
        st.error("No datasets found in HDF5.")
        st.stop()

    img_np = load_h5_dataset(file_bytes, ds)
    status.info(f"HDF5 OK • {ds} • shape={img_np.shape} • device={device}")

# If we have an image, run pipeline
img_np = np.asarray(img_np)
if img_np.ndim != 2:
    img_np = np.squeeze(img_np)
    if img_np.ndim != 2:
        img_np = img_np[..., 0]

x = preprocess_image_np(img_np, TARGET_SIZE).to(device)  # [1,1,770,770]
with torch.no_grad():
    z = model.encode(x)
    z_man = manipulate_latent(z, defect_gain=defect_gain, noise_gain=noise_gain)
    y = model.decode(z_man)
    y = apply_affine_on_image(y, rot_deg=rot_deg, scale=scale)

x_show = x[0, 0].detach().cpu().numpy()
y_show = y[0, 0].detach().cpu().numpy()
z_show = z_man[0].detach().cpu().numpy()

with colA:
    st.subheader("Input (Normalized, 770×770)")
    st.image(to_pil(x_show), use_container_width=True)

with colB:
    st.subheader("Digital Twin Reconstruction (MVP)")
    st.image(to_pil(y_show), use_container_width=True)

st.subheader("Latent (64-d)")
st.caption("Partition: 1–16 geometry, 17–48 defects, 49–64 noise (gains applied).")
st.line_chart(z_show)

if meta:
    with st.expander("Metadata"):
        st.json(meta)
