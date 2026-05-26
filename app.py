"""
ForensicNet V2 — Backend Flask API
Endpoints : /predict, /health, /info
"""

import os
import io
import time
import base64
import torch
import numpy as np

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

import torchvision.transforms as T
import torch.nn as nn
import torchvision.models as models

from huggingface_hub import hf_hub_download

# ─────────────────────────────────────────────────────────────
# Flask
# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
DEVICE = torch.device("cpu")
PATCH_SIZE = 128
THRESHOLD = 0.5

# ─────────────────────────────────────────────────────────────
# Channel Attention
# ─────────────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False)
        )

    def forward(self, x):
        return x * torch.sigmoid(self.fc(x))


# ─────────────────────────────────────────────────────────────
# Cross Attention Fusion
# ─────────────────────────────────────────────────────────────
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        for name in [
            "q_rgb", "k_fft", "v_fft",
            "q_fft", "k_rgb", "v_rgb",
            "out_rgb", "out_fft"
        ]:
            setattr(self, name, nn.Linear(dim, dim))

        self.norm_rgb = nn.LayerNorm(dim)
        self.norm_fft = nn.LayerNorm(dim)

        self.drop = nn.Dropout(dropout)

        self.gate_alpha = nn.Parameter(torch.zeros(1))

    def _attend(
        self,
        q_proj,
        k_proj,
        v_proj,
        q_src,
        k_src,
        v_src,
        out_proj,
        norm
    ):
        B = q_src.size(0)

        def sh(x):
            return (
                x.unsqueeze(1)
                .view(B, 1, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )

        Q = sh(q_proj(q_src))
        K = sh(k_proj(k_src))
        V = sh(v_proj(v_src))

        attn = self.drop(
            torch.softmax(
                (Q @ K.transpose(-2, -1)) * self.scale,
                dim=-1
            )
        )

        out = (
            (attn @ V)
            .transpose(1, 2)
            .contiguous()
            .view(B, -1)
        )

        return norm(q_src + out_proj(out))

    def forward(self, rgb_feat, fft_feat):

        rgb_out = self._attend(
            self.q_rgb,
            self.k_fft,
            self.v_fft,
            rgb_feat,
            fft_feat,
            fft_feat,
            self.out_rgb,
            self.norm_rgb
        )

        fft_out = self._attend(
            self.q_fft,
            self.k_rgb,
            self.v_rgb,
            fft_feat,
            rgb_feat,
            rgb_feat,
            self.out_fft,
            self.norm_fft
        )

        w_rgb = 0.5 + 0.2 * torch.tanh(self.gate_alpha)
        w_fft = 1.0 - w_rgb

        fused = torch.cat([
            rgb_out,
            fft_out,
            w_rgb * rgb_out + w_fft * fft_out
        ], dim=-1)

        gate_w = torch.stack([
            w_rgb.expand(rgb_feat.size(0)),
            w_fft.expand(rgb_feat.size(0))
        ], dim=-1).detach()

        return fused, gate_w


# ─────────────────────────────────────────────────────────────
# ForensicNet V2
# ─────────────────────────────────────────────────────────────
class ForensicNetV2(nn.Module):
    def __init__(self, num_types=3, dropout=0.4):
        super().__init__()

        self.rgb_backbone = models.efficientnet_b4(weights=None)

        feat_dim = self.rgb_backbone.classifier[1].in_features

        self.rgb_backbone.classifier = nn.Identity()

        self.fft_backbone = models.efficientnet_b4(weights=None)
        self.fft_backbone.classifier = nn.Identity()

        self.feat_dim = feat_dim

        self.rgb_channel_att = ChannelAttention(feat_dim)
        self.fft_channel_att = ChannelAttention(feat_dim)

        self.cross_attention = CrossAttentionFusion(feat_dim)

        fusion_in = feat_dim * 3

        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout * 0.75),
        )

        self.label_head = nn.Linear(512, 2)
        self.type_head = nn.Linear(512, num_types)

        self.fft_aux_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, rgb, fft):

        rgb_feat = self.rgb_backbone(rgb)
        fft_feat = self.fft_backbone(fft)

        fft_aux = self.fft_aux_head(fft_feat)

        rgb_feat = self.rgb_channel_att(rgb_feat)
        fft_feat = self.fft_channel_att(fft_feat)

        fused, gate_w = self.cross_attention(rgb_feat, fft_feat)

        out = self.fusion_head(fused)

        return (
            self.label_head(out),
            self.type_head(out),
            gate_w,
            fft_aux
        )


# ─────────────────────────────────────────────────────────────
# Globals
# ─────────────────────────────────────────────────────────────
MODEL = None
FFT_MEAN = None
FFT_STD = None


# ─────────────────────────────────────────────────────────────
# Load model from HuggingFace
# ─────────────────────────────────────────────────────────────
def load_model():

    global MODEL, FFT_MEAN, FFT_STD

    print("[INFO] Downloading model from HuggingFace...")

    ckpt_path = hf_hub_download(
        repo_id="Elcaid-abdelhamid/forensicnet-v2",
        filename="best_forensicnet_v2.pth"
    )

    print("[INFO] Loading checkpoint...")

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False
    )

    MODEL = ForensicNetV2().to(DEVICE)

    MODEL.load_state_dict(
    ckpt["model_state"],
    strict=False
    )

    MODEL.eval()

    FFT_MEAN = ckpt.get("fft_mean", None)
    FFT_STD = ckpt.get("fft_std", None)

    print(
        f"[OK] Model loaded — "
        f"Val AUC={ckpt.get('val_auc', '?')} "
        f"@ epoch={ckpt.get('epoch', '?')}"
    )


# ─────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────
rgb_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ─────────────────────────────────────────────────────────────
# FFT
# ─────────────────────────────────────────────────────────────
def compute_fft(patch: np.ndarray) -> np.ndarray:

    out = []

    for c in range(3):

        ch = patch[:, :, c].astype(np.float32)

        mag = np.abs(np.fft.fftshift(np.fft.fft2(ch)))

        mag = np.log1p(mag)

        out.append(mag)

    raw = np.stack(out, axis=-1).astype(np.float32)

    if FFT_MEAN is not None and FFT_STD is not None:

        return (
            (raw - FFT_MEAN) /
            (FFT_STD + 1e-8)
        ).astype(np.float32)

    return (
        (raw - raw.min()) /
        (raw.max() - raw.min() + 1e-8)
    ).astype(np.float32)


# ─────────────────────────────────────────────────────────────
# Preprocess
# ─────────────────────────────────────────────────────────────
def preprocess_image(pil_img: Image.Image):

    img = pil_img.convert("RGB").resize(
        (PATCH_SIZE, PATCH_SIZE),
        Image.BILINEAR
    )

    arr = np.array(img)

    rgb = rgb_transform(img).unsqueeze(0).to(DEVICE)

    fft = (
        torch.from_numpy(compute_fft(arr))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(DEVICE)
    )

    return rgb, fft, arr


# ─────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "patch_size": PATCH_SIZE,
    })


# ─────────────────────────────────────────────────────────────
# Info
# ─────────────────────────────────────────────────────────────
@app.route("/info", methods=["GET"])
def info():

    return jsonify({
        "name": "ForensicNet V2",
        "version": "2.0",
        "threshold": THRESHOLD,
    })


# ─────────────────────────────────────────────────────────────
# Predict
# ─────────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():

    if MODEL is None:
        return jsonify({
            "error": "Model not loaded"
        }), 503

    if "image" not in request.files:
        return jsonify({
            "error": "Image required"
        }), 400

    t_start = time.time()

    try:

        file_bytes = request.files["image"].read()

        pil_img = Image.open(io.BytesIO(file_bytes))

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 400

    rgb, fft, arr = preprocess_image(pil_img)

    with torch.no_grad():

        label_logits, type_logits, gate_w, _ = MODEL(rgb, fft)

        probs = torch.softmax(label_logits, dim=1)[0]

        prob_fake = float(probs[1].item())
        prob_real = float(probs[0].item())

        pred = int(prob_fake >= THRESHOLD)

        type_id = int(type_logits.argmax(dim=1).item())

        w_rgb = float(gate_w[0, 0].item())
        w_fft = float(gate_w[0, 1].item())

    types_map = {
        0: "Manipulation faciale",
        1: "Objet / Scène",
        2: "Splicing"
    }

    elapsed = round(
        (time.time() - t_start) * 1000,
        1
    )

    fft_vis = compute_fft(arr).mean(axis=-1)

    fft_norm = (
        (fft_vis - fft_vis.min()) /
        (fft_vis.max() - fft_vis.min())
        * 255
    ).astype(np.uint8)

    fft_pil = Image.fromarray(fft_norm, mode="L")

    buf = io.BytesIO()

    fft_pil.save(buf, format="PNG")

    fft_b64 = base64.b64encode(
        buf.getvalue()
    ).decode()

    return jsonify({

        "verdict": "FAKE" if pred else "REAL",

        "is_fake": bool(pred),

        "confidence": round(prob_fake * 100, 1),

        "prob_fake": round(prob_fake, 4),

        "prob_real": round(prob_real, 4),

        "type": types_map.get(type_id, "Unknown"),

        "type_id": type_id,

        "gate_rgb": round(w_rgb, 3),

        "gate_fft": round(w_fft, 3),

        "threshold": THRESHOLD,

        "inference_ms": elapsed,

        "fft_spectrum": f"data:image/png;base64,{fft_b64}",
    })


# ─────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────
load_model()

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 7860))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )