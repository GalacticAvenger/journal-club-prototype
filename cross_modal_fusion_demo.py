"""
Cross-Modal Fusion Prototype
=============================
Inspired by the Ovi paper ("Twin Backbone Cross-Modal Fusion for Audio-Video Generation")
and the Wan video generation framework.

This prototype demonstrates the KEY ARCHITECTURAL IDEA from Ovi:
  - A visual backbone processes video/image features
  - An audio backbone (mirroring the visual architecture) processes audio features
  - A fusion branch synchronizes the two modalities via cross-attention

We implement a miniature version of this architecture using small transformer
blocks to show how cross-modal fusion enables temporally aligned audio-video generation.

Usage:
    python cross_modal_fusion_demo.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os


# ============================================================
# 1. Mini Transformer Block (shared building block)
# ============================================================
class MiniTransformerBlock(nn.Module):
    """A small transformer block used in both visual and audio backbones.
    Ovi mirrors the Wan architecture for the audio branch -- same structure,
    different modality. We do the same here at a tiny scale."""

    def __init__(self, dim=64, num_heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        # Self-attention + residual
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        # FFN + residual
        x = x + self.ffn(self.norm2(x))
        return x


# ============================================================
# 2. Visual Backbone (inspired by Wan's DiT architecture)
# ============================================================
class VisualBackbone(nn.Module):
    """Simplified visual backbone.
    In Wan/Ovi, this is a ~5B param diffusion transformer that generates
    video frames in latent space. Here we use a tiny version to demonstrate
    the architecture."""

    def __init__(self, dim=64, num_frames=8, depth=2):
        super().__init__()
        self.frame_embed = nn.Linear(32, dim)  # project "frame features"
        self.time_embed = nn.Embedding(num_frames, dim)
        self.blocks = nn.ModuleList([MiniTransformerBlock(dim) for _ in range(depth)])

    def forward(self, frame_tokens, timesteps):
        x = self.frame_embed(frame_tokens) + self.time_embed(timesteps)
        for block in self.blocks:
            x = block(x)
        return x


# ============================================================
# 3. Audio Backbone (mirrors visual backbone -- key Ovi insight)
# ============================================================
class AudioBackbone(nn.Module):
    """Simplified audio backbone.
    Ovi's key design: the audio branch MIRRORS the visual backbone's
    architecture. Same transformer structure, but operating on audio features.
    This symmetry enables effective cross-modal fusion."""

    def __init__(self, dim=64, num_frames=8, depth=2):
        super().__init__()
        self.audio_embed = nn.Linear(16, dim)  # project "audio features"
        self.time_embed = nn.Embedding(num_frames, dim)
        self.blocks = nn.ModuleList([MiniTransformerBlock(dim) for _ in range(depth)])

    def forward(self, audio_tokens, timesteps):
        x = self.audio_embed(audio_tokens) + self.time_embed(timesteps)
        for block in self.blocks:
            x = block(x)
        return x


# ============================================================
# 4. Cross-Modal Fusion Branch (the core Ovi contribution)
# ============================================================
class CrossModalFusion(nn.Module):
    """The fusion branch that binds audio and video together.

    In Ovi, this is a ~1B parameter module that performs cross-attention
    between the visual and audio representations. This is what enables
    temporal synchronization -- e.g., lip movements matching speech,
    sound effects matching on-screen actions.

    Key mechanism: cross-attention where video features attend to audio
    features and vice versa, allowing bidirectional information flow."""

    def __init__(self, dim=64, num_heads=4):
        super().__init__()
        # Video attends to audio
        self.v2a_norm = nn.LayerNorm(dim)
        self.v2a_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        # Audio attends to video
        self.a2v_norm = nn.LayerNorm(dim)
        self.a2v_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        # Joint processing
        self.joint_ffn = nn.Sequential(
            nn.Linear(dim * 2, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, visual_features, audio_features):
        # Video attends to audio (video queries, audio keys/values)
        v_norm = self.v2a_norm(visual_features)
        a_norm = self.a2v_norm(audio_features)
        v_fused, v_attn_weights = self.v2a_attn(v_norm, a_norm, a_norm)
        visual_out = visual_features + v_fused

        # Audio attends to video (audio queries, video keys/values)
        a_fused, a_attn_weights = self.a2v_attn(a_norm, v_norm, v_norm)
        audio_out = audio_features + a_fused

        # Joint features for synchronization signal
        joint = torch.cat([visual_out, audio_out], dim=-1)
        sync_signal = self.joint_ffn(joint)

        return visual_out, audio_out, sync_signal, v_attn_weights


# ============================================================
# 5. Full Twin-Backbone Model (Mini Ovi)
# ============================================================
class MiniOvi(nn.Module):
    """Complete mini version of Ovi's twin-backbone architecture.

    Architecture overview:
      Text prompt --> [Visual Backbone] --> video features --|
                                                              |--> [Fusion] --> synchronized output
      Text prompt --> [Audio Backbone]  --> audio features  --|

    The fusion branch ensures temporal alignment between modalities."""

    def __init__(self, dim=64, num_frames=8):
        super().__init__()
        self.num_frames = num_frames
        self.visual_backbone = VisualBackbone(dim, num_frames)
        self.audio_backbone = AudioBackbone(dim, num_frames)
        self.fusion = CrossModalFusion(dim)

        # Output heads
        self.video_head = nn.Linear(dim, 32)   # "decoded" video features
        self.audio_head = nn.Linear(dim, 16)   # "decoded" audio features

    def forward(self, video_input, audio_input):
        timesteps = torch.arange(self.num_frames).unsqueeze(0).expand(video_input.size(0), -1)

        # Run both backbones (in Ovi, these run in parallel)
        visual_features = self.visual_backbone(video_input, timesteps)
        audio_features = self.audio_backbone(audio_input, timesteps)

        # Cross-modal fusion
        v_out, a_out, sync_signal, attn_weights = self.fusion(visual_features, audio_features)

        # Decode outputs
        video_out = self.video_head(v_out + sync_signal)
        audio_out = self.audio_head(a_out + sync_signal)

        return video_out, audio_out, attn_weights


# ============================================================
# 6. Demo: Visualize Cross-Modal Attention
# ============================================================
def create_synthetic_data(batch_size=2, num_frames=8):
    """Create synthetic video and audio features for demonstration.
    In real Ovi, these come from VAE-encoded video and mel-spectrogram audio."""
    video_features = torch.randn(batch_size, num_frames, 32)
    audio_features = torch.randn(batch_size, num_frames, 16)

    # Make frames 2-4 have correlated features (simulating speech scene)
    # This mimics a person speaking -- visual mouth movement correlates with audio
    for i in range(2, 5):
        shared = torch.randn(batch_size, 1)
        video_features[:, i, :8] = shared.expand(-1, 8) * 2
        audio_features[:, i, :8] = shared.expand(-1, 8) * 2

    return video_features, audio_features


def train_sync_demo(model, epochs=200):
    """Train the model to learn audio-video synchronization.

    We train with a simple objective: given correlated audio-video pairs,
    the model should learn to reconstruct both modalities while maintaining
    temporal alignment through the fusion branch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    for epoch in range(epochs):
        video_in, audio_in = create_synthetic_data()

        video_out, audio_out, attn_weights = model(video_in, audio_in)

        # Reconstruction loss (simplified diffusion objective)
        video_loss = F.mse_loss(video_out, video_in)
        audio_loss = F.mse_loss(audio_out, audio_in)

        # Synchronization loss: correlated frames should have high cross-attention
        # This encourages the fusion branch to learn temporal alignment
        sync_loss = -attn_weights[:, 2:5, 2:5].mean()  # encourage attention on correlated frames

        total_loss = video_loss + audio_loss + 0.5 * sync_loss
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        losses.append(total_loss.item())
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Loss: {total_loss.item():.4f} "
                  f"(video: {video_loss.item():.4f}, audio: {audio_loss.item():.4f}, "
                  f"sync: {sync_loss.item():.4f})")

    return losses


def visualize_results(model, losses):
    """Visualize the cross-modal attention patterns and training progress."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 1. Training loss curve
    axes[0].plot(losses, color='steelblue')
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].grid(True, alpha=0.3)

    # 2. Cross-modal attention heatmap
    model.eval()
    with torch.no_grad():
        video_in, audio_in = create_synthetic_data(batch_size=1)
        _, _, attn_weights = model(video_in, audio_in)

    attn = attn_weights[0].numpy()
    im = axes[1].imshow(attn, cmap='viridis', aspect='auto')
    axes[1].set_title('Cross-Modal Attention\n(Video → Audio)')
    axes[1].set_xlabel('Audio Frame')
    axes[1].set_ylabel('Video Frame')
    # Mark the correlated frames (2-4)
    for i in range(2, 5):
        for j in range(2, 5):
            axes[1].plot(j, i, 'rx', markersize=8, markeredgewidth=2)
    axes[1].legend(['Correlated frames'], loc='upper right', fontsize=8)
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    # 3. Architecture diagram (text-based)
    axes[2].axis('off')
    arch_text = (
        "Mini-Ovi Architecture\n"
        "(Inspired by Ovi's Twin Backbone)\n\n"
        "┌─────────────────┐\n"
        "│  Text Prompt     │\n"
        "└────────┬────────┘\n"
        "         │\n"
        "    ┌────┴────┐\n"
        "    ▼         ▼\n"
        "┌───────┐ ┌───────┐\n"
        "│Visual │ │Audio  │\n"
        "│Backbone│ │Backbone│\n"
        "│(DiT)  │ │(Mirror)│\n"
        "└───┬───┘ └───┬───┘\n"
        "    │         │\n"
        "    └────┬────┘\n"
        "         ▼\n"
        "  ┌────────────┐\n"
        "  │  Fusion     │\n"
        "  │  Branch     │\n"
        "  │(Cross-Attn) │\n"
        "  └──────┬─────┘\n"
        "         ▼\n"
        "  Synchronized\n"
        "  Audio + Video"
    )
    axes[2].text(0.5, 0.5, arch_text, transform=axes[2].transAxes,
                 fontsize=9, verticalalignment='center', horizontalalignment='center',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), 'cross_modal_fusion_results.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  Results saved to {output_path}")
    plt.close()


def print_model_summary(model):
    """Print a summary of the model architecture and parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    visual = sum(p.numel() for p in model.visual_backbone.parameters())
    audio = sum(p.numel() for p in model.audio_backbone.parameters())
    fusion = sum(p.numel() for p in model.fusion.parameters())

    print(f"\n  Model Summary:")
    print(f"  {'='*45}")
    print(f"  Visual Backbone:  {visual:>8,} params")
    print(f"  Audio Backbone:   {audio:>8,} params")
    print(f"  Fusion Branch:    {fusion:>8,} params")
    print(f"  {'─'*45}")
    print(f"  Total:            {total:>8,} params")
    print(f"  {'='*45}")
    print(f"\n  (Ovi uses ~5B visual + ~5B audio + ~1B fusion = ~11B total)")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  Cross-Modal Fusion Prototype")
    print("  Inspired by Ovi (Katyal et al.) & Wan")
    print("=" * 60)

    # Build model
    model = MiniOvi(dim=64, num_frames=8)
    print_model_summary(model)

    # Train
    print(f"\n  Training cross-modal fusion...")
    losses = train_sync_demo(model, epochs=200)

    # Visualize
    print(f"\n  Generating visualizations...")
    visualize_results(model, losses)

    # Show learned synchronization
    print(f"\n  Key Insight from Ovi:")
    print(f"  The cross-modal attention heatmap should show stronger")
    print(f"  attention (brighter colors) at frames 2-4 (marked with X),")
    print(f"  where we injected correlated audio-video features.")
    print(f"  This demonstrates how the fusion branch learns to")
    print(f"  temporally synchronize audio and video content.")
    print(f"\n{'='*60}")
