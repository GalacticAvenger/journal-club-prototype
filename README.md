# Journal Club Prototype: Wan & Ovi

**Papers:**
1. [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/abs/2503.20314)
2. [Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation](https://aaxwaz.github.io/Ovi/)

## Learnings

### Wan Paper
- Wan is a fully open-source video generation suite built on **diffusion transformers (DiT)**. The key architectural insight is that the same transformer-based diffusion approach that revolutionized image generation (via models like Stable Diffusion 3) scales effectively to video when paired with a temporal-aware VAE and massive training data.
- They release two model sizes: **1.3B** (runs on consumer GPUs with ~8GB VRAM) and **14B** (SOTA quality). The fact that a 1.3B model can produce reasonable videos is impressive and makes the technology accessible -- this is a deliberate design choice, not just a byproduct.
- The paper provides evidence for **scaling laws in video generation**: more parameters + more data = predictably better output. This mirrors findings in LLMs (Chinchilla scaling laws) and suggests video generation is on a similar trajectory.
- The 14B model reportedly outperforms commercial solutions, which is significant for the open-source ecosystem. Full weight release (not just an API) enables downstream research like Ovi.

### Ovi Paper
- Ovi tackles a harder problem than Wan: **synchronized audio-video generation**. Generating video alone is hard; generating audio that is temporally aligned with the video (lip sync, sound effects matching actions, contextual music) is significantly harder.
- The core architectural idea is **twin backbones with cross-modal fusion**:
  - A ~5B visual backbone (built on Wan 2.2 5B)
  - A ~5B audio backbone that **mirrors** the visual architecture -- same transformer structure, different modality
  - A ~1B fusion branch that uses **cross-attention** to synchronize the two
- The mirroring design is elegant: by making the audio backbone structurally identical to the video backbone, cross-modal fusion becomes more natural because features at corresponding layers have compatible representations.
- **Data-driven lip sync** is a notable choice. Rather than using explicit facial landmark detection (which is brittle and adds pipeline complexity), Ovi learns lip synchronization implicitly from data. This is more flexible and handles edge cases better.
- The model supports **multi-speaker dialogue**, which requires the fusion branch to handle multiple simultaneous audio-visual correspondences -- a harder version of the synchronization problem.

### Cross-Cutting Insights
- Both papers demonstrate the power of **building on open-source foundations**. Ovi directly leverages Wan's pretrained weights, which would have been impossible without Wan's open release. This creates a virtuous cycle for the research community.
- The trend toward **unified generative models** (one model handling multiple modalities/tasks) continues. Wan handles 8 different video tasks; Ovi extends to joint audio-video.
- Consumer accessibility is a recurring theme -- the field is moving from "needs a datacenter" to "runs on your laptop," which democratizes both research and application development.

## Prototype

### `cross_modal_fusion_demo.py` (Main Prototype)
A miniature implementation of Ovi's twin-backbone cross-modal fusion architecture. Demonstrates:
- Mirrored visual and audio transformer backbones
- Cross-attention fusion branch for temporal synchronization
- How the fusion branch learns to attend to correlated audio-video frames

Run: `python cross_modal_fusion_demo.py`

### `wan_text2video_demo.py` (Optional)
Uses the actual Wan 1.3B model via HuggingFace diffusers for text-to-video generation. Requires ~8GB VRAM or Apple Silicon.

Run: `python wan_text2video_demo.py --prompt "A cat playing piano"`

## Setup
```bash
pip install -r requirements.txt
python cross_modal_fusion_demo.py
```
