# Journal Club Prototype: Wan & Ovi

**Papers:**
1. [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/abs/2503.20314)
2. [Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation](https://aaxwaz.github.io/Ovi/)

## Learnings

### Wan Paper
- Wan is a open source video generation tool suite that uses diffusion transformers. the main insight is that the same transformer diffusion models used for image generation also works for video when u use temporal aware VAE and have a lot of training data.
- There's two models where the less powerful runs on consumer GPUs and the other uses SOTA quality but even the 1.3B model which uses consumer GPUs can create really good videos. 
- This helps prove the scaling laws in video generation where more parameters and more data helps create more predictable output which miorrors what people saw with LLms with Chinchilla's scaloing law. 
- The SOTA model that is 14B is way better than commercial solutions and is even open source.

### Ovi Paper
- The Ovi paper is a lot more ambitious looking at synchronized audio video generation. Basically generating video alone is hard so generating audio that lines up is even tougher
- The architecture relies on the twin backbones with cross modal fusion. it has a 5B visual backbone and a 5B audio backbones that mirrors the visual architecture with the same transformer structure. There's also a 1B fusion branch that has cross attention to align the two.
- This works because it makes them structurally the same so this becomes more natural becasuse at each layer there is compatible representations for both 
- I also thought the way lip syncs work was cool and how it wa able to learn this pattern from large amounts of data which then worked for edge cases and made it very flexible.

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
