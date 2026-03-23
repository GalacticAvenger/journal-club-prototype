"""
Wan Text-to-Video Generation Demo
===================================
Uses the Wan 2.1 model (1.3B parameter version) via HuggingFace diffusers
to generate a short video from a text prompt.

The 1.3B model requires ~8GB VRAM (consumer GPU friendly -- a key
contribution of the Wan paper).

Requirements:
    pip install diffusers torch transformers accelerate

Usage:
    python wan_text2video_demo.py --prompt "A cat playing piano" --steps 20
"""

import argparse
import os


def generate_video(prompt: str, num_steps: int = 25, output_path: str = "output.mp4"):
    """Generate a video from a text prompt using Wan 1.3B."""
    try:
        import torch
        from diffusers import WanPipeline
        from diffusers.utils import export_to_video
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install with: pip install diffusers torch transformers accelerate")
        return

    print(f"Loading Wan 1.3B model...")
    print(f"(First run will download ~5GB of model weights)")

    # Load the consumer-friendly 1.3B model
    pipe = WanPipeline.from_pretrained(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        torch_dtype=torch.float16,
    )

    # Use MPS on Apple Silicon, CUDA on NVIDIA, or CPU as fallback
    if torch.cuda.is_available():
        pipe = pipe.to("cuda")
        print("Using CUDA GPU")
    elif torch.backends.mps.is_available():
        pipe = pipe.to("mps")
        print("Using Apple Silicon MPS")
    else:
        pipe = pipe.to("cpu")
        print("Using CPU (will be slow)")

    # Enable memory optimizations
    pipe.enable_model_cpu_offload()

    print(f"Generating video for prompt: '{prompt}'")
    print(f"Using {num_steps} inference steps...")

    output = pipe(
        prompt=prompt,
        num_frames=16,
        guidance_scale=5.0,
        num_inference_steps=num_steps,
    )

    # Export to video file
    export_to_video(output.frames[0], output_path, fps=8)
    print(f"Video saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wan Text-to-Video Demo")
    parser.add_argument("--prompt", type=str, default="A golden retriever playing in autumn leaves",
                        help="Text prompt for video generation")
    parser.add_argument("--steps", type=int, default=25,
                        help="Number of diffusion steps (more = better quality, slower)")
    parser.add_argument("--output", type=str, default="wan_output.mp4",
                        help="Output video path")
    args = parser.parse_args()

    generate_video(args.prompt, args.steps, args.output)
