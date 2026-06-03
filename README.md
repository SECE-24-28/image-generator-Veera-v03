# AI Image Generator using Stable Diffusion

This project is a beginner-friendly terminal application that generates images from text prompts using Python, UV, Hugging Face Diffusers, and Stable Diffusion v1.5.

## Features

- Uses Stable Diffusion v1.5 from Hugging Face
- Accepts a text prompt from the terminal
- Automatically detects CUDA GPU when available
- Uses `float16` on CUDA for lower GPU memory usage
- Uses `float32` on CPU for compatibility
- Creates a `result` folder automatically
- Saves images with timestamp-based filenames
- Prints the full saved image path after generation
- Includes exception handling for common errors
- Uses memory-friendly settings for laptops with 8GB RAM

## Project Structure

```text
image-generator-veera-v03/
├── main.py
├── pyproject.toml
├── requirements.txt
├── README.md
└── result/
```

The `result` folder is created automatically after you generate your first image.

## Requirements

- Python 3.10 or newer
- UV package manager
- Internet connection for the first run, because the Stable Diffusion model must be downloaded
- Optional: NVIDIA GPU with CUDA for faster generation

CPU generation works, but it can be slow.

## UV Installation Commands

Install UV:

```bash
pip install uv
```

Check that UV is installed:

```bash
uv --version
```

## Setup Commands

Create or update the virtual environment:

```bash
uv sync
```

Install dependencies from `requirements.txt` if needed:

```bash
uv pip install -r requirements.txt
```

## Run the Project

Start the application:

```bash
uv run python main.py
```

Enter a prompt when asked:

```text
Enter your image prompt: a futuristic city at sunset, cinematic lighting
```

After generation, the application prints the saved image path:

```text
Image saved successfully: C:\path\to\image-generator-veera-v03\result\generated_image_20260603_153000.png
```

## How It Works

1. The app asks for a text prompt in the terminal.
2. It checks whether CUDA is available.
3. If CUDA is available, it loads the model with `float16`.
4. If CUDA is unavailable, it loads the model with `float32` on CPU.
5. It enables memory-saving options from Diffusers.
6. It generates a 512 by 512 image.
7. It saves the image inside the `result` folder using a timestamped filename.

## Memory Optimization Notes

The code uses these settings to work better on laptops with limited RAM or VRAM:

- `torch.float16` on CUDA
- `torch.float32` on CPU
- `enable_attention_slicing()`
- `enable_vae_slicing()`
- 512 by 512 image size
- 25 inference steps

If generation fails because of memory limits, close other applications and run the project again.

## Hugging Face Model

This project uses:

```text
runwayml/stable-diffusion-v1-5
```

If Hugging Face asks you to accept the model license or log in, complete that step on the Hugging Face website and run:

```bash
huggingface-cli login
```

## Files Generated

Generated images are saved here:

```text
result/
```

Example filename:

```text
generated_image_20260603_153000.png
```

## Troubleshooting

**Model download takes too long:**
- The model is ~4GB and downloads on first run. Be patient.

**Out of memory error:**
- Close other applications
- Reduce `num_inference_steps` to 15 in main.py
- Try running on CPU instead

**CUDA not detected:**
- Verify CUDA installation: `nvidia-smi`
- Install PyTorch with CUDA support from pytorch.org

## Dependencies

All dependencies are listed in `requirements.txt`:

- **torch**: PyTorch deep learning framework
- **diffusers**: Hugging Face library for diffusion models
- **transformers**: Hugging Face NLP library (required by Diffusers)
- **accelerate**: Speeds up model loading
- **safetensors**: Efficient model format
- **pillow**: Image processing library

## License

This project is for educational purposes. The Stable Diffusion model has its own license from Hugging Face.
