from datetime import datetime
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


# Stable Diffusion v1.5 model hosted on Hugging Face.
# The first run will download the model files, so it can take some time.
MODEL_ID = "runwayml/stable-diffusion-v1-5"

# All generated images are saved in this folder.
RESULT_DIR = Path("result")


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    """Choose CUDA when available, otherwise use CPU."""
    if torch.cuda.is_available():
        return "cuda", torch.float16

    return "cpu", torch.float32


def load_pipeline(device: str, dtype: torch.dtype) -> StableDiffusionPipeline:
    """Load Stable Diffusion with memory-friendly settings."""
    print("Loading Stable Diffusion v1.5 model...")
    print(f"Using device: {device}")

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
    )

    # Move the model to CUDA GPU or CPU.
    pipe = pipe.to(device)

    # These settings reduce RAM/VRAM usage on laptops.
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    # xFormers is optional. If installed, it can reduce CUDA memory usage further.
    if device == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
            print("Enabled xFormers memory efficient attention.")
        except Exception:
            print("xFormers is not installed. Continuing with standard attention.")

    return pipe


def get_prompt_from_user() -> str:
    """Ask the user for a text prompt and validate it."""
    prompt = input("Enter your image prompt: ").strip()

    if not prompt:
        raise ValueError("Prompt cannot be empty. Please enter a text prompt.")

    return prompt


def create_result_folder() -> None:
    """Create the result folder if it does not already exist."""
    RESULT_DIR.mkdir(exist_ok=True)


def build_output_path() -> Path:
    """Create a timestamp-based filename for the generated image."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return RESULT_DIR / f"generated_image_{timestamp}.png"


def generate_image(pipe: StableDiffusionPipeline, prompt: str) -> Path:
    """Generate an image from the prompt and save it to disk."""
    create_result_folder()
    output_path = build_output_path()

    print("Generating image. This may take a few minutes...")

    # Conservative settings keep memory usage lower and make the app usable on
    # CPU or small GPUs. Increase these values later for higher quality.
    image = pipe(
        prompt=prompt,
        num_inference_steps=25,
        guidance_scale=7.5,
        height=512,
        width=512,
    ).images[0]

    image.save(output_path)
    return output_path


def main() -> None:
    """Run the terminal-based AI image generator."""
    try:
        prompt = get_prompt_from_user()
        device, dtype = get_device_and_dtype()
        pipe = load_pipeline(device, dtype)
        saved_path = generate_image(pipe, prompt)

        print(f"Image saved successfully: {saved_path.resolve()}")

    except KeyboardInterrupt:
        print("\nImage generation cancelled by user.")
    except ValueError as error:
        print(f"Input error: {error}")
    except RuntimeError as error:
        print("Runtime error while generating the image.")
        print("If you are on an 8GB laptop, close other apps and try again.")
        print(f"Details: {error}")
    except Exception as error:
        print("Unexpected error occurred.")
        print(f"Details: {error}")


if __name__ == "__main__":
    main()
