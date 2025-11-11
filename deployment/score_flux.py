import os
import json
from diffusers import FluxPipeline
import torch
from PIL import Image
import base64
from io import BytesIO


def init():
    """
    Called once when the container is initialized.
    Load the Flux model.
    """
    global pipe
    
    base_path = os.getenv("AZUREML_MODEL_DIR")
    model_path = os.path.join(base_path, "model_output")
    hf_token = os.getenv("HF_TOKEN")
    
    print(f"Loading Flux model from: {model_path}")
    
    # Prepare authentication kwargs
    kwargs = {"torch_dtype": torch.bfloat16}
    if hf_token:
        kwargs["token"] = hf_token
        print("Using Hugging Face authentication token")
    
    # Load the fine-tuned Flux pipeline
    pipe = FluxPipeline.from_pretrained(
        model_path,
        **kwargs
    )
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    
    print(f"Flux model loaded successfully on {device}")


def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def run(raw_data):
    """
    Process a single request and generate an image.
    
    Expected input format (JSON):
    {
        "prompt": "a photo of filipw in a suit",
        "num_inference_steps": 50,
        "guidance_scale": 7.5,
        "height": 512,
        "width": 512,
        "seed": 42
    }
    
    Output format (JSON):
    {
        "prompt": "...",
        "image_base64": "...",
        "seed": 42
    }
    """
    try:
        # Parse input
        data = json.loads(raw_data)
        prompt = data.get("prompt", "")
        
        if not prompt:
            return json.dumps({"error": "Empty prompt provided"})
        
        # Get generation parameters with defaults
        num_inference_steps = data.get("num_inference_steps", 50)
        guidance_scale = data.get("guidance_scale", 7.5)
        height = data.get("height", 512)
        width = data.get("width", 512)
        seed = data.get("seed", 42)
        
        print(f"Generating image for prompt: '{prompt}'")
        
        # Set seed for reproducibility
        generator = torch.Generator(device=pipe.device).manual_seed(seed)
        
        # Generate image
        with torch.no_grad():
            image = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]
        
        # Convert image to base64
        image_base64 = image_to_base64(image)
        
        # Prepare result
        result = {
            "prompt": prompt,
            "image_base64": image_base64,
            "seed": seed,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "height": height,
            "width": width,
        }
        
        print(f"Successfully generated image for prompt: '{prompt}'")
        return json.dumps(result)
        
    except Exception as e:
        error_msg = f"Error processing request: {str(e)}"
        print(error_msg)
        return json.dumps({"error": error_msg})

