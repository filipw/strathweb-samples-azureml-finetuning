import os
import json
import pandas as pd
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
    
    print(f"Loading Flux model from: {model_path}")
    
    # Load the fine-tuned Flux pipeline
    pipe = FluxPipeline.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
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


def run(mini_batch):
    """
    Process batch of prompts and generate images.
    
    Expected input format (JSONL):
    {"prompt": "a photo of filipw in a suit", "num_inference_steps": 50, "guidance_scale": 7.5}
    
    Output format (JSONL):
    {"prompt": "...", "image_base64": "...", "seed": 42}
    """
    output_dir = os.environ.get("AZUREML_BI_OUTPUT_PATH")
    output_file_path = os.path.join(output_dir, "generated_images.jsonl")
    
    processed_files = []
    
    with open(output_file_path, 'w', encoding="utf-8") as out_f:
        for file_path in mini_batch:
            print(f"Processing file: {file_path}")
            
            with open(file_path, 'r', encoding="utf-8") as in_f:
                for line_num, line in enumerate(in_f, 1):
                    try:
                        data = json.loads(line)
                        prompt = data.get("prompt", "")
                        
                        if not prompt:
                            print(f"Warning: Empty prompt in line {line_num}, skipping")
                            continue
                        
                        # Get generation parameters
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
                        
                        out_f.write(json.dumps(result, ensure_ascii=False) + '\n')
                        print(f"Successfully generated image for prompt: '{prompt}'")
                        
                    except Exception as e:
                        print(f"Error processing line {line_num}: {str(e)}")
                        continue
            
            processed_files.append({"file_processed": file_path, "status": "success"})
    
    return pd.DataFrame(processed_files)


# Initialize on module load
init()
