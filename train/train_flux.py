import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from diffusers import FluxPipeline, AutoencoderKL
from diffusers.training_utils import compute_snr
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import math


class FluxFineTuneDataset(Dataset):
    """Dataset for Flux fine-tuning with images and captions."""
    
    def __init__(self, image_dir: str, captions_file: str, resolution: int = 512):
        self.image_dir = Path(image_dir)
        self.resolution = resolution
        
        # Load image paths and captions
        self.data = []
        with open(captions_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or '|' not in line:
                    continue
                filename, caption = line.split('|', 1)
                image_path = self.image_dir / filename
                if image_path.exists():
                    self.data.append((str(image_path), caption.strip()))
        
        if not self.data:
            raise ValueError(f"No valid images found in {image_dir} with captions from {captions_file}")
        
        print(f"Loaded {len(self.data)} training images")
        
        # Image transformations
        self.transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        image_path, caption = self.data[idx]
        
        # Load and transform image
        image = Image.open(image_path).convert('RGB')
        pixel_values = self.transform(image)
        
        return {
            'pixel_values': pixel_values,
            'caption': caption,
        }


def collate_fn(examples):
    """Collate function for the dataloader."""
    pixel_values = torch.stack([example['pixel_values'] for example in examples])
    captions = [example['caption'] for example in examples]
    
    return {
        'pixel_values': pixel_values,
        'captions': captions,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Flux with LoRA")
    parser.add_argument("--model_id", type=str, default="black-forest-labs/FLUX.1-dev", 
                        help="Flux model ID from Hugging Face")
    parser.add_argument("--image_dir", type=str, required=True, 
                        help="Directory containing training images")
    parser.add_argument("--captions_file", type=str, required=True, 
                        help="File containing image captions (filename|caption format)")
    parser.add_argument("--model_output", type=str, required=True, 
                        help="Directory to save the fine-tuned model")
    parser.add_argument("--resolution", type=int, default=512, 
                        help="Image resolution for training")
    parser.add_argument("--epochs", type=int, default=50, 
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, 
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=1, 
                        help="Batch size for training")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, 
                        help="Number of gradient accumulation steps")
    parser.add_argument("--lora_rank", type=int, default=16, 
                        help="LoRA rank")
    parser.add_argument("--save_merged_model", type=bool, default=True, 
                        help="Save merged LoRA weights into base model")
    
    args = parser.parse_args()
    
    print(f"Starting Flux fine-tuning with parameters:")
    print(f"  Model: {args.model_id}")
    print(f"  Image directory: {args.image_dir}")
    print(f"  Resolution: {args.resolution}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Gradient accumulation: {args.gradient_accumulation_steps}")
    print(f"  LoRA rank: {args.lora_rank}")
    
    # Create output directory
    os.makedirs(args.model_output, exist_ok=True)
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = FluxFineTuneDataset(
        image_dir=args.image_dir,
        captions_file=args.captions_file,
        resolution=args.resolution
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    
    # Load Flux model
    print(f"\nLoading Flux model: {args.model_id}")
    pipe = FluxPipeline.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
    )
    
    # Move components to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # The transformer is what we'll fine-tune with LoRA
    transformer = pipe.transformer
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    text_encoder_2 = pipe.text_encoder_2
    tokenizer = pipe.tokenizer
    tokenizer_2 = pipe.tokenizer_2
    
    # Move to device
    transformer = transformer.to(device)
    vae = vae.to(device)
    text_encoder = text_encoder.to(device)
    text_encoder_2 = text_encoder_2.to(device)
    
    # Freeze VAE and text encoders
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)
    
    # Configure LoRA for transformer
    print("\nConfiguring LoRA...")
    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    
    transformer = get_peft_model(transformer, lora_config)
    transformer.print_trainable_parameters()
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )
    
    # Training loop
    print("\nStarting training...")
    global_step = 0
    total_steps = len(dataloader) * args.epochs
    
    transformer.train()
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
        
        for step, batch in enumerate(progress_bar):
            pixel_values = batch['pixel_values'].to(device, dtype=torch.bfloat16)
            captions = batch['captions']
            
            # Encode images to latents
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
            
            # Encode text
            with torch.no_grad():
                text_inputs = tokenizer(
                    captions,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                
                text_inputs_2 = tokenizer_2(
                    captions,
                    padding="max_length",
                    max_length=tokenizer_2.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                
                prompt_embeds = text_encoder(
                    text_inputs.input_ids,
                    output_hidden_states=True,
                )
                pooled_prompt_embeds = prompt_embeds[0]
                prompt_embeds = prompt_embeds.hidden_states[-2]
                
                prompt_embeds_2 = text_encoder_2(
                    text_inputs_2.input_ids,
                    output_hidden_states=True,
                )
                pooled_prompt_embeds_2 = prompt_embeds_2[0]
                prompt_embeds_2 = prompt_embeds_2.hidden_states[-2]
                
                # Concatenate embeddings
                prompt_embeds = torch.cat([prompt_embeds, prompt_embeds_2], dim=-1)
                pooled_prompt_embeds = torch.cat([pooled_prompt_embeds, pooled_prompt_embeds_2], dim=-1)
            
            # Sample noise
            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            
            # Sample timesteps
            timesteps = torch.randint(
                0, pipe.scheduler.config.num_train_timesteps, (bsz,), device=device
            ).long()
            
            # Add noise to latents
            noisy_latents = pipe.scheduler.add_noise(latents, noise, timesteps)
            
            # Predict noise
            model_pred = transformer(
                hidden_states=noisy_latents,
                encoder_hidden_states=prompt_embeds,
                pooled_projections=pooled_prompt_embeds,
                timestep=timesteps,
                return_dict=False,
            )[0]
            
            # Calculate loss
            if pipe.scheduler.config.prediction_type == "epsilon":
                target = noise
            elif pipe.scheduler.config.prediction_type == "v_prediction":
                target = pipe.scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unknown prediction type {pipe.scheduler.config.prediction_type}")
            
            loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="mean")
            
            # Backward pass
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            
            epoch_loss += loss.item()
            
            if (step + 1) % args.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
            
            progress_bar.set_postfix({"loss": loss.item() * args.gradient_accumulation_steps})
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
    
    print("\nTraining completed!")
    
    # Save model
    print(f"\nSaving model to {args.model_output}...")
    
    if args.save_merged_model:
        print("Merging LoRA weights and saving full model...")
        # Merge LoRA weights
        transformer = transformer.merge_and_unload()
        
        # Save the full pipeline
        pipe.transformer = transformer
        pipe.save_pretrained(args.model_output)
        print("Full model with merged LoRA weights saved.")
    else:
        # Save just LoRA weights
        transformer.save_pretrained(os.path.join(args.model_output, "lora_weights"))
        print("LoRA weights saved.")
    
    print(f"\nModel saved to: {args.model_output}")


if __name__ == "__main__":
    main()
