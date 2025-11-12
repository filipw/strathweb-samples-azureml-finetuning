import argparse
import os
from pathlib import Path
from typing import Dict, List

import torch
from diffusers import FluxPipeline
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm


def generate_validation_images(
    pipe,
    prompts: List[str],
    output_dir: str,
    step: int,
    num_images: int = 3,
    height: int = 512,
    width: int = 512,
):
    """Generate validation images to monitor training progress."""
    validation_dir = os.path.join(output_dir, "validation_images")
    os.makedirs(validation_dir, exist_ok=True)
    
    step_dir = os.path.join(validation_dir, f"step_{step}")
    os.makedirs(step_dir, exist_ok=True)
    
    pipe.eval()
    
    for i, prompt in enumerate(prompts[:num_images]):
        try:
            # Generate image
            generator = torch.Generator(device=pipe.device).manual_seed(42 + i)
            
            with torch.no_grad():
                image = pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_inference_steps=20,  # Fewer steps for faster validation
                    guidance_scale=7.5,
                    generator=generator,
                ).images[0]
            
            # Save image
            image_path = os.path.join(step_dir, f"image_{i}_{prompt.replace(' ', '_')[:30]}.png")
            image.save(image_path)
            print(f"  Saved validation image: {image_path}")
            
        except Exception as e:
            print(f"  Error generating validation image for '{prompt}': {str(e)}")
    
    pipe.train()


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
    parser.add_argument("--resolution", type=int, default=1024, 
                        help="Image resolution for training (1024 recommended for faces on H100)")
    parser.add_argument("--max_train_steps", type=int, default=1500, 
                        help="Maximum number of training steps (1500-2000 recommended for 24 images on H100)")
    parser.add_argument("--learning_rate", type=float, default=1.5e-4, 
                        help="Learning rate (1.5e-4 recommended for rank 64+ on H100)")
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Batch size for training (4 recommended for H100)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, 
                        help="Number of gradient accumulation steps (effective batch: batch_size * gradient_accumulation_steps)")
    parser.add_argument("--lora_rank", type=int, default=64, 
                        help="LoRA rank (64 recommended for faces on H100, 128 for more detail)")
    parser.add_argument("--save_merged_model", type=bool, default=True, 
                        help="Save merged LoRA weights into base model")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="Hugging Face token for accessing gated models")
    parser.add_argument("--validation_prompts", type=str, nargs='+', 
                        default=["a photo of filipw", "filipw wearing a suit", "portrait of filipw"],
                        help="Prompts for validation image generation")
    parser.add_argument("--validation_steps", type=int, default=250,
                        help="Generate validation images every N steps (250-500 recommended)")
    parser.add_argument("--num_validation_images", type=int, default=3,
                        help="Number of validation images to generate per checkpoint")
    
    args = parser.parse_args()
    
    print(f"Starting Flux fine-tuning with parameters:")
    print(f"  Model: {args.model_id}")
    print(f"  Image directory: {args.image_dir}")
    print(f"  Resolution: {args.resolution}")
    print(f"  Max training steps: {args.max_train_steps}")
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
    
    # Prepare authentication kwargs
    kwargs = {"torch_dtype": torch.bfloat16}
    if args.hf_token:
        kwargs["token"] = args.hf_token
        print("Using Hugging Face authentication token")
    
    pipe = FluxPipeline.from_pretrained(
        args.model_id,
        **kwargs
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
    scheduler = pipe.scheduler
    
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
    
    transformer.train()
    
    # Create infinite dataloader by cycling through the dataset
    from itertools import cycle
    dataloader_iter = cycle(dataloader)
    
    progress_bar = tqdm(range(args.max_train_steps), desc="Training")
    total_loss = 0.0
    
    while global_step < args.max_train_steps:
        batch = next(dataloader_iter)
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
            0, scheduler.config.num_train_timesteps, (bsz,), device=device
        ).long()
        
        # Add noise to latents
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)
        
        # Predict noise
        model_pred = transformer(
            hidden_states=noisy_latents,
            encoder_hidden_states=prompt_embeds,
            pooled_projections=pooled_prompt_embeds,
            timestep=timesteps,
            return_dict=False,
        )[0]
        
        # Calculate loss (using epsilon prediction for Flux)
        target = noise
        loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="mean")
        
        # Backward pass
        loss = loss / args.gradient_accumulation_steps
        loss.backward()
        
        total_loss += loss.item()
        
        if (global_step + 1) % args.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        global_step += 1
        progress_bar.update(1)
        
        # Update progress bar with loss
        if global_step % 10 == 0:
            avg_loss = (total_loss * args.gradient_accumulation_steps) / 10
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}", "step": global_step})
            total_loss = 0.0
        
        # Generate validation images
        if global_step % args.validation_steps == 0 and global_step > 0:
            print(f"\n[Step {global_step}] Generating validation images...")
            
            # Temporarily reconstruct the full pipeline for inference
            temp_pipe = FluxPipeline(
                transformer=transformer,
                scheduler=scheduler,
                vae=vae,
                text_encoder=text_encoder,
                text_encoder_2=text_encoder_2,
                tokenizer=tokenizer,
                tokenizer_2=tokenizer_2,
            )
            
            generate_validation_images(
                pipe=temp_pipe,
                prompts=args.validation_prompts,
                output_dir=args.model_output,
                step=global_step,
                num_images=args.num_validation_images,
                height=512,  # Use smaller resolution for validation
                width=512,
            )
            
            print(f"[Step {global_step}] Validation images saved. Resuming training...")
    
    progress_bar.close()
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
