# Flux Fine-tuning for Azure ML

This directory contains an end-to-end working notebook for fine-tuning Flux.1-dev for person identity image generation in Azure ML.

## Repository Structure

```
.
├── data/
│   └── flux_images/                 # Flux training images directory
│       ├── captions.txt             # Image captions (filename|caption format)
│       ├── README.md                # Dataset documentation
│       └── filipw_*.jpg             # Training images (24 images, not in repo)
├── train/
│   ├── train_flux.py                # Flux training script
│   └── environment_flux.yml         # Flux training environment
├── deployment/
│   ├── score_flux.py                # Flux scoring script
│   └── environment_flux.yml         # Flux deployment environment
└── run_pipeline_flux.ipynb          # Flux fine-tuning notebook
```

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Azure credentials**
   
   Copy `.env.example` to `.env` and fill in your Azure details:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` with your Azure ML workspace details:
   - `SUBSCRIPTION_ID` - Your Azure subscription ID
   - `RESOURCE_GROUP` - Your Azure resource group
   - `WORKSPACE_NAME` - Your Azure ML workspace name
   - `CLUSTER_NAME` - Name for your compute cluster
   - `VM_SIZE` - VM size (see recommendations below)
   - `HF_TOKEN` - Your Hugging Face token (required for FLUX.1-dev access)

3. **Get Hugging Face Token**
   
   FLUX.1-dev is a gated model. You need to:
   - Create account at https://huggingface.co
   - Accept the model license at https://huggingface.co/black-forest-labs/FLUX.1-dev
   - Create a token at https://huggingface.co/settings/tokens
   - Add the token to your `.env` file as `HF_TOKEN=your_token_here`

## Quick Start

1. **Prepare your dataset**:
   - Place 10-24 images of the person in `data/flux_images/` (10-20 recommended for best results)
   - Images should be named `filipw_001.jpg` through `filipw_024.jpg`
   - Update `data/flux_images/captions.txt` if needed

2. **Open the notebook**:
   ```bash
   jupyter notebook run_pipeline_flux.ipynb
   ```

3. **Configure environment**:
   - Ensure `.env` is configured with H100 or A100 GPU
   - Add your Hugging Face token to `.env` (HF_TOKEN)
   - Recommended: `VM_SIZE=Standard_NC80adis_H100_v5` (single H100)

4. **Run all cells**

## Recommended Configuration (H100-Optimized for Face/Human Learning)

These parameters are optimized for H100 GPUs following ai-toolkit best practices for high-fidelity face/character reproduction with 24 images:

- **VM Size**: 
  - `Standard_NC80adis_H100_v5` (single H100) - **Recommended** for ~1-2 hour training
  - `Standard_NC24ads_A100_v4` (A100) - Alternative (may take longer)
- **Training Time**: 
  - ~1-2 hours on H100 with 1500 steps at 1024x1024 (target: under 2 hours)
- **Training Steps**: **1500** (optimized for 24 images on H100)
- **Resolution**: **1024x1024** (fixed resolution for consistent facial features)
- **Image Count**: **24 images** (or 10-20 for minimal dataset)
- **Batch Size**: **4** (exploits H100 VRAM, up from 1)
- **Gradient Accumulation**: **4** (effective batch size: 16)
- **Learning Rate**: **1.5e-4** (optimized for rank 64+)
- **LoRA Rank**: **64** (increased from 16 for better facial detail; can use 128 for more nuance)
- **Validation Frequency**: Every **250 steps** (more frequent monitoring)
- **Model**: black-forest-labs/FLUX.1-dev
- **Precision**: BF16 (native H100, no quantization needed)

### Why These Settings for H100?

The ai-toolkit defaults target 24GB consumer GPUs (3090/4090), not 80GB H100s. These optimized settings:
- **Remove memory constraints**: No quantization needed, higher batch size
- **Increase LoRA capacity**: Rank 64 (vs 16) captures subtle facial features
- **Larger effective batch**: 16 (4×4) for smoother gradients and better identity convergence
- **More frequent validation**: Every 250 steps to catch overfitting early
- **Higher learning rate**: 1.5e-4 works well with larger rank without instability

## Dataset Requirements

For Flux fine-tuning, you need:

1. **24 images** of the person (our optimized configuration for H100):
   - Diverse poses (frontal, profile, three-quarter)
   - Various settings (indoor, outdoor, office)
   - Different lighting conditions
   - Multiple clothing styles
   - **Note**: 10-20 images also work well; 24 provides good coverage

2. **Image format**:
   - Format: JPG or PNG
   - Resolution: Best results with 1024x1024 or higher. The training script will automatically resize and center crop to 1024x1024.
   - File naming: `filipw_001.jpg` to `filipw_024.jpg`
   - Quality: High-quality images with consistent face framing

3. **Captions file** (`captions.txt`):
   - Format: `filename.jpg|caption text`
   - One line per image
   - Include consistent identifier (e.g., "filipw") in every caption
   - Add descriptive context: pose, setting, clothing, expression

Example `captions.txt`:
```
filipw_001.jpg|a photo of filipw
filipw_002.jpg|filipw wearing a suit
filipw_003.jpg|portrait of filipw
```

## Training Parameters

Key parameters in the Flux training script (H100-optimized for face learning with 24 images):

- `--max_train_steps` (default: **1500**): Total training steps (1500-2000 for 24 images on H100, target <2h runtime)
- `--learning_rate` (default: **1.5e-4**): Learning rate (higher rate works well with rank 64+)
- `--resolution` (default: **1024**): Image resolution (fixed 1024 for consistent facial features)
- `--batch_size` (default: **4**): Batch size per device (H100 can handle larger batches)
- `--gradient_accumulation_steps` (default: **4**): Gradient accumulation (effective batch: 16)
- `--lora_rank` (default: **64**): LoRA rank (64 for facial detail, 128 for maximum fidelity)
- `--hf_token`: Hugging Face token for model access (required)

### Validation During Training

The training script generates validation images at regular intervals to monitor progress:

- `--validation_steps` (default: **250**): Generate validation images every N steps (more frequent for early stopping)
- `--num_validation_images` (default: 3): Number of validation images per checkpoint
- `--validation_prompts`: List of prompts for validation (default: "a photo of filipw", "filipw wearing a suit", "portrait of filipw")

Validation images are saved to `model_output/validation_images/step_N/` and allow you to:
- Monitor training progress visually
- Detect overfitting or quality degradation early
- Stop training if results go in the wrong direction (important with 2h budget)
- Choose the best checkpoint based on visual quality

## Inference

After fine-tuning, you can generate images using prompts like:
- "a photo of filipw"
- "filipw wearing a suit"
- "portrait of filipw"
- "filipw in casual clothes"

The managed online endpoint will return base64-encoded images that can be decoded and saved.

## Troubleshooting

### Common Issues

1. **Hugging Face authentication errors**: 
   - Ensure HF_TOKEN is set in `.env`
   - Accept the FLUX.1-dev license at https://huggingface.co/black-forest-labs/FLUX.1-dev
   - Verify your token has read access

2. **Azure authentication errors**: Ensure you're logged into Azure CLI
   ```bash
   az login
   ```

3. **Quota limits**: Check your GPU quota in Azure
   - Go to Azure Portal → Subscriptions → Usage + quotas
   - Request quota increase if needed

4. **Out of memory** (unlikely on H100): For Flux training at 1024x1024 with batch_size 4
   - Reduce batch_size to 2 or 1 if needed
   - Increase `gradient_accumulation_steps` to maintain effective batch size
   - As last resort, reduce resolution to 512 (but quality will suffer)

5. **Training taking too long** (exceeding 2h target):
   - Reduce `max_train_steps` to 1200 (still effective for 24 images)
   - Monitor validation images to stop early if quality plateaus
   - Consider reducing `validation_steps` frequency to save time

6. **Overfitting or quality degradation**:
   - Watch validation images at each checkpoint
   - If faces become distorted or backgrounds memorize, stop training early
   - Try reducing learning rate to 1e-4 for more stable convergence
   - Consider using fewer steps (1200-1500 range)

7. **Missing images**: Ensure image files exist in `data/flux_images/`
   - Check file names match those in `captions.txt`
   - Verify image format (JPG or PNG)
