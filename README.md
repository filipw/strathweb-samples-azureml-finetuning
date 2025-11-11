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

## Recommended Configuration (Best Practices for Face/Human Learning)

These parameters follow Flux fine-tuning best practices specifically optimized for learning faces and human identities:

- **VM Size**: 
  - `Standard_NC80adis_H100_v5` (single H100) - Fastest
  - `Standard_NC24ads_A100_v4` (A100) - Good alternative
- **Training Time**: 
  - ~1-2 hours on H100 with 1000 steps at 1024x1024
  - ~2-3 hours on A100 with 1000 steps at 1024x1024
- **Training Steps**: 1000 (recommended for face learning)
- **Resolution**: 1024x1024 (strongly recommended for faces)
- **Image Count**: 10-20 images (we use 24 for good coverage)
- **Learning Rate**: 1e-4 (stable for face learning)
- **LoRA Rank**: 16 (optimal for characters/faces; use 32-64 for complex styles)
- **Model**: black-forest-labs/FLUX.1-dev
- **Method**: LoRA fine-tuning

## Dataset Requirements

For Flux fine-tuning, you need:

1. **10-24 images** of the person (10-20 recommended for optimal face learning):
   - Poses (frontal, profile, three-quarter)
   - Settings (indoor, outdoor, office)
   - Lighting conditions
   - Clothing styles

2. **Image format**:
   - Format: JPG or PNG
   - Resolution: Best results with 1024x1024 or higher. The training script will automatically resize and center crop to 1024x1024.
   - File naming: `filipw_001.jpg` to `filipw_024.jpg`

3. **Captions file** (`captions.txt`):
   - Format: `filename.jpg|caption text`
   - One line per image
   - Captions should describe the person and context

Example `captions.txt`:
```
filipw_001.jpg|a photo of filipw
filipw_002.jpg|filipw wearing a suit
filipw_003.jpg|portrait of filipw
```

## Training Parameters

Key parameters in the Flux training script (optimized for face learning):

- `--max_train_steps` (default: 1000): Total training steps (recommended for faces)
- `--learning_rate` (default: 1e-4): Learning rate for optimization
- `--resolution` (default: 1024): Image resolution for training (1024 recommended for faces)
- `--batch_size` (default: 1): Batch size per device
- `--gradient_accumulation_steps` (default: 4): Gradient accumulation steps
- `--lora_rank` (default: 16): LoRA rank (16 for faces, 32-64 for complex styles)
- `--hf_token`: Hugging Face token for model access (required)

### Validation During Training

The training script generates validation images at regular intervals to monitor progress:

- `--validation_steps` (default: 100): Generate validation images every N steps
- `--num_validation_images` (default: 3): Number of validation images per checkpoint
- `--validation_prompts`: List of prompts for validation (default: "a photo of filipw", "filipw wearing a suit", "portrait of filipw")

Validation images are saved to `model_output/validation_images/step_N/` and allow you to:
- Monitor training progress visually
- Detect overfitting or quality degradation early
- Stop training if results go in the wrong direction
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

4. **Out of memory**: For Flux training at 1024x1024
   - Ensure batch_size is 1
   - Increase `gradient_accumulation_steps` to 8 or more
   - As last resort, reduce resolution to 512 (but quality may suffer)

5. **Missing images**: Ensure image files exist in `data/flux_images/`
   - Check file names match those in `captions.txt`
   - Verify image format (JPG or PNG)
