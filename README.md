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

## Quick Start

1. **Prepare your dataset**:
   - Place 24 images of the person in `data/flux_images/`
   - Images should be named `filipw_001.jpg` through `filipw_024.jpg`
   - Update `data/flux_images/captions.txt` if needed

2. **Open the notebook**:
   ```bash
   jupyter notebook run_pipeline_flux.ipynb
   ```

3. **Configure environment**:
   - Ensure `.env` is configured with H100 or A100 GPU
   - Recommended: `VM_SIZE=Standard_NC80adis_H100_v5` (single H100)

4. **Run all cells**

## Recommended Configuration

- **VM Size**: 
  - `Standard_NC80adis_H100_v5` (single H100) - Fastest
  - `Standard_NC24ads_A100_v4` (A100) - Good alternative
- **Training Time**: 
  - ~2-4 hours on H100 with 50 epochs
  - ~4-6 hours on A100 with 50 epochs
- **Model**: black-forest-labs/FLUX.1-dev
- **Method**: LoRA fine-tuning (rank 16)

## Dataset Requirements

For Flux fine-tuning, you need:

1. **24 images** of the person in various:
   - Poses (frontal, profile, three-quarter)
   - Settings (indoor, outdoor, office)
   - Lighting conditions
   - Clothing styles

2. **Image format**:
   - Format: JPG or PNG
   - Resolution: Minimum 512x512 (square/quadratic). Any square resolution ≥512x512 works as the training script automatically resizes and center crops to the target resolution.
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

Key parameters in the Flux training script:

- `--epochs` (default: 50): Number of training epochs
- `--learning_rate` (default: 1e-4): Learning rate for optimization
- `--resolution` (default: 512): Image resolution for training
- `--batch_size` (default: 1): Batch size per device
- `--gradient_accumulation_steps` (default: 4): Gradient accumulation steps
- `--lora_rank` (default: 16): LoRA rank for fine-tuning

## Inference

After fine-tuning, you can generate images using prompts like:
- "a photo of filipw"
- "filipw wearing a suit"
- "portrait of filipw"
- "filipw in casual clothes"

The managed online endpoint will return base64-encoded images that can be decoded and saved.

## Troubleshooting

### Common Issues

1. **Authentication errors**: Ensure you're logged into Azure CLI
   ```bash
   az login
   ```

2. **Quota limits**: Check your GPU quota in Azure
   - Go to Azure Portal → Subscriptions → Usage + quotas
   - Request quota increase if needed

3. **Out of memory**: For Flux training
   - Reduce `batch_size` to 1
   - Increase `gradient_accumulation_steps`
   - Use lower resolution (512 instead of 1024)

4. **Missing images**: Ensure image files exist in `data/flux_images/`
   - Check file names match those in `captions.txt`
   - Verify image format (JPG or PNG)
