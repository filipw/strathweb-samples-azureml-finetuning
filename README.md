# Azure ML Fine-Tuning Samples

This repository contains end-to-end working notebooks for fine-tuning models in Azure ML:

1. **Phi-4 Fine-tuning** - For PII extraction tasks
2. **Flux Fine-tuning** - For person identity image generation

## Repository Structure

```
.
├── data/
│   ├── pii_train.jsonl              # Phi-4 training data
│   ├── pii_eval.jsonl               # Phi-4 evaluation data
│   ├── flux_images/                 # Flux training images directory
│   │   ├── captions.txt             # Image captions (filename|caption format)
│   │   ├── README.md                # Dataset documentation
│   │   └── filipw_*.jpg             # Training images (24 images, not in repo)
│   └── flux_test_prompts.jsonl      # Test prompts for Flux inference
├── train/
│   ├── train.py                     # Phi-4 training script
│   ├── environment.yml              # Phi-4 training environment
│   ├── train_flux.py                # Flux training script
│   └── environment_flux.yml         # Flux training environment
├── deployment/
│   ├── score.py                     # Phi-4 scoring script
│   ├── environment.yml              # Phi-4 deployment environment
│   ├── score_flux.py                # Flux scoring script
│   └── environment_flux.yml         # Flux deployment environment
├── run_pipeline.ipynb               # Phi-4 fine-tuning notebook
├── run_pipeline_flux.ipynb          # Flux fine-tuning notebook
├── requirements.txt                 # Python requirements
└── .env.example                     # Environment configuration template
```

## Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd strathweb-samples-azureml-finetuning
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Azure credentials**
   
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

## Phi-4 Fine-tuning for PII Extraction

Fine-tune microsoft/phi-4 for extracting personally identifiable information from text.

### Quick Start

1. Open `run_pipeline.ipynb` in Jupyter
2. Ensure `.env` is configured
3. Run all cells

### Recommended Configuration

- **VM Size**: `Standard_NC24ads_A100_v4` (A100 GPU)
- **Training Time**: ~30-60 minutes for the provided dataset
- **Model**: microsoft/phi-4

### Data Format

Training data should be in JSONL format with `prompt` and `completion` fields:
```json
{"prompt": "Extract PII: 'Contact Jane at jane@email.com'", "completion": "[{\"entity\": \"NAME\", \"value\": \"Jane\"}, {\"entity\": \"EMAIL_ADDRESS\", \"value\": \"jane@email.com\"}]"}
```

## Flux Fine-tuning for Person Identity

Fine-tune Flux.1-dev to generate images of a specific person (filipw) using LoRA.

### Quick Start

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

### Recommended Configuration

- **VM Size**: 
  - `Standard_NC80adis_H100_v5` (single H100) - Fastest
  - `Standard_NC24ads_A100_v4` (A100) - Good alternative
- **Training Time**: 
  - ~2-4 hours on H100 with 50 epochs
  - ~4-6 hours on A100 with 50 epochs
- **Model**: black-forest-labs/FLUX.1-dev
- **Method**: LoRA fine-tuning (rank 16)

### Dataset Requirements

For Flux fine-tuning, you need:

1. **24 images** of the person in various:
   - Poses (frontal, profile, three-quarter)
   - Settings (indoor, outdoor, office)
   - Lighting conditions
   - Clothing styles

2. **Image format**:
   - Format: JPG or PNG
   - Recommended resolution: 512x512 or 1024x1024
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

### Training Parameters

Key parameters in the Flux training script:

- `--epochs` (default: 50): Number of training epochs
- `--learning_rate` (default: 1e-4): Learning rate for optimization
- `--resolution` (default: 512): Image resolution for training
- `--batch_size` (default: 1): Batch size per device
- `--gradient_accumulation_steps` (default: 4): Gradient accumulation steps
- `--lora_rank` (default: 16): LoRA rank for fine-tuning

### Inference

After fine-tuning, you can generate images using prompts like:
- "a photo of filipw"
- "filipw wearing a suit"
- "portrait of filipw"
- "filipw in casual clothes"

The batch endpoint will return base64-encoded images that can be decoded and saved.

## Azure ML Concepts

### Compute Clusters

Both notebooks create or use Azure ML compute clusters:
- Auto-scaling from 0 to max nodes
- LowPriority tier for cost savings
- GPU-accelerated (A100 or H100)

### Data Assets

Training data is registered as versioned data assets in Azure ML for tracking and reproducibility.

### Training Jobs

- Phi-4: Uses `transformers` and `peft` for causal language model fine-tuning
- Flux: Uses `diffusers` and `peft` for diffusion model fine-tuning with LoRA

### Batch Endpoints

Models are deployed to batch endpoints for:
- Cost-effective inference on large datasets
- No always-on compute costs
- Support for low-priority VMs

## Cost Considerations

- **Compute**: GPU instances are the primary cost
  - H100: ~$4-5 per hour
  - A100: ~$3-4 per hour
- **Storage**: Minimal cost for model artifacts and data
- **Tip**: Use LowPriority tier for training to save up to 80%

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

### Logs and Debugging

- Training logs are streamed in the notebook
- View detailed logs in Azure ML Studio
- Check job status: `ml_client.jobs.get(job_name)`

## References

- [Azure ML Documentation](https://docs.microsoft.com/azure/machine-learning/)
- [Phi-4 Model](https://huggingface.co/microsoft/phi-4)
- [Flux.1 Model](https://huggingface.co/black-forest-labs/FLUX.1-dev)
- [PEFT (LoRA)](https://huggingface.co/docs/peft)
- [Diffusers Library](https://huggingface.co/docs/diffusers)

## License

See repository license for details.

## Contributing

Contributions are welcome! Please open an issue or pull request.
