# Flux Fine-tuning Dataset

This directory contains the training images for fine-tuning Flux on the identity of "filipw".

## Structure

- `captions.txt` - Contains image filenames and their corresponding captions (pipe-separated)
- `filipw_*.jpg` - 24 placeholder training images (actual images should be placed here)

## Format

The captions.txt file follows the format:
```
filename.jpg|caption text
```

Each line represents one training image and its associated caption.

## Usage

During training, the script will:
1. Load images from this directory
2. Parse captions from captions.txt
3. Use these for LoRA fine-tuning of the Flux model

## Note

The placeholder image files are not included in the repository. You should:
1. Replace the placeholder references with actual 24 images of the person "filipw"
2. Ensure images are in JPG or PNG format
3. Resolution: Minimum 512x512 (square/quadratic images). The training script will automatically resize and center crop to the target resolution.
4. Images should show the person in various poses, lighting conditions, and settings
