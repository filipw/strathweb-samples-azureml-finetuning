# Flux Fine-tuning Dataset

This directory contains the training images for fine-tuning Flux on the identity of "filipw".

## Structure

- `captions.txt` - Contains image filenames and their corresponding captions (pipe-separated)
- `filipw_*.jpg` - Training images (10-24 images recommended, not included in repo)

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
3. Resize and center crop images to 1024x1024
4. Use these for LoRA fine-tuning of the Flux model

## Best Practices for Face Learning

The placeholder image files are not included in the repository. You should:
1. Use 10-20 images for optimal results (24 works well for good coverage)
2. Ensure images are in JPG or PNG format
3. Resolution: Provide images at 1024x1024 or higher for best quality. The training script will automatically resize and center crop to 1024x1024.
4. Images should show the person in various poses, lighting conditions, and settings
5. Include variety:
   - Different poses (frontal, profile, three-quarter view)
   - Different settings (indoor, outdoor, studio, casual)
   - Different lighting conditions
   - Different expressions and angles
