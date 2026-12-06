"""Extract 768-dimensional embeddings from patient folders of cell patches.

Example: python extract_embeddings.py --patch-root /path/to/patches --output /path/to/embeddings --device cuda
Requires torch, torchvision, timm, Pillow and numpy.
Tested: torch 2.5.1, torchvision 0.20.1, timm 1.0.27, Pillow 9.3.0, numpy 1.26.4.
"""
import argparse
from pathlib import Path
import numpy as np
import timm
import torch
from PIL import Image, ImageFile
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
EXTENSIONS = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.bmp'}
WEIGHTS = Path(__file__).resolve().parent / 'models' / 'encoder.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--patch-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--amp', action='store_true', help='Use mixed precision on CUDA')
    args = parser.parse_args()
    if not args.patch_root.is_dir() or args.batch_size < 1:
        parser.error('patch-root must be a directory and batch-size must be positive')
    if args.amp and args.device != 'cuda':
        parser.error('--amp requires --device cuda')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('output directory must be empty')
    args.output.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    model = timm.create_model(checkpoint['args']['model'], pretrained=False,
                              num_classes=len(checkpoint['classes']))
    model.load_state_dict(checkpoint['model_ema'], strict=True)
    model.to(args.device).eval()
    config = checkpoint['data_config']
    size = int(config['input_size'][-1])
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config['mean'], std=config['std']),
    ])

    patients = sorted(p for p in args.patch_root.iterdir() if p.is_dir())
    if not patients:
        raise ValueError('No patient directories found')
    for patient in patients:
        images = sorted(p for p in patient.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not images:
            raise ValueError(f'No image patches in {patient}')
        batches = []
        for start in range(0, len(images), args.batch_size):
            tensors = []
            for path in images[start:start + args.batch_size]:
                with Image.open(path) as image:
                    tensors.append(transform(image.convert('RGB')))
            x = torch.stack(tensors).to(args.device)
            with torch.inference_mode(), torch.autocast(device_type=args.device, enabled=args.amp):
                features = model.forward_head(model.forward_features(x), pre_logits=True)
            if features.ndim != 2 or features.shape[1] != 768:
                raise ValueError(f'Unexpected feature shape: {tuple(features.shape)}')
            batches.append(features.float().cpu().numpy().astype(np.float16))
        np.savez_compressed(args.output / f'{patient.name}.npz',
                            features=np.concatenate(batches),
                            patch_names=np.asarray([p.name for p in images]))
        print(f'{patient.name}: {len(images)} patches', flush=True)


if __name__ == '__main__':
    main()
