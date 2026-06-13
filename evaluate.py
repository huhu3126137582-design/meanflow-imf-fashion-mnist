"""
Evaluate a trained MeanFlow / iMF checkpoint on Fashion-MNIST.

- Loads checkpoint + config
- Generates a 10×N sample grid (one row per class)
- Computes FID against the Fashion-MNIST test set

Examples
--------
# 1-step sampling, default CFG (range midpoint)
python evaluate.py --ckpt logs/fashion_mnist_imf/ckpts/step_0200000.pt --config configs/fashion_mnist.py

# 5-step sampling, fixed CFG=4.0, 50k FID samples
python evaluate.py --ckpt path/to/step.pt --config configs/fashion_mnist.py \
    --sample_steps 5 --cfg_scale 4.0 --num_samples 50000
"""
import argparse
import importlib.util
import os

import torch
import torchvision
from torchvision import transforms as T
from torchvision.utils import make_grid, save_image
from torchmetrics.image.fid import FrechetInceptionDistance

from meanflow import MeanFlow
from models.dit import MFDiT


def load_config(path):
    spec = importlib.util.spec_from_file_location('cfg', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.config


def to_uint8_3ch(x):
    """(B, 1, H, W) in [0,1] -> (B, 3, H, W) uint8."""
    x = (x.clamp(0, 1) * 255).to(torch.uint8)
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=10000,
                        help='Number of generated samples for FID')
    parser.add_argument('--sample_steps', type=int, default=1,
                        help='Number of sampling steps (1 = one-step generation)')
    parser.add_argument('--cfg_scale', type=float, default=None,
                        help='Fixed CFG scale; if None uses config range midpoint')
    parser.add_argument('--n_per_class_gen', type=int, default=10,
                        help='Samples per class per generation batch')
    parser.add_argument('--grid_per_class', type=int, default=8,
                        help='Samples per class in the visualization grid')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory (default: alongside ckpt)')
    parser.add_argument('--no_fid', action='store_true',
                        help='Skip FID computation, only save sample grid')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    cfg = load_config(args.config)

    model = MFDiT(**cfg['model']).to(device)
    sd = torch.load(args.ckpt, map_location=device, weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    model.load_state_dict(sd)
    model.eval()

    mf_cfg = dict(cfg['meanflow'])
    mf_cfg.update(
        channels=cfg['model']['in_channels'],
        image_size=cfg['model']['input_size'],
        num_classes=cfg['model']['num_classes'],
    )
    if args.cfg_scale is not None:
        mf_cfg['cfg_scale'] = args.cfg_scale
    meanflow = MeanFlow(**mf_cfg)

    if args.out_dir is None:
        ckpt_dir = os.path.dirname(args.ckpt)
        run_dir = os.path.dirname(ckpt_dir)
        ckpt_step = os.path.splitext(os.path.basename(args.ckpt))[0]
        tag = f'eval_{ckpt_step}_s{args.sample_steps}'
        if args.cfg_scale is not None:
            tag += f'_cfg{args.cfg_scale}'
        out_dir = os.path.join(run_dir, tag)
    else:
        out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f'>>> ckpt:         {args.ckpt}')
    print(f'>>> mode:         {meanflow.mode}')
    print(f'>>> sample_steps: {args.sample_steps}')
    print(f'>>> cfg_scale:    {args.cfg_scale if args.cfg_scale is not None else cfg["meanflow"]["cfg_scale"]}')
    print(f'>>> out_dir:      {out_dir}')

    print(f'>>> Sample grid ({args.grid_per_class}/class)')
    with torch.no_grad():
        z = meanflow.sample_each_class(
            model, n_per_class=args.grid_per_class, classes=None,
            sample_steps=args.sample_steps, device=device,
        )
    grid_path = os.path.join(out_dir, 'grid.png')
    save_image(make_grid(z, nrow=10), grid_path)
    print(f'    -> {grid_path}')

    if args.no_fid:
        return

    print(f'>>> FID with {args.num_samples} samples')
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    test_ds = torchvision.datasets.FashionMNIST(
        root=cfg['data_root'], train=False, download=False,
        transform=T.Compose([
            T.Resize((cfg['image_size'], cfg['image_size'])),
            T.ToTensor(),
        ]),
    )
    test_dl = torch.utils.data.DataLoader(
        test_ds, batch_size=200, shuffle=False, num_workers=2
    )
    for x, _ in test_dl:
        fid.update(to_uint8_3ch(x.to(device)), real=True)

    n_gen = 0
    while n_gen < args.num_samples:
        with torch.no_grad():
            z = meanflow.sample_each_class(
                model, n_per_class=args.n_per_class_gen, classes=None,
                sample_steps=args.sample_steps, device=device,
            )
        fid.update(to_uint8_3ch(z), real=False)
        n_gen += z.shape[0]
        print(f'    generated {n_gen}/{args.num_samples}', end='\r')

    score = fid.compute().item()
    print(f'\n>>> FID (n={n_gen}, steps={args.sample_steps}): {score:.4f}')

    report_path = os.path.join(out_dir, 'fid.txt')
    with open(report_path, 'w') as f:
        f.write(f'ckpt:          {args.ckpt}\n')
        f.write(f'mode:          {meanflow.mode}\n')
        f.write(f'sample_steps:  {args.sample_steps}\n')
        f.write(f'cfg_scale:     {args.cfg_scale}\n')
        f.write(f'num_samples:   {n_gen}\n')
        f.write(f'FID:           {score:.4f}\n')
    print(f'    -> {report_path}')


if __name__ == '__main__':
    main()
