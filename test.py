"""Evaluation of AMJSCC on PASCAL VOC / Cityscapes.

Reports the mean PSNR and MS-SSIM over a range of SNR values at a fixed mask
ratio, and optionally saves the masked input and the reconstruction.
"""

import argparse
import os

import numpy as np
import torch
import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms

from util.data import VOCDataset
from util.ms_ssim import ms_ssim
from model.AMJSCC import amjscc


def get_args_parser():
    parser = argparse.ArgumentParser(description='AMJSCC evaluation')

    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--mask_ratio', default=2 / 3, type=float,
                        help='Masking ratio (percentage of removed patches).')
    parser.add_argument('--dataset', default='VOC', type=str, choices=['VOC', 'cityscapes'])
    parser.add_argument('--data_path', default='./data', type=str, help='dataset root directory')
    parser.add_argument('--chkpt_dir', default='output_dir/VOC_AWGN_299.pth',
                        type=str, help='checkpoint dir')
    parser.add_argument('--device', default='cuda', help='device to use for testing')
    parser.add_argument('--channel_type', default='AWGN', type=str,
                        choices=['AWGN', 'Fading', 'Doppler'])
    parser.add_argument('--snr_min', default=-3.0, type=float)
    parser.add_argument('--snr_max', default=24.0, type=float)
    parser.add_argument('--snr_step', default=3.0, type=float)
    parser.add_argument('--visible', action='store_true', help='save visualisations')
    parser.add_argument('--out_dir', default='./visual', type=str)
    parser.add_argument('--num_save', default=5, type=int,
                        help='number of images saved per SNR')

    return parser


def prepare_model(chkpt_dir):
    model = amjscc()
    checkpoint = torch.load(chkpt_dir, map_location='cpu')
    msg = model.load_state_dict(checkpoint['model'], strict=False)
    print(msg)
    return model


def compute_psnr(x, y):
    """x, y in [0, 1]."""
    x = x.clamp(0, 1)
    y = y.clamp(0, 1)
    mse = ((x - y) ** 2).mean(dim=[1, 2, 3])
    return (10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean().item()


def build_dataset(args, transform):
    if args.dataset == 'VOC':
        return VOCDataset(os.path.join(args.data_path, 'VOCdevkit'),
                          image_set='val', transforms=transform)
    return datasets.ImageFolder(os.path.join(args.data_path, 'leftImg8bit', 'val'),
                                transform=transform)


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    device = torch.device(args.device)

    transform = transforms.Compose([transforms.Resize([224, 224]),
                                    transforms.ToTensor()])
    dataset_test = build_dataset(args, transform)
    loader = torch.utils.data.DataLoader(dataset_test, batch_size=args.batch_size,
                                         shuffle=False, num_workers=10,
                                         pin_memory=True, drop_last=False)

    model = prepare_model(args.chkpt_dir)
    model.to(device)
    model.eval()
    print('Model loaded.')
    print(f'# mask_ratio = {args.mask_ratio:.3f}, Channel type: {args.channel_type}')

    snr_values = np.arange(args.snr_min, args.snr_max + 1e-6, args.snr_step)

    for snr_value in snr_values:
        psnr_list = []
        msssim_list = []
        saved = 0
        for i, data in enumerate(loader):
            x = data[0].to(device)
            torch.manual_seed(2)
            snr = torch.ones(x.shape[0], 1, device=device) * float(snr_value)

            with torch.no_grad():
                _, y, mask = model(x.float(), snr, mask_ratio=args.mask_ratio,
                                   channel_type=args.channel_type)

            y = model.unpatchify(y)
            psnr_list.append(compute_psnr(x, y))
            msssim_list.append(ms_ssim(x, y))

            if args.visible and saved < args.num_save:
                mask_img = mask.unsqueeze(-1).repeat(1, 1, model.patchify_size ** 2 * 3)
                mask_img = model.unpatchify(mask_img)
                masked_input = x * (1 - mask_img)
                pic = torch.cat([x.cpu(), masked_input.cpu(), y.cpu()], dim=0)
                out_dir = os.path.join(args.out_dir, args.dataset, args.channel_type,
                                       f'snr{int(round(snr_value))}')
                os.makedirs(out_dir, exist_ok=True)
                torchvision.utils.save_image(
                    pic, os.path.join(out_dir, f'visible_{args.mask_ratio:.3f}_{i}.png'),
                    nrow=args.batch_size, padding=1, normalize=True)
                saved += 1

        print(f'SNR {snr_value:5.1f} dB | PSNR {np.mean(psnr_list):.3f} dB | '
              f'MS-SSIM {np.mean(msssim_list):.4f}')
