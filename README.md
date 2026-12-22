# AMJSCC

Official PyTorch implementation of **AMJSCC**: an asymmetric masked autoencoder-based
deep joint source-channel coding method for wireless image transmission.

The encoder is a Swin Transformer Tiny followed by two ViT blocks; the decoder is a
ViT-Base model. A channel state information (CSI) token drives an attention-based
selective masking module, which selects the patches to transmit according to the
image content, the channel conditions and the transmission rate. Training has two
stages: DINOv2-style self-supervised pre-training of the encoder, then joint
end-to-end training of the encoder, decoder and policy network.

## Requirements

```bash
pip install -r requirements.txt
```

Tested with PyTorch 1.13 and `timm==0.3.2`.

## Data

```
data/
├── VOCdevkit/
│   └── VOC2012/
│       ├── JPEGImages/
│       ├── Annotations/
│       └── ImageSets/Main/{train,val}.txt
└── leftImg8bit/
    ├── train/
    └── val/
```

## Stage 1: self-supervised pre-training

```bash
python train_stage1.py --data_path ./data --epochs 100 \
    --batch_size 4 --accum_iter 32 --lr 1e-4 --out output_dir/stage1.pth
```

## Stage 2: joint training

```bash
python train_stage2.py --dataset VOC --data_path ./data \
    --channel_type AWGN --batch_size 16 --accum_iter 16 --epochs 300 \
    --init_encoder output_dir/stage1.pth --output_dir ./output_dir
```

`--dataset cityscapes` trains on Cityscapes. `--channel_type` can be `AWGN`,
`Fading` or `Doppler`. The SNR is sampled uniformly from [-3, 24] dB and the mask
ratio from {1/3, 1/2, 2/3, 3/4, 5/6, 7/8} at every iteration.

## Evaluation

```bash
python test.py --dataset VOC --data_path ./data \
    --chkpt_dir output_dir/VOC_AWGN_299.pth --channel_type AWGN \
    --mask_ratio 0.6667 --visible
```

The script prints the mean PSNR and MS-SSIM for every SNR and, with `--visible`,
saves the masked input and the reconstruction.

## Files

| File | Description |
|---|---|
| `train_stage1.py` | Stage-1 self-supervised training |
| `train_stage2.py` | Stage-2 joint training |
| `test.py` | PSNR / MS-SSIM evaluation and visualisation |
| `engine.py` | Training loop |
| `model/AMJSCC.py` | AMJSCC network |
| `model/blocks.py` | Swin / ViT blocks, gate MLP and position embedding |
| `model/channel.py` | AWGN, Rayleigh fading and Doppler channels (block fading with log-normal shadowing and a random phase per block, Eq. (7)) |
| `util/data.py` | PASCAL VOC dataset |
| `util/ms_ssim.py` | MS-SSIM |
