# AMJSCC

Code for the paper *Asymmetric Masked Autoencoder-based Deep Joint Source-Channel Coding for Wireless Image Transmission*.

## Usage

```bash
pip install -r requirements.txt
python train.py --dataset VOC --data_path ./data --channel_type AWGN
python test.py --dataset VOC --data_path ./data --chkpt_dir output_dir/VOC_AWGN_299.pth --channel_type AWGN
```

`--dataset` can be `VOC` or `cityscapes`. `--channel_type` can be `AWGN` or `Fading`.

## Dataset layout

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

`--data_path` points to the directory that contains `VOCdevkit/` and `leftImg8bit/` (default `./data`).
