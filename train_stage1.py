"""AMJSCC stage-1 training: DINOv2-style self-supervised pre-training of the encoder.

The teacher (an EMA copy of the encoder) sees all tokens, whereas the student
sees the tokens retained by different mask ratios and predicts the teacher's
representation at the same spatial positions.
"""

import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

from util.data import VOCDataset
from model.AMJSCC import amjscc


class DINOHead(nn.Module):
    def __init__(self, in_dim, hidden=2048, out_dim=256, n_layers=3):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.GELU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(hidden, hidden), nn.GELU()]
        layers += [nn.Linear(hidden, out_dim)]
        self.mlp = nn.Sequential(*layers)
        self.last = self.mlp[-1]
        self.last.weight.data.zero_()
        self.last.bias.data.fill_(0.0)
        self.out_dim = out_dim

    def forward(self, x):
        return self.mlp(x)


def dino_loss(p_s, p_t, center, tau_t=0.04, tau_s=0.1):
    p_t = F.softmax((p_t - center) / tau_t, dim=-1)
    log_p_s = F.log_softmax(p_s / tau_s, dim=-1)
    return -(p_t * log_p_s).sum(-1).mean()


@torch.no_grad()
def update_center(center, p_t, momentum=0.9):
    return center * momentum + p_t.reshape(-1, p_t.size(-1)).mean(0) * (1 - momentum)


@torch.no_grad()
def ema_update(teacher, student, m=0.996):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(m).add_(ps.detach(), alpha=1 - m)


def encode(model, x, mask_ratio, snr):
    """Return (tokens (B, k, C), ids_keep (B, k)).

    snr is given in dB and normalised to [-1, 1] in the same way as in AMJSCC.forward.
    """
    snr_norm = 2 * (snr - (-3)) / (24 - (-3)) - 1
    out = model.forward_encoder(x, mask_ratio, snr_norm)
    x_flat, ids_restore = out[0], out[2]

    C = model.num_features_enc
    B = x.shape[0]
    k = x_flat.numel() // (B * C)
    tokens = x_flat.view(B, k, C)
    ids_keep = torch.argsort(ids_restore, dim=1)[:, :k]
    return tokens, ids_keep


def align_teacher(ids_t, ids_s, p_t):
    pos2tok = torch.argsort(ids_t, dim=1)
    gidx = torch.gather(pos2tok, 1, ids_s)
    return torch.gather(p_t, 1, gidx.unsqueeze(-1).expand(-1, -1, p_t.size(-1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_size", default=224, type=int)
    ap.add_argument("--data_path", default="./data", help="directory that contains VOCdevkit")
    ap.add_argument("--epochs", default=100, type=int)
    ap.add_argument("--batch_size", default=4, type=int)
    ap.add_argument("--accum_iter", default=32, type=int)
    ap.add_argument("--lr", default=1e-4, type=float)
    ap.add_argument("--weight_decay", default=0.04, type=float)
    ap.add_argument("--mask_ratios", default=[1 / 3, 1 / 2, 2 / 3, 3 / 4, 5 / 6, 7 / 8],
                    type=float, nargs="+")
    ap.add_argument("--tau_t", default=0.04, type=float)
    ap.add_argument("--tau_s", default=0.1, type=float)
    ap.add_argument("--center_m", default=0.9, type=float)
    ap.add_argument("--ema_m", default=0.996, type=float)
    ap.add_argument("--snr_min", default=-3.0, type=float)
    ap.add_argument("--snr_max", default=24.0, type=float)
    ap.add_argument("--workers", default=10, type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="output_dir/stage1.pth")
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    student = amjscc().to(dev)
    student.train()

    teacher = copy.deepcopy(student).to(dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    head_s = DINOHead(student.num_features_enc).to(dev)
    head_t = copy.deepcopy(head_s).to(dev)
    head_t.eval()
    for p in head_t.parameters():
        p.requires_grad = False

    print(f"num_features_enc={student.num_features_enc} | "
          f"params={sum(p.numel() for p in student.parameters()) / 1e6:.1f}M")

    tf = transforms.Compose([
        transforms.Resize(int(args.img_size * 256 / 224)),
        transforms.RandomCrop(args.img_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    ds = VOCDataset(os.path.join(args.data_path, "VOCdevkit"), image_set="train", transforms=tf)
    print(f"train images = {len(ds)}")
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                         num_workers=args.workers, drop_last=True,
                                         pin_memory=True)

    opt = torch.optim.AdamW(list(student.parameters()) + list(head_s.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    center = torch.zeros(head_s.out_dim, device=dev)

    for ep in range(args.epochs):
        s_loss = s_ent = n = 0.0
        opt.zero_grad(set_to_none=True)
        for it, data in enumerate(loader):
            x = data[0].to(dev, non_blocking=True)
            snr = torch.rand(x.shape[0], 1, device=dev) * (args.snr_max - args.snr_min) + args.snr_min

            with torch.no_grad(), torch.cuda.amp.autocast():
                t_tok, ids_t = encode(teacher, x, 0.0, snr)
                p_t = head_t(t_tok)

            losses = []
            for mr in args.mask_ratios:
                with torch.cuda.amp.autocast():
                    s_tok, ids_s = encode(student, x, mr, snr)
                    p_s = head_s(s_tok)
                    p_t_k = align_teacher(ids_t, ids_s, p_t)
                    losses.append(dino_loss(p_s.float(), p_t_k.float(), center,
                                            args.tau_t, args.tau_s))
            loss = torch.stack(losses).mean() / args.accum_iter

            scaler.scale(loss).backward()

            last = (it + 1) == len(loader)
            if (it + 1) % args.accum_iter == 0 or last:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    list(student.parameters()) + list(head_s.parameters()), 3.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

                with torch.no_grad():
                    center = update_center(center, p_t, args.center_m)
                    ema_update(teacher, student, args.ema_m)
                    ema_update(head_t, head_s, args.ema_m)

            with torch.no_grad():
                lg = F.log_softmax((p_t - center) / args.tau_t, -1)
                s_ent += -(lg.exp() * lg).sum(-1).mean().item()

            s_loss += loss.item() * args.accum_iter
            n += 1
            if (it + 1) % 100 == 0:
                print(f"  [ep {ep} it {it + 1}/{len(loader)}] align={s_loss / n:.4f}")

        sched.step()
        print(f"[ep {ep:3d}] align={s_loss / n:.4f}  teacher_entropy={s_ent / n:.3f}")

        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            torch.save({"model": student.state_dict(), "epoch": ep,
                        "args": vars(args)}, args.out)
            print(f"  saved -> {args.out}")

    print("done.")


if __name__ == "__main__":
    main()
