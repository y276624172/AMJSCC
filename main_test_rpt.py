"""
main_test_snr.py —— 在 main_test.py 基础上修改：
    1. 修 PSNR 的归一化 bug（原来虚高 6.02 dB）
    2. 修 mask_ratio NameError / MAX_SAMPLES 按 batch 计 / heat_tensor 用全局
    3. 加「随机掩码」对照（同一模型、同一 k，只换掩码来源）
    4. 加 Jaccard 的零假设与跨 SNR 稳定性
    5. 输出 PSNR-SNR / 增益 / Jaccard 三张图 + CSV

运行前需要在模型的 selective_masking 里，thr = x_P.topk(...) 之前加两行：
        if getattr(self, "random_mask", False):
            x_P = torch.rand_like(x_P)
否则 selective 与 random 结果完全相同（脚本会检测并告警）。

用法：
    python main_test_snr.py --chkpt_dir output_dir/xxx.pth --dataset VOC \
        --mask_ratio 0.5 --channel_type VOC --modes selective,random
"""

import os
import argparse
import time
import csv
from itertools import combinations

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from util.datasets import VOCDataset
from util.ms_ssim import ms_ssim
from util.CAM import overlay_heatmap
from model import AsymmetricJSCC_swin_blockintx

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ==========================================================================
# 参数
# ==========================================================================
def get_args_parser():
    parser = argparse.ArgumentParser(description="MAE / SemCom evaluation")

    parser.add_argument("--model", default="mae_swin_tiny2base_patch2", type=str)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--mask_ratio", default=0.75, type=float)

    parser.add_argument("--dataset", default="VOC", type=str)
    parser.add_argument("--data_path", default="", type=str)
    parser.add_argument("--chkpt_dir", default="output_dir/VOC/AMJSCC-swin_csi_VOC_AWGN_random_299.pth", type=str)

    parser.add_argument("--channel_type", default="AWGN", type=str)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modes", default="selective,nosnr,nocsi,noboth", type=str,
                        help="逗号分隔：selective / random / fixed")
    parser.add_argument("--snr_list", default="-3,0,6,12,18,24", type=str)
    parser.add_argument("--max_samples", default=200, type=int,
                        help="每个 (mode, snr) 收集多少个样本的掩码用于 Jaccard")
    parser.add_argument("--visible", default=False, action="store_true", help="保存可视化图")
    parser.add_argument("--vis_every", default=50, type=int)
    parser.add_argument("--use_lpips", action="store_true")
    parser.add_argument("--repeats", default=1, type=int,
                        help="每个 (mode, snr) 重复几次（不同信道噪声实现），>1 时输出均值±标准差")
    parser.add_argument("--out", default="results/ablation/nocsi", type=str)
    return parser


def build_dataset(args):
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    if args.dataset == "cityscapes":
        return torchvision.datasets.ImageFolder(os.path.join(args.data_path or "/media/chd1803/F/Datasets/Cityscape/leftImg8bit", "val"), transform=transform)
    if args.dataset == "VOC":
        #transform = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
        root = args.data_path or "/media/chd1803/F/VOCdevkit"
        return VOCDataset(root, image_set="val", transforms=transform)
    if args.dataset == "Kodak":
        return torchvision.datasets.ImageFolder(args.data_path, transform=transform)
    raise ValueError(f"unknown dataset {args.dataset}")


# ==========================================================================
# 模型
# ==========================================================================
def prepare_model(chkpt_dir, arch="mae_swin_tiny2base_patch2"):
    model = getattr(AsymmetricJSCC_swin_blockintx, arch)()
    checkpoint = torch.load(chkpt_dir, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    msg = model.load_state_dict(state, strict=False)
    print(msg)
    return model


# ==========================================================================
# 指标
# ==========================================================================
def compute_psnr(x, y):
    """x, y 都在 [0,1]。

    原版写成 (v + 1) / 2 * 255，但 transform 只有 ToTensor，图像本来就在 [0,1]，
    这等于把所有像素压到 [127.5, 255]，差分被缩小一半 → PSNR 虚高 6.02 dB。
    """
    x = x.clamp(0, 1)
    y = y.clamp(0, 1)
    mse = ((x - y) ** 2).mean(dim=[1, 2, 3])
    return (10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean().item()


def unpatch_mask(model, mask):
    """(B, L) token 掩码 → (B, 3, H, W) 像素掩码（1 = 丢弃）。"""
    m = mask.unsqueeze(-1).repeat(1, 1, 16 ** 2 * 3)
    return model.unpatchify(m).clamp(0, 1)


# ==========================================================================
# Jaccard
# ==========================================================================
def jaccard_set(a, b):
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def pairwise_jaccard(keep_sets):
    if len(keep_sets) < 2:
        return np.array([np.nan])
    vals = [jaccard_set(keep_sets[i], keep_sets[j])
            for i, j in combinations(range(len(keep_sets)), 2)]
    return np.array(vals)


def jaccard_null(k, L):
    """两个独立随机掩码（各保留 k 个）的期望 Jaccard。"""
    return k / (2.0 * L - k)


# ==========================================================================
# 可视化
# ==========================================================================
def _to_tensor(t, H, W):
    """统一成 (B,3,H,W)、值域 [0,1] 的 CPU 张量。"""
    if isinstance(t, np.ndarray):
        t = torch.from_numpy(t)
        if t.shape[-1] == 3:                     # (B,H,W,3) -> (B,3,H,W)
            t = t.permute(0, 3, 1, 2)
        t = t.float() / 255.0 if t.max() > 1.5 else t.float()
    t = t.detach().float().cpu()
    if t.dim() == 3:
        t = t.unsqueeze(0)
    if t.shape[1] == 1:
        t = t.repeat(1, 3, 1, 1)
    if t.shape[-2:] != (H, W):
        t = F.interpolate(t, size=(H, W), mode="nearest")
    return t.clamp(0, 1)


def visualize(x, y, mask_pixel, heat, i, args, snr_value):
    """四联图：原图 | 热力图 | 重建拼接 | 纯重建。

    统一 clamp 到 [0,1] 且用 normalize=False —— 原来的 normalize=True 会按
    整张 grid 的全局最大最小值缩放，四个面板之间不可比，而且遇到 NaN 时会
    直接抛错导致图片存不下来。整段包在 try 里，画图失败不影响主实验。
    """
    try:
        B, _, H, W = x.shape
        x_ = _to_tensor(x, H, W)
        y_ = _to_tensor(y, H, W)
        m_ = _to_tensor(mask_pixel, H, W)
        h_ = _to_tensor(heat, H, W)

        # 标准的重建拼接：保留区用原图，丢弃区用重建
        paste = x_ * (1 - m_) + y_ * m_
        pic = torch.cat([x_, h_, paste, y_], dim=0)

        d = os.path.join(args.out, args.dataset, args.channel_type, "visual",
                         f"mr{args.mask_ratio:.2f}_snr{snr_value:+.0f}")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"vis_{i:04d}.png")
        torchvision.utils.save_image(pic, path, nrow=B, padding=2, normalize=False)
        #print(f"[vis] {path}")
    except Exception as e:
        print(f"[vis] 跳过（{type(e).__name__}: {e}）")


# ==========================================================================
# 单次评测（一次遍历验证集）
# ==========================================================================
@torch.no_grad()
def _run_one(model, loader, args, device, snr_value, seed_base, lpips_fn):
    psnr_l, ssim_l, lpips_l, margin_l, ratio_l = [], [], [], [], []
    ks = []

    for i, data in enumerate(loader):
        x = data[0].to(device, non_blocking=True).float()
        # 种子 = seed_base + batch：同一次 repeat 内，不同 mode / SNR 用同一组噪声
        torch.manual_seed(seed_base + i)
        snr = torch.ones(x.shape[0], 1, device=device) * snr_value

        _, y, mask, attn = model(x, snr, mask_ratio=args.mask_ratio, channel_type=args.channel_type)

        if getattr(model, "last_margin", None) is not None:
            margin_l.append(model.last_margin.item())
            ratio_l.append(model.last_ratio.item())

        if len(ks) < args.max_samples:
            mb = mask.reshape(mask.shape[0], -1)
            for b in range(mb.shape[0]):
                if len(ks) >= args.max_samples:
                    break
                ks.append(set((mb[b] == 0).nonzero(as_tuple=True)[0].cpu().tolist()))

        y_img = model.unpatchify(y)
        mask_pix = unpatch_mask(model, mask)

        psnr_l.append(compute_psnr(x, y_img))
        ssim_l.append(float(ms_ssim(x, y_img)))
        if lpips_fn is not None:
            lpips_l.append(1.0 - lpips_fn(x, y_img, normalize=True).mean().item())

        if args.visible and i % args.vis_every == 0:
            heat = overlay_heatmap(x, attn, grid_hw=(14, 14), has_cls=False,
                                   alpha=0.5, colormap="jet")
            visualize(x, y_img, mask_pix, heat, i, args, snr_value)

    j = pairwise_jaccard(ks)
    return dict(
        psnr=float(np.mean(psnr_l)),
        ssim=float(np.mean(ssim_l)),
        lpips=float(np.mean(lpips_l)) if lpips_l else float("nan"),
        margin=float(np.mean(margin_l)) if margin_l else float("nan"),
        ratio=float(np.mean(ratio_l)) if ratio_l else float("nan"),
        jac=float(np.nanmean(j)),
    ), ks


# ==========================================================================
# 策略消融（纯推理，不改任何训练权重，也不需要重训）
#   nopolicy : 把策略网络最后一层清零 → x_P = attn_score
# 模型侧没有为消融加任何东西，这里只动最后一层 Linear 的数值。
# ==========================================================================
_POLICY_BACKUP = None


def _snapshot(model):
    global _POLICY_BACKUP
    if _POLICY_BACKUP is not None:
        return
    last = model.policy_network[-1]
    _POLICY_BACKUP = (last.weight.detach().clone(),
                      None if last.bias is None else last.bias.detach().clone())


def policy_on(model):
    global _POLICY_BACKUP
    if _POLICY_BACKUP is None:
        return
    last = model.policy_network[-1]
    w, b = _POLICY_BACKUP
    last.weight.data.copy_(w)
    if last.bias is not None and b is not None:
        last.bias.data.copy_(b)


def policy_off(model):
    _snapshot(model)
    last = model.policy_network[-1]
    last.weight.data.zero_()
    if last.bias is not None:
        last.bias.data.zero_()


# ==========================================================================
@torch.no_grad()
def main():
    args = get_args_parser().parse_args()
    save_dir = os.path.join(args.out, f"{args.dataset}/{args.channel_type}/{args.mask_ratio}")
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    dataset_test = build_dataset(args)
    loader = torch.utils.data.DataLoader(
        dataset_test, batch_size=args.batch_size, shuffle=False,
        num_workers=10, pin_memory=True, drop_last=True)

    model = prepare_model(args.chkpt_dir, args.model).to(device)
    model.eval()
    print("Model loaded.")

    print(f"# test batches = {len(loader)}, mask_ratio = {args.mask_ratio:.2f}, "
          f"channel = {args.channel_type}")

    lpips_fn = None
    if args.use_lpips:
        import lpips
        lpips_fn = lpips.LPIPS(net="vgg", verbose=True).eval().to(device)
        for p in lpips_fn.parameters():
            p.requires_grad = False

    snr_list = [float(s) for s in args.snr_list.split(",")]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # (mode, snr) -> 聚合后的指标
    records = {}
    # (mode, snr) -> [ [set(keep idx), ...] per repeat ]，按图像顺序
    keep_sets = {}

    for mode in modes:
        # 策略消融：纯推理，不改权重
        if mode == "nopolicy":
            policy_off(model)
        else:
            policy_on(model)
        model.random_mask = (mode == "random")
        model.fixed_mask = (mode == "fixed")
        model.disable_snr_fusion(mode == "nosnr")
        model.no_csi_info = (mode == "nocsi")
        if mode == "noboth":
            model.disable_snr_fusion(True)
            model.no_csi_info = True

        for snr_value in snr_list:
            t0 = time.time()
            runs, sets_per_rep = [], []
            for rep in range(args.repeats):
                r, ks = _run_one(model, loader, args, device, snr_value,
                                 1234 + 1000 * rep, lpips_fn)
                runs.append(r)
                sets_per_rep.append(ks)

            def agg(key):
                v = [r[key] for r in runs]
                return (float(np.mean(v)),
                        float(np.std(v)) if len(v) > 1 else 0.0)

            rec = {}
            for k in ("psnr", "ssim", "lpips", "margin", "ratio", "jac"):
                rec[f"{k}_mean"], rec[f"{k}_std"] = agg(k)
            rec["jac_null"] = jaccard_null(int(196 * (1 - args.mask_ratio)), 196)
            rec["repeats"] = args.repeats
            records[(mode, snr_value)] = rec
            keep_sets[(mode, snr_value)] = sets_per_rep

            print(f"[{mode:9s} | {snr_value:5.1f} dB] "
                  f"PSNR={rec['psnr_mean']:.3f}±{rec['psnr_std']:.3f}  "
                  f"SSIM={rec['ssim_mean']:.4f}  margin={rec['margin_mean']:.4f}  "
                  f"J={rec['jac_mean']:.3f} (null={rec['jac_null']:.3f})  "
                  f"{time.time() - t0:.1f}s")

    # ---------------- 同图像跨 SNR 的 Jaccard ----------------
    print("\n=== 跨 SNR Jaccard（同一图像，不同信道）===")
    print(f"{'mode':>10} | {'SNR pair':>14} | {'mean':>7} | {'std':>7} | {'改变':>6}")
    print("-" * 58)

    cross_rows = []
    for mode in modes:
        for s1, s2 in combinations(snr_list, 2):
            per = []
            for a, b in zip(keep_sets[(mode, s1)], keep_sets[(mode, s2)]):
                n = min(len(a), len(b))
                per.extend(jaccard_set(a[i], b[i]) for i in range(n))
            if not per:
                continue
            per = np.array(per)
            jm, js = float(per.mean()), float(per.std())
            cross_rows.append(dict(mode=mode, snr_a=s1, snr_b=s2,
                                   delta_snr=abs(s2 - s1), jaccard_mean=jm,
                                   jaccard_std=js,
                                   changed_frac=(1 - jm) / (1 + jm)))
            if abs(s1 - s2) >= 6:      # 只打印间隔够大的，避免刷屏
                print(f"{mode:>10} | {s1:5.0f} vs {s2:5.0f} | {jm:7.4f} | "
                      f"{js:7.4f} | {(1 - jm) / (1 + jm):6.2%}")

    if cross_rows:
        p = os.path.join(save_dir, f"jaccard_cross_snr_{args.mask_ratio}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cross_rows[0].keys()))
            w.writeheader()
            for r in cross_rows:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                            for k, v in r.items()})
        print(f"[out] {p}")

    # ---------------- 策略消融：掩码改了多少、换来多少 ----------------
    if "selective" in modes and "nopolicy" in modes:
        print("\n=== 策略消融（同一图像，成对比较）===")
        print(f"{'对比':>24} | {'SNR':>6} | {'Jaccard':>7} | {'换掉比例':>8} | {'ΔPSNR':>7}")
        print("-" * 68)
        for s in snr_list:
            per = []
            for a, b in zip(keep_sets[("selective", s)], keep_sets[("nopolicy", s)]):
                n = min(len(a), len(b))
                per.extend(jaccard_set(a[i], b[i]) for i in range(n))
            if not per:
                continue
            j = float(np.mean(per))
            d = records[("selective", s)]["psnr_mean"] - records[("nopolicy", s)]["psnr_mean"]
            print(f"{'selective vs nopolicy':>24} | {s:6.1f} | {j:7.4f} | "
                  f"{1 - j:8.2%} | {d:+7.3f}")

    # ---------------- 自检 ----------------
    if "selective" in modes and "random" in modes:
        same = all(abs(records[("selective", s)]["psnr_mean"]
                       - records[("random", s)]["psnr_mean"]) < 1e-9
                   for s in snr_list)
        if same:
            print("\n[警告] selective 与 random 完全一致 →"
                  "模型里 random_mask 那两行没加上。")

    # ---------------- 存 CSV ----------------
    csv_path = os.path.join(save_dir, f"results_{args.mask_ratio}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        keys = list(records[list(records.keys())[0]].keys())
        w = csv.writer(f)
        w.writerow(["mode", "snr"] + keys)
        for (mode, snr), r in records.items():
            w.writerow([mode, snr] + [f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]
                                      for k in keys])
    print(f"\n[out] {csv_path}")

    # ---------------- 作图 ----------------
    policy_on(model)          # 确保恢复
    get = lambda m, k: [records[(m, s)][k] for s in snr_list if (m, s) in records]
    STYLE = {"selective": ("#c0392b", "-", "o"),
             "random": ("#2c3e50", "--", "s"),
             "nopolicy": ("#16a085", ":", "^")}
    sty = lambda m: STYLE.get(m, ("#7f8c8d", "-.", "d"))
    has_err = args.repeats > 1

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for m in modes:
        c, ls, mk = sty(m)
        if has_err:
            ax.errorbar(snr_list, get(m, "psnr_mean"), yerr=get(m, "psnr_std"),
                        fmt=mk + ls, color=c, label=m, capsize=3, lw=1.4, ms=5)
        else:
            ax.plot(snr_list, get(m, "psnr_mean"), mk + ls, color=c, label=m)
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("PSNR (dB)")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(save_dir, f"psnr_vs_snr_{args.mask_ratio}.png"), dpi=220)
    plt.close(fig)

    refs = [r for r in ("random", "nopolicy") if r in modes]
    if "selective" in modes and refs:
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        ax.axhline(0, color="gray", lw=0.8)
        for r in refs:
            g = [a - b for a, b in zip(get("selective", "psnr_mean"),
                                       get(r, "psnr_mean"))]
            if has_err:
                # 两路独立，误差按平方和相加
                e = [float(np.hypot(a, b)) for a, b in
                     zip(get("selective", "psnr_std"), get(r, "psnr_std"))]
                ax.errorbar(snr_list, g, yerr=e, fmt="o-", capsize=3, lw=1.4,
                            label=f"selective − {r}")
            else:
                ax.plot(snr_list, g, "o-", label=f"selective − {r}")
        ax.set_xlabel("SNR (dB)"); ax.set_ylabel("ΔPSNR [dB]")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(save_dir, f"gain_vs_snr_{args.mask_ratio}.png"), dpi=220)
        plt.close(fig)
        print(f"[out] {save_dir}/gain_vs_snr.png")

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for m in modes:
        c, ls, mk = sty(m)
        ax.plot(snr_list, get(m, "jac_mean"), mk + ls, color=c, label=f"{m}")
    ax.axhline(jaccard_null(int(196 * (1 - args.mask_ratio)), 196),
               color="gray", lw=0.9, ls=":", label="随机零假设")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Jaccard（不同图像之间）")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(save_dir, f"jaccard_vs_snr_{args.mask_ratio}.png"), dpi=220)
    plt.close(fig)

    # ---- 跨 SNR Jaccard 曲线（有数据才画）----
    if cross_rows:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for m in modes:
            pts = sorted([r for r in cross_rows if r["mode"] == m],
                         key=lambda r: r["delta_snr"])
            if not pts:
                continue
            c, ls, mk = sty(m)
            ax.plot([r["delta_snr"] for r in pts],
                    [r["jaccard_mean"] for r in pts], mk + ls, color=c, label=m)
        ax.axhline(1.0, color="gray", lw=0.8, ls="--", label="完全不看信道")
        ax.axhline(jaccard_null(int(196 * (1 - args.mask_ratio)), 196),
                   color="gray", lw=0.8, ls=":", label="完全由信道决定")
        ax.set_xlabel("ΔSNR (dB)"); ax.set_ylabel("Jaccard（同一图像）")
        ax.set_ylim(0, 1.02); ax.grid(alpha=0.25); ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"jaccard_cross_snr_{args.mask_ratio}.png"), dpi=220)
        plt.close(fig)
        print(f"[out] {save_dir}/jaccard_cross_snr_{args.mask_ratio}.png")

    print(f"[out] {save_dir}/psnr_vs_snr_{args.mask_ratio}.png, jaccard_vs_snr_{args.mask_ratio}.png")


if __name__ == "__main__":
    main()
