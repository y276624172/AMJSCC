# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import math
import sys
from typing import Iterable
import torch

from model.SSIM_loss import SSIMLoss
import util.misc as misc
import util.lr_sched as lr_sched



def train_one_epoch(model: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    log_writer=None,
                    args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 100

    accum_iter = args.accum_iter

    SSIM = SSIMLoss(window_size=7, channels=3, reduction='mean').to(device)

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, _) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        samples = samples.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            snr_train = (torch.rand(samples.shape[0], 1, device=device) * 27 - 3) #[Batch_size, 1]
            if args.random_mask_ratio:
                mask_ratio_candidates = torch.tensor([0.33, 0.5, 0.66, 0.75, 0.83, 0.875])
                idx = torch.randint(0, len(mask_ratio_candidates), (1, ))
                mask_ratio = mask_ratio_candidates[idx.item()]
            else:
                mask_ratio = args.mask_ratio
            loss_rec, y, _, _  = model(samples, mask_ratio=mask_ratio, channel_type=args.channel_type, snr=snr_train, epoch=epoch)
            #loss = loss_rec
            y = model.unpatchify(y)
            loss_ssim = SSIM(samples, y)
            if epoch<100:
                loss = loss_rec
            elif epoch<200:
                loss = loss_rec + 0.1 * loss_ssim
            else:
                loss = loss_rec + 0.2 *loss_ssim

        loss_value = loss.item()
        loss_rec_value = loss_rec.item()
        loss_ssim_value = loss_ssim.item()
        mask_ratio_value = mask_ratio
        #avg_cr_value = avg_cr.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, parameters=model.parameters(),
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        metric_logger.update(loss_rec=loss_rec_value)
        metric_logger.update(loss_ssim=loss_ssim_value)
        metric_logger.update(mask_ratio=mask_ratio_value)
        #metric_logger.update(CR=avg_cr_value)

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', lr, epoch_1000x)

    print(f"delta_scale={1 + 3 * torch.sigmoid(model.delta_logit).item():.2f}")
    '''s_crossattn = model.selective_block_2.attn.pop_stats()
    s_corss = model.selective_block_2.pop_stats()
    s_self = model.selective_block_1.pop_stats()
    print(f"[Epoch {epoch}]\n"
          f"Cross attn: "
          f"q_std={s_crossattn['q_std']:.6f}, "
          f"qk_std={s_crossattn['qk_std']:.6f}, "
          f"attn_max_std={s_crossattn['attn_max_std']:.6f}, "
          f"attn_conc_std={s_crossattn['attn_conc_std']:.6f}.\n"
          f"Cross block: "
          f"x_in={s_corss['x_in_std']:.4f}, "
          f"y={s_corss['y_std']:.4f}, "
          f"y/x={s_corss['y_x_ratio']:.4f}, "
          f"x_mid={s_corss['x_mid_std']:.4f}, "
          f"x_out={s_corss['x_out_std']:.4f}.\n"
          f"Self block: "
          f"x_in={s_self['x_in_std']:.4f}, "
          f"y={s_self['y_std']:.4f}, "
          f"y/x={s_self['y_x_ratio']:.4f}, "
          f"x_mid={s_self['x_mid_std']:.4f}, "
          f"x_out={s_self['x_out_std']:.4f}.")'''

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}