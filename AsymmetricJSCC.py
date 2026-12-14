"""
AsymmetricJSCC —— 「两个 block 并入主干，传输 block2 输出」版本

--------------------------------------------------------------------------
数据流
--------------------------------------------------------------------------

    x ──► selective_block_1 ──► x_ ──► selective_block_2 ──► x_tx
     │                                                        │
     │                                                        ├──► gather(ids_keep) ──► 信道 ──► 解码器 ──► loss
     │                                                        │      （重建损失训练主干 + 两个 block）
     │                                                        │
     │                                                        └──► attn_self / attn_cross
     │                                                                  │
     │                                                             attn_score ──[detach]──► policy ──► delta
     │                                                                  │
     └────────────────────────────────────────────────────────  x_P = attn_score + tanh(delta) + pos_bias

关键点：
  1. block1 的输入 **不能** detach，否则 x → loss 的通路在起点断开，
     主干和两个 block 都收不到梯度（loss 仍会降，但编码器冻在初始化）。
  2. 传输的是 x_tx（block2 的输出），不是原始的 x。
  3. STE 的梯度乘子也必须是 x_tx（不是 x），否则梯度方向是错的。
  4. attn_score 上的 detach 现在只切断"选择目标 → 打分器"这一路；
     block 的权重仍然被重建损失训练，所以注意力本身会随训练变化。
     这是"特征精炼"和"分数绝对稳定"之间的固有取舍。

两个开关：
  detach_score_after  : 从第 N 个 epoch 起切断 attn_score 的梯度（默认 0 = 全程切断）
      0    → 两个 block 只由重建损失训练，打分器不再收到任何选择目标梯度（推荐）
      10   → 前 10 epoch 允许选择目标也参与训练两个 block
      None → 不切断（等价于旧的联合训练）
  freeze_blocks_after : 从第 N 个 epoch 起把 block1/2 的权重完全冻结（默认 None）
      None  → block 随重建任务持续精炼，attn_score 会随特征慢漂
      10    → 第 10 epoch 后彻底固定，分数绝对稳定，但特征不再变
"""

from functools import partial
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from model.swin_transformer import PatchEmbed, BasicLayer, PatchMerging
from model.vision_transformer import Block, selective_Block, SinusoidalSNRTokenBuilder
from model import Channel
from util.pos_embed import get_2d_sincos_pos_embed


def corr_loss(x_p, s, eps=1e-6):
    """x_p 与重要性目标 s 的排序一致性（越接近 0 越好）。

    s 只提供"顺序"，先转成名次：梯度幅值跨 token 可能差几个数量级，
    直接做 Pearson 会被少数极端值主导。s 是 detach 的，转秩不损失梯度。
    """
    L = s.shape[1]
    order = s.argsort(dim=1)
    ar = torch.arange(L, device=s.device, dtype=torch.float32)
    ar = ar.unsqueeze(0).expand_as(order)
    rk = torch.zeros_like(ar).scatter_(1, order, ar)          # 名次 0..L-1
    b = rk - rk.mean(dim=1, keepdim=True)

    a = x_p - x_p.mean(dim=1, keepdim=True)
    denom = (a.norm(dim=1) * b.norm(dim=1)).clamp_min(eps)
    return 1.0 - ((a * b).sum(dim=1) / denom).mean()          # 1 - 余弦相似度


class AsymmetricJSCC(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024, depth=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 decoder_embed_dim=512, decoder_depth=12, decoder_num_heads=12, window_size=7,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True, norm_pix_loss=False, use_side_csi=False,
                 use_score_loss=False, score_lambda=0.05):
        super(AsymmetricJSCC, self).__init__()
        self.num_layers_enc = len(depth)
        self.embed_dim = embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features_enc = int(embed_dim * 2 ** (self.num_layers_enc - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.pos_drop = nn.Dropout(p=drop_rate)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.csi_embed_enc = SinusoidalSNRTokenBuilder(dim=embed_dim * 8, M=4, in_dim=5 if use_side_csi else 1)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches // 64, embed_dim * 8))
        trunc_normal_(self.pos_embed, std=.02)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depth))]  # stochastic depth decay rule

        self.encoder_blocks = nn.ModuleList()
        for i_layer in range(self.num_layers_enc):
            enc_layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depth[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, qk_scale=qk_scale,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depth[:i_layer]):sum(depth[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers_enc - 1) else None)
            self.encoder_blocks.append(enc_layer)

        # 这两个 block 现在属于主干（传输路径），不再是纯打分器
        self.selective_block_1 = Block(embed_dim * 8,  num_heads[1], mlp_ratio, qkv_bias=True, qk_scale=None,
                                       norm_layer=norm_layer)
        self.selective_block_2 = selective_Block(embed_dim * 8,  num_heads[1], mlp_ratio, qkv_bias=True, qk_scale=None,
                                                 norm_layer=norm_layer)
        #self.pos_bias = nn.Parameter(torch.randn(1, num_patches // 64) * 0.01)
        D_IN = num_patches // 64 + 1 + 3 * (num_patches // 64)  # 197 + 588 = 785
        Policynetwork = [nn.Linear(D_IN, 196), nn.ReLU(True), nn.LayerNorm(196),
                         nn.Linear(196, 48), nn.ReLU(True), nn.LayerNorm(48),
                         nn.Linear(48, num_patches // 64)]
        self.policy_network = nn.Sequential(*Policynetwork)
        self.delta_logit = nn.Parameter(torch.tensor(-4.0))
        self.norm_slc = norm_layer(self.num_features_enc)
        self.norm = norm_layer(self.num_features_enc)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # MAE decoder specifics
        self.csi_embed_dec = SinusoidalSNRTokenBuilder(dim=decoder_embed_dim, M=1)
        self.decoder_embed = nn.Linear(embed_dim * 8, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches // 64 + 1, decoder_embed_dim)*0.02)
        trunc_normal_(self.decoder_pos_embed, std=.02)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, (patch_size * 8) ** 2 * in_chans, bias=True)
        cls_head = [nn.LayerNorm(decoder_embed_dim), nn.Linear(decoder_embed_dim, 20)]
        self.cls_head = nn.Sequential(*cls_head)
        # --------------------------------------------------------------------------

        self.pos_drop = nn.Dropout(p=drop_rate)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.norm_pix_loss = norm_pix_loss
        self.use_side_csi = use_side_csi

        # ----------------------------------------------------------------------
        # 开关与日志
        # ----------------------------------------------------------------------
        self.use_score_loss = use_score_loss
        self.score_lambda = score_lambda
        self.random_mask = False                         # 测试脚本切换随机掩码基线用（非参数，不进 state_dict）
        self.fixed_mask = False
        self.no_csi_info = False
        self._grad_cache = None
        self._last_s = None
        self.last_corr = None
        self.last_margin = None
        self.last_ratio = None
        # ----------------------------------------------------------------------

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int((self.patch_embed.num_patches // 64)**.5), cls_token=False, snr_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int((self.patch_embed.num_patches // 64)**.5), cls_token=False, snr_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        self.apply(self._init_weights)

        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        torch.nn.init.normal_(self.mask_token, std=.02)

        for layer in self.policy_network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        # 最后一层零初始化：delta 从 0 起步，x_P 起初严格等于 attn_score + pos_bias
        nn.init.zeros_(self.policy_network[-1].weight)
        nn.init.zeros_(self.policy_network[-1].bias)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.no_grad()
    def _capture_grad(self, grad):
        self._grad_cache = grad.detach().clone()

    def set_blocks_frozen(self, flag=True):
        """彻底冻结 / 解冻两个 block（权重不再更新）。"""
        for blk in (self.selective_block_1, self.selective_block_2, self.csi_embed_enc):
            for p in blk.parameters():
                p.requires_grad_(not flag)

    def patchify(self, imgs):
        p = PatchEmbed(224, 16, 3, 768).patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def unpatchify(self, x):
        p = PatchEmbed(224, 16, 3, 768).patch_size[0]
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, h * p))
        return imgs

    def disable_snr_fusion(self, flag=True):
        for m in self.modules():
            if m.__class__.__name__ == "Mlp":
                m.no_snr = flag

    def random_masking(self, x, mask_ratio, snr):
        N, L, D = x.shape
        len_keep = int(L  * (1 - mask_ratio))

        x = self.selective_block_1(x, snr, return_attn=False)
        snr_token = self.csi_embed_enc(snr)
        x_ = self.selective_block_2(x, snr_token, snr, return_attn=False)

        noise = torch.rand(N, L, device=x.device)

        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x_, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def fixed_masking(self, x, mask_ratio, snr):
        N, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))

        x = self.selective_block_1(x, snr)
        snr_token = self.csi_embed_enc(snr)
        x_ = self.selective_block_2(x, snr_token, snr)

        idx = torch.arange(L).repeat(N, 1)
        idx = idx.cuda()
        ids_shuffle = torch.argsort(idx, dim=1, descending=False)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x_, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def selective_masking(self, x, mask_ratio, snr, epoch=0):
        B, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))

        # 掩码错配
        #snr_fake = torch.ones(x.shape[0], 1, device=x.device) * 0
        #snr= 2 * (snr_fake - (-3)) / (24 - (-3)) - 1

        # ==================================================================
        # 主干路径：x 不 detach。两个 block 的输出就是传输特征。
        # 这里如果不小心写成 x.detach()，x → loss 的通路会在起点断开，
        # 主干与两个 block 全部收不到梯度（且不会报错）。
        # ==================================================================
        x_, attn_self = self.selective_block_1(x, snr, return_attn=True)
        cs = attn_self.mean(dim=1).sum(dim=-2)  # (B, N)
        s_n = (cs - cs.mean(-1, keepdim=True)) / cs.std(-1, keepdim=True).clamp(min=1e-5)

        if getattr(self, "use_side_csi", False):
            topv = torch.topk(s_n, max(1, min(len_keep, s_n.shape[1])), dim=-1).values
            side = torch.cat([snr,  # (B,1) 上下文
                              s_n.mean(-1, keepdim=True),
                              s_n.std(-1, keepdim=True),
                              topv.mean(-1, keepdim=True),
                              torch.full_like(snr, 1.0 - mask_ratio)], dim=-1)  # (B,5)
        else:
            side = snr

        if self.no_csi_info:
            snr_token = self.csi_embed_enc(torch.zeros_like(side))  # 固定 12 dB
        else:
            snr_token = self.csi_embed_enc(side)

        x_tx, attn_cross = self.selective_block_2(x_, snr_token, snr, return_attn=True)
        x_tx = self.norm_slc(x_tx)

        # ---- 打分：从注意力里读，不额外加参数 ----
        attn_score = s_n.detach()

        m = attn_score.view(B, 1, 14, 14)
        local_mean = F.avg_pool2d(m, 3, 1, 1).view(B, -1)
        local_max = F.max_pool2d(m, 3, 1, 1).view(B, -1)
        xt = x_tx.detach().transpose(1, 2).reshape(B, D, 14, 14)
        contrast = (xt - F.avg_pool2d(xt, 3, 1, 1)).pow(2).mean(dim=1).sqrt().view(B, -1)
        contrast = contrast / (contrast.mean(dim=1, keepdim=True) + 1e-6)  # 归一到 ~1 量级

        delta = self.policy_network(torch.cat((snr, attn_score, local_mean, local_max, contrast), dim=-1))
        s = 1.0 + 3.0 * torch.sigmoid(self.delta_logit)
        #delta = self.policy_network(torch.cat((snr, attn_score), dim=-1))
        x_P = attn_score + s * torch.tanh(delta)


        # 随机掩码基线：仅测试时打开，训练时保持 False
        if self.random_mask:
            x_P = torch.rand_like(x_P)
        if self.fixed_mask:
            sel = torch.arange(L, device=x.device)[:len_keep]  # 前 k 个，栅格序
            x_P = torch.zeros_like(x_P).scatter_(1, sel.unsqueeze(0).expand(B, -1), 1.0)
            #g = torch.Generator(device="cpu").manual_seed(0)
            #sel = torch.randperm(L, generator=g)[:len_keep].to(x.device)
            #x_P = torch.zeros_like(x_P).scatter_(1, sel.unsqueeze(0).expand(B, -1), 1.0)

        thr = x_P.topk(len_keep, dim=1).values[:, -1:]
        soft = torch.sigmoid((x_P - thr) / 0.3)

        ids_shuffle = torch.argsort(x_P, dim=1, descending=True)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        hard = torch.zeros_like(x_P).scatter_(1, ids_keep, 1.0)

        # 传输的是 x_tx（block2 的输出），不是 x
        x_masked = torch.gather(x_tx, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = 1.0 - hard
        # STE 的梯度乘子也必须是 x_tx，否则梯度方向与"实际传了什么"不一致
        x_soft = x_tx.detach() * soft.unsqueeze(-1)

        # ---- 掩码稳定性指标（只记录，不参与训练）----
        with torch.no_grad():
            k6 = min(len_keep + 6, L)
            if len_keep >= 6 and k6 > len_keep + 5:
                srt = x_P.topk(k6, dim=1).values
                gap = srt[:, len_keep - 1] - srt[:, len_keep]
                local = (srt[:, len_keep - 6] - srt[:, len_keep + 5]) / 10.0
                self.last_ratio = (gap / local.clamp_min(1e-8)).mean()
                self.last_margin = (gap / (x_P.std(dim=1) + 1e-8)).mean()

        return x_masked, mask, ids_restore, x_P-thr.detach(), x_soft, x_tx

    def forward_encoder(self, x, mask_ratio, snr, epoch):
        x = self.patch_embed(x)

        for blk in self.encoder_blocks:
            x = blk(x, snr)
        x = self.norm(x)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        x_masked, mask, ids_restore, attn, x_soft, x_tx = self.selective_masking(x, mask_ratio, snr, epoch)
        # 注意：供 corr 目标使用的"真特征"必须是实际传输的那个 x_tx
        x_full = x_tx
        x = x_masked.flatten(start_dim=1)

        return x, mask, ids_restore, attn, x_soft, x_full

    def forward_decoder(self, x, ids_restore, snr, x_soft=None, x_full=None):
        B, L = x.shape
        x = x.view(B, L // 384, 384)
        x = self.decoder_embed(x)

        if self.no_csi_info:
            snr_tokens = self.csi_embed_dec(torch.zeros_like(snr))  # 固定 12 dB
        else:
            snr_tokens = self.csi_embed_dec(snr)

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2]))

        # ---------------- 可选：稠密重要性目标 ----------------
        self._last_s = None
        if self.training and self.use_score_loss:
            if x_.requires_grad:
                x_.register_hook(self._capture_grad)
            if x_full is not None and self._grad_cache is not None:
                with torch.no_grad():
                    x_proj = self.decoder_embed(x_full)
                if self._grad_cache.shape == x_proj.shape:
                    self._last_s = -(self._grad_cache * (x_proj - self.mask_token)).sum(-1)
        # ------------------------------------------------------

        if self.training:
            inj = torch.nn.functional.linear(x_soft, self.decoder_embed.weight.detach())
            x_ = x_ + (inj - inj.detach())
        x = torch.cat([snr_tokens, x_], dim=1)

        x = x + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            x = blk(x, snr)
        x = self.decoder_norm(x)

        x = self.decoder_pred(x)

        x = x[:, 1:, :]

        return x

    def forward_loss(self, imgs, pred, mask):
        target = self.patchify(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6)**.5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)

        N, L = loss.shape
        loss_patch = (loss * mask).sum() / mask.sum()
        loss_vis = (loss * (1 - mask)).sum() / (1 - mask).sum()

        return loss_patch + 0.2 * loss_vis

    def forward(self, imgs, snr, mask_ratio, channel_type, epoch=100):
        snr_norm = 2 * (snr - (-3)) / (24 - (-3)) - 1
        # 完全错配
        #snr_fake = torch.ones(imgs.shape[0], 1, device=imgs.device) * 0
        #snr_norm = 2 * (snr_fake - (-3)) / (24 - (-3)) - 1
        latent, mask, ids_restore, attn, x_soft, x_full = self.forward_encoder(imgs, mask_ratio, snr_norm, epoch)
        latent_ = Channel.Channel(latent, snr, channel_type)
        pred = self.forward_decoder(latent_, ids_restore, snr_norm, x_soft, x_full)
        loss = self.forward_loss(imgs, pred, mask)

        if self.training and self.use_score_loss and self._last_s is not None:
            l_score = corr_loss(attn, self._last_s)
            self.last_corr = (1.0 - l_score).detach()
            loss = loss + self.score_lambda * l_score

        return loss, pred, mask, attn


def mae_swin_tiny2base_patch2_dec768d12b(**kwargs):
    model = AsymmetricJSCC(
        patch_size=2, embed_dim=48, depth=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        decoder_embed_dim=768, decoder_depth=12, decoder_num_heads=12,
        window_size=7, drop_path_rate=0.2, mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs)
    return model

def mae_swin_base2base_patch2_dec768d12b(**kwargs):
    model = AsymmetricJSCC(
        patch_size=2, embed_dim=96, depth=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        decoder_embed_dim=768, decoder_depth=12, decoder_num_heads=12,
        window_size=7, drop_path_rate=0.2, mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs)
    return model

# set recommended archs
mae_swin_tiny2base_patch2 = mae_swin_tiny2base_patch2_dec768d12b
mae_swin_base2base_patch2 = mae_swin_base2base_patch2_dec768d12b
