"""AMJSCC: asymmetric masked autoencoder-based deep joint source-channel coding.

The encoder consists of four Swin Transformer stages followed by two ViT
blocks. The selective masking module ranks the patches by an attention-based
score and keeps the top-k patches for transmission. The decoder is a ViT-Base
model. Training of the policy network uses the soft-mask straight-through
estimator described in Section IV-B of the paper.
"""

from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

from model.blocks import (PatchEmbed, BasicLayer, PatchMerging,
                          Block, selective_Block, SinusoidalSNRTokenBuilder,
                          get_2d_sincos_pos_embed)
from model.channel import Channel


class AMJSCC(nn.Module):

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024,
                 depth=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 decoder_embed_dim=512, decoder_depth=12, decoder_num_heads=12,
                 window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, norm_pix_loss=False):
        super().__init__()
        self.num_layers_enc = len(depth)
        self.embed_dim = embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.num_features_enc = int(embed_dim * 2 ** (self.num_layers_enc - 1))
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        self.patchify_size = img_size // int((num_patches // 64) ** 0.5)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # ------------------------------------------------------------------
        # Encoder
        # ------------------------------------------------------------------
        self.csi_embed_enc = SinusoidalSNRTokenBuilder(dim=embed_dim * 8, M=4)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches // 64, embed_dim * 8))
        trunc_normal_(self.pos_embed, std=.02)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depth))]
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

        self.selective_block_1 = Block(embed_dim * 8, num_heads[1], mlp_ratio, qkv_bias=True, qk_scale=None,
                                       norm_layer=norm_layer)
        self.selective_block_2 = selective_Block(embed_dim * 8, num_heads[1], mlp_ratio, qkv_bias=True, qk_scale=None,
                                                 norm_layer=norm_layer)

        # policy network: [snr, attn_score, local_mean, local_max, contrast] -> score correction
        d_in = (num_patches // 64) + 1 + 3 * (num_patches // 64)
        policy = [nn.Linear(d_in, 196), nn.ReLU(True), nn.LayerNorm(196),
                  nn.Linear(196, 48), nn.ReLU(True), nn.LayerNorm(48),
                  nn.Linear(48, num_patches // 64)]
        self.policy_network = nn.Sequential(*policy)
        self.delta_logit = nn.Parameter(torch.tensor(-4.0))
        self.norm_slc = norm_layer(self.num_features_enc)
        self.norm = norm_layer(self.num_features_enc)

        # ------------------------------------------------------------------
        # Decoder
        # ------------------------------------------------------------------
        self.csi_embed_dec = SinusoidalSNRTokenBuilder(dim=decoder_embed_dim, M=1)
        self.decoder_embed = nn.Linear(embed_dim * 8, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches // 64 + 1, decoder_embed_dim) * 0.02)
        trunc_normal_(self.decoder_pos_embed, std=.02)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None,
                  norm_layer=norm_layer)
            for _ in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, (patch_size * 8) ** 2 * in_chans, bias=True)

        self.norm_pix_loss = norm_pix_loss
        self.initialize_weights()

    def initialize_weights(self):
        grid = int((self.patch_embed.num_patches // 64) ** 0.5)
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid,
                                            cls_token=False, snr_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], grid,
                                                    cls_token=False, snr_token=True)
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

        # zero-init the last layer so that the correction starts at zero
        nn.init.zeros_(self.policy_network[-1].weight)
        nn.init.zeros_(self.policy_network[-1].bias)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        p = self.patchify_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p ** 2 * 3))
        return x

    def unpatchify(self, x):
        p = self.patchify_size
        h = w = int(x.shape[1] ** .5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, h * p))
        return imgs

    def selective_masking(self, x, mask_ratio, snr):
        B, L, D = x.shape
        len_keep = int(L * (1 - mask_ratio))

        # 1) first ViT block: self-attention, its in-degree gives the initial score
        x_, attn_self = self.selective_block_1(x, snr, return_attn=True)
        cs = attn_self.mean(dim=1).sum(dim=-2)  # (B, N)
        s_n = (cs - cs.mean(-1, keepdim=True)) / cs.std(-1, keepdim=True).clamp(min=1e-5)

        # 2) second ViT block: cross-attention with the CSI token
        snr_token = self.csi_embed_enc(snr)
        x_tx, _ = self.selective_block_2(x_, snr_token, snr, return_attn=True)
        x_tx = self.norm_slc(x_tx)

        # 3) policy network: correct the score with local statistics and the SNR
        attn_score = s_n.detach()
        h = w = int(L ** 0.5)
        m = attn_score.view(B, 1, h, w)
        local_mean = F.avg_pool2d(m, 3, 1, 1).view(B, -1)
        local_max = F.max_pool2d(m, 3, 1, 1).view(B, -1)
        xt = x_tx.detach().transpose(1, 2).reshape(B, D, h, w)
        contrast = (xt - F.avg_pool2d(xt, 3, 1, 1)).pow(2).mean(dim=1).sqrt().view(B, -1)
        contrast = contrast / (contrast.mean(dim=1, keepdim=True) + 1e-6)

        delta = self.policy_network(torch.cat((snr, attn_score, local_mean, local_max, contrast), dim=-1))
        s = 1.0 + 3.0 * torch.sigmoid(self.delta_logit)
        x_P = attn_score + s * torch.tanh(delta)

        # 4) hard selection + soft-mask straight-through estimator
        thr = x_P.topk(len_keep, dim=1).values[:, -1:]
        soft = torch.sigmoid((x_P - thr) / 0.3)

        ids_shuffle = torch.argsort(x_P, dim=1, descending=True)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        hard = torch.zeros_like(x_P).scatter_(1, ids_keep, 1.0)
        x_masked = torch.gather(x_tx, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = 1.0 - hard
        x_soft = x_tx.detach() * soft.unsqueeze(-1)
        return x_masked, mask, ids_restore, x_soft

    def forward_encoder(self, x, mask_ratio, snr):
        x = self.patch_embed(x)
        for blk in self.encoder_blocks:
            x = blk(x, snr)
        x = self.norm(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x_masked, mask, ids_restore, x_soft = self.selective_masking(x, mask_ratio, snr)
        x = x_masked.flatten(start_dim=1)
        return x, mask, ids_restore, x_soft

    def forward_decoder(self, x, ids_restore, snr, x_soft=None):
        B, L = x.shape
        x = x.view(B, L // self.num_features_enc, self.num_features_enc)
        x = self.decoder_embed(x)

        snr_tokens = self.csi_embed_dec(snr)

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[2]))

        if self.training:
            # straight-through injection of the soft mask into the decoder input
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
            target = (target - mean) / (var + 1.e-6) ** .5

        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)

        loss_patch = (loss * mask).sum() / mask.sum()
        loss_vis = (loss * (1 - mask)).sum() / (1 - mask).sum()
        return loss_patch + 0.2 * loss_vis

    def forward(self, imgs, snr, mask_ratio, channel_type):
        snr_norm = 2 * (snr - (-3)) / (24 - (-3)) - 1
        latent, mask, ids_restore, x_soft = self.forward_encoder(imgs, mask_ratio, snr_norm)
        latent_ = Channel(latent, snr, channel_type)
        pred = self.forward_decoder(latent_, ids_restore, snr_norm, x_soft)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, pred, mask


def amjscc(**kwargs):
    """AMJSCC with a Swin-Tiny encoder and a ViT-Base decoder (224 x 224)."""
    model = AMJSCC(
        patch_size=2, embed_dim=48, depth=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        decoder_embed_dim=768, decoder_depth=12, decoder_num_heads=12,
        window_size=7, drop_path_rate=0.2, mlp_ratio=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
