import torch
import torch.nn as nn


class DenseBlock(nn.Module):
    def __init__(self, channels: int = 64, growth: int = 32):
        super().__init__()
        self.c1 = nn.Conv2d(channels, growth, 3, 1, 1)
        self.c2 = nn.Conv2d(channels + growth, growth, 3, 1, 1)
        self.c3 = nn.Conv2d(channels + growth * 2, growth, 3, 1, 1)
        self.c4 = nn.Conv2d(channels + growth * 3, growth, 3, 1, 1)
        self.c5 = nn.Conv2d(channels + growth * 4, channels, 3, 1, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.act(self.c1(x))
        x2 = self.act(self.c2(torch.cat([x, x1], dim=1)))
        x3 = self.act(self.c3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.act(self.c4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.c5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x + 0.2 * x5


class RRDB(nn.Module):
    def __init__(self, channels: int = 64):
        super().__init__()
        self.db1 = DenseBlock(channels)
        self.db2 = DenseBlock(channels)
        self.db3 = DenseBlock(channels)

    def forward(self, x):
        out = self.db1(x)
        out = self.db2(out)
        out = self.db3(out)
        return x + 0.2 * out


class GeneratorVideoESRGAN(nn.Module):
    """
    ESRGAN-inspired generator with temporal 3D fusion.
    Input: LR clip [B, T, C, H, W]
    Output: SR center frame [B, C, H*upscale, W*upscale]
    """

    def __init__(self, in_channels: int = 3, channels: int = 64, num_blocks: int = 12, upscale: int = 2):
        super().__init__()
        self.upscale = upscale
        self.temporal_fusion = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=(3, 3, 3), stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(32, in_channels, kernel_size=(3, 3, 3), stride=1, padding=1),
        )

        self.conv_in = nn.Conv2d(in_channels, channels, kernel_size=3, stride=1, padding=1)
        self.trunk = nn.Sequential(*[RRDB(channels) for _ in range(num_blocks)])
        self.conv_trunk = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

        up_layers = []
        n_up = int(torch.log2(torch.tensor(upscale, dtype=torch.float32)).item())
        for _ in range(n_up):
            up_layers.extend(
                [
                    nn.Conv2d(channels, channels * 4, kernel_size=3, stride=1, padding=1),
                    nn.PixelShuffle(2),
                    nn.PReLU(),
                ]
            )
        self.upsample = nn.Sequential(*up_layers)
        self.hr_conv = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.out_act = nn.Tanh()

    def forward(self, clip):
        # [B, T, C, H, W] -> [B, C, T, H, W]
        clip_3d = clip.permute(0, 2, 1, 3, 4)
        fused_3d = self.temporal_fusion(clip_3d)
        center = fused_3d[:, :, fused_3d.size(2) // 2, :, :]

        feat = self.conv_in(center)
        trunk = self.conv_trunk(self.trunk(feat))
        feat = feat + trunk
        feat = self.upsample(feat)
        feat = self.hr_conv(feat)
        out = self.conv_out(feat)
        return self.out_act(out)


class Discriminator3D(nn.Module):
    """
    3D discriminator over video clips [B, T, C, H, W].
    """

    def __init__(self, in_channels: int = 3, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, base, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base, base * 2, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(base * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base * 2, base * 4, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(base * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(base * 4, base * 8, kernel_size=3, stride=(1, 2, 2), padding=1),
            nn.BatchNorm3d(base * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool3d((1, 4, 4)),
            nn.Flatten(),
            nn.Linear(base * 8 * 4 * 4, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, clip):
        # [B, T, C, H, W] -> [B, C, T, H, W]
        clip_3d = clip.permute(0, 2, 1, 3, 4)
        return self.net(clip_3d)
