"""Zero-DCE++ (Li, Guo & Loy, 2021) — arsitektur DCE-Net++ dari repo resmi Li-Chongyi/Zero-DCE_extension."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 12


class CSDN_Tem(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.depth_conv = nn.Conv2d(in_ch, in_ch, 3, 1, 1, groups=in_ch)
        self.point_conv = nn.Conv2d(in_ch, out_ch, 1, 1, 0)

    def forward(self, x):
        return self.point_conv(self.depth_conv(x))


class enhance_net_nopool(nn.Module):
    def __init__(self, scale_factor=SCALE):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.scale_factor = scale_factor
        self.upsample = nn.UpsamplingBilinear2d(scale_factor=scale_factor)
        nf = 32
        self.e_conv1 = CSDN_Tem(3, nf)
        self.e_conv2 = CSDN_Tem(nf, nf)
        self.e_conv3 = CSDN_Tem(nf, nf)
        self.e_conv4 = CSDN_Tem(nf, nf)
        self.e_conv5 = CSDN_Tem(nf * 2, nf)
        self.e_conv6 = CSDN_Tem(nf * 2, nf)
        self.e_conv7 = CSDN_Tem(nf * 2, 3)

    def enhance(self, x, x_r):
        for _ in range(8):  # 8 iterasi kurva LE(x) = LE(x) + A(x)·LE(x)·(1 − LE(x))
            x = x + x_r * (torch.pow(x, 2) - x)
        return x

    def forward(self, x):
        x_down = x if self.scale_factor == 1 else F.interpolate(x, scale_factor=1 / self.scale_factor, mode='bilinear')
        x1 = self.relu(self.e_conv1(x_down))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        if self.scale_factor != 1:
            x_r = self.upsample(x_r)
        return self.enhance(x, x_r), x_r


class ZeroDCE:
    """Pembungkus siap pakai: BGR uint8 -> BGR uint8 (ukuran tetap)."""

    def __init__(self, weights, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # bobot resmi mengandung angka denormal -> di CPU sangat lambat (±3,5x). Flush ke nol: hasil identik.
        torch.set_flush_denormal(True)
        self.net = enhance_net_nopool(SCALE).to(self.device).eval()
        self.net.load_state_dict(torch.load(weights, map_location=self.device))

    @torch.no_grad()
    def __call__(self, img_bgr):
        rgb = np.ascontiguousarray(img_bgr[:, :, ::-1], dtype=np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        H, W = x.shape[2:]
        ph, pw = (-H) % SCALE, (-W) % SCALE
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode='reflect' if (ph < H and pw < W) else 'replicate')
        out, _ = self.net(x)
        out = out[:, :, :H, :W].clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return np.ascontiguousarray((out * 255.0 + 0.5).astype(np.uint8)[:, :, ::-1])
