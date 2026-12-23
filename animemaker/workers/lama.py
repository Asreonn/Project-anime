"""LaMa (big-lama layout) generator, matching the AnimeMangaInpainting checkpoint keys."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_layer = nn.Conv2d(c * 2, c * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(c * 2)

    def forward(self, x):
        b, c, h, w = x.shape
        f = torch.fft.rfftn(x.float(), dim=(-2, -1), norm="ortho")
        f = torch.stack((f.real, f.imag), dim=2).view(b, c * 2, h, -1).to(x.dtype)
        f = F.relu(self.bn(self.conv_layer(f)))
        f = f.view(b, c, 2, h, -1).float()
        return torch.fft.irfftn(torch.complex(f[:, :, 0], f[:, :, 1]), s=(h, w),
                                dim=(-2, -1), norm="ortho").to(x.dtype)


class SpectralTransform(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(i, o // 2, 1, bias=False), nn.BatchNorm2d(o // 2), nn.ReLU())
        self.fu = FourierUnit(o // 2)
        self.conv2 = nn.Conv2d(o // 2, o, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    def __init__(self, il, ig, ol, og, k, stride=1, pad=0):
        super().__init__()
        def conv(i, o):
            return nn.Conv2d(i, o, k, stride, pad, bias=False, padding_mode="reflect") if i and o else None
        self.convl2l, self.convl2g, self.convg2l = conv(il, ol), conv(il, og), conv(ig, ol)
        self.convg2g = SpectralTransform(ig, og) if ig and og else None

    def forward(self, l, g):
        out_l = self.convl2l(l) + (self.convg2l(g) if self.convg2l is not None else 0)
        out_g = None
        if self.convl2g is not None:
            out_g = self.convl2g(l) + (self.convg2g(g) if self.convg2g is not None else 0)
        return out_l, out_g


class FFCBlock(nn.Module):
    def __init__(self, *a, **kw):
        super().__init__()
        self.ffc = FFC(*a, **kw)
        ol, og = a[2], a[3]
        self.bn_l = nn.BatchNorm2d(ol)
        self.bn_g = nn.BatchNorm2d(og) if og else None

    def forward(self, x):
        l, g = self.ffc(*x)
        return F.relu(self.bn_l(l)), F.relu(self.bn_g(g)) if g is not None else None


class ResBlock(nn.Module):
    def __init__(self, l=128, g=384):
        super().__init__()
        self.conv1 = FFCBlock(l, g, l, g, 3, 1, 1)
        self.conv2 = FFCBlock(l, g, l, g, 3, 1, 1)

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x[0] + y[0], x[1] + y[1]


class Split(nn.Module):
    def forward(self, x):
        return x, None


class Join(nn.Module):
    def forward(self, x):
        return torch.cat(x, 1)


class Pad(nn.Module):
    def forward(self, x):
        return F.pad(x, (3, 3, 3, 3), mode="reflect")


class LaMa(nn.Module):
    def __init__(self, blocks=18):
        super().__init__()
        class PadSplit(nn.Module):
            def forward(self, x):
                return F.pad(x, (3, 3, 3, 3), mode="reflect"), None
        layers = [PadSplit(), FFCBlock(4, 0, 64, 0, 7), FFCBlock(64, 0, 128, 0, 3, 2, 1),
                  FFCBlock(128, 0, 256, 0, 3, 2, 1), FFCBlock(256, 0, 128, 384, 3, 2, 1)]
        layers += [ResBlock() for _ in range(blocks)] + [Join()]
        for c in (512, 256, 128):
            layers += [nn.ConvTranspose2d(c, c // 2, 3, 2, 1, 1), nn.BatchNorm2d(c // 2), nn.ReLU()]
        layers += [Pad(), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)

    def forward(self, image, mask):
        return self.model(torch.cat([image * (1 - mask), mask], 1))

    @classmethod
    def load(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["gen_state_dict"]
        net = cls()
        net.load_state_dict(state)
        return net.eval()
