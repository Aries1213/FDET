import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchvision import ops
from basicsr.utils.registry import ARCH_REGISTRY

# class DMlp(nn.Module):
#     def __init__(self, dim, growth_rate=2.0, bias=True):
#         super().__init__()
#         hidden_dim = int(dim * growth_rate)
#         self.conv_0 = nn.Sequential(
#             nn.Conv2d(dim, hidden_dim, 3, 1, 1, groups=dim, bias=bias),
#             nn.Conv2d(hidden_dim, hidden_dim, 1, 1, 0, bias=bias)
#         )
#         self.act = nn.GELU()
#         self.conv_1 = nn.Conv2d(hidden_dim, dim, 1, 1, 0, bias=bias)
#
#     def forward(self, x):
#         x = self.conv_0(x)
#         x = self.act(x)
#         x = self.conv_1(x)
#         return x


# class PCFN(nn.Module):
#     def __init__(self, dim, growth_rate=2.0, p_rate=0.25, bias=True):
#         super().__init__()
#         hidden_dim = int(dim * growth_rate)
#         p_dim = int(hidden_dim * p_rate)
#         self.conv_0 = nn.Conv2d(dim, hidden_dim, 1, 1, 0, bias=bias)
#         self.conv_1 = nn.Conv2d(p_dim, p_dim, 3, 1, 1, bias=bias)
#
#         self.act = nn.GELU()
#         self.conv_2 = nn.Conv2d(hidden_dim, dim, 1, 1, 0, bias=bias)
#
#         self.p_dim = p_dim
#         self.hidden_dim = hidden_dim
#
#     def forward(self, x):
#         if self.training:
#             x = self.act(self.conv_0(x))
#             x1, x2 = torch.split(x, [self.p_dim, self.hidden_dim - self.p_dim], dim=1)
#             x1 = self.act(self.conv_1(x1))
#             x = self.conv_2(torch.cat([x1, x2], dim=1))
#         else:
#             x = self.act(self.conv_0(x))
#             x[:, :self.p_dim, :, :] = self.act(self.conv_1(x[:, :self.p_dim, :, :]))
#             x = self.conv_2(x)
#         return x


class SMFA(nn.Module):
    def __init__(self, dim=36, bias=True):
        super(SMFA, self).__init__()
        # self.linear_0 = nn.Conv2d(dim, dim * 2, 1, 1, 0, bias=bias)
        # self.linear_1 = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
        # self.linear_2 = nn.Conv2d(dim, dim, 1, 1, 0, bias=bias)
        self.linear_1 = CBR(dim, dim)
        self.linear_2 = CBR(dim, dim)

        # self.lde = DMlp(dim, 2, bias)

        # self.dw_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=bias)
        self.dw_conv = CBR(dim, dim)

        # self.gelu = nn.GELU()
        self.down_scale = 8

    def forward(self, x):
        _, _, h, w = x.shape
        # y, x = self.linear_0(f).chunk(2, dim=1)
        x_s = self.dw_conv(F.adaptive_max_pool2d(x, (h // self.down_scale, w // self.down_scale)))
        print(x_s.shape)
        x_v = torch.var(x, dim=(-2, -1), keepdim=True)
        print(x_v.shape)
        x_l = x * F.interpolate(self.linear_1(x_s + x_v), size=(h, w), mode='nearest')
        # y_d = self.lde(y)
        return self.linear_2(x_l)


# Spatially Attention Feature Modulation Block
class FMB1(nn.Module):
    def __init__(self, dim, ffn_scale=2.0, bias=True, num_heads = 8):
        super().__init__()

        # self.smfa = SMFA(dim, bias)
        # self.pcfn = PCFN(dim, ffn_scale, bias=bias)
        # self.fsda = Frequency_Spectrum_Dynamic_Aggregation(dim)
        # self.mix = CGAFusion(dim, reduction=2)
        self.mix = CGA(dim, reduction=2)
        # self.sea = Sea_Attention(dim, num_heads)
        # self.linear_1 = nn.Conv2d(dim, dim * 2, 1, 1, 0, bias=bias)
        # self.hidden_dim = int(dim * 1)
        # self.processmag = nn.Sequential(
        #     nn.Conv2d(dim, dim, 1, 1, 0),
        #     nn.LeakyReLU(0.1, inplace=True),
        #     SELayer(channel=dim),
        #     nn.Conv2d(dim, dim, 1, 1, 0))
        # self.processpha = nn.Sequential(
        #     nn.Conv2d(dim, dim, 1, 1, 0),
        #     nn.LeakyReLU(0.1, inplace=True),
        #     SELayer(channel=dim),
        #     nn.Conv2d(dim, dim, 1, 1, 0))
        self.processmag = CBR(dim, dim)
        self.processpha = CBR(dim, dim)

        self.num_heads = num_heads
        self.dim = dim
        self.to_q = CBR(dim, dim)
        self.to_k = CBR(dim, dim)
        self.to_v = CBR(dim, dim)
        self.proj = CBR(dim, dim)
        self.proj_encode_row = CBR(dim, dim)
        self.pos_emb_rowq = SqueezeAxialPositionalEmbedding(dim, 16)
        self.pos_emb_rowk = SqueezeAxialPositionalEmbedding(dim, 16)
        self.proj_encode_column = CBR(dim, dim)
        self.pos_emb_columnq = SqueezeAxialPositionalEmbedding(dim, 16)
        self.pos_emb_columnk = SqueezeAxialPositionalEmbedding(dim, 16)

    def forward(self, x):
        _, _, H1, W2 = x.shape
        # print(x.shape)torch.Size([1, 40, 320, 180])

        x_freq = torch.fft.rfft2(x, norm='backward')
        B, C, H, W = x_freq.shape
        # print(x_freq.shape)torch.Size([1, 40, 320, 91])
        ori_mag = torch.abs(x_freq)
        # print(ori_mag.shape)torch.Size([3, 64, 63, 32])
        ori_pha = torch.angle(x_freq)
        # print(ori_pha.shape)torch.Size([3, 64, 63, 32])
        mag = self.processmag(ori_mag)
        mag = ori_mag + mag

        x1 = F.normalize(mag) + mag
        pha = self.processpha(ori_pha)
        pha = ori_pha + pha
        x2 = F.normalize(pha) + pha
        # print(x2.shape)torch.Size([1, 40, 320, 91])
        real = x1 * torch.cos(x2)
        imag = x1 * torch.sin(x2)

        q = self.to_q(real)
        # print(q.shape)torch.Size([1, 40, 320, 91])
        k = self.to_k(imag)
        v1 = self.to_v(x2)
        v2 = self.to_v(x2)

        qrow = self.pos_emb_rowq(q.mean(-1)).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)
        krow = self.pos_emb_rowk(k.mean(-1)).reshape(B, self.num_heads, -1, H)
        vrow = v1.mean(-1).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)

        attn_row = torch.matmul(qrow, krow)
        attn_row = attn_row.softmax(dim=-1)
        xx_row = torch.matmul(attn_row, vrow)  # B nH H C
        xx_row = xx_row.permute(0, 1, 3, 2).reshape(B, self.dim, H, 1)
        xx_row = self.proj_encode_row(xx_row)

        ## squeeze column
        qcolumn = self.pos_emb_columnq(q.mean(-2)).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)
        kcolumn = self.pos_emb_columnk(k.mean(-2)).reshape(B, self.num_heads, -1, W)
        vcolumn = v2.mean(-2).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)

        attn_column = torch.matmul(qcolumn, kcolumn)
        attn_column = attn_column.softmax(dim=-1)
        xx_column = torch.matmul(attn_column, vcolumn)  # B nH W C
        xx_column = self.proj_encode_column(xx_column.permute(0, 1, 3, 2).reshape(B, self.dim, 1, W))
        # print(xx_column.shape)torch.Size([1, 60, 1, 32])

        attn = xx_row.add(xx_column)
        # xx = x.add(xx)
        attn = self.proj(attn)
        x_out = torch.complex(real, imag)
        x_out = attn + x_out
        xx = torch.fft.irfft2(x_out, s=(H1, W2), norm='backward')

        # x_freq = torch.fft.rfft2(x1, norm='backward')
        # x_freq = self.fsda(x_freq)
        # x_freq_spatial = torch.fft.irfft2(x_freq, s=(H, W), norm='backward')

        # x = self.mix(xx, xx) + x
        x = self.mix(xx) + x

        return x





# class FMB(nn.Module):
#     def __init__(self, dim, ffn_scale=2.0, bias=True, num_heads = 8):
#         super().__init__()
#
#         self.smfa = SMFA(dim, bias)
#         # self.pcfn = PCFN(dim, ffn_scale, bias=bias)
#         # self.fsda = Frequency_Spectrum_Dynamic_Aggregation(dim)
#         # self.mix = CGAFusion(dim, reduction=2)
#         self.mix = CGA(dim, reduction=2)
#         self.sea = Sea_Attention(dim, num_heads)
#         # self.linear_1 = nn.Conv2d(dim, dim * 2, 1, 1, 0, bias=bias)
#         # self.hidden_dim = int(dim * 1)
#         self.processmag = nn.Sequential(
#             nn.Conv2d(dim, dim, 1, 1, 0),
#             nn.LeakyReLU(0.1, inplace=True),
#             SELayer(channel=dim),
#             nn.Conv2d(dim, dim, 1, 1, 0))
#         self.processpha = nn.Sequential(
#             nn.Conv2d(dim, dim, 1, 1, 0),
#             nn.LeakyReLU(0.1, inplace=True),
#             SELayer(channel=dim),
#             nn.Conv2d(dim, dim, 1, 1, 0))
#
#     def forward(self, x):
#         B, C, H, W = x.shape
#
#         x_freq = torch.fft.rfft2(x, norm='backward')
#         ori_mag = torch.abs(x_freq)
#         # print(ori_mag.shape)torch.Size([3, 64, 63, 32])
#         ori_pha = torch.angle(x_freq)
#         # print(ori_pha.shape)torch.Size([3, 64, 63, 32])
#         mag = self.processmag(ori_mag)
#         mag = ori_mag + mag
#
#         x1 = self.smfa(F.normalize(mag)) + mag
#         pha = self.processpha(ori_pha)
#         pha = ori_pha + pha
#         x2 = self.sea(F.normalize(pha)) + pha
#         real = x1 * torch.cos(x2)
#         imag = x1 * torch.sin(x2)
#         x_out = torch.complex(real, imag)
#         xx = torch.fft.irfft2(x_out, s=(H, W), norm='backward')
#
#         # x_freq = torch.fft.rfft2(x1, norm='backward')
#         # x_freq = self.fsda(x_freq)
#         # x_freq_spatial = torch.fft.irfft2(x_freq, s=(H, W), norm='backward')
#
#         # x = self.mix(xx, xx) + x
#         x = self.mix(xx) + x
#
#         return x


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# class Frequency_Spectrum_Dynamic_Aggregation(nn.Module):
#     def __init__(self, nc):
#         super(Frequency_Spectrum_Dynamic_Aggregation, self).__init__()
#         self.processmag = nn.Sequential(
#             nn.Conv2d(nc, nc, 1, 1, 0),
#             nn.LeakyReLU(0.1, inplace=True),
#             SELayer(channel=nc),
#             nn.Conv2d(nc, nc, 1, 1, 0))
#         self.processpha = nn.Sequential(
#             nn.Conv2d(nc, nc, 1, 1, 0),
#             nn.LeakyReLU(0.1, inplace=True),
#             SELayer(channel=nc),
#             nn.Conv2d(nc, nc, 1, 1, 0))
#
#     def forward(self, x):
#         ori_mag = torch.abs(x)
#         # print(ori_mag.shape)torch.Size([3, 64, 63, 32])
#         ori_pha = torch.angle(x)
#         # print(ori_pha.shape)torch.Size([3, 64, 63, 32])
#         mag = self.processmag(ori_mag)
#         mag = ori_mag + mag
#         pha = self.processpha(ori_pha)
#         pha = ori_pha + pha
#         real = mag * torch.cos(pha)
#         imag = mag * torch.sin(pha)
#         x_out = torch.complex(real, imag)
#
#         return x_out

#
# class CGAFusion(nn.Module):
#     def __init__(self, dim, reduction=8):
#         super(CGAFusion, self).__init__()
#         self.sa = SpatialAttention()
#         self.ca = ChannelAttention(dim, reduction)
#         self.pa = PixelAttention(dim)
#         self.conv = nn.Conv2d(dim, dim, 1, bias=True)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x, y):
#         initial = x + y
#         cattn = self.ca(initial)
#         sattn = self.sa(initial)
#         pattn1 = sattn + cattn
#         pattn2 = self.sigmoid(self.pa(initial, pattn1))
#         result = initial + pattn2 * x + (1 - pattn2) * y
#         result = self.conv(result)
#         return result

class CGA(nn.Module):
    def __init__(self, dim, reduction=8):
        super(CGA, self).__init__()
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(dim, reduction)
        self.pa = PixelAttention(dim)
        # self.conv = nn.Conv2d(dim, dim, 1, bias=True)
        self.conv = CBR(dim, dim)
        self.sigmoid = nn.Sigmoid()
        # self.linearin = CBR(dim, dim)

    def forward(self, x):
        # initial = self.linearin(x)
        initial = x
        cattn = self.ca(initial)
        sattn = self.sa(initial)
        pattn1 = sattn + cattn
        pattn2 = self.pa(initial, pattn1)
        # result = initial + pattn2
        x_v = torch.var(initial, dim=(-2, -1), keepdim=True)
        result = initial + pattn2 + x_v
        # x = self.conv(x)
        result = self.conv(result) + x
        return result


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.sa = nn.Conv2d(2, 1, 7, padding=3, padding_mode='reflect', bias=True)

    def forward(self, x):
        x_avg = torch.mean(x, dim=1, keepdim=True)
        x_max, _ = torch.max(x, dim=1, keepdim=True)
        x2 = torch.concat([x_avg, x_max], dim=1)
        sattn = self.sa(x2)
        return sattn


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super(ChannelAttention, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.ca = nn.Sequential(
            nn.Conv2d(dim, dim // reduction, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1, padding=0, bias=True),
        )

    def forward(self, x):
        x_gap = self.gap(x)
        cattn = self.ca(x_gap)
        return cattn


from einops.layers.torch import Rearrange


class PixelAttention(nn.Module):
    def __init__(self, dim):
        super(PixelAttention, self).__init__()
        self.pa2 = nn.Conv2d(2 * dim, dim, 7, padding=3, padding_mode='reflect', groups=dim, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, pattn1):
        B, C, H, W = x.shape
        x = x.unsqueeze(dim=2)  # B, C, 1, H, W
        pattn1 = pattn1.unsqueeze(dim=2)  # B, C, 1, H, W
        x2 = torch.cat([x, pattn1], dim=2)  # B, C, 2, H, W
        x2 = Rearrange('b c t h w -> b (c t) h w')(x2)
        pattn2 = self.pa2(x2)
        pattn2 = self.sigmoid(pattn2)
        return pattn2


# Efficient Attention Feature Modulation Net


class CBR(nn.Sequential):
    def __init__(self, in_d, out_d,):
        super().__init__()
        self.c = nn.Conv2d(in_d, out_d, kernel_size=1, stride=1, groups=out_d)
        self.b = nn.BatchNorm2d(out_d)
        self.r = nn.GELU()
    def forward(self, x):
        x = self.r(self.b(self.c(x)))
        return x

class SqueezeAxialPositionalEmbedding(nn.Module):
    def __init__(self, dim, shape):
        super().__init__()

        self.pos_embed = nn.Parameter(torch.randn([1, dim, shape]), requires_grad=True)

    def forward(self, x):
        B, C, N = x.shape
        x = x + F.interpolate(self.pos_embed, size=(N), mode='linear', align_corners=False)
        return x


class Sea_Attention(torch.nn.Module):
    def __init__(self, dim, num_heads, activation=nn.ReLU,):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.to_q = CBR(dim, dim)
        self.to_k = CBR(dim, dim)
        self.to_v = CBR(dim, dim)
        self.proj = CBR(dim, dim)
        self.proj_encode_row = CBR(dim, dim)
        self.pos_emb_rowq = SqueezeAxialPositionalEmbedding(dim, 16)
        self.pos_emb_rowk = SqueezeAxialPositionalEmbedding(dim, 16)
        self.proj_encode_column = CBR(dim, dim)
        self.pos_emb_columnq = SqueezeAxialPositionalEmbedding(dim, 16)
        self.pos_emb_columnk = SqueezeAxialPositionalEmbedding(dim, 16)
        # self.dwconv = CBR(dim*3, dim)
        # self.dwt = DWTForward(J=1, mode='zero', wave='db1')  # 1级离散小波变换
        # self.iwt = DWTInverse(mode='zero', wave='db1')       # 逆小波变换

    def forward(self, x):  # x (B,N,C)
        B, C, H, W = x.shape        # torch.Size([1, 60, 64, 64])
        # Yl, Yh = self.dwt(x)
        # x = self.iwt((Yl, Yh))
        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        # f = self.to_q(x)
        # s = self.to_q(x)
        # t = self.to_q(x)
        # x = torch.cat((f, s, t), dim=1)
        # x = self.dwconv(x)

        qrow = self.pos_emb_rowq(q.mean(-1)).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)
        krow = self.pos_emb_rowk(k.mean(-1)).reshape(B, self.num_heads, -1, H)
        vrow = v.mean(-1).reshape(B, self.num_heads, -1, H).permute(0, 1, 3, 2)

        attn_row = torch.matmul(qrow, krow)
        attn_row = attn_row.softmax(dim=-1)
        xx_row = torch.matmul(attn_row, vrow)  # B nH H C
        xx_row = xx_row.permute(0, 1, 3, 2).reshape(B, self.dim, H, 1)
        xx_row = self.proj_encode_row(xx_row)

        ## squeeze column
        qcolumn = self.pos_emb_columnq(q.mean(-2)).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)
        kcolumn = self.pos_emb_columnk(k.mean(-2)).reshape(B, self.num_heads, -1, W)
        vcolumn = v.mean(-2).reshape(B, self.num_heads, -1, W).permute(0, 1, 3, 2)

        attn_column = torch.matmul(qcolumn, kcolumn)
        attn_column = attn_column.softmax(dim=-1)
        xx_column = torch.matmul(attn_column, vcolumn)  # B nH W C
        xx_column = self.proj_encode_column(xx_column.permute(0, 1, 3, 2).reshape(B, self.dim, 1, W))
        # print(xx_column.shape)torch.Size([1, 60, 1, 32])

        xx = xx_row.add(xx_column)
        # xx = x.add(xx)
        xx = self.proj(xx)
        return xx



# @ARCH_REGISTRY.register()
class SMFAN(nn.Module):
    def __init__(self, dim=24, n_blocks=8, ffn_scale=1.5, upscaling_factor=4, bias=False):
        super().__init__()
        self.to_feat = nn.Conv2d(3, dim, 3, 1, 1, bias=bias)

        self.feats = nn.Sequential(*[FMB1(dim, ffn_scale) for _ in range(n_blocks)])

        self.to_img = nn.Sequential(
            nn.Conv2d(dim, 3 * upscaling_factor ** 2, 3, 1, 1, bias=bias),
            nn.PixelShuffle(upscaling_factor)
        )

    def forward(self, x):
        x = self.to_feat(x)
        x = self.feats(x) + x
        x = self.to_img(x)

        return x

if __name__ == '__main__':
    #############Test Model Complexity #############
    # import time
    from fvcore.nn import flop_count_table, FlopCountAnalysis, ActivationCountAnalysis

    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # x = torch.randn(1, 3, 63, 63)
    # x = torch.randn(1, 3, 640, 360)
    # x = torch.randn(1, 3, 427, 240)
    # x = torch.randn(1, 3, 320, 180)#.to(device)
    # x = torch.randn(1, 3, 1280, 720)
    x = torch.randn(1, 3, 320, 180)
    # scale = 4
    # FLOPs: 28163635200.0
    # Params: 272419.0
    model = SMFAN(dim=48, n_blocks=18, ffn_scale=2, upscaling_factor=4, bias=False)
    print(model)
    print(flop_count_table(FlopCountAnalysis(model, x), activations=ActivationCountAnalysis(model, x)))
    # output = model(x)
    # print(output.shape)
    iterations = 500
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    device = torch.device("cuda:0")
    model.to(device)
    random_input = x.to(device)
    times = torch.zeros(iterations)  # 存储每轮iteration的时间
    with torch.no_grad():
        for iter in range(iterations):
            starter.record()
            _= model(random_input)
            ender.record()
            # 同步GPU时间
            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)  # 计算时间
            times[iter] = curr_time
            # print(curr_time)

    mean_time = times.mean().item()
    print("Inference time: {:.6f}, FPS: {} ".format(mean_time, 1000 / mean_time))
