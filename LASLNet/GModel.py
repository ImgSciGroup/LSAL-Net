import math
import torch
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import torch.nn as nn
import torch.nn.functional as F
import torch
from einops import rearrange
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x, x1):
        for attn, ff in self.layers:
            x = attn(x, x1) + x
            x = ff(x) + x
        return x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, x1, **kwargs):
        return self.fn(self.norm(x), self.norm(x1) ** kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_qkv_1 = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x, x1):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        qkv1 = self.to_qkv(x1).chunk(3, dim=-1)
        q1, k1, v1 = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv1)

        dots = torch.matmul(q1, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool='cls', channels=3,
                 dim_head=64, dropout=0., emb_dropout=0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.Linear(patch_dim, dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.pos_embedding1 = nn.Parameter(torch.randn(1, dim + 1, num_patches))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.cls_token1 = nn.Parameter(torch.randn(1, 1, num_patches))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.transformer1 = Transformer(num_patches, depth, heads, dim_head, mlp_dim, dropout)

        self.pool = pool
        self.to_latent = nn.Identity()
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, x):
        # x = self.to_patch_embedding(img)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 n d -> b n d', b=b)
        # print(cls_tokens.shape, x.shape)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, :(n + 1)]
        x = self.dropout(x)
        x = self.transformer(x)

        x1_class = x[:, 0]
        x1 = x[:, 1:]
        x1 = x1.permute(0, 2, 1)
        b, n, _ = x1.shape
        cls_tokens1 = repeat(self.cls_token1, '1 n d -> b n d', b=b)
        # print(cls_tokens1.shape, x1.shape)
        x2 = torch.cat((cls_tokens1, x1), dim=1)
        x2 += self.pos_embedding1[:, :(n + 1)]
        x2 = self.dropout(x2)
        x2 = self.transformer1(x2)
        x2_class = x2[:, 0]
        # x2 = x2[:, 1:]
        out = torch.cat((x1_class, x2_class), dim=-1)

        # x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]

        out = self.to_latent(out)

        return out


class Conv_block_Encoder(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Conv_block_Encoder, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True), )
        # self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        # 逐通道卷积
        self.depth_conv = nn.Conv2d(in_channels=in_channels,
                                    out_channels=in_channels,
                                    kernel_size=3,
                                    stride=1,
                                    padding=1,
                                    groups=in_channels)
        # 逐点卷积
        self.point_conv = nn.Conv2d(in_channels=in_channels,
                                    out_channels=out_channels,
                                    kernel_size=1,
                                    stride=1,
                                    padding=0,
                                    groups=1)
        self.dwconv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=0, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=False, groups=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x1 = self.dwconv(x)
        # x2 = self.relu1(self.conv2(x1))
        return x1


class Conv_block_Decoder(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(Conv_block_Decoder, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)
        self.do = nn.Dropout2d(p=0.2)
        # self.dwconv = nn.Sequential(
        #     nn.ConvTranspose2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, groups=in_channels, bias=False),
        #     nn.BatchNorm2d(in_channels),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
        #     nn.BatchNorm2d(out_channels),
        #     nn.ReLU(inplace=True),
        # )

        # self.batch1 = nn.BatchNorm2d(out_channels)
        # self.do1 = nn.Dropout2d(p=0.2)
        # self.relu1 = nn.ReLU(inplace=True)
        #
        # self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # self.batch2 = nn.BatchNorm2d(out_channels)
        # self.relu2 = nn.ReLU(inplace=True)
        #
        # self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # self.batch3 = nn.BatchNorm2d(out_channels)
        # self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x):
        return (F.relu(self.bn(self.conv(x))))
        # x1 = self.dwconv(x)
        # x2 = self.relu1(self.conv2(x1))
        return x1


class FF(Module):
    def __init__(self, in_channels, out_channels):
        super(FF, self).__init__()
        self.conv = nn.Conv2d(out_channels + in_channels, out_channels, kernel_size=3, padding=1)
        self.conv_ = nn.Conv2d(2 * in_channels, in_channels, kernel_size=3, padding=1)
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size=3)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(2 * out_channels, out_channels, kernel_size=1, padding=0)
        self.conv4 = nn.Conv2d(2 * out_channels, out_channels, kernel_size=1, padding=0)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x1, x2, x_12):
        x_12 = self.conv0(x_12)

        # x2=self.conv_(x2)

        x1_1 = self.conv1(x1)
        x2_1 = self.conv1(x2)

        x_12 = x_12 + torch.abs((x1_1 - x2_1))
        x_12_1_avg = self.avg_pool(x_12)
        x_12_1_max = self.max_pool(x_12)
        x_12_1 = torch.cat([x_12_1_avg, x_12_1_max], dim=1)
        x_12_1 = self.conv3(x_12_1)
        x1_2 = self.conv2(torch.add(x1_1, x_12_1))
        x2_2 = self.conv2(torch.add(x2_1, x_12_1))

        x_12_2 = self.conv4(torch.cat([x1_2, x2_2], dim=1)) + x_12_1

        return x_12_2 * x1_1 * x2_1 + x_12


class Project(Module):
    def __init__(self):
        super(Project, self).__init__()
        self.l1 = nn.Sequential(nn.Linear(512, 512 * 2))
        self.l2 = nn.Sequential(nn.Linear(512 * 2, 512))
        self.do1 = nn.Dropout1d(p=0.1)
        self.bn = nn.BatchNorm1d(512, eps=0.001)
        self.do2 = nn.Dropout1d(p=0.1)

    def forward(self, x):
        x = (F.relu(self.l1(x)))
        x = (self.bn(self.l2(x)))
        return x


class CrossAttention(nn.Module):
    def __init__(self, num_attention_heads, input_size, hidden_size):
        super(CrossAttention, self).__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "the hidden size %d is not a multiple of the number of attention heads"
                "%d" % (hidden_size, num_attention_heads)
            )

        self.num_attention_heads = num_attention_heads
        self.attention_head_size = int(hidden_size / num_attention_heads)
        self.all_head_size = hidden_size
        self.Batch = nn.BatchNorm2d(2)
        self.key_layer = nn.Linear(input_size, hidden_size)
        self.query_layer = nn.Linear(input_size, hidden_size)
        self.value_layer = nn.Linear(input_size, hidden_size)

    def trans_to_multiple_heads(self, x):
        new_size = x.size()[: -1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_size)
        return x.permute(0, 2, 1, 3)

    def forward(self, x, x_img):
        key = self.key_layer(x)
        query = self.query_layer(x_img)
        value = self.value_layer(x)

        key_heads = self.trans_to_multiple_heads(key)
        query_heads = self.trans_to_multiple_heads(query)
        value_heads = self.trans_to_multiple_heads(value)

        attention_scores = self.Batch(torch.matmul(query_heads, key_heads.permute(0, 1, 3, 2)))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_probs = F.softmax(attention_scores, dim=-1)
        context = torch.matmul(attention_probs, value_heads)
        context = context.permute(0, 2, 1, 3).contiguous()
        new_size = context.size()[: -2] + (self.all_head_size,)
        context = context.view(*new_size)
        return context + x_img


class Contrastive_Network(Module):
    def __init__(self, fea_in):
        super(Contrastive_Network, self).__init__()
        self.conv0 = Conv_block_Encoder(256 * 2, 256)  # 9->7
        self.conv0 = nn.Conv2d(fea_in, out_channels=128, kernel_size=1)
        self.conv0_1 = nn.Conv2d(fea_in, out_channels=128, kernel_size=1)
        self.conv1 = Conv_block_Encoder(fea_in, 128)  # 9->7
        self.FF1 = FF(128, 256)
        self.conv2 = Conv_block_Encoder(128, 256)  # 7->5
        # self.do12 = nn.Dropout2d(p=0.2)
        self.FF2 = FF(256, 512)
        self.conv3 = Conv_block_Encoder(256, 512)  # 5->3
        self.do13 = nn.Dropout2d(p=0.2)
        self.FF3 = FF(512, 512)

    def forward(self, x1_fea, x2_fea):
        separte = self.conv0(torch.abs(x1_fea - x2_fea))  # 9 9 128
        x1_1 = (self.conv1(x1_fea))
        x2_1 = (self.conv1(x2_fea))
        # 9 9 128

        # x1_1 = self.conv1(x1_1)#7 7 256
        # x2_1 = self.conv1(x2_1)
        fusion_1 = self.FF1(x1_1, x2_1, separte)

        x1_2 = (self.conv2(x1_1))
        x2_2 = (self.conv2(x2_1))
        fusion_2 = self.FF2(x1_2, x2_2, fusion_1)

        x1_3 = (self.conv3(x1_2))
        x2_3 = (self.conv3(x2_2))
        fusion_3 = self.FF3(x1_3, x2_3, fusion_2)
        # down_3 = self.Up3(torch.abs(x1_3-x2_3))

        return x1_1, x2_1, x1_2, x2_2, x1_3, x2_3, fusion_1, fusion_2, fusion_3


class SimLoss(nn.Module):
    def __init__(self, gamma=1):
        super(SimLoss, self).__init__()
        self.cos = nn.CosineSimilarity(dim=1, eps=1e-6)

    def forward(self, p1, p2):
        cos_ = self.cos(p1, p2.detach())
        loss = 1 - cos_
        return loss


class MainModule(Module):
    def __init__(self, fea_in):
        super(MainModule, self).__init__()
        self.diffnet_img = Contrastive_Network(fea_in)
        self.diffnet_aug = Contrastive_Network(fea_in)
        self.Up3 = Conv_block_Decoder(512 * 2, 256 * 2)  # 3->5
        self.Up2 = Conv_block_Decoder(256 * 2, 256)  # 5->7
        self.Up1 = Conv_block_Decoder(256, 128)  # 7->9

        self.Up3_ = Conv_block_Decoder(512 * 2, 256 * 2)  # 3->5
        self.Up2_ = Conv_block_Decoder(256 * 2, 256)  # 5->7
        self.Up1_ = Conv_block_Decoder(256, 128)  # 7->9
        self.fc = nn.Sequential(
            nn.Linear(9 * 9 * 128, 512, bias=True),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.fc_ = nn.Sequential(
            nn.Linear(9 * 9 * 128, 512, bias=True),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )
        self.cross = CrossAttention(2, 512, 512)
        self.cross1 = CrossAttention(2, 512, 512)
        self.project = Project()
        self.fc1 = nn.Linear(512, 2)
        self.softmax = nn.Softmax(dim=-1)
        self.simloss = SimLoss()

    def test(self, img_1, img_2):
        flt1 = self.diffnet_img(img_1, img_2)
        return self.softmax(self.fc(flt1)).detach()

    def forward(self, img_1, img_2, aug_1, aug_2):
        x1_1, x2_1, x1_2, x2_2, x1_3, x2_3, fusion_1, fusion_2, fusion_3 = self.diffnet_img(img_1, img_2)

        x1_1_a, x2_1_a, x1_2_a, x2_2_a, x1_3_a, x2_3_a, fusion_1_a, fusion_2_a, fusion_3_aug = self.diffnet_aug(aug_1,
                                                                                                                aug_2)
        b, c, h, w = fusion_3_aug.size()
        fusion_3_aug_ = fusion_3_aug.view(b, c, h * w).transpose(1, 2)
        fusion_3_ = fusion_3.view(b, c, h * w).transpose(1, 2)

        score_spe = self.cross(fusion_3_aug_, fusion_3_).view(b, c, h, w) + fusion_3

        down_3 = self.Up3(torch.cat([torch.abs(x1_3 - x2_3), score_spe], dim=1)) + fusion_2
        down_2 = self.Up2(down_3) + fusion_1
        down_1 = self.Up1(down_2)
        flt1 = self.fc(torch.flatten(down_1, 1, 3))

        score_spe_ = self.cross1(fusion_3_, fusion_3_aug_).view(b, c, h, w) + fusion_3_aug
        down_3_ = self.Up3_(torch.cat([torch.abs(x1_3_a - x2_3_a), score_spe_], dim=1)) + fusion_2_a
        down_2_ = self.Up2_(down_3_) + fusion_1_a
        down_1_ = self.Up1_(down_2_)
        flt2 = self.fc_(torch.flatten(down_1_, 1, 3))

        pro_1 = self.project(flt1)
        pro_2 = self.project(flt2)

        out_1 = self.softmax(self.fc1(flt1))
        out_2 = self.softmax(self.fc1(flt2))
        sim = self.simloss(pro_1, pro_2)
        return out_1, out_2, sim


class GraphConvolution(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)  # 特征矩阵与权重矩阵相乘
        output = torch.mm(adj, support)  # 将新的特征矩阵与邻接矩阵相乘
        if self.bias is not None:  # 如果有偏移项加上便偏移项
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
            + str(self.in_features) + ' -> ' \
            + str(self.out_features) + ')'


# class Module_Global_Guide
class Conv_Guide_Network(Module):
    def __init__(self, fea_in):
        super(Conv_Guide_Network, self).__init__()

        self.Conv1 = nn.Sequential(
            nn.Conv2d(fea_in, fea_in, 3, padding=1),
            nn.BatchNorm2d(fea_in),
            nn.ReLU(inplace=True)
        )
        self.Conv2 = nn.Sequential(
            nn.Conv2d(fea_in, fea_in, 3, padding=1),
            nn.BatchNorm2d(fea_in),
            nn.ReLU(inplace=True)
        )
        self.Conv3 = nn.Sequential(
            nn.Conv2d(fea_in, fea_in, 3, padding=1),
            nn.BatchNorm2d(fea_in),
            nn.ReLU(inplace=True)
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(fea_in, fea_in // 4, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(fea_in // 4, fea_in, kernel_size=1),
            nn.Sigmoid()
        )

        # nn.Sequential( self.avgpool =nn.AdaptiveAvgPool2d((1, 1)),
        #     self.conv1 = nn.Conv2d(in_planes, in_planes // 16, kernel_size=1),
        # self.relu = nn.ReLU(),
        # self.conv2 = nn.Conv2d(in_planes // 16, in_planes, kernel_size=1),
        # self.sigmoid = nn.Sigmoid())
        # self.avg = nn.AdaptiveAvgPool2d(1)
        # self.ln=nn.Linear(in_features=fea_in, out_features=fea_in//2, bias=False),
        # self.rl=nn.ReLU(),
        # self.ln2=nn.Linear(in_features=fea_in // 2, out_features=fea_in, bias=False),
        # self.sig = nn.Sigmoid()

        self.linear = nn.Sequential(nn.Linear(fea_in * 9 * 9, 256),
                                    nn.ReLU(inplace=True),  # first layer
                                    nn.Linear(256, 1024),
                                    nn.BatchNorm1d(1024, affine=False))

        self.fc = nn.Linear(1024, 2)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, diff_label, diff_un_label):  # ,diff_test):

        diff_1_label = self.Conv1(diff_label)
        diff_1_un_label = self.Conv1(diff_un_label)

        b, c, h, w = diff_1_label.shape
        b1, c1, h1, w1 = diff_1_un_label.shape
        # attention_l = self.sig(self.ln2(self.rl(self.ln(self.avg(diff_label).view([b,c]))))).view([b,c,1,1])
        # attention_u = self.sig(self.ln2(self.rl(self.ln(self.avg(diff_un_label).view([b, c]))))).view([b, c, 1, 1])

        diff_2_label = self.Conv2(diff_1_label)
        diff_2_un_label = self.Conv2(diff_1_un_label)

        attention_l_1 = self.se(
            diff_2_label)  # self.sig(self.ln2(self.rl(self.ln(self.avg(diff_2_label).view([b,c]))))).view([b,c,1,1])
        attention_u_1 = self.se(
            diff_2_un_label)  # self.sig(self.ln2(self.rl(self.ln(self.avg(diff_un_label).view([b1, c1]))))).view([b1, c1, 1, 1])

        diff_3_label = self.Conv3(diff_2_label * attention_l_1)
        diff_3_un_label = self.Conv3(diff_2_un_label * attention_u_1)

        out = self.softmax(self.fc(self.linear(torch.flatten(diff_3_label, 1, 3))))
        return out, diff_1_label, diff_2_label, diff_3_label, diff_1_un_label, diff_2_un_label, diff_3_un_label


class Local_Spectral_feature_extraction(Module):
    def __init__(self, fea_in):  # ,fea_out,band_k):
        super(Local_Spectral_feature_extraction, self).__init__()
        self.GCN_1 = GraphConvolution(fea_in, 8)  # 3-8
        self.GCN_1_after = nn.Sequential(
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Dropout(0.2)
        )  # b*b*16
        self.GCN_2 = GraphConvolution(8, fea_in)
        self.GCN_2_after = nn.Sequential(
            nn.BatchNorm1d(fea_in),
            nn.ReLU(),
            nn.Dropout(0.2)
        )  # b*b*8
        # self.GCN_3 = GraphConvolution(8, 4)
        # self.GCN_3_after = nn.Sequential(
        #     nn.BatchNorm1d(4),
        #     nn.ReLU(),
        #     nn.Dropout(0.2)
        # )# b*b*4
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.sigmoid = nn.Sigmoid()  # band_weight

        # self.GCN_3 = GraphConvolution(8, 16)  # b*b*8
        # self.GCN_3_after = nn.Sequential(
        #     nn.BatchNorm1d(16),
        #     nn.ReLU(),
        #     nn.Dropout(0.2)
        # )
        # self.GCN_5 = GraphConvolution(8, 16)  # b*b*8
        # self.GCN_5_after = nn.Sequential(
        #     nn.BatchNorm1d(16),
        #     nn.ReLU(),
        #     nn.Dropout(0.2)
        # )
        #
        # self.GCN_4 = GraphConvolution(16, 3)  # b*b*8
        # self.GCN_4_after = nn.Sequential(
        #     nn.BatchNorm1d(3),
        #     nn.ReLU(),
        #     nn.Dropout(0.2))

    def forward(self, x1, x2, adj1, adj2, guide_1, guide_2, guide_3):
        x_11 = self.GCN_1(x1, adj1)
        x_1_1 = x_11 * guide_1.unsqueeze(1) * 0.2
        x1_1 = self.GCN_1_after(x_1_1)

        weight1 = self.avg(x1_1)
        weight1 = self.sigmoid(weight1)

        x_12 = self.GCN_2(weight1 * x1_1 + x1_1, adj1)
        x1_2 = x_12 * guide_2.unsqueeze(1) * 0.2 + x_12
        x1_3 = self.GCN_2_after(x1_2)

        x_21 = self.GCN_1(x2, adj2)
        x_2_1 = x_21 * guide_1.unsqueeze(1) * 0.2
        x2_1 = self.GCN_1_after(x_2_1)

        weight2 = self.avg(x2_1)
        weight2 = self.sigmoid(weight2)

        x_22 = self.GCN_2(weight2 * x2_1 + x2_1, adj2)
        x2_2 = x_22 * guide_2.unsqueeze(1) * 0.2 + x_22
        x2_3 = self.GCN_2_after(x2_2)

        return x1_3, x2_3, weight1, weight2, x1_1, x2_1
        # x1_14 = self.GCN_3(weight1*x1_3,adj1)
        # x1_14_2=x1_14*guide_3.unsqueeze(1)#+x3
        # x1_5 =self.GCN_3_after(x1_14_2)
        #
        # x1_6 = self.GCN_4(x1_5,adj1)
        # x1_7 =self.GCN_4_after(x1_6)

        # x_21 = self.GCN_1(x2, adj2)
        # x_2_1 = x_21 * guide_1.unsqueeze(1)
        # x2_1 = self.GCN_1_after(x_2_1)
        #
        # x_22 = self.GCN_2(x2_1, adj2)
        # x2_2 = x_22 * guide_2.unsqueeze(1)  # + x12
        # x2_3 = self.GCN_2_after(x2_2)
        #
        # weight2 = self.avg(x2_3)
        # weight2 = self.sigmoid(weight2)
        #
        # x2_14 = self.GCN_3(weight2 * x2_3, adj2)
        # x2_14_2 = x2_14 * guide_3.unsqueeze(1)  # +x3
        # x2_5 = self.GCN_3_after(x2_14_2)
        #
        # x2_6 = self.GCN_4(x2_5, adj2)
        # x2_7 = self.GCN_4_after(x2_6)


if __name__ == "__main__":
    net = MainModule(155)
    x1 = torch.randn(64, 155, 9, 9)
    x2 = torch.randn(64, 155, 9, 9)
    img = net(x1, x2, x1, x2)
