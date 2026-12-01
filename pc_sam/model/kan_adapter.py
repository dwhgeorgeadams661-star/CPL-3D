import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class KANLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        base_activation=nn.SiLU,
        grid_eps=0.02,
        grid_range=[-1, 1],
    ):
        super(KANLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (
                torch.arange(-spline_order, grid_size + spline_order + 1) * h
                + grid_range[0]
            )
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features, grid_size + spline_order)
        )
        self.spline_scaler = nn.Parameter(
            torch.Tensor(out_features, in_features)
        )

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (
                    torch.rand(self.grid_size + 1, self.in_features, self.out_features)
                    - 1 / 2
                )
                * self.scale_noise
                / self.grid_size
            )
            self.spline_weight.data.copy_(
                self.scale_spline
                * self.curve2coeff(
                    self.grid.T[self.spline_order : -self.spline_order],
                    noise,
                )
            )
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        grid: torch.Tensor = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, : -(k + 1)])
                / (grid[:, k:-1] - grid[:, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, k + 1 :] - x)
                / (grid[:, k + 1 :] - grid[:, 1:(-k)])
                * bases[:, :, 1:]
            )
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        assert y.size() == (x.size(0), self.in_features, self.out_features)
        A = self.b_splines(x).transpose(0, 1)
        B = y.transpose(0, 1)
        solution = torch.linalg.lstsq(A, B).solution
        result = solution.permute(2, 0, 1)
        return result.contiguous()

    def forward(self, x: torch.Tensor):
        # Support [B, N, C] input by reshaping
        original_shape = x.shape
        if x.dim() == 3:
            x = x.reshape(-1, self.in_features)

        base_output = F.linear(self.base_activation(x), self.base_weight)
        
        spline_basis = self.b_splines(x).view(x.size(0), -1)
        spline_weight = (
            self.spline_weight * self.spline_scaler.unsqueeze(-1)
        ).view(self.out_features, -1)
        
        spline_output = F.linear(spline_basis, spline_weight)
        
        output = base_output + spline_output
        
        if len(original_shape) == 3:
            output = output.reshape(original_shape[0], original_shape[1], self.out_features)
            
        return output

class MultiScaleKANAdapter(nn.Module):
    """
    [Advanced Strategy] 多尺度 KAN Adapter
    原理：利用不同 Grid Size 的 KAN 分别拟合特征的低频（整体形状）和高频（边缘细节）分量。
    """
    def __init__(self, in_dim, reduction=4, drop=0.):
        super().__init__()
        mid_dim = in_dim // reduction
        
        # 1. Down Projection
        self.down_proj = nn.Linear(in_dim, mid_dim)
        
        # 2. Split Processing (如同 Inception)
        # 将中间特征分为两半，一半走低频 KAN，一半走高频 KAN
        self.split_dim = mid_dim // 2
        
        # Path A: Low Frequency (Coarse Grid) - 拟合整体趋势
        self.kan_low = KANLinear(
            in_features=self.split_dim, 
            out_features=self.split_dim, 
            grid_size=3,        # 粗网格
            spline_order=3,
            scale_base=1.0,     # 基础线性部分权重较大
            scale_spline=0.8
        )
        
        # Path B: High Frequency (Fine Grid) - 拟合高频细节
        self.kan_high = KANLinear(
            in_features=self.split_dim, 
            out_features=self.split_dim, 
            grid_size=10,       # 细网格，捕捉剧烈变化
            spline_order=3,
            scale_base=0.5,     # 基础线性部分权重较小
            scale_spline=1.2    # 样条部分权重较大
        )
        
        # 特征交互 (简单的 Channel Shuffle 或 Linear 融合)
        self.fusion = nn.Linear(mid_dim, mid_dim)
        
        # 3. Up Projection
        self.up_proj = nn.Linear(mid_dim, in_dim)
        
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(drop)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # x: [B, N, C]
        
        # Bottleneck Flow
        out = self.norm(x)
        out = self.down_proj(out)
        out = self.act(out)
        
        # Split & Multi-Scale Processing
        # 假设 mid_dim 是偶数
        x1, x2 = torch.split(out, self.split_dim, dim=-1)
        
        y1 = self.kan_low(x1)   # 处理低频
        y2 = self.kan_high(x2)  # 处理高频
        
        # Concat & Fuse
        out = torch.cat([y1, y2], dim=-1)
        out = self.fusion(out) + out # 残差融合
        out = self.act(out)
        
        # Up Project
        out = self.up_proj(out)
        out = self.dropout(out)
        
        return out * self.scale

class ParallelAdapterWrapper(nn.Module):
    def __init__(self, original_mlp, adapter):
        super().__init__()
        self.original_mlp = original_mlp 
        self.adapter = adapter           

    def forward(self, x):
        # Parallel Execution: Original(x) + Adapter(x)
        orig_out = self.original_mlp(x)
        adapt_out = self.adapter(x)
        return orig_out + adapt_out