from typing import Union, List
import torch
from torch import nn
from torch.nn import functional as F

# ==============================================================================
# 1. 基础工具函数 (缺失的部分已补全)
# ==============================================================================

def square_distance(src, dst):
    """ 计算欧氏距离平方 """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist

def three_nn(xyz1, xyz2):
    """ 
    在 xyz1 (Sparse) 中寻找 xyz2 (Dense) 的 3 个最近邻 
    xyz1: [B, N, 3], xyz2: [B, M, 3]
    """
    dists = square_distance(xyz2, xyz1)
    dists, idx = dists.sort(dim=-1)
    dists, idx = dists[:, :, :3], idx[:, :, :3]
    return dists, idx

def three_interpolate(xyz1, xyz2, points1):
    """
    基于距离权重的线性插值 (消除马赛克，平滑边界)
    xyz1: [B, N, 3] (稀疏坐标)
    xyz2: [B, M, 3] (稠密坐标)
    points1: [B, N, C] (稀疏特征/Logits)
    """
    B, N, C = points1.shape
    M = xyz2.shape[1]
    
    dists, idx = three_nn(xyz1, xyz2)
    dists = torch.maximum(dists, torch.tensor(1e-10).to(dists.device))
    
    #反距离权重: 距离越近权重越大
    weight = 1.0 / dists
    weight = weight / torch.sum(weight, dim=-1).view(B, M, 1) # [B, M, 3]
    
    # Gather values
    # 为了简化 gather 操作，展平 batch 维度
    # points1: [B, N, C] -> [B*N, C]
    points1_flat = points1.view(B * N, C)
    
    # idx: [B, M, 3] -> 加上 batch 偏移量
    batch_offset = torch.arange(B, device=xyz1.device).view(B, 1, 1) * N
    idx_flat = (idx + batch_offset).view(-1) # [B*M*3]
    
    gathered_points = torch.index_select(points1_flat, 0, idx_flat) # [B*M*3, C]
    gathered_points = gathered_points.view(B, M, 3, C)
    
    # 加权求和
    interpolated = torch.sum(gathered_points * weight.unsqueeze(-1), dim=2) # [B, M, C]
    return interpolated

def index_points(points, idx):
    """
    根据索引取点 (纯 PyTorch 实现)
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S] or [B, S, K]
    Return:
        new_points:, indexed points data, [B, S, C] or [B, S, K, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long, device=device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points

def batch_index_select(data, inds, dim=0):
    """
    替代 torkit3d 的 batch_index_select
    Select data from batch using indices.
    """
    if inds.dim() == 1:
        inds = inds.unsqueeze(1)
        squeeze_output = True
    else:
        squeeze_output = False
        
    B = data.shape[0]
    view_shape = list(inds.shape)
    view_shape.extend([1] * (data.dim() - inds.dim())) 
    
    expand_shape = list(data.shape)
    expand_shape[0] = B
    expand_shape[dim] = inds.shape[1] 
    
    index = inds.view(view_shape).expand(expand_shape)
    out = torch.gather(data, dim, index)
    if squeeze_output:
        out = out.squeeze(1)
    return out

def sample_farthest_points(xyz, npoint):
    """
    纯 PyTorch 实现 FPS，替代 torkit3d
    Input:
        xyz: pointcloud data, [B, N, 3]
        npoint: number of samples
    Return:
        centroids: sampled pointcloud index, [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.ones(B, N, device=device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids

def knn_point(nsample, xyz, new_xyz):
    """
    Simple KNN for dense validation
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx

# ==============================================================================
# 2. Groupers & Sampling Logic
# ==============================================================================

def fps(points: torch.Tensor, num_samples: int):
    idx = sample_farthest_points(points, num_samples)
    sampled_points = batch_index_select(points, idx, dim=1)
    return sampled_points

def knn_points(p1, p2, k, sorted=True):
    distance = square_distance(p1, p2)  # B x M x P
    actual_k = min(k, distance.shape[2])  # 动态调整 k <= P
    if actual_k < k:
        print(f"Warning: Adjusted k from {k} to {actual_k} due to insufficient points.")
    knn_dist, knn_ind = torch.topk(distance, actual_k, dim=2, largest=False, sorted=sorted)
    # 如果 actual_k < k，需要填充 knn_ind 和 knn_dist 到 k
    if actual_k < k:
        pad_dist = torch.full((distance.shape[0], distance.shape[1], k - actual_k), float('inf'), device=distance.device)
        pad_ind = torch.full((distance.shape[0], distance.shape[1], k - actual_k), -1, dtype=torch.long, device=distance.device)  # -1 表示无效
        knn_dist = torch.cat([knn_dist, pad_dist], dim=2)
        knn_ind = torch.cat([knn_ind, pad_ind], dim=2)
    return knn_dist, knn_ind

class KNNGrouper(nn.Module):
    def __init__(self, num_groups, group_size, radius=None, centralize_features=False):
        super().__init__()
        self.num_groups = num_groups
        self.group_size = group_size
        self.radius = radius
        self.centralize_features = centralize_features

    def forward(self, xyz: torch.Tensor, features: torch.Tensor, use_fps=True):
        batch_size, num_points, _ = xyz.shape
        with torch.no_grad():
            if use_fps:
                fps_idx = sample_farthest_points(xyz.float(), self.num_groups)
                centers = batch_index_select(xyz, fps_idx, dim=1)
            else:
                fps_idx = torch.arange(self.num_groups, device=xyz.device)
                fps_idx = fps_idx.expand(batch_size, -1)
                centers = xyz[:, : self.num_groups]
            _, knn_idx = knn_points(centers, xyz, self.group_size)

        knn_idx = knn_idx.long() # Ensure LongTensor
        
        # Manually gather to avoid shape issues
        # centers: [B, G, 3], xyz: [B, N, 3]
        # knn_idx: [B, G, K]
        
        # Gather Neighbors XYZ
        nbr_xyz = index_points(xyz, knn_idx) # [B, G, K, 3]
        nbr_xyz = nbr_xyz - centers.unsqueeze(2)
        
        if self.radius is not None:
            nbr_xyz = nbr_xyz / self.radius

        # Gather Neighbors Features
        nbr_feats = index_points(features, knn_idx) # [B, G, K, C]

        group_feats = [nbr_xyz, nbr_feats]
        if self.centralize_features:
            center_feats = batch_index_select(features, fps_idx, dim=1)
            group_feats.append(nbr_feats - center_feats.unsqueeze(2))

        group_feats = torch.cat(group_feats, dim=-1)
        return dict(
            features=group_feats, centers=centers, knn_idx=knn_idx, fps_idx=fps_idx
        )

def group_with_centers_and_knn(
    xyz: torch.Tensor,
    features: torch.Tensor,
    centers: torch.Tensor,
    knn_idx: torch.Tensor,
    radius: float = None,
    centralize_features: bool = False,
    center_idx: torch.Tensor = None,
):
    # Functional version used by MaskEncoder
    # 1. Gather Coordinates
    grouped_coords = index_points(xyz, knn_idx) # [B, L, K, 3]
    grouped_coords_norm = grouped_coords - centers.unsqueeze(2)
    
    if radius is not None:
        grouped_coords_norm = grouped_coords_norm / radius

    # 2. Gather Features
    grouped_features = index_points(features, knn_idx) # [B, L, K, C]

    # 3. Concat
    # [LocalXYZ(3) + Features(C)]
    patches = torch.cat([grouped_coords_norm, grouped_features], dim=-1)
    
    return patches


class NNGrouper(nn.Module):
    def __init__(self, num_groups: int):
        super().__init__()
        self.num_groups = num_groups

    def forward(self, xyz: torch.Tensor, features: torch.Tensor):
        with torch.no_grad():
            fps_idx = sample_farthest_points(xyz.float(), self.num_groups)
            centers = batch_index_select(xyz, fps_idx, dim=1)
            _, nn_idx = knn_points(xyz, centers, 1)

        nn_idx = nn_idx.squeeze(-1)
        nbr_xyz = xyz - batch_index_select(centers, nn_idx, dim=1)
        dist = torch.linalg.norm(nbr_xyz, dim=-1, keepdim=True, ord=2)
        nbr_xyz = nbr_xyz / torch.clamp(dist, min=1e-8)

        group_feats = torch.cat([nbr_xyz, dist, features], dim=-1)
        return dict(features=group_feats, centers=centers, nn_idx=nn_idx)

def compute_interp_weights(query, key, k=3, eps=1e-8):
    dist, idx = knn_points(query, key, k)
    inv_dist = 1.0 / torch.clamp(dist.square(), min=eps)
    normalizer = torch.sum(inv_dist, dim=2, keepdim=True)
    weight = inv_dist / normalizer
    return idx, weight

def interpolate_features(x, index, weight):
    B, Nq, K = index.shape
    # Pure PyTorch gather implementation
    # x: [B, Nk, C]
    # index: [B, Nq, K]
    gathered = index_points(x, index) # [B, Nq, K, C]
    weighted = gathered * weight.unsqueeze(-1) # [B, Nq, K, C]
    return weighted.sum(dim=2) # [B, Nq, C]

def repeat_interleave(x, repeats, dim=0):
    return torch.repeat_interleave(x, repeats, dim=dim)

# ==============================================================================
# 3. Sampling Logic (Re-implemented with Pure PyTorch to avoid torkit3d dependency)
# ==============================================================================

@torch.no_grad()
def sample_prompts_adapter(points, gt_masks, pred_logits, threshold=None, is_eval=False):
    # Compatibility wrapper
    # In PTSOD V17.5 we implement our own sampling logic inside the model class
    # but we keep this for legacy support if needed
    if pred_logits is None:
        return sample_prompts(points, gt_masks, pred_logits, threshold)
    return sample_prompts(points, gt_masks, pred_logits, threshold)

@torch.no_grad()
def sample_prompts(points, gt_masks, pred_logits, threshold=None):
    batch_size, num_masks, _ = gt_masks.shape
    if pred_logits is None:
        diff_masks = gt_masks
    else:
        pred_logits = pred_logits.reshape(batch_size, num_masks, -1)
        if threshold is None: pred_masks = pred_logits > 0
        else: pred_masks = pred_logits.sigmoid() > threshold
        diff_masks = gt_masks != pred_masks

    prompt_coords, prompt_labels = [], []
    for i in range(batch_size):
        for j in range(num_masks):
            diff_inds = torch.nonzero(diff_masks[i, j]).squeeze(1)
            if len(diff_inds) == 0:
                diff_inds = torch.nonzero(gt_masks[i, j]).squeeze(1)
            
            if len(diff_inds) > 0:
                idx = diff_inds[torch.randint(0, len(diff_inds), [1])]
                prompt_coords.append(points[i][idx])
                prompt_labels.append(gt_masks[i, j][idx].float()) # Ensure float
            else:
                prompt_coords.append(torch.zeros(3, device=points.device))
                prompt_labels.append(torch.tensor(-1.0, device=points.device))

    prompt_coords = torch.stack(prompt_coords).unsqueeze(1) # [B*M, 1, 3]
    prompt_labels = torch.stack(prompt_labels).unsqueeze(1) # [B*M, 1]
    return prompt_coords, prompt_labels

@torch.no_grad()
def sample_furthest_points_from_border(coords, lables, gt):
    # Pure PyTorch Chamfer Distance simplified
    bg_inds = lables == 0
    fg_inds = lables == 1
    if bg_inds.sum() == 0 or fg_inds.sum() == 0: return None, None, -1
    
    fg_pts = coords[fg_inds]
    bg_pts = coords[bg_inds]
    
    # Simple Distance Matrix
    dists = torch.cdist(fg_pts.unsqueeze(0), bg_pts.unsqueeze(0)).squeeze(0)
    min_dists, _ = dists.min(dim=1)
    
    center_idx = torch.argmax(min_dists)
    center_coords = fg_pts[center_idx]
    center_dist = torch.max(min_dists)
    center_label = gt[fg_inds][center_idx]
    
    return center_coords[None, ...], center_label[None, ...], center_dist

# ==============================================================================
# 4. Encoders
# ==============================================================================

class PatchEncoder(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_dims: List[int]):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv1 = nn.Sequential(
            nn.Linear(in_channels, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Linear(hidden_dims[0], hidden_dims[0]),
        )
        self.conv2 = nn.Sequential(
            nn.Linear(hidden_dims[0] * 2, hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.GELU(),
            nn.Linear(hidden_dims[1], out_channels),
        )

    def forward(self, point_patches):
        # [Fix]: Handle 9-dim input (RelXYZ + AbsXYZ + RGB) -> 6-dim (RelXYZ + RGB)
        if point_patches.shape[-1] == 9:
            rel_xyz = point_patches[..., :3]
            rgb = point_patches[..., -3:]
            point_patches = torch.cat([rel_xyz, rgb], dim=-1)

        x = self.conv1(point_patches)
        y = torch.max(x, dim=-2, keepdim=True).values
        x = torch.cat([y.expand_as(x), x], dim=-1)
        x = self.conv2(x)
        y = torch.max(x, dim=-2).values
        return y