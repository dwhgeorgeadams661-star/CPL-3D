import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np

# ==============================================================================
# Foundation Model Core Components (SAM)
# ==============================================================================
from models.pc_sam.model.pc_encoder import PointCloudEncoder, PatchEmbed
from models.pc_sam.model.mask_decoder import MaskDecoder, AuxInputs
from models.pc_sam.model.transformer import TwoWayTransformer
from models.pc_sam.model.prompt_encoder import MaskEncoder, PositionEmbeddingRandom
from models.pc_sam.model.pc_sam import PointCloudSAM

# ==============================================================================
# Utility: Spatial Feature Broadcasting
# ==============================================================================
def scatter_patch_to_point(patch_feats, knn_idx, N):
    B, L, C = patch_feats.shape
    K = knn_idx.shape[-1]
    device = patch_feats.device
    dtype = patch_feats.dtype
    
    patch_feats_expanded = patch_feats.unsqueeze(2).expand(B, L, K, C)
    patch_feats_flat = patch_feats_expanded.reshape(B, L*K, C)
    idx_flat = knn_idx.reshape(B, L*K).unsqueeze(-1).expand(-1, -1, C)
    
    point_feats = torch.zeros(B, N, C, device=device, dtype=dtype)
    count_map = torch.zeros(B, N, 1, device=device, dtype=dtype)
    
    point_feats.scatter_add_(1, idx_flat, patch_feats_flat)
    ones_flat = torch.ones(B, L*K, 1, device=device, dtype=dtype)
    idx_flat_count = knn_idx.reshape(B, L*K).unsqueeze(-1)
    count_map.scatter_add_(1, idx_flat_count, ones_flat)
    
    return point_feats / (count_map + 1e-6)

# ==============================================================================
# Innovation 1: Geometry-Aware Saliency Prior Network
# ==============================================================================
class GeoAwareSaliencyHead(nn.Module):
    def __init__(self, in_dim=256, k=16):
        super().__init__()
        self.k = k
        self.dim_reduce = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2)
        )
        self.local_agg = nn.Sequential(
            nn.Conv2d(128 * 2, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), 
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, coords, feats):
        B, N, C = feats.shape
        x = self.dim_reduce(feats)
        dist = torch.cdist(coords, coords)
        _, knn_idx = dist.topk(k=self.k, dim=-1, largest=False)
        batch_idx = torch.arange(B, device=x.device).view(B, 1, 1).expand(-1, N, self.k)
        knn_feats = x[batch_idx, knn_idx] 
        center_feats = x.unsqueeze(2).expand_as(knn_feats)
        graph_feats = torch.cat([knn_feats - center_feats, center_feats], dim=-1)
        graph_feats = graph_feats.permute(0, 3, 1, 2).contiguous()
        agg_feats = self.local_agg(graph_feats).max(dim=-1)[0].transpose(1, 2)
        final_feats = torch.cat([x, agg_feats], dim=-1) 
        logits = self.classifier(final_feats)
        return logits

class BoundaryDetectionHead(nn.Module):
    def __init__(self, in_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# Innovation 2: Prior-Modulated Implicit Prompt Translator (PM-IPT)
# ==============================================================================
class ImplicitPromptTranslator(nn.Module):
    """
    彻底抛弃 Concat。
    采用条件特征调制 (Feature Modulation) 范式：
    - U (不确定度) 和 Edge 作为 Scale (权重开关)，点亮边界几何细节
    - P_fg (概率) 作为 Shift (语义极性偏移)，分离前景/背景簇
    """
    def __init__(self, embed_dim=256, num_tokens=4):
        super().__init__()
        self.num_tokens = num_tokens
        # 可学习的隐式纠错令牌 (Query Tokens)
        self.query_embed = nn.Parameter(torch.randn(1, num_tokens, embed_dim))
        
        # 空间编码器
        self.coord_pe = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, embed_dim)
        )
        
        # 调制信号生成器
        self.scale_net = nn.Linear(1 + 1, embed_dim) # uncertainty(1) + edge(1)
        self.shift_net = nn.Linear(1, embed_dim)     # p_fg(1)
        
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, coords, feats, p_fg, uncertainty, edge_prob):
        B, N, C = feats.shape
        q = self.query_embed.expand(B, -1, -1) 

        # 1. 空间位置锚定
        aware_feats = feats + self.coord_pe(coords)

        # 2. 条件先验调制 (Modulation) - 核心逻辑：
        # 计算缩放因子 gamma (结合不确定度和边界)
        # 不确定度越高、边缘越明显的地方，gamma 越大，特征响应越强
        gamma = F.softplus(self.scale_net(torch.cat([uncertainty, edge_prob], dim=-1)))
        
        # 计算偏移因子 beta (基于前景概率)
        beta = self.shift_net(p_fg)
        
        # 执行调制：F_mod = F * (1 + gamma) + beta
        modulated_feats = aware_feats * (1.0 + gamma) + beta

        # 3. 注意力蒸馏：Query 自动寻找被“点亮”且“极性分离”后的边界精华
        attn_out, _ = self.cross_attn(q, modulated_feats, modulated_feats)
        sparse_embeddings = self.norm(q + attn_out)
        
        return sparse_embeddings 

# ==============================================================================
# Innovation 3: Fully Autonomous Closed-Loop Framework
# ==============================================================================
class PTSOD_ISPT_Pure(PointCloudSAM):
    def __init__(self, checkpoint_path=None, iter_steps=3):
        decoder_dim = 256        
        
        print("Initializing PTSOD_ISPT_Pure (Prior-Modulated, 100% Autonomous)...")
        image_encoder = timm.create_model("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", pretrained=False, img_size=448)
        patch_embed = PatchEmbed(6, 512, 1024, 64)
        pc_encoder = PointCloudEncoder(patch_embed, image_encoder, decoder_dim) 
        
        mask_encoder = MaskEncoder(decoder_dim)
        transformer = TwoWayTransformer(depth=2, embedding_dim=decoder_dim, num_heads=8, mlp_dim=2048)
        mask_decoder = MaskDecoder(transformer_dim=decoder_dim, transformer=transformer, num_multimask_outputs=3)
        
        super().__init__(pc_encoder, mask_encoder, mask_decoder, prompt_iters=iter_steps)
        
        self.pe_layer = PositionEmbeddingRandom(num_pos_feats=128)
        self.saliency_head = GeoAwareSaliencyHead(in_dim=decoder_dim, k=16)
        self.edge_head = BoundaryDetectionHead(decoder_dim) 
        self.ispt_module = ImplicitPromptTranslator(embed_dim=decoder_dim, num_tokens=4)
        
        self.iter_steps = iter_steps

        if checkpoint_path:
            self._load_weights_safely(checkpoint_path)

    def _load_weights_safely(self, path):
        print(f"Loading weights from {path}...")
        try:
            state_dict = torch.load(path, map_location='cpu')
            if 'model' in state_dict: state_dict = state_dict['model']
            new_sd = {k.replace("module.", ""): v for k, v in state_dict.items()}
            self.load_state_dict(new_sd, strict=False)
            print("Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")

    def forward(self, coords, features, gt_masks=None, epoch=0, is_stage1=False):
        if coords.min() >= 0.0: coords = coords - 0.5
        B, N, _ = coords.shape
        
        # --- Stage 1: Endogenous Prior Generation ---
        pc_embeddings_patch, patches = self.pc_encoder(coords, features)
        knn_idx = patches["knn_idx"]
        centers = patches["centers"] 
        dense_feats = scatter_patch_to_point(pc_embeddings_patch, knn_idx, N) 
        
        saliency_logits = self.saliency_head(coords, dense_feats) 
        edge_logits = self.edge_head(dense_feats)
        
        init_p_fg = torch.sigmoid(saliency_logits)
        init_uncertainty = 1.0 - torch.abs(2.0 * init_p_fg - 1.0)
        
        if is_stage1:
            return {
                "saliency_logits": saliency_logits,
                "edge_logits": edge_logits,
                "uncertainty": init_uncertainty,
                "pc_embeddings": dense_feats 
            }

        # --- Stage 2: Uncertainty-Aware Adaptive Refinement ---
        outputs = []
        fixed_edge_prob = torch.sigmoid(edge_logits).detach()
        fixed_saliency_logits = saliency_logits.detach()
        
        curr_mask_logits = fixed_saliency_logits.clone()
        if self.training:
            curr_mask_logits = curr_mask_logits + torch.randn_like(curr_mask_logits) * 1.5

        pc_pe = self.pe_layer(centers)
        aux_inputs = AuxInputs(coords=coords, features=features, centers=centers)
        
        for i in range(self.iter_steps):
            
            # 1. 动态认知评估
            curr_p_fg = torch.sigmoid(curr_mask_logits).detach()
            curr_uncertainty = 1.0 - torch.abs(2.0 * curr_p_fg - 1.0) # [B, N, 1]
            
            # 2. 调用 PM-IPT 生成条件纠错 Token
            # 注意：这里我们给游标提供了物理边缘、当前概率、当前不确定度进行三位一体调制
            sparse_embeddings = self.ispt_module(
                coords, dense_feats, curr_p_fg, curr_uncertainty, fixed_edge_prob
            )
            
            # 3. 动态掩码矫正 (Uncertainty-Guided Mask Rectification)
            # 策略：主动清空底稿中的高熵区域(模糊边界)，逼迫模型根据纠错 Token 重绘
            rectified_mask_input = curr_mask_logits.squeeze(-1) * (1.0 - curr_uncertainty.squeeze(-1))
            
            # 初始步 Context Dropout
            if self.training and i == 0:
                max_dropout_prob = 0.8
                current_dropout_prob = 0.2 + (max_dropout_prob - 0.2) * min(1.0, epoch / 40.0)
                if torch.rand(1).item() < current_dropout_prob:
                    rectified_mask_input = None  
            
            dense_embeddings = self.mask_encoder(rectified_mask_input, coords, centers, knn_idx)

            # 4. 解码
            masks, iou_preds = self.mask_decoder(
                pc_embeddings_patch, pc_pe, sparse_embeddings, dense_embeddings,
                aux_inputs=aux_inputs, multimask_output=True
            )
            
            best_idx = torch.argmax(iou_preds, dim=1)
            batch_idx = torch.arange(B, device=coords.device)
            best_mask_logits = masks[batch_idx, best_idx].unsqueeze(1) 
            
            # 5. 残差锚定：融合新预测与初始底稿，抑制迭代中的结构漂移
            curr_mask_logits = (best_mask_logits.detach().permute(0, 2, 1) * 0.9) + (fixed_saliency_logits * 0.1)
            
            outputs.append({
                "masks": masks,
                "iou_preds": iou_preds,
                "best_idx": best_idx,
                "saliency_logits": saliency_logits, 
                "edge_logits": edge_logits,
                "uncertainty": curr_uncertainty 
            })

        return outputs