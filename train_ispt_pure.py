import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import argparse
import numpy as np
import random
import open3d as o3d  # <--- 确保这一行存在！
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler

try:
    from datautils import PCSODDataset
    # 导入刚才那份极致纯净版模型代码 (请确保文件名一致)
    from models.models_ispt_pure import PTSOD_ISPT_Pure 
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please ensure 'datautils.py' and your model file are correctly placed.")
    exit(1)

# ==============================================================================
# HELPER FUNCTIONS (几何特征提取与数据增强)
# ==============================================================================
def get_knn_idx(coords, k=16):
    dist = torch.cdist(coords, coords) 
    _, idx = dist.topk(k=k, dim=-1, largest=False)
    return idx

def extract_boundary_gt(mask, coords, k=16):
    """动态生成 3D 边缘 GT，用于辅助监督 BoundaryHead，给 ISPT 提供强力先验"""
    B, N = mask.shape
    idx = get_knn_idx(coords, k=k)
    batch_idx = torch.arange(B, device=mask.device).view(B, 1, 1).expand(-1, N, k)
    
    neighbor_masks = mask[batch_idx, idx] 
    local_mean = neighbor_masks.mean(dim=-1)
    boundary_mask = (local_mean > 0.15) & (local_mean < 0.85)
    return boundary_mask.float()

def normalize_batch(pts):
    """物理空间归一化"""
    p_min = pts.min(1, keepdim=True)[0]
    p_max = pts.max(1, keepdim=True)[0]
    center = (p_min + p_max) / 2
    pts_centered = pts - center
    scale = (p_max - p_min).max(2, keepdim=True)[0] + 1e-6
    return pts_centered / scale, center, scale

def augment_point_cloud(pts):
    """3D 点云刚性数据增强"""
    B, N, _ = pts.shape
    device = pts.device
    theta = torch.rand(B, device=device) * 2 * np.pi
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    zeros = torch.zeros(B, device=device)
    ones = torch.ones(B, device=device)
    rot_mat = torch.stack([
        torch.stack([cos_t, -sin_t, zeros], dim=1),
        torch.stack([sin_t, cos_t, zeros], dim=1),
        torch.stack([zeros, zeros, ones], dim=1)
    ], dim=1)
    pts = torch.bmm(pts, rot_mat)
    scale = torch.rand(B, 1, 1, device=device) * 0.4 + 0.8 
    pts = pts * scale
    pts = pts + torch.randn(B, N, 3, device=device).clamp(-0.05, 0.05) * 0.01
    return pts

# ==============================================================================
# LOSS FUNCTIONS (多任务结构监督)
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        pred = pred.float()
        target = target.float()
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.mean()

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.float()
        target = target.float()
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()

class FullLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.focal = FocalLoss()
        self.dice = DiceLoss()
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()

    def structure_loss(self, pred, mask):
        return self.focal(pred, mask) + self.dice(pred, mask)

    def forward(self, outputs, gt_mask, coords, is_stage1=False):
        gt_mask = gt_mask.float()
        loss_dict = {}
        total_loss = 0.0

        if is_stage1:
            # 监督小脑画的底稿
            sal_logits = torch.clamp(outputs['saliency_logits'].squeeze(-1), min=-50, max=50) 
            loss_sal = self.structure_loss(sal_logits, gt_mask)
            
            # 监督物理边缘预测 (供 Stage 2 的 ISPT 提取先验)
            edge_logits = torch.clamp(outputs['edge_logits'].squeeze(-1), min=-50, max=50)
            gt_edge = extract_boundary_gt(gt_mask, coords).to(edge_logits.device)
            loss_edge = self.bce(edge_logits.float(), gt_edge.float()) * 5.0
            
            total_loss = loss_sal + loss_edge
            loss_dict = {'L_Sal': loss_sal.item(), 'L_Edge': loss_edge.item()}
            return total_loss, loss_dict

        else:
            total_mask_loss = 0.0
            total_iou_loss = 0.0
            num_steps = len(outputs)
            
            # 指数衰减权重：越往后的迭代步，权重越大。逼迫模型在每一步都必须有进步。
            gammas = [0.5 ** (num_steps - i - 1) for i in range(num_steps)]
            
            for i, res in enumerate(outputs):
                best_idx = res['best_idx']
                batch_idx = torch.arange(len(gt_mask), device=gt_mask.device)
                pred_mask = torch.clamp(res['masks'][batch_idx, best_idx], min=-50, max=50)
                
                l_mask = self.structure_loss(pred_mask, gt_mask)
                total_mask_loss += l_mask * gammas[i]
                
                with torch.no_grad():
                    pred_prob = torch.sigmoid(pred_mask)
                    inter = (pred_prob * gt_mask).sum(1)
                    union = pred_prob.sum(1) + gt_mask.sum(1) - inter
                    iou_gt = inter / (union + 1e-6)
                
                pred_iou = res['iou_preds'][batch_idx, best_idx]
                l_iou = self.mse(pred_iou.float(), iou_gt.float())
                total_iou_loss += l_iou * gammas[i]

            total_loss = total_mask_loss + total_iou_loss 
            loss_dict = {'L_Mask': total_mask_loss.item(), 'L_IoU': total_iou_loss.item()}
            return total_loss, loss_dict

# ==============================================================================
# VISUALIZATION & LOGGING
# ==============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_logger(save_dir, stage):
    os.makedirs(save_dir, exist_ok=True)
    log_file = f"{save_dir}/train_stage{stage}.log"
    logger = logging.getLogger()
    logger.handlers = []
    logging.basicConfig(
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()], 
        level=logging.INFO, 
        format='%(asctime)s - %(message)s', force=True
    )
    return logger

def compute_metrics(logits, gt_masks):
    with torch.no_grad():
        probs = torch.sigmoid(logits.float())
        preds = (probs > 0.5).float()
        mae = torch.abs(probs - gt_masks.float()).mean()
        inter = (preds * gt_masks.float()).sum(dim=1)
        union = preds.sum(dim=1) + gt_masks.float().sum(dim=1) - inter
        iou = (inter + 1e-5) / (union + 1e-5)
    return mae.item(), iou.mean().item()

class Visualizer:
    def __init__(self, save_dir):
        self.save_dir = os.path.join(save_dir, "vis_output")
        os.makedirs(self.save_dir, exist_ok=True)

    def _write_ply(self, path, points, colors):
        """修复了 Open3D Color Clamp 警告，强制颜色限制在 0.0~1.0 之间"""
        colors = np.clip(colors, 0.0, 1.0)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        o3d.io.write_point_cloud(path, pcd)

    def save_sample(self, points, gt_mask, model_outputs, epoch, batch_idx, prefix="Train", is_stage1=False):
        sample_dir = os.path.join(self.save_dir, f"Ep{epoch}_{prefix}_Sample{batch_idx}")
        os.makedirs(sample_dir, exist_ok=True)
        N = points.shape[0]
        
        # 1. 保存 GT
        colors_gt = np.ones((N, 3)) * 0.4 # 底色深灰
        colors_gt[gt_mask > 0.5] = [0, 1.0, 0] # 目标亮绿
        self._write_ply(os.path.join(sample_dir, "GT.ply"), points, colors_gt)
        
        # 2. Stage 1 可视化
        if is_stage1:
            sal_logits = model_outputs['saliency_logits'][0].detach().cpu().numpy().flatten()
            sal_prob = 1.0 / (1.0 + np.exp(-np.clip(sal_logits, -80, 80)))
            colors_sal = np.zeros((N, 3))
            colors_sal[:, 0] = sal_prob
            self._write_ply(os.path.join(sample_dir, "S1_Sal_Prob.ply"), points, colors_sal)
            
            # 绘制静态的不确定度热力图
            uncertainty = model_outputs['uncertainty'][0].detach().cpu().numpy().flatten()
            colors_unc = np.zeros((N, 3))
            colors_unc[:, 0] = uncertainty          
            colors_unc[:, 2] = (1.0 - uncertainty) * 0.5 # 压暗蓝色背景
            self._write_ply(os.path.join(sample_dir, "S1_Uncertainty.ply"), points, colors_unc)
            return

        # 3. Stage 2 迭代掩码与动态不确定度输出
        for iter_i, out in enumerate(model_outputs):
            best_idx = out['best_idx'][0]
            mask_logits = out['masks'][0, best_idx].detach().cpu().numpy().flatten()
            mask_prob = 1.0 / (1.0 + np.exp(-np.clip(mask_logits, -80, 80)))
            
            colors_vis = np.ones((N, 3)) * 0.15 # 背景深蓝黑
            colors_vis[mask_prob > 0.5] = [0.0, 1.0, 1.0] # 预测前景亮青色
            self._write_ply(os.path.join(sample_dir, f"Iter_{iter_i}_Mask.ply"), points, colors_vis)
            
            # 保存这一轮大模型精修后的动态不确定度图
            if 'uncertainty' in out:
                unc = out['uncertainty'][0].detach().cpu().numpy().flatten()
                colors_unc = np.zeros((N, 3))
                colors_unc[:, 0] = unc           
                colors_unc[:, 2] = (1.0 - unc) * 0.5  
                self._write_ply(os.path.join(sample_dir, f"Iter_{iter_i}_Uncertainty.ply"), points, colors_unc)

# ==============================================================================
# TRAINING LOOPS (两阶段对齐训练范式)
# ==============================================================================

def train_stage1(args, model, device):
    logger = get_logger(args.save_dir, 1)
    logger.info(">>> STAGE 1: Pretraining Geo-Aware Saliency Head <<<")
    vis = Visualizer(args.save_dir)
    
    # 严格冻结主干和 Decoder，只训练 Saliency Head 和 Edge Head
    for n, p in model.named_parameters(): p.requires_grad = False
    trainable_names = ["pc_encoder", "saliency_head", "edge_head"]
    for n, p in model.named_parameters():
        if any(t in n for t in trainable_names): p.requires_grad = True
            
    params = [p for p in model.parameters() if p.requires_grad]
    
    opt = AdamW(params, lr=args.lr_stage1, weight_decay=args.weight_decay)
    sch = CosineAnnealingLR(opt, args.epochs_stage1, eta_min=1e-6)
    scaler = GradScaler()
    criterion = FullLoss().to(device)
    
    train_dl = DataLoader(PCSODDataset(args.data_root, 'train', args.n_points), 
                          args.batch_size, shuffle=True, num_workers=4, drop_last=True)
    
    best_loss = float('inf')

    for ep in range(args.epochs_stage1):
        model.train()
        stats = {'loss': 0, 'mae': 0, 'iou': 0}
        pbar = tqdm(train_dl, desc=f"[S1] Ep {ep+1}")
        
        for i, batch in enumerate(pbar):
            pts, gt = batch['points'].to(device), batch['gt_masks'].to(device)
            pts = augment_point_cloud(pts)
            pts, _, _ = normalize_batch(pts)
            
            with autocast():
                out = model(pts, pts, is_stage1=True)
                loss, _ = criterion(out, gt, pts, is_stage1=True)
            
            if torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad(); continue
            
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(opt)
            scaler.update()
            
            sal_logits = out['saliency_logits'].squeeze(-1)
            mae, iou = compute_metrics(sal_logits, gt)
            
            stats['loss'] += loss.item()
            stats['mae'] += mae
            stats['iou'] += iou
            
            pbar.set_postfix({'L': f"{loss.item():.3f}", 'IoU': f"{iou:.3f}"})
            
            if i == 0 and (ep % 5 == 0):
                vis.save_sample(pts[0].detach().cpu().numpy(), gt[0].detach().cpu().numpy(), 
                                out, ep, 0, is_stage1=True)
            
        sch.step()
        n_b = max(1, len(train_dl))
        avg_loss = stats['loss'] / n_b
        
        logger.info(f"Ep {ep+1} | Loss: {avg_loss:.4f} | MAE: {stats['mae']/n_b:.4f} | IoU: {stats['iou']/n_b:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f"{args.save_dir}/stage1_best.pth")
            logger.info(f"    ★ Saved Best Model (Loss: {best_loss:.4f})")

def train_stage2(args, model, device):
    logger = get_logger(args.save_dir, 2)
    logger.info(">>> STAGE 2: End-to-End Implicit Prompt Translator (ISPT) Training <<<")
    vis = Visualizer(args.save_dir)
    
    s1_path = f"{args.save_dir}/stage1_best.pth"
    if os.path.exists(s1_path):
        logger.info(f"Loading Stage 1 weights from {s1_path}")
        model._load_weights_safely(s1_path)
    else:
        logger.warning("Stage 1 weights not found! Training from scratch.")

    # === 关键防遗忘冻结策略 ===
    # 将先验知识库（Backbone, Saliency Head, Edge Head）彻底封死！
    # 只允许大模型解码器（Decoder）和 隐式提示游标（ISPT）在对抗中学习纠错
    for n, p in model.named_parameters():
        if "pc_encoder" in n or "saliency_head" in n or "edge_head" in n:
            p.requires_grad = False
        else:
            p.requires_grad = True

    # 学习率分层衰减 (Layer-wise LR Decay)
    # ISPT 是全新初始化的，需要大火力(x5)；Decoder 是老功臣，只需要微调
    ispt_params = [p for n, p in model.named_parameters() if "ispt_module" in n and p.requires_grad]
    decoder_params = [p for n, p in model.named_parameters() if "ispt_module" not in n and p.requires_grad]

    opt = AdamW([
        {'params': ispt_params, 'lr': args.lr_stage2 * 5.0}, 
        {'params': decoder_params, 'lr': args.lr_stage2}     
    ], weight_decay=args.weight_decay)

    sch = CosineAnnealingLR(opt, args.epochs_stage2, eta_min=1e-7)
    scaler = GradScaler()
    criterion = FullLoss().to(device)
    
    train_dl = DataLoader(PCSODDataset(args.data_root, 'train', args.n_points), args.batch_size, True, num_workers=4, drop_last=True)
    val_dl = DataLoader(PCSODDataset(args.data_root, 'test', args.n_points), 1, False, num_workers=4)
    
    best_iou = 0.0
    
    for ep in range(args.epochs_stage2):
        model.train()
        stats = {'loss': 0, 'mae': 0, 'iou': 0}
        pbar = tqdm(train_dl, desc=f"[S2] Ep {ep+1}")
        
        for i, batch in enumerate(pbar):
            pts, gt = batch['points'].to(device), batch['gt_masks'].to(device)
            pts = augment_point_cloud(pts)
            pts, _, _ = normalize_batch(pts)
            
            with autocast():
                # 注意：这里传了 epoch，会触发模型内部的 Dropout 对抗强度衰减
                outputs = model(pts, pts, gt_masks=gt, epoch=ep, is_stage1=False)
                loss, _ = criterion(outputs, gt, pts, is_stage1=False)
                loss = loss / args.accum_steps
            
            if torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad(); continue

            scaler.scale(loss).backward()
            
            if (i + 1) % args.accum_steps == 0:
                scaler.unscale_(opt)
                # 强效梯度裁剪，保证在剧烈的对抗噪声下 ISPT 不会崩溃
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad()
                
            stats['loss'] += loss.item() * args.accum_steps
            
            with torch.no_grad():
                last_out = outputs[-1]
                batch_idx = torch.arange(len(pts), device=device)
                best_logits = last_out['masks'][batch_idx, last_out['best_idx']]
                mae, iou = compute_metrics(best_logits, gt)
                stats['mae'] += mae; stats['iou'] += iou
            
            pbar.set_postfix({'L': f"{stats['loss']/(i+1):.3f}", 'IoU': f"{stats['iou']/(i+1):.3f}"})
            
            if i == 0:
                vis_outs = [{k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in o.items()} for o in outputs]
                vis.save_sample(pts[0].detach().cpu().numpy(), gt[0].detach().cpu().numpy(), vis_outs, ep, 0, is_stage1=False)

        sch.step()
        tr_loss = stats['loss'] / len(train_dl)
        
        if (ep + 1) % args.val_freq == 0:
            val_iou = validate_stage2(model, val_dl, device, vis, ep)
            logger.info(f"Ep {ep+1} | Loss: {tr_loss:.4f} | Tr IoU: {stats['iou']/len(train_dl):.4f} | Val IoU: {val_iou:.4f}")
            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(model.state_dict(), f"{args.save_dir}/stage2_best.pth")
                logger.info(f"    ★ Saved Best Model (IoU: {best_iou:.4f})")
        else:
            logger.info(f"Ep {ep+1} | Loss: {tr_loss:.4f}")

@torch.no_grad()
def validate_stage2(model, val_dl, device, vis, epoch):
    model.eval()
    iou_sum = 0
    count = 0
    for i, batch in enumerate(tqdm(val_dl, desc="Validating", leave=False)):
        pts, gt = batch['points'].to(device), batch['gt_masks'].to(device)
        pts, _, _ = normalize_batch(pts)
        
        with autocast():
            # 设 epoch=9999 是为了彻底关闭内部所有的对抗 Dropout 和 Noise 注入
            # 在极其纯净的无偏环境下测试模型的硬实力
            outputs = model(pts, pts, gt_masks=gt, epoch=9999, is_stage1=False)
            last_out = outputs[-1]
            best_logits = last_out['masks'][0, last_out['best_idx']]
            _, iou = compute_metrics(best_logits, gt)
            
        iou_sum += iou
        count += 1
        
        if i < 2:
            vis_outs = [{k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in o.items()} for o in outputs]
            vis.save_sample(pts[0].detach().cpu().numpy(), gt[0].detach().cpu().numpy(), vis_outs, epoch, i, prefix="Val", is_stage1=False)
            
    return iou_sum / count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--data_root", default="./Data/data")
    parser.add_argument("--save_dir", default="./output_ispt_pure") 
    parser.add_argument("--ckpt_path", default="./checkpoint/point_sam_vit.pth")  # /checkpoint/point_sam_vit.pth
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_points", type=int, default=4096)
    parser.add_argument("--iter_steps", type=int, default=3) 
    parser.add_argument("--epochs_stage1", type=int, default=80)
    
    parser.add_argument("--epochs_stage2", type=int, default=120) 
    parser.add_argument("--lr_stage1", type=float, default=5e-4)
    # 基础学习率设定为 2e-5，ISPT 将以 1e-4 的 5倍高转速狂奔
    parser.add_argument("--lr_stage2", type=float, default=2e-5) 
    
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--val_freq", type=int, default=5)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = PTSOD_ISPT_Pure(checkpoint_path=args.ckpt_path, iter_steps=args.iter_steps).to(device)
    
    if args.stage == 1:
        train_stage1(args, model, device)
    else:
        train_stage2(args, model, device)