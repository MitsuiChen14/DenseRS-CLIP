import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset
from torchvision.transforms import v2
from PIL import Image

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC
    
class D2CImageDataset(Dataset):
    def __init__(self, img_dir):
        self.img_dir = img_dir
        self.teacher_image_size = 1024
        self.student_image_size = 224

        self.teacher_t = self._build_teacher_transform()
        self.student_t = self._build_student_transform()
        self.img_names = [
            f for f in os.listdir(img_dir)
            if os.path.isfile(os.path.join(img_dir, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))
        ]

    def _build_teacher_transform(self):
        return v2.Compose([
            v2.ToImage(),
            v2.Resize((self.teacher_image_size, self.teacher_image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143)),
        ])

    def _build_student_transform(self):
        return v2.Compose([
            v2.ToImage(),
            v2.Resize(self.student_image_size, interpolation=BICUBIC),  # resize to n_px
            v2.CenterCrop(self.student_image_size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
        ])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_names[idx])
        image = Image.open(img_path).convert("RGB")
        teacher_input = self.teacher_t(image)
        student_input = self.student_t(image)

        return teacher_input, student_input

class FeatureAligner(nn.Module):
    def __init__(self, dino_dim=1024, clip_dim=768, num_patches_clip=196):
        super().__init__()
        self.dino_dim = dino_dim
        self.clip_dim = clip_dim
        self.num_patches_clip = num_patches_clip  # H_c * W_c

        # 线性投影：DINO dim -> CLIP dim
        self.proj = nn.Linear(dino_dim, clip_dim)

    def forward(self, x):
        """
        x: [B, M, D_dino]  # M = H_d * W_d
        returns: [B, N, D_clip] where N = num_patches_clip
        """
        B, M, D = x.shape
        H_d = W_d = int(M ** 0.5)  # 假设是方形 grid
        H_c = W_c = int(self.num_patches_clip ** 0.5)

        # 1. 维度投影
        x = self.proj(x)  # [B, M, D_clip]

        # 2. Reshape to 2D
        x = x.permute(0, 2, 1).view(B, self.clip_dim, H_d, W_d)  # [B, D, H, W]

        # 3. 自适应池化到目标空间尺度
        x = F.adaptive_avg_pool2d(x, (H_c, W_c))  # [B, D_clip, H_c, W_c]

        # 4. Flatten back
        x = x.flatten(2).permute(0, 2, 1)  # [B, N, D_clip]
        return x

def mixed_distillation_loss(
    student_patch: torch.Tensor,        # 学生特征: [B, N, D]
    teacher_patch: torch.Tensor,        # 教师特征: [B, N, D]，已对齐
    temp: float = 4.0,                  # 温度参数（KL散度用）
    alpha: float = 0.5,                 # MSE 损失权重
    beta: float = 0.25,                  # Gram 损失权重
    gamma: float = 0.25,                 # KL 损失权重
    normalize: bool = True,             # 是否归一化特征
    patch_sampling_rate: float = 1.0,   # 随机采样比例（用于加速）
) -> torch.Tensor:
    """
    混合知识蒸馏损失（MSE + Gram + KL），输入必须是已对齐的 patch embeddings。
    
    Args:
        student_patch: [B, N, D] 学生模型的 patch tokens（已对齐）
        teacher_patch: [B, N, D] 教师模型的 patch tokens（已对齐）
        temp: KL 散度中的温度系数
        alpha, beta, gamma: 各项损失的加权系数
        normalize: 是否对特征进行 L2 归一化
        patch_sampling_rate: 采样部分 patches 计算损失以加速（0~1）

    Returns:
        total_loss: 标量损失值
        loss_dict: 包含各子项损失的字典，便于监控
    """
    B, N, D = student_patch.shape
    
    # 确保输入形状一致
    assert teacher_patch.shape == (B, N, D), \
        f"Teacher shape {teacher_patch.shape} does not match student {(B, N, D)}"

    # -------------------------------
    # Step 1: 可选 - 随机采样部分 patches（加速训练）
    # -------------------------------
    if patch_sampling_rate < 1.0 and patch_sampling_rate > 0.0:
        k = int(N * patch_sampling_rate)
        idx = torch.randperm(N, device=student_patch.device)[:k]  # GPU-friendly
        student = student_patch[:, idx, :]  # [B, K, D]
        teacher = teacher_patch[:, idx, :]  # [B, K, D]
    else:
        student = student_patch
        teacher = teacher_patch

    # -------------------------------
    # Step 2: 特征归一化（推荐开启）
    # -------------------------------
    if normalize:
        student = F.normalize(student, dim=-1)
        teacher = F.normalize(teacher, dim=-1)

    # -------------------------------
    # Step 3: 计算三种损失
    # -------------------------------

    # 1. 特征空间对齐：MSE Loss
    loss_mse = F.mse_loss(student, teacher) * 100

    # 2. 结构/关系对齐：Gram 矩阵 MSE Loss
    G_s = student @ student.transpose(-2, -1)  # [B, K, K]
    G_t = teacher @ teacher.transpose(-2, -1)
    loss_gram = F.mse_loss(G_s, G_t) * 10

    # 3. 分布对齐：KL 散度（基于 token 相似性矩阵）
    sim_s = student @ student.transpose(-2, -1) / temp  # [B, K, K]
    sim_t = teacher @ teacher.transpose(-2, -1) / temp

    P_s = F.log_softmax(sim_s, dim=-1)  # student 输出 log-prob
    P_t = F.softmax(sim_t, dim=-1)      # teacher 输出 prob

    loss_kl = F.kl_div(P_s, P_t, reduction='batchmean')

    # -------------------------------
    # Step 4: 加权混合损失
    # -------------------------------
    total_loss = alpha * loss_mse + beta * loss_gram + gamma * loss_kl

    # 返回总损失 + 监控信息
    return total_loss, {
        'loss_mse': loss_mse.item(),
        'loss_gram': loss_gram.item(),
        'loss_kl': loss_kl.item(),
        'total': total_loss.item()
    }  