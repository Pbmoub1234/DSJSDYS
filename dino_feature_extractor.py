# DINOv2 特征提取器模块
# 使用预训练的 DINOv2 模型从图像中提取深度特征

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import os


class DINOv2FeatureExtractor:
    # DINOv2 特征提取器
    
    def __init__(self, model_name='dinov2_vits14', device=None):
        # 初始化 DINOv2 特征提取器（使用官方预训练模型）
        import threading
        import sys
        
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 支持离线模式：如果是打包后的程序，设置TORCH_HOME
        if getattr(sys, 'frozen', False):
            if hasattr(sys, '_MEIPASS'):
                # PyInstaller 单文件模式
                base_dir = sys._MEIPASS
                os.environ['TORCH_HOME'] = base_dir
            else:
                # PyInstaller 目录模式
                base_dir = os.path.dirname(sys.executable)
                os.environ['TORCH_HOME'] = base_dir
        
        # 加载预训练模型
        print(f"加载 DINOv2 预训练模型: {model_name}")
        self.model = torch.hub.load('facebookresearch/dinov2', model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 添加线程锁以支持多线程访问（PyTorch模型在多线程访问时需要锁）
        self._lock = threading.Lock()
        
        # 获取模型参数
        self.patch_size = self.model.patch_size
        self.embed_dim = self.model.embed_dim
        
        # 图像预处理
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"模型加载完成 - Patch大小: {self.patch_size}, 特征维度: {self.embed_dim}")
    
    def preprocess_image(self, image_path, target_size=None, image_array=None, max_size=None, fast_resize=False):

        # 预处理图像



        # 如果提供了图像数组，直接使用
        if image_array is not None:
            # 确保是RGB格式
            if len(image_array.shape) == 2:
                image_array = np.repeat(image_array[:, :, np.newaxis], 3, axis=2)
            elif image_array.shape[2] > 3:
                image_array = image_array[:, :, :3]
            
            original_image = image_array
            # 快速模式直接使用numpy数组，避免PIL转换开销
            image_np = image_array.astype(np.uint8)
            # 始终准备一个PIL副本，便于在需要时调用resize
            image = Image.fromarray(image_np)
        else:
            # 加载图像
            image = Image.open(image_path).convert('RGB')
            original_image = np.array(image)
            image_np = original_image.astype(np.uint8)
        
        # 如果设置了最大尺寸限制，且图像超过限制，先进行初步缩放
        if image_np is not None:
            h, w = image_np.shape[:2]
        elif image is not None:
            w, h = image.size
        else:
            raise ValueError("Both image_np and image are None")
            
        if max_size and (h > max_size[0] or w > max_size[1]):
            # 计算缩放比例，保持宽高比
            scale_h = max_size[0] / h if h > max_size[0] else 1.0
            scale_w = max_size[1] / w if w > max_size[1] else 1.0
            scale = min(scale_h, scale_w)
            
            new_w_pre = int(w * scale)
            new_h_pre = int(h * scale)
            print(f"图像过大 ({w}x{h})，先缩放到: {new_w_pre}x{new_h_pre}")
            # 初步缩放使用快速方法
            if fast_resize and image_np is not None:
                image_np = cv2.resize(image_np, (new_w_pre, new_h_pre), interpolation=cv2.INTER_LINEAR)
                h, w = image_np.shape[:2]
            else:
                image = image.resize((new_w_pre, new_h_pre), Image.BILINEAR)
                if fast_resize:
                    image_np = np.array(image)
                w, h = image.size
        
        # 调整大小（确保能被patch_size整除）
        if target_size:
            # 确保目标尺寸也能被patch_size整除
            target_h = (target_size[0] // self.patch_size) * self.patch_size
            target_w = (target_size[1] // self.patch_size) * self.patch_size
            if target_h == 0:
                target_h = self.patch_size
            if target_w == 0:
                target_w = self.patch_size
            
            # 检查是否需要resize
            if image_np is not None:
                need_resize = (target_w, target_h) != (w, h)
            elif image is not None:
                need_resize = (target_w, target_h) != (image.size[0], image.size[1])
            else:
                need_resize = False
                
            if need_resize:
                # 检查是否有明显变形（宽高比差异超过20%）
                current_ar = w / h if h > 0 else 1
                target_ar = target_w / target_h if target_h > 0 else 1
                ar_diff = abs(current_ar - target_ar) / current_ar if current_ar > 0 else 0
                
                if ar_diff > 0.2:
                    print(f"⚠️  警告: 宽高比变化较大 ({ar_diff*100:.1f}%)，可能导致图像变形")
                    print(f"   原始: {w}x{h} (宽高比: {current_ar:.2f})")
                    print(f"   目标: {target_w}x{target_h} (宽高比: {target_ar:.2f})")
                
                print(f"调整图像尺寸到目标: {w}x{h} -> {target_w}x{target_h}")
                if fast_resize and image_np is not None:
                    # 使用cv2快速resize
                    print("  [DEBUG] 使用cv2进行resize...")
                    image_np = cv2.resize(image_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                    print("  [DEBUG] cv2.resize完成，转换为PIL Image...")
                    image = Image.fromarray(image_np)
                    print("  [DEBUG] Image.fromarray完成")
                else:
                    resize_method = Image.BILINEAR if fast_resize else Image.LANCZOS
                    image = image.resize((target_w, target_h), resize_method)
        else:
            # 调整到最接近的能被patch_size整除的尺寸
            new_w = max(self.patch_size, (w // self.patch_size) * self.patch_size)
            new_h = max(self.patch_size, (h // self.patch_size) * self.patch_size)
            if new_w != w or new_h != h:
                print(f"调整图像尺寸: {w}x{h} -> {new_w}x{new_h} (patch_size: {self.patch_size})")
                if fast_resize and image_np is not None:
                    print("  [DEBUG] 使用cv2进行resize...")
                    image_np = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                    print("  [DEBUG] cv2.resize完成，转换为PIL Image...")
                    image = Image.fromarray(image_np)
                    print("  [DEBUG] Image.fromarray完成")
                else:
                    resize_method = Image.BILINEAR if fast_resize else Image.LANCZOS
                    image = image.resize((new_w, new_h), resize_method)
        
        # 转换为张量
        if image is None:
            if image_np is None:
                raise ValueError("无法构建PIL图像：image与image_np均为None")
            image = Image.fromarray(image_np.astype(np.uint8))

        print("  [DEBUG] 开始转换为张量...")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        print("  [DEBUG] 张量转换完成")
        
        return image_tensor, np.array(image), original_image
    
    def extract_features(self, image_tensor):

        # 提取图像特征（线程安全）

        with self._lock:  # 确保多线程安全
            with torch.no_grad():
                # 获取patch特征（不包括CLS token）
                features = self.model.forward_features(image_tensor)
                patch_features = features['x_norm_patchtokens']
                
                # 获取特征图的尺寸
                B, N, C = patch_features.shape
                
                # 计算图像的实际patch网格尺寸
                # 图像尺寸 / patch_size = patch网格尺寸
                img_h, img_w = image_tensor.shape[2], image_tensor.shape[3]
                H = img_h // self.patch_size
                W = img_w // self.patch_size
                
                # 验证尺寸是否匹配
                expected_N = H * W
                if N != expected_N:
                    print(f"警告: patch数量不匹配! 期望 {expected_N}, 实际 {N}")
                    print(f"图像尺寸: {img_h}x{img_w}, patch_size: {self.patch_size}")
                    print(f"计算的patch网格: {H}x{W}")
                    # 使用较小的维度来避免错误
                    H = W = int(np.sqrt(N))
                    if H * W != N:
                        # 如果仍然不匹配，尝试找到最接近的因子分解
                        import math
                        for h in range(int(np.sqrt(N)), 0, -1):
                            if N % h == 0:
                                H, W = h, N // h
                                break
                
                # 重塑为空间特征图
                features_map = patch_features.reshape(B, H, W, C)
        
        return features_map
    
    def extract_features_batch(self, image_tensors):
        # 批量提取特征（同时处理多张图像，更高效）
        # image_tensors: List of tensors or stacked tensor (B, C, H, W)
        
        # 如果输入是列表，堆叠成batch
        if isinstance(image_tensors, list):
            batch_tensor = torch.cat(image_tensors, dim=0)
        else:
            batch_tensor = image_tensors
        
        # 批量提取特征
        print("  [DEBUG] 开始批量特征提取...")
        with self._lock:
            print("  [DEBUG] 已获取锁，开始模型推理...")
            with torch.no_grad():
                features = self.model.forward_features(batch_tensor)
                print("  [DEBUG] 模型推理完成")
                patch_features = features['x_norm_patchtokens']
                
                B, N, C = patch_features.shape
                
                # 计算patch网格尺寸
                img_h, img_w = batch_tensor.shape[2], batch_tensor.shape[3]
                H = img_h // self.patch_size
                W = img_w // self.patch_size
                
                # 重塑为空间特征图
                features_map = patch_features.reshape(B, H, W, C)
        
        # 分离为单个特征图
        print("  [DEBUG] 开始分离为单个特征图...")
        if isinstance(image_tensors, list) and len(image_tensors) > 1:
            result = [features_map[i:i+1] for i in range(B)]
            print(f"  [DEBUG] 分离完成，返回 {len(result)} 个特征图")
            return result
        print("  [DEBUG] 返回完整特征图")
        return features_map
    
    def extract_features_from_path(self, image_path, target_size=None, max_size=None, fast_resize=False):

        # 从图像路径直接提取特征



        image_tensor, processed_image, original_image = self.preprocess_image(
            image_path, target_size, max_size=max_size, fast_resize=fast_resize
        )
        features = self.extract_features(image_tensor)
        
        return features, processed_image, original_image
    
    def compute_similarity(self, features1, features2, method='cosine'):

        # 计算两个特征图之间的相似度



        # 移除batch维度
        feat1 = features1.squeeze(0)  # (H, W, C)
        feat2 = features2.squeeze(0)  # (H, W, C)
        
        if method == 'cosine':
            # 余弦相似度
            feat1_norm = F.normalize(feat1, p=2, dim=-1)
            feat2_norm = F.normalize(feat2, p=2, dim=-1)
            similarity = (feat1_norm * feat2_norm).sum(dim=-1)  # (H, W)
        elif method == 'l2':
            # L2距离（转换为相似度）
            distance = torch.norm(feat1 - feat2, p=2, dim=-1)
            # 归一化到[0, 1]，距离越小相似度越高
            max_dist = distance.max()
            if max_dist > 0:
                similarity = 1 - (distance / max_dist)
            else:
                similarity = torch.ones_like(distance)
        else:
            raise ValueError(f"不支持的相似度计算方法: {method}")
        
        print("  [DEBUG] 开始将相似度矩阵从GPU传回CPU...")
        import time
        cpu_start = time.time()
        # 在传输前清理缓存，避免内存碎片
        if similarity.is_cuda:
            torch.cuda.empty_cache()
        result = similarity.cpu().numpy()
        del similarity  # 及时释放GPU内存
        if hasattr(self, 'device') and 'cuda' in str(self.device):
            torch.cuda.empty_cache()
        cpu_time = time.time() - cpu_start
        print(f"  [DEBUG] CPU传输完成（耗时: {cpu_time:.2f}秒）")
        return result
    
    def get_model_info(self):
        # 获取模型信息
        return {
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim,
            'device': self.device,
            'model_type': self.model.__class__.__name__
        }


