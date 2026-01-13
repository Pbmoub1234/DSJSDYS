# SAM3语义分类器
# 使用SAM3文本提示对变化区域进行语义分类
# 替代YOLO的语义分类功能
# 
# 基于官方SAM3 API实现（参考官方示例）

import os
import sys
import threading
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import torch
import cv2
from PIL import Image


class SAM3Classifier:
    """
    使用SAM3文本提示对变化区域进行语义分类
    替代YOLO的语义分类功能
    
    基于官方SAM3 API：
    - from sam3.model_builder import build_sam3_image_model
    - from sam3.model.sam3_image_processor import Sam3Processor
    """
    
    def __init__(self,
                 model_path: str | None = None,  # SAM3模型权重路径（可选）
                 device: str | None = None,
                 classes: List[str] | None = None):
        """
        初始化SAM3分类器
        
        Args:
            model_path: SAM3模型权重文件路径（可选，如果不提供则使用默认模型）
            device: 设备 ('cuda' 或 'cpu')
            classes: 目标类别列表，如 ['road', 'bridge', 'building']
        """
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            self.build_sam3_image_model = build_sam3_image_model
            self.Sam3Processor = Sam3Processor
        except ImportError:
            raise ImportError(
                "未找到 SAM3 库。请安装:\n"
                "  pip install sam3\n"
                "或参考: https://github.com/facebookresearch/sam3"
            )
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        # 添加线程锁以支持多线程访问
        self._lock = threading.Lock()
        
        # 类别列表（默认：road, bridge, building）
        self.classes = classes or ["road", "bridge", "building"]
        
        # 初始化模型和处理器
        print(f"[SAM3] 正在加载SAM3模型...")
        print(f"[SAM3] 设备: {self.device}")
        
        try:
            # 加载模型（根据官方API）
            self.model = self.build_sam3_image_model()
            
            # 如果有提供模型路径，加载权重
            if model_path and os.path.exists(model_path):
                print(f"[SAM3] 从本地加载模型权重: {model_path}")
                checkpoint = torch.load(model_path, map_location=self.device)
                # 兼容不同的checkpoint格式
                if 'model' in checkpoint:
                    self.model.load_state_dict(checkpoint['model'], strict=False)
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'], strict=False)
                else:
                    self.model.load_state_dict(checkpoint, strict=False)
            else:
                print(f"[SAM3] 使用默认模型（可能未加载权重）")
            
            self.model = self.model.to(self.device)
            self.model.eval()
            
            # 创建处理器（根据官方API）
            self.processor = self.Sam3Processor(self.model)
            
        except Exception as e:
            print(f"[SAM3] 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        print(f"[SAM3] ✓ 模型加载成功 (设备: {self.device})")
        print(f"[SAM3] ✓ 支持类别: {', '.join(self.classes)}")
    
    def _numpy_to_pil(self, img: np.ndarray) -> Image.Image:
        """将numpy数组转换为PIL Image"""
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        if img.shape[2] == 4:
            img = img[:, :, :3]
        # 确保是RGB格式（假设输入已经是RGB）
        if img.shape[2] == 3:
            return Image.fromarray(img, mode='RGB')
        raise ValueError(f"不支持的图像格式: shape={img.shape}, dtype={img.dtype}")
    
    def _calculate_mask_iou(self, mask1: np.ndarray, mask2: np.ndarray) -> float:
        """计算两个掩码的IoU"""
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()
        if union == 0:
            return 0.0
        return float(intersection / union)
    
    @torch.inference_mode()
    def classify_crops(self, crops: List[np.ndarray], change_masks: List[np.ndarray] = None) -> Tuple[List[str], List[Dict[str, float]]]:
        """
        对一批裁剪区域进行分类（使用SAM3文本提示）
        
        Args:
            crops: 裁剪图像列表，每个图像为 numpy array (H, W, 3), dtype=uint8, RGB格式
            change_masks: 可选的変化掩码列表，用于计算IoU匹配度
        
        Returns:
            (pred_labels, prob_dicts):
            - pred_labels: 预测的类别标签列表
            - prob_dicts: 每个类别的概率字典列表
        """
        if len(crops) == 0:
            return [], []
        
        # 预处理图像：确保为RGB HWC uint8格式
        processed_crops = []
        pil_images = []
        for img in crops:
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            if img.shape[2] == 4:
                img = img[:, :, :3]
            if img.shape[2] == 3:
                processed_crops.append(img)
                # 转换为PIL Image（SAM3需要PIL格式）
                pil_img = Image.fromarray(img)
                pil_images.append(pil_img)
        
        if len(processed_crops) == 0:
            return [], []
        
        # 使用锁保护模型访问
        with self._lock:
            pred_labels: List[str] = []
            prob_dicts: List[Dict[str, float]] = []
            
            # 批量处理每个裁剪区域
            for idx, (crop, pil_image) in enumerate(zip(processed_crops, pil_images)):
                try:
                    # 对每个类别使用文本提示进行分割
                    category_scores = {}
                    category_masks = {}
                    
                    # 1. 设置图像（根据官方API）
                    inference_state = self.processor.set_image(pil_image)
                    
                    for category in self.classes:
                        try:
                            # 2. 使用文本提示分割（根据官方API）
                            # 构建文本提示，例如："a building", "a road", "a bridge"
                            text_prompt = f"a {category}"
                            
                            output = self.processor.set_text_prompt(
                                state=inference_state,
                                prompt=text_prompt
                            )
                            
                            # 3. 提取结果（根据官方API）
                            if isinstance(output, dict):
                                masks = output.get("masks", [])
                                scores = output.get("scores", [])
                                boxes = output.get("boxes", [])
                            else:
                                # 如果output不是字典，尝试其他方式
                                masks = []
                                scores = []
                            
                            # 计算最佳匹配
                            best_score = 0.0
                            best_mask = None
                            
                            if len(masks) > 0:
                                # 如果有多个mask，选择得分最高的
                                if len(scores) > 0:
                                    best_idx = np.argmax(scores)
                                    best_mask = masks[best_idx]
                                    best_score = float(scores[best_idx])
                                else:
                                    # 如果没有scores，选择最大的mask
                                    mask_areas = [m.sum() if hasattr(m, 'sum') else len(m[m > 0]) for m in masks]
                                    best_idx = np.argmax(mask_areas)
                                    best_mask = masks[best_idx]
                                    best_score = 0.5  # 默认分数
                            
                            # 如果提供了变化掩码，计算IoU作为匹配度
                            if change_masks and idx < len(change_masks) and best_mask is not None:
                                change_mask = change_masks[idx]
                                # 确保尺寸匹配
                                if isinstance(best_mask, torch.Tensor):
                                    best_mask_np = best_mask.cpu().numpy()
                                else:
                                    best_mask_np = np.array(best_mask)
                                
                                # 调整尺寸
                                if best_mask_np.shape != change_mask.shape:
                                    h, w = change_mask.shape
                                    best_mask_np = cv2.resize(
                                        best_mask_np.astype(np.uint8),
                                        (w, h),
                                        interpolation=cv2.INTER_NEAREST
                                    ) > 0
                                
                                # 计算IoU
                                iou = self._calculate_mask_iou(change_mask, best_mask_np.astype(bool))
                                # 结合IoU和confidence score
                                best_score = (best_score + iou) / 2.0
                            
                            if best_score > 0:
                                category_scores[category] = best_score
                                category_masks[category] = best_mask
                                
                        except Exception as e:
                            print(f"[SAM3] 类别 {category} 分割失败: {e}")
                            import traceback
                            traceback.print_exc()
                            category_scores[category] = 0.0
                    
                    # 选择得分最高的类别
                    if category_scores:
                        pred_label = max(category_scores, key=category_scores.get)
                        max_score = category_scores[pred_label]
                        
                        # 归一化概率
                        total_score = sum(category_scores.values())
                        prob_dict = {}
                        if total_score > 0:
                            for cls in self.classes:
                                prob_dict[cls] = category_scores.get(cls, 0.0) / total_score
                        else:
                            prob_dict[pred_label] = 1.0
                            for cls in self.classes:
                                if cls != pred_label:
                                    prob_dict[cls] = 0.0
                        
                        # 如果最高分太低，使用默认类别
                        if max_score < 0.3:
                            pred_label = self.classes[0]
                            print(f"[SAM3] ⚠ [{idx+1}/{len(crops)}] 所有类别得分较低 (最高: {max_score:.2f})，使用默认类别: {pred_label}")
                        else:
                            print(f"[SAM3] ✓ [{idx+1}/{len(crops)}] 预测类别: {pred_label} (得分: {max_score:.2f})")
                    else:
                        # 没有找到匹配的类别
                        pred_label = self.classes[0]
                        prob_dict = {cls: 0.0 for cls in self.classes}
                        prob_dict[pred_label] = 0.5
                        print(f"[SAM3] ⚠ [{idx+1}/{len(crops)}] 未能匹配任何类别，使用默认类别: {pred_label}")
                    
                    pred_labels.append(pred_label)
                    prob_dicts.append(prob_dict)
                    
                except Exception as e:
                    print(f"[SAM3] [{idx+1}/{len(crops)}] 分类失败: {e}")
                    import traceback
                    traceback.print_exc()
                    # 错误时返回默认值
                    pred_labels.append(self.classes[0] if self.classes else 'unknown')
                    prob_dicts.append({cls: 0.0 for cls in self.classes})
        
        return pred_labels, prob_dicts
