# YOLO语义分类器
# 使用YOLOv8检测模式对变化区域进行地物类型分类
# 支持离线模式：如果模型已打包，会从本地加载
# 使用预训练检测模型，无需训练即可使用

import os
import sys
import threading
from typing import List, Tuple, Dict, Any
import numpy as np
import torch


class YOLOSemanticClassifier:
    """
    使用 YOLOv8 对变化区域进行语义分类。
    默认类别: road, bridge, building
    
    支持离线模式：如果模型已打包，会从本地加载
    """
    
    def __init__(self,
                 model_name: str = 'yolov8n.pt',  # YOLOv8检测模型（默认使用COCO预训练）
                 device: str | None = None,
                 classes: List[str] | None = None,
                 model_path: str | None = None):  # 自定义训练的模型路径
        """
        初始化YOLO分类器（使用检测模式）
        
        Args:
            model_name: YOLOv8检测模型文件名（如 'yolov8n.pt', 'yolov8s.pt'）
                       默认使用COCO预训练的检测模型，包含building等类别
            device: 设备 ('cuda' 或 'cpu')
            classes: 目标类别列表，如 ['road', 'bridge', 'building']
            model_path: 自定义训练的模型完整路径（优先级最高，如果提供则直接使用此路径）
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "未找到 ultralytics 库。请安装: pip install ultralytics"
            )
        
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        # 添加线程锁以支持多线程访问
        self._lock = threading.Lock()
        
        # 类别列表（默认：road, bridge, building）
        self.classes = classes or ["road", "bridge", "building"]
        
        # 优先级1: 如果提供了自定义模型路径，直接使用
        yolo_model_path = None
        if model_path and os.path.exists(model_path):
            yolo_model_path = model_path
            print(f"[YOLO] 使用自定义训练的模型: {model_path}")
        elif model_path:
            # 如果提供了路径但文件不存在，尝试作为相对路径
            if os.path.isabs(model_path):
                # 绝对路径不存在
                print(f"[YOLO] 警告: 指定的模型路径不存在: {model_path}")
            else:
                # 相对路径，尝试多个可能的位置
                possible_paths = [
                    model_path,  # 当前目录
                    os.path.join('models', 'yolo', model_path),  # models/yolo/目录
                ]
                if getattr(sys, 'frozen', False):
                    # 打包模式，添加更多可能路径
                    if hasattr(sys, '_MEIPASS'):
                        possible_paths.append(os.path.join(sys._MEIPASS, 'models', 'yolo', model_path))
                    exe_dir = os.path.dirname(sys.executable)
                    possible_paths.append(os.path.join(exe_dir, 'models', 'yolo', model_path))
                
                for path in possible_paths:
                    if os.path.exists(path):
                        yolo_model_path = path
                        print(f"[YOLO] 找到自定义模型: {path}")
                        break
        
        # 优先级2: 如果model_name是完整路径，直接使用
        if not yolo_model_path and os.path.isabs(model_name) and os.path.exists(model_name):
            yolo_model_path = model_name
            print(f"[YOLO] 使用模型路径: {model_name}")
        
        # 优先级3: 优先查找自定义训练的模型（best.pt）
        # 根据训练脚本，模型保存在 {project}/{name}/weights/best.pt
        # - train_yolo_dota.py: yolo_dota_runs/dota_detection/weights/best.pt
        # - train_yolo_building.py: yolo_multi_class_runs/multi_class_detection/weights/best.pt
        if not yolo_model_path:
            # 自定义训练模型的常见文件名（优先使用best.pt）
            custom_model_names = ['best.pt', 'last.pt']
            
            if getattr(sys, 'frozen', False):
                # 打包模式下，尝试多个可能的路径
                possible_base_dirs = []
                if hasattr(sys, '_MEIPASS'):
                    possible_base_dirs.append(sys._MEIPASS)
                exe_dir = os.path.dirname(sys.executable)
                possible_base_dirs.append(exe_dir)
                if os.path.basename(exe_dir) != '_internal':
                    possible_base_dirs.append(os.path.join(exe_dir, '_internal'))
                
                # 首先尝试查找自定义训练的模型（best.pt优先）
                for base_dir in possible_base_dirs:
                    for custom_name in custom_model_names:
                        test_path = os.path.join(base_dir, 'models', 'yolo', custom_name)
                        if os.path.exists(test_path):
                            yolo_model_path = test_path
                            print(f"[YOLO] 在 {base_dir} 找到自定义训练的模型: {custom_name}")
                            break
                    if yolo_model_path:
                        break
                
                # 如果没找到自定义模型，再尝试使用指定的model_name
                if not yolo_model_path:
                    for base_dir in possible_base_dirs:
                        test_path = os.path.join(base_dir, 'models', 'yolo', model_name)
                        if os.path.exists(test_path):
                            yolo_model_path = test_path
                            print(f"[YOLO] 在 {base_dir} 找到模型文件: {model_name}")
                            break
            else:
                # 开发环境：优先查找自定义训练的模型
                # 1. 先查找models/yolo/best.pt
                for custom_name in custom_model_names:
                    test_path = os.path.join('models', 'yolo', custom_name)
                    if os.path.exists(test_path):
                        yolo_model_path = test_path
                        print(f"[YOLO] 找到自定义训练的模型: {test_path}")
                        break
                
                # 2. 如果没找到，尝试从训练输出目录查找
                if not yolo_model_path:
                    train_output_paths = [
                        os.path.join('yolo_dota_runs', 'dota_detection', 'weights', 'best.pt'),
                        os.path.join('yolo_multi_class_runs', 'multi_class_detection', 'weights', 'best.pt'),
                    ]
                    # 通用查找：扫描所有训练输出目录
                    for runs_dir in ['yolo_dota_runs', 'yolo_multi_class_runs', 'yolo_building_runs']:
                        if os.path.exists(runs_dir):
                            for subdir in os.listdir(runs_dir):
                                weights_path = os.path.join(runs_dir, subdir, 'weights', 'best.pt')
                                if os.path.exists(weights_path) and weights_path not in train_output_paths:
                                    train_output_paths.append(weights_path)
                    
                    # 查找最新的模型
                    for model_path in train_output_paths:
                        if os.path.exists(model_path):
                            yolo_model_path = model_path
                            print(f"[YOLO] 从训练输出目录找到模型: {model_path}")
                            break
                
                # 3. 如果还没找到，尝试使用指定的model_name
                if not yolo_model_path:
                    test_path = os.path.join('models', 'yolo', model_name)
                    if os.path.exists(test_path):
                        yolo_model_path = test_path
        
        # 加载模型
        try:
            if yolo_model_path and os.path.exists(yolo_model_path):
                print(f"[YOLO] 从本地加载模型: {yolo_model_path}")
                self.model = YOLO(yolo_model_path)
                model_loaded = True
            else:
                # 优先级4: 尝试使用预训练模型或从ultralytics自动下载
                print(f"[YOLO] 本地未找到模型，尝试加载/下载: {model_name}")
                self.model = YOLO(model_name)
                model_loaded = True
        except Exception as e:
            print(f"[YOLO] 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # 将模型移到指定设备
        self.model.to(self.device)
        print(f"[YOLO] ✓ 模型加载成功: {model_name} (设备: {self.device})")
        
        # 验证模型类型（检测模型）
        self.model_type = 'detect'  # 默认使用检测模式
        if hasattr(self.model.model, 'names'):
            model_classes = list(self.model.model.names.values())
            print(f"[YOLO] 检测模型类别数: {len(model_classes)}")
            print(f"[YOLO] 模型类别: {model_classes[:10] if len(model_classes) >= 10 else model_classes}")
            
            # COCO数据集的类别映射（building等通用类别）
            # COCO类别：0-79，包括 person, bicycle, car, building, bridge等
            self.coco_class_names = model_classes
            
            # 建立映射关系：COCO类别 -> 目标类别
            self.class_mapping = self._build_class_mapping(model_classes)
            if self.class_mapping:
                print(f"[YOLO] ✓ 类别映射建立成功 ({len(self.class_mapping)} 个映射):")
                for coco_cls, target_cls in sorted(self.class_mapping.items()):
                    print(f"     {coco_cls} -> {target_cls}")
            else:
                print(f"[YOLO] ⚠ 警告: 类别映射为空！无法将COCO类别映射到目标类别: {self.classes}")
                print(f"[YOLO]   这可能导致YOLO检测结果无法使用。请检查目标类别设置。")
        else:
            print("[YOLO] ⚠ 警告: 无法获取模型类别信息")
            self.class_mapping = {}
            self.coco_class_names = []
        
        print("[YOLO] ✓ 使用检测模式，无需训练即可使用预训练模型")
    
    def _build_class_mapping(self, model_classes: List[str]) -> Dict[str, str]:
        """
        建立COCO类别到目标类别的映射
        
        Args:
            model_classes: 模型支持的类别列表
        
        Returns:
            映射字典：{coco_class: target_class}
        """
        mapping = {}
        target_classes_lower = [cls.lower() for cls in self.classes]
        
        # COCO类别 -> 目标类别映射规则
        # 注意：COCO数据集包含80个类别，但可能没有直接的road和bridge
        # 我们通过相关类别间接推断
        coco_to_target = {
            # 直接匹配（优先）
            'building': 'building',
            # 道路相关：车辆和道路基础设施映射到road
            'car': 'road',           # 车辆通常在道路上
            'truck': 'road',
            'bus': 'road',
            'motorcycle': 'road',
            'bicycle': 'road',        # 自行车也在道路上
            'traffic light': 'road',  # 交通灯在道路上
            'stop sign': 'road',      # 停止标志在道路上
            'parking meter': 'road',  # 停车表在道路上
            'fire hydrant': 'road',   # 消防栓通常在路边
            # 桥梁相关：水上交通工具和大型基础设施映射到bridge
            'train': 'bridge',        # 火车轨道可能在桥上
            'boat': 'bridge',         # 船在桥下
            'airplane': 'bridge',     # 飞机可能在机场桥上（间接）
            # 建筑相关（补充）
            'house': 'building',
            'construction': 'building',  # 建筑工地
            # 其他可能相关的类别
            'bench': 'road',          # 长椅通常在路边
            'couch': 'building',      # 沙发在建筑内（间接）
        }
        
        # 遍历模型类别，建立映射
        for i, coco_class in enumerate(model_classes):
            coco_class_lower = coco_class.lower()
            
            # 直接匹配
            if coco_class_lower in coco_to_target:
                target = coco_to_target[coco_class_lower]
                if target in target_classes_lower:
                    mapping[coco_class] = target
                    continue
            
            # 模糊匹配（部分匹配）
            for target in self.classes:
                target_lower = target.lower()
                if target_lower in coco_class_lower or coco_class_lower in target_lower:
                    mapping[coco_class] = target
                    break
        
        return mapping
    
    @torch.inference_mode()
    def classify_crops(self, crops: List[np.ndarray]) -> Tuple[List[str], List[Dict[str, float]]]:
        """
        对一批裁剪区域进行分类（线程安全）
        
        Args:
            crops: 裁剪图像列表，每个图像为 numpy array (H, W, 3), dtype=uint8, RGB格式
        
        Returns:
            (pred_labels, prob_dicts):
            - pred_labels: 预测的类别标签列表
            - prob_dicts: 每个类别的概率字典列表
        """
        if len(crops) == 0:
            return [], []
        
        # 预处理图像：确保为RGB HWC uint8格式
        processed_crops = []
        for img in crops:
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, axis=2)
            if img.shape[2] == 4:
                img = img[:, :, :3]
            # YOLO期望RGB格式
            if img.shape[2] == 3:
                processed_crops.append(img)
        
        if len(processed_crops) == 0:
            return [], []
        
        # 使用锁保护模型访问
        with self._lock:
            pred_labels: List[str] = []
            prob_dicts: List[Dict[str, float]] = []
            
            # 批量处理每个裁剪区域
            for crop in processed_crops:
                try:
                    # YOLO检测推理
                    results = self.model.predict(
                        crop,
                        imgsz=640,  # 输入尺寸
                        device=self.device,
                        verbose=False,  # 不输出详细信息
                        conf=0.25,  # 置信度阈值（检测模式）
                    )
                    
                    if len(results) > 0:
                        result = results[0]
                        
                        # 检测模式：处理检测框
                        pred_label = self.classes[0] if self.classes else 'unknown'
                        prob_dict = {cls: 0.0 for cls in self.classes}
                        
                        if hasattr(result, 'boxes') and len(result.boxes) > 0:
                            # 获取所有检测框的类别和置信度
                            boxes = result.boxes
                            detected_classes = boxes.cls.cpu().numpy()  # 类别索引
                            confidences = boxes.conf.cpu().numpy()  # 置信度
                            
                            # 调试信息：显示检测到的所有类别
                            detected_coco_classes = []
                            for cls_idx, conf in zip(detected_classes, confidences):
                                if cls_idx < len(self.coco_class_names):
                                    coco_class = self.coco_class_names[int(cls_idx)]
                                    detected_coco_classes.append((coco_class, float(conf)))
                            
                            # 统计各类别的最高置信度
                            class_scores = {}
                            for cls_idx, conf in zip(detected_classes, confidences):
                                if cls_idx < len(self.coco_class_names):
                                    coco_class = self.coco_class_names[int(cls_idx)]
                                    # 映射到目标类别
                                    target_class = self.class_mapping.get(coco_class, None)
                                    if target_class:
                                        # 取该类别检测的最高置信度
                                        if target_class not in class_scores or conf > class_scores[target_class]:
                                            class_scores[target_class] = float(conf)
                            
                            # 选择置信度最高的类别
                            if class_scores:
                                pred_label = max(class_scores, key=class_scores.get)
                                # 归一化概率（将置信度转换为概率分布）
                                total_score = sum(class_scores.values())
                                if total_score > 0:
                                    for cls in self.classes:
                                        prob_dict[cls] = class_scores.get(cls, 0.0) / total_score
                                else:
                                    prob_dict[pred_label] = 1.0
                                # 调试信息：成功映射
                                if len(detected_coco_classes) > 0:
                                    print(f"[YOLO] ✓ 检测到 {len(detected_coco_classes)} 个目标，成功映射到类别: {pred_label} (置信度: {class_scores[pred_label]:.2f})")
                            else:
                                # 没有检测到相关类别，使用默认值
                                if len(detected_coco_classes) > 0:
                                    detected_str = ", ".join([f"{cls}({conf:.2f})" for cls, conf in detected_coco_classes[:5]])
                                    print(f"[YOLO] ⚠ 检测到目标但无法映射到目标类别: {detected_str}")
                                    print(f"[YOLO]   类别映射表: {self.class_mapping}")
                                prob_dict[pred_label] = 0.5
                        else:
                            # 没有检测到任何目标
                            # 调试信息：降低置信度阈值重试
                            print(f"[YOLO] ⚠ 未检测到目标（置信度阈值0.25），尝试降低阈值...")
                            results_low_conf = self.model.predict(
                                crop,
                                imgsz=640,
                                device=self.device,
                                verbose=False,
                                conf=0.1,  # 降低阈值
                            )
                            if len(results_low_conf) > 0 and hasattr(results_low_conf[0], 'boxes') and len(results_low_conf[0].boxes) > 0:
                                boxes_low = results_low_conf[0].boxes
                                cls_low = boxes_low.cls.cpu().numpy()
                                conf_low = boxes_low.conf.cpu().numpy()
                                detected_low = [(self.coco_class_names[int(c)], float(conf)) for c, conf in zip(cls_low, conf_low) if c < len(self.coco_class_names)]
                                if detected_low:
                                    detected_str = ", ".join([f"{cls}({conf:.2f})" for cls, conf in detected_low[:3]])
                                    print(f"[YOLO]   降低阈值后检测到: {detected_str}")
                            prob_dict[pred_label] = 0.3  # 低置信度
                        
                        pred_labels.append(pred_label)
                        prob_dicts.append(prob_dict)
                    else:
                        # 没有结果，使用默认类别
                        print(f"[YOLO] ⚠ YOLO推理无结果，使用默认类别: {self.classes[0] if self.classes else 'unknown'}")
                        pred_labels.append(self.classes[0] if self.classes else 'unknown')
                        prob_dicts.append({cls: 0.0 for cls in self.classes})
                        
                except Exception as e:
                    print(f"[YOLO] 分类失败: {e}")
                    import traceback
                    traceback.print_exc()
                    # 错误时返回默认值
                    pred_labels.append(self.classes[0] if self.classes else 'unknown')
                    prob_dicts.append({cls: 0.0 for cls in self.classes})
        
        return pred_labels, prob_dicts

