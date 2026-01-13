# 可视化模块
# 生成各种变化检测结果的可视化

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import os
import matplotlib
from matplotlib import font_manager

# 配置中文字体
def setup_chinese_font():
    # 设置中文字体
    try:
        # 尝试设置系统中文字体
        system_fonts = [
            'SimHei',           # Windows 黑体
            'Microsoft YaHei',  # Windows 微软雅黑
            'WenQuanYi Micro Hei',  # Linux 文泉驿微米黑
            'Hiragino Sans GB',     # macOS 冬青黑体
            'STHeiti',              # macOS 华文黑体
            'DejaVu Sans'           # 备用字体
        ]
        
        for font_name in system_fonts:
            try:
                plt.rcParams['font.sans-serif'] = [font_name]
                plt.rcParams['axes.unicode_minus'] = False
                # 测试字体是否可用
                fig, ax = plt.subplots(figsize=(1, 1))
                ax.text(0.5, 0.5, '测试', fontsize=12)
                plt.close(fig)
                print(f"中文字体设置成功: {font_name}")
                return True
            except:
                continue
        
        # 如果所有字体都不可用，使用默认字体但禁用中文字符
        print("警告: 未找到可用的中文字体，将使用英文标签")
        return False
        
    except Exception as e:
        print(f"字体设置失败: {e}")
        return False

# 初始化时设置字体
setup_chinese_font()


class ChangeVisualizer:
    # 变化检测可视化器
    
    def __init__(self, output_dir='results'):
        # 初始化可视化器
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def save_heatmap(self, heatmap, filename='difference_heatmap.png'):
        # 保存差异热图
        output_path = os.path.join(self.output_dir, filename)
        
        # 转换RGB到BGR用于OpenCV保存
        heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, heatmap_bgr)
        
        print(f"差异热图已保存: {output_path}")
        return output_path
    
    def save_mask(self, mask, filename='change_mask.png'):
        # 保存变化掩码
        output_path = os.path.join(self.output_dir, filename)
        
        # 转换为0-255范围
        mask_uint8 = (mask * 255).astype(np.uint8)
        cv2.imwrite(output_path, mask_uint8)
        
        print(f"变化掩码已保存: {output_path}")
        return output_path
    
    def save_overlay(self, overlay_image, filename='overlay_result.png'):
        # 保存叠加结果
        output_path = os.path.join(self.output_dir, filename)
        
        # 转换RGB到BGR
        overlay_bgr = cv2.cvtColor(overlay_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(output_path, overlay_bgr)
        
        print(f"叠加结果已保存: {output_path}")
        return output_path
    
    def create_semantic_overlay(self, image, mask, change_info, filename='enhanced_comparison.png'):
        # 创建带语义类别标签的叠加图
        output_path = os.path.join(self.output_dir, filename)
        
        # 调整掩码尺寸
        if mask is not None and mask.shape[:2] != image.shape[:2]:
            mask_resized = cv2.resize(mask.astype(np.uint8), 
                                     (image.shape[1], image.shape[0]), 
                                     interpolation=cv2.INTER_NEAREST) > 0
        elif mask is not None:
            mask_resized = mask if mask.dtype == bool else (mask > 0)
        else:
            mask_resized = np.zeros(image.shape[:2], dtype=bool)
        
        # 创建叠加图
        overlay = image.copy()
        
        # 类别颜色映射 (BGR格式，用于OpenCV)
        category_colors_bgr = {
            'road': (0, 255, 255),      # yellow
            'bridge': (255, 255, 0),    # cyan
            'building': (0, 255, 0),    # lime green
            'other': (0, 165, 255),     # orange
            'unknown': (0, 0, 255)      # red
        }
        
        # 为不同类别使用不同颜色
        # 创建区域信息映射
        regions_info = {}
        for region in change_info.get('regions', []):
            min_row, min_col, max_row, max_col = region['bbox']
            centroid = region.get('centroid', ((min_row + max_row) / 2, (min_col + max_col) / 2))
            regions_info[(min_row, min_col, max_row, max_col)] = {
                'category': region.get('category', 'unknown'),
                'centroid': centroid,
                'polygon_pixels': region.get('polygon_pixels', None)
            }
        
        # 存储每个区域的标签信息（坐标、类别、颜色）
        label_info = []
        
        # 获取所有轮廓
        contours, _ = cv2.findContours(mask_resized.astype(np.uint8), 
                                       cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        # 绘制每个区域（先完成所有OpenCV操作）
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # 匹配最接近的区域类别
            matched_category = 'unknown'
            matched_info = None
            min_distance = float('inf')
            for (r1, c1, r2, c2), info in regions_info.items():
                center_x = x + w // 2
                center_y = y + h // 2
                region_center_x = (c1 + c2) / 2
                region_center_y = (r1 + r2) / 2
                distance = ((center_x - region_center_x)**2 + (center_y - region_center_y)**2)**0.5
                if distance < min_distance:
                    min_distance = distance
                    matched_category = info['category']
                    matched_info = info
            
            color = category_colors_bgr.get(matched_category, (0, 0, 255))
            
            # 使用区域的多边形轮廓绘制掩膜
            if matched_info and matched_info.get('polygon_pixels'):
                # 将(row, col)转换为(x, y)格式用于OpenCV
                polygon_points = np.array([[col, row] for row, col in matched_info['polygon_pixels']], dtype=np.int32)
                
                # 创建该区域的掩码
                region_mask = np.zeros(mask_resized.shape, dtype=np.uint8)
                cv2.fillPoly(region_mask, [polygon_points], 255)
                region_mask = region_mask > 0
            else:
                # 如果没有多边形信息，使用轮廓
                region_mask = np.zeros(mask_resized.shape, dtype=np.uint8)
                cv2.fillPoly(region_mask, [contour], 255)
                region_mask = region_mask > 0
            
            # 叠加颜色（半透明）
            color_mask = np.zeros_like(overlay)
            color_mask[region_mask] = color
            overlay = cv2.addWeighted(overlay, 0.7, color_mask, 0.3, 0)
            
            # 绘制边界（使用多边形或轮廓）
            if matched_info and matched_info.get('polygon_pixels'):
                polygon_points = np.array([[col, row] for row, col in matched_info['polygon_pixels']], dtype=np.int32)
                cv2.drawContours(overlay, [polygon_points], -1, color, 3)
            else:
                cv2.drawContours(overlay, [contour], -1, color, 3)
            
            # 保存标签信息供后续使用
            if matched_info and matched_info.get('centroid'):
                centroid_row, centroid_col = matched_info['centroid']
                label_info.append({
                    'x': int(centroid_col), 'y': int(centroid_row),
                    'category': matched_category,
                    'color': color
                })
            else:
                label_info.append({
                    'x': x, 'y': y,
                    'category': matched_category,
                    'color': color
                })
        
        # 使用PIL添加文字标签（一次性转换）
        try:
            from PIL import Image, ImageDraw, ImageFont
            from PIL import Image as PILImage
            import platform
            
            # 将OpenCV图像转换为PIL图像（只转换一次）
            overlay_pil = PILImage.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
            overlay_with_alpha = overlay_pil.convert('RGBA')
            
            # 尝试加载中文字体
            use_chinese_label = False
            font = ImageFont.load_default()
            
            if platform.system() == 'Windows':
                font_paths = [
                    'C:/Windows/Fonts/simhei.ttf',
                    'C:/Windows/Fonts/msyh.ttc',
                    'C:/Windows/Fonts/simsun.ttc',
                ]
            elif platform.system() == 'Darwin':  # macOS
                font_paths = [
                    '/System/Library/Fonts/STHeiti Medium.ttc',
                    '/System/Library/Fonts/PingFang.ttc',
                ]
            else:  # Linux
                font_paths = [
                    '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
                    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                ]
            
            for font_path in font_paths:
                try:
                    if os.path.exists(font_path):
                        font = ImageFont.truetype(font_path, 20)
                        use_chinese_label = True
                        break
                except:
                    continue
            
            # 类别名称映射
            if use_chinese_label:
                category_names = {
                    'road': '道路',
                    'bridge': '桥梁',
                    'building': '建筑',
                    'other': '其他',
                    'unknown': '未知'
                }
            else:
                category_names = {
                    'road': 'Road',
                    'bridge': 'Bridge',
                    'building': 'Building',
                    'other': 'Other',
                    'unknown': 'Unknown'
                }
            
            # 创建文字图层
            text_layer = PILImage.new('RGBA', overlay_with_alpha.size, (0, 0, 0, 0))
            text_draw = ImageDraw.Draw(text_layer)
            
            # 绘制所有标签
            for info in label_info:
                x, y = info['x'], info['y']
                category = info['category']
                color_bgr = info['color']
                label = category_names.get(category, category)
                text_color_rgb = tuple(reversed(color_bgr))  # BGR转RGB
                
                # 获取文字尺寸
                try:
                    text_bbox = text_draw.textbbox((x, y - 25), label, font=font)
                except AttributeError:
                    bbox = text_draw.textsize(label, font=font)
                    text_bbox = (x, y - 25, x + bbox[0], y - 25 + bbox[1])
                
                # 绘制背景
                padding = 5
                bg_coords = [
                    text_bbox[0] - padding,
                    text_bbox[1] - padding,
                    text_bbox[2] + padding,
                    text_bbox[3] + padding
                ]
                text_draw.rectangle(bg_coords, fill=(0, 0, 0, 200))
                
                # 绘制文字
                text_draw.text((x, y - 25), label, fill=(*text_color_rgb, 255), font=font)
            
            # 合并图层
            overlay_with_alpha = PILImage.alpha_composite(overlay_with_alpha, text_layer)
            overlay_pil = overlay_with_alpha.convert('RGB')
            
            # 转换回OpenCV格式
            overlay = cv2.cvtColor(np.array(overlay_pil), cv2.COLOR_RGB2BGR)
            
        except Exception as e:
            # 如果PIL不可用，使用OpenCV的简单文本
            for info in label_info:
                cv2.putText(overlay, info['category'].capitalize(), 
                           (info['x'], info['y'] - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, info['color'], 2)
        
        # 保存结果
        cv2.imwrite(output_path, overlay)
        print(f"带语义标签的叠加图已保存: {output_path}")
        return output_path
    
    def create_comparison_plot(self, image1, image2, heatmap, mask, 
                              change_info, filename='comparison.png'):
        # 创建综合对比图
        output_path = os.path.join(self.output_dir, filename)
        
        # 检查中文字体是否可用
        try:
            # 测试中文字符显示
            fig_test, ax_test = plt.subplots(figsize=(1, 1))
            ax_test.text(0.5, 0.5, '测试', fontsize=12)
            plt.close(fig_test)
            use_chinese = True
        except:
            use_chinese = False
        
        # 创建2x2子图
        fig, axes = plt.subplots(2, 2, figsize=(16, 16))
        
        # 根据字体可用性选择标题
        if use_chinese:
            fig.suptitle('变化检测结果', fontsize=16, fontweight='bold')
            title1 = '图像 1 (变化前)'
            title2 = '图像 2 (变化后)'
            title3 = '差异热图'
            title4 = f'检测结果 (变化区域: {change_info["num_regions"]}, 变化率: {change_info["change_percentage"]:.2f}%)'
        else:
            fig.suptitle('Change Detection Results', fontsize=16, fontweight='bold')
            title1 = 'Image 1 (Before)'
            title2 = 'Image 2 (After)'
            title3 = 'Difference Heatmap'
            title4 = f'Detection Results (Regions: {change_info["num_regions"]}, Change: {change_info["change_percentage"]:.2f}%)'
        
        # 左上：原图1
        axes[0, 0].imshow(image1)
        axes[0, 0].set_title(title1, fontsize=14)
        axes[0, 0].axis('off')
        
        # 右上：原图2
        axes[0, 1].imshow(image2)
        axes[0, 1].set_title(title2, fontsize=14)
        axes[0, 1].axis('off')
        
        # 左下：差异热图
        if heatmap is not None:
            axes[1, 0].imshow(heatmap)
            axes[1, 0].set_title(title3, fontsize=14)
        else:
            # 如果没有热图，显示提示信息
            axes[1, 0].text(0.5, 0.5, '热图生成已跳过\n(图像过大或内存不足)', 
                           ha='center', va='center', fontsize=12)
            axes[1, 0].set_title(title3 + ' (已跳过)', fontsize=14)
        axes[1, 0].axis('off')
        
        # 右下：叠加结果
        # 注意：image2 和 mask 已经在上面降采样过了，确保尺寸匹配
        overlay = image2.copy()
        if mask is not None:
            if mask.shape[:2] != image2.shape[:2]:
                mask_resized = cv2.resize(mask.astype(np.uint8), 
                                         (image2.shape[1], image2.shape[0]), 
                                         interpolation=cv2.INTER_NEAREST) > 0
            else:
                mask_resized = mask if mask.dtype == bool else (mask > 0)
        else:
            mask_resized = np.zeros(image2.shape[:2], dtype=bool)
        
        # 创建红色叠加
        overlay_vis = overlay.copy()
        color_mask = np.zeros_like(overlay)
        color_mask[mask_resized] = [255, 0, 0]
        overlay_vis = cv2.addWeighted(overlay_vis, 0.7, color_mask, 0.3, 0)
        
        # 绘制多边形掩膜和类别标签
        # 创建区域信息映射
        regions_info = {}
        for region in change_info.get('regions', []):
            min_row, min_col, max_row, max_col = region['bbox']
            centroid = region.get('centroid', ((min_row + max_row) / 2, (min_col + max_col) / 2))
            regions_info[(min_row, min_col, max_row, max_col)] = {
                'category': region.get('category', 'unknown'),
                'centroid': centroid,
                'polygon_pixels': region.get('polygon_pixels', None)
            }
        
        # 类别颜色映射
        category_colors = {
            'road': 'yellow',
            'bridge': 'cyan',
            'building': 'lime',
            'other': 'orange',
            'unknown': 'red'
        }
        
        # 类别名称映射（中文）
        if use_chinese:
            category_names = {
                'road': '道路',
                'bridge': '桥梁',
                'building': '建筑',
                'other': '其他',
                'unknown': '未知'
            }
        else:
            category_names = {
                'road': 'Road',
                'bridge': 'Bridge',
                'building': 'Building',
                'other': 'Other',
                'unknown': 'Unknown'
            }
        
        # 获取所有轮廓
        contours, _ = cv2.findContours(mask_resized.astype(np.uint8), 
                                       cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # 尝试匹配最接近的区域
            matched_category = 'unknown'
            matched_info = None
            min_distance = float('inf')
            for (r1, c1, r2, c2), info in regions_info.items():
                # 计算bbox中心距离
                center_x = x + w // 2
                center_y = y + h // 2
                region_center_x = (c1 + c2) / 2
                region_center_y = (r1 + r2) / 2
                distance = ((center_x - region_center_x)**2 + (center_y - region_center_y)**2)**0.5
                if distance < min_distance:
                    min_distance = distance
                    matched_category = info['category']
                    matched_info = info
            
            color = category_colors.get(matched_category, 'red')
            label = category_names.get(matched_category, matched_category)
            
            # 绘制多边形掩膜（使用区域的多边形轮廓）
            if matched_info and matched_info.get('polygon_pixels'):
                # 将(row, col)转换为(x, y)用于matplotlib绘图
                polygon_xy = [(col, row) for row, col in matched_info['polygon_pixels']]
                polygon_patch = Polygon(polygon_xy, closed=True, 
                                      linewidth=2, edgecolor=color, 
                                      facecolor=color, alpha=0.3)
                axes[1, 1].add_patch(polygon_patch)
                
                # 添加类别标签（在多边形中心）
                if matched_info.get('centroid'):
                    centroid_row, centroid_col = matched_info['centroid']
                    axes[1, 1].text(centroid_col, centroid_row, label, 
                                   color=color, fontsize=10, fontweight='bold',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='black', alpha=0.7, 
                                           edgecolor=color, linewidth=1.5),
                                   ha='center', va='center')
            else:
                # 如果没有多边形信息，使用轮廓绘制
                contour_xy = [(pt[0][0], pt[0][1]) if len(pt.shape) == 2 else (pt[0], pt[1]) 
                             for pt in contour]
                polygon_patch = Polygon(contour_xy, closed=True, 
                                      linewidth=2, edgecolor=color, 
                                      facecolor=color, alpha=0.3)
                axes[1, 1].add_patch(polygon_patch)
                
                # 添加类别标签
                axes[1, 1].text(x, y - 5, label, 
                               color=color, fontsize=10, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.3', 
                                       facecolor='black', alpha=0.7, 
                                       edgecolor=color, linewidth=1.5))
        
        axes[1, 1].imshow(overlay_vis)
        axes[1, 1].set_title(title4, fontsize=14)
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"对比图已保存: {output_path}")
        return output_path
    
    def create_detailed_report(self, image1, image2, change_info, 
                             filename='detailed_report.png'):
        # 创建详细分析报告
        output_path = os.path.join(self.output_dir, filename)
        
        # 显示所有变化区域
        num_regions = len(change_info['regions'])
        
        if num_regions == 0:
            print("未检测到显著变化区域")
            return None
        
        # 检查中文字体是否可用
        try:
            fig_test, ax_test = plt.subplots(figsize=(1, 1))
            ax_test.text(0.5, 0.5, '测试', fontsize=12)
            plt.close(fig_test)
            use_chinese = True
        except:
            use_chinese = False
        
        # 创建图形（每行2个区域，前后对比并排）
        # 如果区域很多，适当限制每页显示的数量以避免图像过大
        # 这里仍然显示所有区域，但每行2个，按列排列
        fig = plt.figure(figsize=(18, 6 * max(1, (num_regions + 1) // 2)))
        
        # 添加标题和统计信息
        if use_chinese:
            title_text = (
                f"变化检测详细报告\n"
                f"检测到 {change_info['num_regions']} 个变化区域 | "
                f"总变化像素: {change_info['total_changed_pixels']:,} | "
                f"变化率: {change_info['change_percentage']:.2f}%"
            )
        else:
            title_text = (
                f"Detailed Change Detection Report\n"
                f"Detected {change_info['num_regions']} change regions | "
                f"Total changed pixels: {change_info['total_changed_pixels']:,} | "
                f"Change rate: {change_info['change_percentage']:.2f}%"
            )
        fig.suptitle(title_text, fontsize=16, fontweight='bold')
        
        # 按区域面积排序（从大到小）
        sorted_regions = sorted(change_info['regions'], 
                              key=lambda x: x['area'], 
                              reverse=True)
        
        # 显示所有变化区域（按面积降序）
        for idx, region in enumerate(sorted_regions):
            # 获取边界框
            min_row, min_col, max_row, max_col = region['bbox']
            
            # 验证 bbox 有效性
            if max_row <= min_row or max_col <= min_col:
                print(f"[警告] 区域 {idx + 1} 的边界框无效，跳过: ({min_row}, {min_col}, {max_row}, {max_col})")
                continue
            
            # 扩展边界框以包含更多上下文（10%边距）
            margin_h = max(1, int((max_row - min_row) * 0.1))
            margin_w = max(1, int((max_col - min_col) * 0.1))
            
            min_row = max(0, min_row - margin_h)
            max_row = min(image1.shape[0], max_row + margin_h)
            min_col = max(0, min_col - margin_w)
            max_col = min(image1.shape[1], max_col + margin_w)
            
            # 再次验证裁剪区域有效性
            if max_row <= min_row or max_col <= min_col:
                print(f"[警告] 区域 {idx + 1} 裁剪后边界框无效，跳过")
                continue
            
            # 裁剪区域
            crop1 = image1[min_row:max_row, min_col:max_col]
            crop2 = image2[min_row:max_row, min_col:max_col]
            
            # 检查裁剪后的图像是否为空
            if crop1.size == 0 or crop2.size == 0:
                print(f"[警告] 区域 {idx + 1} 裁剪后图像为空，跳过")
                continue
            
            # 获取类别信息
            category = region.get('category', 'unknown')
            if use_chinese:
                category_names = {
                    'road': '道路',
                    'bridge': '桥梁',
                    'building': '建筑',
                    'other': '其他',
                    'unknown': '未知'
                }
                category_label = category_names.get(category, category)
            else:
                category_label = category.capitalize()
            
            # 如果有YOLO概率，显示最高概率
            yolo_info = ""
            if 'yolo_probs' in region:
                probs = region['yolo_probs']
                if probs:
                    max_prob_label = max(probs.items(), key=lambda x: x[1])
                    yolo_info = f" | YOLO: {max_prob_label[0]}({max_prob_label[1]:.2f})"
            elif 'clip_probs' in region:  # 向后兼容
                probs = region['clip_probs']
                if probs:
                    max_prob_label = max(probs.items(), key=lambda x: x[1])
                    yolo_info = f" | YOLO: {max_prob_label[0]}({max_prob_label[1]:.2f})"
            
            # 创建子图（每行2个，每个区域显示前后对比）
            try:
                ax1 = plt.subplot(num_regions, 2, idx * 2 + 1)
                # 确保图像不为空且有效
                if crop1.size > 0 and crop1.shape[0] > 0 and crop1.shape[1] > 0:
                    ax1.imshow(crop1)
                else:
                    ax1.text(0.5, 0.5, '图像为空', ha='center', va='center')
                if use_chinese:
                    ax1.set_title(f'区域 {idx + 1} - 变化前 [{category_label}]\n'
                                f'位置: ({min_row}, {min_col})', 
                                fontsize=10)
                else:
                    ax1.set_title(f'Region {idx + 1} - Before [{category_label}]\n'
                                f'Position: ({min_row}, {min_col})', 
                                fontsize=10)
                ax1.axis('off')
                
                ax2 = plt.subplot(num_regions, 2, idx * 2 + 2)
                # 确保图像不为空且有效
                if crop2.size > 0 and crop2.shape[0] > 0 and crop2.shape[1] > 0:
                    ax2.imshow(crop2)
                else:
                    ax2.text(0.5, 0.5, '图像为空', ha='center', va='center')
                
                if use_chinese:
                    ax2.set_title(f'区域 {idx + 1} - 变化后 [{category_label}]{yolo_info}\n'
                                f'面积: {region["area"]} 像素', 
                                fontsize=10)
                else:
                    ax2.set_title(f'Region {idx + 1} - After [{category_label}]{yolo_info}\n'
                                f'Area: {region["area"]} pixels', 
                                fontsize=10)
                ax2.axis('off')
            except Exception as e:
                print(f"[警告] 显示区域 {idx + 1} 时出错: {e}")
                continue
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"详细报告已保存: {output_path}")
        return output_path
    
    def print_statistics(self, change_info):
        # 打印变化统计信息摘要（详细列表请查看semantic_report.txt）
        print("\n" + "="*60)
        print("变化检测统计摘要")
        print("="*60)
        print(f"检测到的变化区域数量: {change_info['num_regions']}")
        print(f"总变化像素数: {change_info['total_changed_pixels']:,}")
        print(f"总像素数: {change_info['total_pixels']:,}")
        print(f"变化百分比: {change_info['change_percentage']:.2f}%")
        
        # 只显示类别统计，不显示所有区域详情（详情在文件中）
        if 'category_counts' in change_info:
            print("\n语义类别统计:")
            cc = change_info['category_counts']
            print(f"  道路: {cc.get('road', 0)}")
            print(f"  桥梁: {cc.get('bridge', 0)}")
            print(f"  建筑: {cc.get('building', 0)}")
            print(f"  其他: {cc.get('other', 0)}")
        
        print("\n提示: 所有变化区域的详细信息已保存到 semantic_report.txt")
        print("="*60 + "\n")

    def save_semantic_report(self, change_info, filename='semantic_report.txt'):
        # 保存语义变化报告（基于启发式分类）
        # 内容包含：总体统计、各类数量、每个区域的基本属性与类别。
        # 如果包含地理坐标，会输出UTM坐标。
        output_path = os.path.join(self.output_dir, filename)
        lines = []
        lines.append("语义变化报告")
        lines.append("=" * 60)
        lines.append(f"总区域数: {change_info.get('num_regions', 0)}")
        lines.append(f"变化像素: {change_info.get('total_changed_pixels', 0):,}")
        lines.append(f"变化百分比: {change_info.get('change_percentage', 0.0):.2f}%")
        
        # 检查是否有地理坐标
        has_geo = change_info.get('has_geo_coords', False)
        if has_geo:
            lines.append("坐标系统: 经纬度（WGS84）")
        else:
            lines.append("坐标系统: 像素坐标")
        
        cc = change_info.get('category_counts', {})
        lines.append("")
        lines.append("类别统计:")
        lines.append(f"  道路: {cc.get('road', 0)}")
        lines.append(f"  桥梁: {cc.get('bridge', 0)}")
        lines.append(f"  建筑: {cc.get('building', 0)}")
        lines.append(f"  其他: {cc.get('other', 0)}")
        
        lines.append("")
        lines.append("区域明细（按面积降序，全部区域）：")
        sorted_regions = sorted(change_info.get('regions', []), key=lambda x: x.get('area', 0), reverse=True)
        for idx, r in enumerate(sorted_regions, 1):
            category = r.get('category', 'unknown')
            area = r.get('area', 0)
            
            # 优先使用经纬度坐标（polygon_lonlat），如果没有则尝试polygon_utm（向后兼容）
            if has_geo and 'polygon_lonlat' in r:
                # 输出多边形经纬度坐标
                polygon_lonlat = r.get('polygon_lonlat', [])
                centroid_lonlat = r.get('centroid_lonlat', (0, 0))
                
                lines.append(
                    f"{idx}. 类别: {category} | 面积: {area} 像素 | "
                    f"经纬度中心: ({centroid_lonlat[0]:.6f}, {centroid_lonlat[1]:.6f})"
                )
                lines.append(f"   多边形经纬度坐标 ({len(polygon_lonlat)}个点):")
                coord_line = "   "
                for pt_idx, (lon, lat) in enumerate(polygon_lonlat, 1):
                    coord_line += f"[{lon:.6f}, {lat:.6f}] "
                    if pt_idx % 5 == 0:  # 每5个点换行
                        lines.append(coord_line.rstrip())
                        coord_line = "   "
                if coord_line.strip() != "":  # 如果有剩余的点
                    lines.append(coord_line.rstrip())
                lines.append(f"   AR: {r.get('aspect_ratio', 0.0):.2f}")
            elif has_geo and 'bbox_lonlat' in r:
                # 如果没有多边形但有边界框，输出边界框经纬度坐标
                bbox_lonlat = r.get('bbox_lonlat', (0, 0, 0, 0))
                centroid_lonlat = r.get('centroid_lonlat', (0, 0))
                lines.append(
                    f"{idx}. 类别: {category} | 面积: {area} 像素 | "
                    f"经纬度边界: ({bbox_lonlat[0]:.6f}, {bbox_lonlat[1]:.6f}, {bbox_lonlat[2]:.6f}, {bbox_lonlat[3]:.6f}) | "
                    f"经纬度中心: ({centroid_lonlat[0]:.6f}, {centroid_lonlat[1]:.6f}) | "
                    f"AR: {r.get('aspect_ratio', 0.0):.2f}"
                )
            elif has_geo and 'polygon_utm' in r:
                # 向后兼容：如果有polygon_utm但没有polygon_lonlat，输出UTM（旧格式）
                polygon_utm = r.get('polygon_utm', [])
                centroid_utm = r.get('centroid_utm', (0, 0))
                
                lines.append(
                    f"{idx}. 类别: {category} | 面积: {area} 像素 | "
                    f"UTM中心: ({centroid_utm[0]:.2f}, {centroid_utm[1]:.2f})"
                )
                lines.append(f"   多边形UTM坐标 ({len(polygon_utm)}个点):")
                coord_line = "   "
                for pt_idx, (utm_x, utm_y) in enumerate(polygon_utm, 1):
                    coord_line += f"[{utm_x:.2f}, {utm_y:.2f}] "
                    if pt_idx % 5 == 0:  # 每5个点换行
                        lines.append(coord_line.rstrip())
                        coord_line = "   "
                if coord_line.strip() != "":  # 如果有剩余的点
                    lines.append(coord_line.rstrip())
                lines.append(f"   AR: {r.get('aspect_ratio', 0.0):.2f}")
            elif has_geo and 'bbox_utm' in r:
                # 向后兼容：如果有bbox_utm但没有bbox_lonlat，输出UTM（旧格式）
                bbox_utm = r.get('bbox_utm', (0, 0, 0, 0))
                centroid_utm = r.get('centroid_utm', (0, 0))
                lines.append(
                    f"{idx}. 类别: {category} | 面积: {area} 像素 | "
                    f"UTM边界: ({bbox_utm[0]:.2f}, {bbox_utm[1]:.2f}, {bbox_utm[2]:.2f}, {bbox_utm[3]:.2f}) | "
                    f"UTM中心: ({centroid_utm[0]:.2f}, {centroid_utm[1]:.2f}) | "
                    f"AR: {r.get('aspect_ratio', 0.0):.2f}"
                )
            else:
                # 输出像素坐标
                bbox = r.get('bbox', (0, 0, 0, 0))
                polygon_pixels = r.get('polygon_pixels', [])
                if polygon_pixels:
                    lines.append(
                        f"{idx}. 类别: {category} | 面积: {area} 像素 | "
                        f"像素多边形 ({len(polygon_pixels)}个点)"
                    )
                    lines.append(f"   像素坐标: {polygon_pixels[:5]}..." if len(polygon_pixels) > 5 else f"   像素坐标: {polygon_pixels}")
                else:
                    lines.append(
                        f"{idx}. 类别: {category} | 面积: {area} | "
                        f"像素BBox: (r{bbox[0]}, c{bbox[1]}, r{bbox[2]}, c{bbox[3]}) | "
                        f"AR: {r.get('aspect_ratio', 0.0):.2f} | ECC: {r.get('eccentricity', 0.0):.2f} | "
                        f"SOL: {r.get('solidity', 0.0):.2f} | EXT: {r.get('extent', 0.0):.2f}"
                    )
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        print(f"语义报告已保存: {output_path}")
        return output_path

