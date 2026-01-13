# 变化检测核心模块
# 基于特征相似度进行变化检测和分析

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from skimage.morphology import remove_small_objects, binary_dilation, disk
from skimage.measure import label, regionprops


class ChangeDetector:
    # 变化检测器

    def __init__(self, threshold=0.5, min_area=100, smooth_sigma=2.0, cluster_distance=0.0, 
                 filter_deformation=True, edge_margin_ratio=0.05):
        # 初始化变化检测器
        self.threshold = threshold
        self.min_area = min_area
        self.smooth_sigma = smooth_sigma
        self.cluster_distance = cluster_distance
        self.filter_deformation = filter_deformation  # 是否过滤图像变形误检
        self.edge_margin_ratio = edge_margin_ratio  # 边缘区域比例（用于过滤边缘变形）

    @staticmethod
    def normalize_map(data_map):
        """归一化图像/差异图到 [0, 1] 范围
        
        对于大数组，使用更节省内存的方式：
        先计算 min/max，然后使用 in-place 操作（如果可能）
        """
        data_min = data_map.min()
        data_max = data_map.max()
        if data_max > data_min:
            # 使用 astype 确保类型正确，避免中间数组过大
            diff = data_max - data_min
            # 对于大数组，直接计算避免中间数组
            normalized = (data_map - data_min) / diff
            return normalized
        return data_map
    
    def detect_changes(self, similarity_map):
        # 从相似度图中检测变化
        difference_map = 1 - similarity_map

        # 应用高斯平滑减少噪声
        if self.smooth_sigma > 0:
            difference_map = gaussian_filter(difference_map, sigma=self.smooth_sigma)

        # 归一化到 [0, 1]
        difference_map = self.normalize_map(difference_map)

        # 阈值化得到二值掩码
        change_mask = difference_map > self.threshold
        
        # 移除小的孤立区域
        if self.min_area > 0:
            change_mask = remove_small_objects(change_mask, min_size=self.min_area)
        
        # 过滤图像变形导致的误检
        if self.filter_deformation:
            change_mask = self._filter_deformation_artifacts(change_mask, similarity_map.shape)
        
        return change_mask, difference_map
    
    def _filter_deformation_artifacts(self, mask, image_shape):
        """过滤图像变形导致的误检
        
        图像变形通常会产生以下特征：
        1. 边缘区域的细长变化
        2. 形状不规则（高长宽比、低填充度）
        3. 边缘对齐的变化模式
        
        Args:
            mask: 变化掩码 (H, W)
            image_shape: 图像形状 (H, W)
        
        Returns:
            过滤后的掩码
        """
        from skimage.measure import label, regionprops
        
        if not np.any(mask):
            return mask
        
        labeled_mask = label(mask)
        regions = regionprops(labeled_mask)
        
        filtered_mask = np.zeros_like(mask, dtype=bool)
        h, w = image_shape[:2]
        edge_margin_h = int(h * self.edge_margin_ratio)
        edge_margin_w = int(w * self.edge_margin_ratio)
        
        for region in regions:
            # 获取区域属性
            minr, minc, maxr, maxc = region.bbox
            region_height = maxr - minr
            region_width = maxc - minc
            area = region.area
            
            # 计算形状特征
            aspect_ratio = max(region_height, region_width) / (min(region_height, region_width) + 1e-6)
            extent = region.extent  # 填充度（区域面积/边界框面积）
            solidity = region.solidity  # 实心度（区域面积/凸包面积）
            
            # 判断是否在边缘区域
            is_near_edge = (
                minr < edge_margin_h or 
                minc < edge_margin_w or 
                maxr > h - edge_margin_h or 
                maxc > w - edge_margin_w
            )
            
            # 过滤规则：
            # 1. 边缘区域 + 细长形状（可能是配准误差）
            # 2. 边缘区域 + 低填充度（可能是变形伪影）
            # 3. 极细长的区域（长宽比 > 10）
            should_filter = False
            
            if is_near_edge:
                # 边缘区域：如果形状不规则，可能是变形
                if aspect_ratio > 8 or extent < 0.3 or solidity < 0.5:
                    should_filter = True
            else:
                # 非边缘区域：只过滤极细长的区域
                if aspect_ratio > 15:
                    should_filter = True
            
            # 保留不满足过滤条件的区域
            if not should_filter:
                region_mask = labeled_mask == region.label
                filtered_mask |= region_mask
        
        return filtered_mask
    
    def refine_mask(self, mask, iterations=1):
        # 细化变化掩码
        selem = disk(2)
        refined_mask = binary_dilation(mask, selem, iterations=iterations)
        
        return refined_mask
    
    def analyze_changes(self, mask, image_shape, geo_transform=None, geo_crs=None):
        # 分析变化区域
        labeled_mask = label(mask)
        regions = regionprops(labeled_mask)
        
        # 如果有地理坐标，提示用户可能会需要一些时间
        if geo_transform is not None and geo_crs is not None:
            print(f"  [分析] 开始分析 {len(regions)} 个变化区域（包含地理坐标转换，可能需要一些时间）...")
        
        total_changed_pixels = mask.sum()
        total_pixels = mask.size
        change_percentage = (total_changed_pixels / total_pixels) * 100
        
        change_info = {
            'num_regions': len(regions),
            'total_changed_pixels': int(total_changed_pixels),
            'total_pixels': int(total_pixels),
            'change_percentage': float(change_percentage),
            'regions': [],
            'has_geo_coords': geo_transform is not None
        }
        
        # 如果有地理坐标信息，导入地理坐标工具
        geo_processor = None
        if geo_transform is not None and geo_crs is not None:
            try:
                from geo_utils import GeoTIFFProcessor
                from rasterio.coords import BoundingBox
                geo_processor = GeoTIFFProcessor()
                utm_crs = geo_processor.get_utm_crs_from_bounds(
                    BoundingBox(0, 0, image_shape[1], image_shape[0]),
                    geo_crs
                )
            except Exception as e:
                print(f"警告: 地理坐标处理初始化失败: {e}")
                geo_processor = None
        
        total_regions = len(regions)
        region_infos = []
        for idx, region in enumerate(regions):
            region_mask = labeled_mask == (idx + 1)
            info = self._build_region_info(
                region_mask,
                label_id=idx + 1,
                geo_processor=geo_processor,
                geo_transform=geo_transform,
                geo_crs=geo_crs,
                region_index=idx,
                total_regions=total_regions
            )
            if info is not None:
                region_infos.append(info)
        
        # 根据空间距离合并邻近区域
        region_infos = self._apply_spatial_clustering(
            region_infos,
            labeled_mask,
            geo_processor,
            geo_transform,
            geo_crs
        )
        
        change_info['regions'] = region_infos
        change_info['num_regions'] = len(region_infos)
        
        return change_info
    
    def _build_region_info(self,
                           region_mask: np.ndarray,
                           label_id: int,
                           geo_processor,
                           geo_transform,
                           geo_crs,
                           region_index: int = 0,
                           total_regions: int = 0):
        """
        从布尔掩码中提取区域信息。
        """
        if region_mask is None or not np.any(region_mask):
            return None
        
        mask_uint8 = region_mask.astype(np.uint8)
        # regionprops 需要整型标签；将区域整体标记为1即可
        labeled = mask_uint8.copy()
        labeled[mask_uint8 > 0] = 1
        props = regionprops(labeled)
        if not props:
            return None
        region = props[0]
        
        minr, minc, maxr, maxc = region.bbox
        height = maxr - minr
        width = maxc - minc
        aspect_ratio = (max(height, width) + 1e-6) / (min(height, width) + 1e-6)
        
        contour_mask = (mask_uint8 > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            main_contour = max(contours, key=cv2.contourArea)
            epsilon = 0.01 * cv2.arcLength(main_contour, True)
            main_contour = cv2.approxPolyDP(main_contour, epsilon, True)
            contour_pixels = [
                (int(pt[0][1]), int(pt[0][0]))
                for pt in main_contour
            ]
        else:
            contour_pixels = [
                (minr, minc),
                (minr, maxc),
                (maxr, maxc),
                (maxr, minc)
            ]
        
        region_info = {
            'label': label_id,
            'area': int(region.area),
            'bbox': region.bbox,
            'centroid': tuple(float(x) for x in region.centroid),
            'eccentricity': float(getattr(region, 'eccentricity', 0.0)),
            'solidity': float(getattr(region, 'solidity', 0.0)),
            'extent': float(getattr(region, 'extent', 0.0)),
            'major_axis_length': float(getattr(region, 'major_axis_length', 0.0)),
            'minor_axis_length': float(getattr(region, 'minor_axis_length', 0.0)),
            'orientation': float(getattr(region, 'orientation', 0.0)),
            'aspect_ratio': float(aspect_ratio),
            'polygon_pixels': contour_pixels,
        }
        
        if geo_processor and geo_transform is not None and geo_crs is not None:
            try:
                # 转换为经纬度（WGS84 EPSG:4326）而不是UTM
                bbox_lonlat = geo_processor.bbox_pixel_to_lonlat(
                    region.bbox, geo_transform, geo_crs
                )
                region_info['bbox_lonlat'] = bbox_lonlat
                
                centroid_row, centroid_col = region.centroid
                centroid_lonlat = geo_processor.pixel_to_lonlat(
                    centroid_row, centroid_col, geo_transform, geo_crs
                )
                region_info['centroid_lonlat'] = centroid_lonlat
                
                # 使用批量转换提升性能（相比逐点转换快10-100倍）
                num_points = len(contour_pixels)
                if num_points > 1000 and total_regions and region_index % 10 == 0:
                    print(f"  [进度] 处理区域 {region_index+1}/{total_regions}，轮廓点: {num_points}")

                polygon_lonlat = geo_processor.pixels_to_lonlat_batch(
                    contour_pixels, geo_transform, geo_crs
                )
                region_info['polygon_lonlat'] = polygon_lonlat
            except Exception as e:
                print(f"警告: 区域坐标转换失败: {e}")
        
        return region_info
    
    def _apply_spatial_clustering(self,
                                  regions: list[dict],
                                  labeled_mask: np.ndarray,
                                  geo_processor,
                                  geo_transform,
                                  geo_crs):
        """
        使用空间聚类合并邻近的变化区域。
        """
        if (self.cluster_distance is None or
                self.cluster_distance <= 0 or
                len(regions) <= 1):
            return regions
        
        try:
            from sklearn.cluster import DBSCAN
        except ImportError:
            print("警告: 缺少 scikit-learn，无法执行空间聚类，已跳过。")
            return regions
        
        # 优先使用经纬度坐标，如果没有则使用UTM（向后兼容）
        use_geo = geo_transform is not None and geo_crs is not None and all(
            ('centroid_lonlat' in r or 'centroid_utm' in r) for r in regions
        )
        if use_geo:
            # 优先使用经纬度坐标
            if all('centroid_lonlat' in r for r in regions):
                coords = [[r['centroid_lonlat'][0], r['centroid_lonlat'][1]] for r in regions]
                # 经纬度坐标：需要将米转换为近似的度数
                # 1度纬度 ≈ 111公里，1度经度 ≈ 111公里 * cos(纬度)
                # 取平均纬度进行近似转换
                if len(coords) > 0:
                    avg_lat = np.mean([c[1] for c in coords])
                    # 1度纬度 ≈ 111000米
                    # 1度经度 ≈ 111000 * cos(lat)米
                    meters_per_degree_lat = 111000.0
                    meters_per_degree_lon = 111000.0 * np.cos(np.radians(avg_lat))
                    # 使用较大的值作为eps（保守估计）
                    # 对于50米，大约相当于50/111000 ≈ 0.00045度
                    # 但为了保守，我们使用经纬度的平均值
                    avg_meters_per_degree = (meters_per_degree_lat + meters_per_degree_lon) / 2
                    eps = self.cluster_distance / avg_meters_per_degree
                    print(f"使用经纬度坐标进行空间聚类，距离阈值: {self.cluster_distance}米 ≈ {eps:.6f}度")
                else:
                    eps = self.cluster_distance / 111000.0  # 默认值
            else:
                # 向后兼容：使用UTM坐标（米）
                coords = [[r['centroid_utm'][0], r['centroid_utm'][1]] for r in regions]
                eps = self.cluster_distance
                print(f"使用UTM坐标进行空间聚类，距离阈值: {eps}米")
        else:
            coords = [[r['centroid'][1], r['centroid'][0]] for r in regions]
            eps = self.cluster_distance
            print(f"提示: 使用像素距离({eps})进行空间聚类。")
        
        if len(coords) == 0:
            return regions
        
        db = DBSCAN(eps=eps, min_samples=1)
        labels = db.fit(coords).labels_
        
        clusters = {}
        for idx, lbl in enumerate(labels):
            clusters.setdefault(lbl, []).append(regions[idx])
        
        if len(clusters) == len(regions):
            # 没有任何合并
            return regions
        
        merged_regions = []
        next_label = 1
        cluster_keys = sorted(clusters.keys())
        for cluster_id in cluster_keys:
            members = clusters[cluster_id]
            if len(members) == 1:
                member = members[0]
                member['label'] = next_label
                merged_regions.append(member)
                next_label += 1
                continue
            
            label_ids = [m.get('label') for m in members if m.get('label') is not None]
            if not label_ids:
                continue
            cluster_mask = np.isin(labeled_mask, label_ids)
            region_info = self._build_region_info(
                cluster_mask,
                label_id=next_label,
                geo_processor=geo_processor,
                geo_transform=geo_transform,
                geo_crs=geo_crs
            )
            next_label += 1
            if region_info is None:
                continue
            region_info['source_labels'] = label_ids
            region_info['merged_from'] = len(members)
            merged_regions.append(region_info)
        
        print(f"  [聚类] 使用{'地理' if use_geo else '像素'}距离聚合区域: {len(regions)} -> {len(merged_regions)} "
              f"(阈值: {self.cluster_distance})")
        return merged_regions
    
    def classify_regions(self, change_info):
        # 基于简单几何规则为变化区域打标签（道路/桥梁/建筑/其他）
        # 规则偏启发式：
        # - 道路: 细长（高长宽比、较高离心率）、面积中等、较低填充度
        # - 桥梁: 更细且规则（高长宽比、较高矩形度extent），面积较小
        # - 建筑: 面积较大、形状较规整（高solidity与extent）、长宽比中等
        def _classify(r):
            area = r['area']
            ar = r['aspect_ratio']
            ecc = r['eccentricity']
            sol = r['solidity']
            ext = r['extent']
            minor = r['minor_axis_length']
            major = r['major_axis_length']
            
            # 归一规则边界（经验值，可按需要微调）
            is_elongated = ar >= 4.0 or (ecc >= 0.95 and major > 5 * (minor + 1e-6))
            is_thin = minor <= 8.0  # 像素尺度；输入越大可适度提高
            is_regular_rect = sol >= 0.9 and ext >= 0.65
            is_large = area >= 1000
            is_medium = 200 <= area < 1000
            
            # 桥梁（极细且狭长、规则度较高）
            if is_elongated and is_thin and ext >= 0.6:
                return 'bridge'
            
            # 道路（狭长但不一定极细）
            if is_elongated and (is_medium or is_large) and sol >= 0.7:
                return 'road'
            
            # 建筑（面积较大、规则）
            if is_large and is_regular_rect and ar <= 3.0:
                return 'building'
            
            return 'other'
        
        category_counts = {'road': 0, 'bridge': 0, 'building': 0, 'other': 0}
        for r in change_info.get('regions', []):
            cat = _classify(r)
            r['category'] = cat
            category_counts[cat] += 1
        change_info['category_counts'] = category_counts
        return change_info
    
    def upsample_mask(self, mask, target_shape):
        # 将掩码上采样到目标尺寸
        mask_uint8 = (mask * 255).astype(np.uint8)
        upsampled = cv2.resize(mask_uint8, (target_shape[1], target_shape[0]), 
                              interpolation=cv2.INTER_LINEAR)
        upsampled_mask = upsampled > 127
        
        return upsampled_mask
    
    def compute_change_heatmap(self, difference_map, target_shape=None):
        # 生成变化热图
        # 注意：normalize_map 会返回新数组，不需要复制原数组
        # 对于大图，直接使用原数组可以节省内存
        diff_norm = self.normalize_map(difference_map)

        # 上采样到目标尺寸
        if target_shape is not None:
            diff_norm = cv2.resize(diff_norm, (target_shape[1], target_shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
        
        # 转换为热图（使用JET颜色映射）
        heatmap_uint8 = (diff_norm * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        return heatmap
    
    def create_overlay(self, image, mask, color=(255, 0, 0), alpha=0.5):
        # 在图像上叠加变化掩码
        overlay = image.copy()
        
        # 确保掩码尺寸匹配
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask.astype(np.uint8), 
                            (image.shape[1], image.shape[0]), 
                            interpolation=cv2.INTER_NEAREST)
            mask = mask > 0
        
        # 创建彩色掩码
        color_mask = np.zeros_like(image)
        color_mask[mask] = color
        
        # 混合图像和掩码
        overlay = cv2.addWeighted(overlay, 1 - alpha, color_mask, alpha, 0)
        
        # 绘制边界
        contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                       cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
        
        return overlay
    
    def get_bounding_boxes(self, mask):
        # 获取变化区域的边界框
        contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                       cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        bboxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            bboxes.append((x, y, w, h))
        
        return bboxes

