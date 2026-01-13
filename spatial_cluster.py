# 空间聚类模块
# 将多个小TIFF的变化检测结果整合到大TIFF坐标系中，并进行空间聚类

import numpy as np
import cv2
from typing import List, Dict, Any, Tuple, Optional
from skimage.morphology import binary_closing, disk
from skimage.measure import label, regionprops
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
from collections import defaultdict
import matplotlib.pyplot as plt

try:
    import rasterio
    from rasterio.warp import transform_bounds, transform as warp_transform
    from rasterio import CRS, Affine
    from rasterio.coords import BoundingBox
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    print("警告: rasterio 未安装，无法处理地理坐标。运行: pip install rasterio")


class SpatialCluster:
    # 空间聚类器 - 整合多个小TIFF的变化检测结果
    
    def __init__(self, big_tiff_path: str, cluster_distance: float = 50.0):

        # 初始化空间聚类器


        if not HAS_RASTERIO:
            raise ImportError("需要安装 rasterio: pip install rasterio")
        
        self.big_tiff_path = big_tiff_path
        self.cluster_distance = cluster_distance  # 米
        
        # 读取大TIFF信息
        from geo_utils import GeoTIFFProcessor
        self.geo_processor = GeoTIFFProcessor()
        self.big_tiff_info = self.geo_processor.read_tiff_with_geo(big_tiff_path)
        
        # 存储所有小TIFF的变化检测结果
        self.change_results: List[Dict[str, Any]] = []
    
    def add_change_result(self, change_mask: np.ndarray, change_info: Dict[str, Any],
                          small_tiff_geo_info: Dict[str, Any], 
                          crop_offset: Optional[Tuple[int, int]] = None):

        # 添加一个小TIFF的变化检测结果


        result = {
            'change_mask': change_mask,
            'change_info': change_info,
            'small_tiff_geo': small_tiff_geo_info,
            'crop_offset': crop_offset
        }
        self.change_results.append(result)
    
    def project_to_big_tiff(self) -> Tuple[np.ndarray, Dict[str, Any]]:

        # 将所有变化区域投影到大TIFF坐标系中


        big_height = self.big_tiff_info['height']
        big_width = self.big_tiff_info['width']
        big_transform = self.big_tiff_info['transform']
        big_crs = self.big_tiff_info['crs']
        
        # 创建大TIFF尺寸的掩码
        big_tiff_mask = np.zeros((big_height, big_width), dtype=bool)
        
        # 存储所有变化区域的信息（UTM坐标）
        all_regions = []
        
        print(f"\n将 {len(self.change_results)} 个小TIFF的变化区域投影到大TIFF坐标系...")
        
        for idx, result in enumerate(self.change_results):
            change_mask = result['change_mask']
            change_info = result['change_info']
            small_tiff_geo = result['small_tiff_geo']
            crop_offset = result.get('crop_offset')
            
            small_transform = small_tiff_geo['transform']
            small_crs = small_tiff_geo['crs']
            
            # 获取变化区域的像素坐标（在小TIFF坐标系中）
            regions = change_info.get('regions', [])
            
            if len(regions) == 0:
                continue
            
            print(f"  处理小TIFF {idx+1}: {len(regions)} 个变化区域")
            
            # 如果坐标系不同，需要转换
            need_crs_transform = (small_crs != big_crs)
            
            # 方法1：如果有裁剪偏移量，可以直接使用像素坐标映射
            if crop_offset is not None:
                crop_row, crop_col = crop_offset
                small_height, small_width = change_mask.shape[:2]
                
                # 在小TIFF掩码中找到所有变化像素
                change_pixels = np.where(change_mask)
                
                # 转换到大TIFF坐标系
                for r, c in zip(change_pixels[0], change_pixels[1]):
                    big_row = crop_row + r
                    big_col = crop_col + c
                    
                    if 0 <= big_row < big_height and 0 <= big_col < big_width:
                        big_tiff_mask[big_row, big_col] = True
                
                # 更新区域信息到大TIFF坐标系
                for region in regions:
                    min_row, min_col, max_row, max_col = region['bbox']
                    new_bbox = (
                        crop_row + min_row,
                        crop_col + min_col,
                        crop_row + max_row,
                        crop_col + max_col
                    )
                    
                    # 转换中心点
                    centroid_row, centroid_col = region['centroid']
                    new_centroid = (crop_row + centroid_row, crop_col + centroid_col)
                    
                    # 获取UTM坐标
                    if 'centroid_utm' in region:
                        utm_coords = region['centroid_utm']
                    else:
                        # 转换到UTM
                        utm_coords = self.geo_processor.pixel_to_utm(
                            new_centroid[0], new_centroid[1], big_transform, big_crs
                        )
                    
                    all_regions.append({
                        'bbox': new_bbox,
                        'centroid': new_centroid,
                        'centroid_utm': utm_coords,
                        'area': region.get('area', 0),
                        'category': region.get('category', 'other'),
                        'source_idx': idx
                    })
            
            else:
                # 方法2：通过地理坐标转换
                # 将小TIFF的变化区域转换到大TIFF坐标系
                small_change_pixels = np.where(change_mask)
                
                for r, c in zip(small_change_pixels[0], small_change_pixels[1]):
                    # 小TIFF像素坐标 -> 地理坐标
                    geo_x, geo_y = small_transform * (c, r)
                    
                    # 如果坐标系不同，转换坐标系
                    if need_crs_transform:
                        try:
                            geo_x, geo_y = warp_transform(
                                small_crs, big_crs, [geo_x], [geo_y]
                            )
                            geo_x, geo_y = geo_x[0], geo_y[0]
                        except Exception as e:
                            print(f"    警告: 坐标转换失败，跳过该像素: {e}")
                            continue
                    
                    # 地理坐标 -> 大TIFF像素坐标
                    inv_transform = ~big_transform
                    big_col, big_row = inv_transform * (geo_x, geo_y)
                    big_row = int(big_row)
                    big_col = int(big_col)
                    
                    if 0 <= big_row < big_height and 0 <= big_col < big_width:
                        big_tiff_mask[big_row, big_col] = True
                
                # 转换区域信息
                for region in regions:
                    # 转换边界框的四个角点
                    min_row, min_col, max_row, max_col = region['bbox']
                    
                    corners = [
                        (min_row, min_col),
                        (min_row, max_col),
                        (max_row, min_col),
                        (max_row, max_col)
                    ]
                    
                    big_corners = []
                    for r, c in corners:
                        geo_x, geo_y = small_transform * (c, r)
                        
                        if need_crs_transform:
                            try:
                                geo_x, geo_y = warp_transform(
                                    small_crs, big_crs, [geo_x], [geo_y]
                                )
                                geo_x, geo_y = geo_x[0], geo_y[0]
                            except:
                                continue
                        
                        inv_transform = ~big_transform
                        big_col, big_row = inv_transform * (geo_x, geo_y)
                        big_corners.append((int(big_row), int(big_col)))
                    
                    if len(big_corners) == 4:
                        big_rows = [c[0] for c in big_corners]
                        big_cols = [c[1] for c in big_corners]
                        new_bbox = (
                            min(big_rows), min(big_cols),
                            max(big_rows), max(big_cols)
                        )
                        
                        # 转换中心点
                        centroid_row, centroid_col = region['centroid']
                        geo_x, geo_y = small_transform * (centroid_col, centroid_row)
                        
                        if need_crs_transform:
                            try:
                                geo_x, geo_y = warp_transform(
                                    small_crs, big_crs, [geo_x], [geo_y]
                                )
                                geo_x, geo_y = geo_x[0], geo_y[0]
                            except:
                                continue
                        
                        inv_transform = ~big_transform
                        big_col, big_row = inv_transform * (geo_x, geo_y)
                        new_centroid = (int(big_row), int(big_col))
                        
                        # 获取UTM坐标
                        utm_coords = self.geo_processor.pixel_to_utm(
                            new_centroid[0], new_centroid[1], big_transform, big_crs
                        )
                        
                        all_regions.append({
                            'bbox': new_bbox,
                            'centroid': new_centroid,
                            'centroid_utm': utm_coords,
                            'area': region.get('area', 0),
                            'category': region.get('category', 'other'),
                            'source_idx': idx
                        })
        
        # 清理掩码：移除小的孤立区域
        from skimage.morphology import remove_small_objects
        big_tiff_mask = remove_small_objects(big_tiff_mask, min_size=100)
        
        # 形态学操作平滑边界
        selem = disk(2)
        big_tiff_mask = binary_closing(big_tiff_mask, selem)
        
        print(f"投影完成: 大TIFF掩码中有 {big_tiff_mask.sum()} 个变化像素")
        print(f"投影了 {len(all_regions)} 个变化区域")
        
        aggregated_info = {
            'num_source_tiffs': len(self.change_results),
            'total_regions': len(all_regions),
            'regions': all_regions,
            'big_tiff_info': self.big_tiff_info
        }
        
        return big_tiff_mask, aggregated_info
    
    def cluster_regions(self, big_tiff_mask: np.ndarray, 
                       aggregated_info: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:

        # 对变化区域进行空间聚类



        print(f"\n开始空间聚类...")
        print(f"聚类距离阈值: {self.cluster_distance} 米")
        
        regions = aggregated_info['regions']
        
        if len(regions) == 0:
            print("没有变化区域需要聚类")
            return big_tiff_mask, aggregated_info
        
        # 提取所有区域的UTM中心点
        utm_points = np.array([r['centroid_utm'] for r in regions])
        
        # 计算区域之间的距离矩阵（米）
        distance_matrix = cdist(utm_points, utm_points)
        
        # 基于距离进行聚类
        n_regions = len(regions)
        clusters = []
        assigned = [False] * n_regions
        
        for i in range(n_regions):
            if assigned[i]:
                continue
            
            # 创建新聚类
            cluster = [i]
            assigned[i] = True
            
            # 查找距离内的其他区域
            for j in range(i + 1, n_regions):
                if assigned[j]:
                    continue
                
                if distance_matrix[i, j] <= self.cluster_distance:
                    cluster.append(j)
                    assigned[j] = True
            
            clusters.append(cluster)
        
        print(f"聚类完成: {len(regions)} 个区域聚合成 {len(clusters)} 个聚类")
        
        # 合并聚类内的区域
        clustered_regions = []
        for cluster_idx, cluster in enumerate(clusters):
            if len(cluster) == 1:
                # 单个区域，直接使用
                region = regions[cluster[0]].copy()
                region['cluster_id'] = cluster_idx
                clustered_regions.append(region)
            else:
                # 合并多个区域
                cluster_regions = [regions[i] for i in cluster]
                
                # 计算合并后的边界框
                all_bboxes = [r['bbox'] for r in cluster_regions]
                min_rows = [b[0] for b in all_bboxes]
                min_cols = [b[1] for b in all_bboxes]
                max_rows = [b[2] for b in all_bboxes]
                max_cols = [b[3] for b in all_bboxes]
                
                merged_bbox = (
                    min(min_rows), min(min_cols),
                    max(max_rows), max(max_cols)
                )
                
                # 计算合并后的中心点（加权平均，按面积加权）
                total_area = sum(r['area'] for r in cluster_regions)
                if total_area > 0:
                    weighted_centroid_row = sum(r['centroid'][0] * r['area'] for r in cluster_regions) / total_area
                    weighted_centroid_col = sum(r['centroid'][1] * r['area'] for r in cluster_regions) / total_area
                    weighted_centroid = (weighted_centroid_row, weighted_centroid_col)
                else:
                    weighted_centroid = cluster_regions[0]['centroid']
                
                # 计算合并后的UTM中心点
                if total_area > 0:
                    weighted_utm_x = sum(r['centroid_utm'][0] * r['area'] for r in cluster_regions) / total_area
                    weighted_utm_y = sum(r['centroid_utm'][1] * r['area'] for r in cluster_regions) / total_area
                    weighted_utm = (weighted_utm_x, weighted_utm_y)
                else:
                    weighted_utm = cluster_regions[0]['centroid_utm']
                
                # 统计类别（取最常见的类别）
                categories = [r.get('category', 'other') for r in cluster_regions]
                category_counts = defaultdict(int)
                for cat in categories:
                    category_counts[cat] += 1
                most_common_category = max(category_counts.items(), key=lambda x: x[1])[0]
                
                merged_region = {
                    'bbox': merged_bbox,
                    'centroid': weighted_centroid,
                    'centroid_utm': weighted_utm,
                    'area': total_area,
                    'category': most_common_category,
                    'cluster_id': cluster_idx,
                    'num_sub_regions': len(cluster),
                    'source_indices': [r.get('source_idx', -1) for r in cluster_regions]
                }
                
                clustered_regions.append(merged_region)
        
        # 更新掩码：基于聚类后的区域重新生成
        clustered_mask = np.zeros_like(big_tiff_mask)
        
        for region in clustered_regions:
            min_row, min_col, max_row, max_col = region['bbox']
            # 确保在范围内
            min_row = max(0, min_row)
            min_col = max(0, min_col)
            max_row = min(big_tiff_mask.shape[0], max_row)
            max_col = min(big_tiff_mask.shape[1], max_col)
            
            # 在掩码中标记该区域
            clustered_mask[min_row:max_row, min_col:max_col] = big_tiff_mask[min_row:max_row, min_col:max_col]
        
        # 再次清理小区域
        from skimage.morphology import remove_small_objects
        clustered_mask = remove_small_objects(clustered_mask, min_size=100)
        
        # 重新分析聚类后的区域
        labeled_mask = label(clustered_mask)
        final_regions = regionprops(labeled_mask)
        
        # 更新区域信息
        final_region_info = []
        for prop in final_regions:
            min_row, min_col, max_row, max_col = prop.bbox
            centroid_row, centroid_col = prop.centroid
            
            # 转换为UTM坐标
            utm_coords = self.geo_processor.pixel_to_utm(
                centroid_row, centroid_col, 
                self.big_tiff_info['transform'], 
                self.big_tiff_info['crs']
            )
            
            final_region_info.append({
                'bbox': prop.bbox,
                'centroid': (centroid_row, centroid_col),
                'centroid_utm': utm_coords,
                'area': int(prop.area),
                'category': 'other'  # 可以后续通过CLIP分类
            })
        
        clustered_info = {
            'num_clusters': len(clustered_regions),
            'num_final_regions': len(final_region_info),
            'regions': final_region_info,
            'clustered_regions': clustered_regions,  # 保留原始聚类信息
            'big_tiff_info': self.big_tiff_info,
            'total_changed_pixels': int(clustered_mask.sum()),
            'total_pixels': clustered_mask.size,
            'change_percentage': float(clustered_mask.sum() / clustered_mask.size * 100)
        }
        
        print(f"聚类后最终有 {len(final_region_info)} 个变化区域")
        
        return clustered_mask, clustered_info

