# 地理坐标工具模块
# 处理TIFF文件的地理坐标信息，进行坐标转换

import numpy as np
import os
import sys

# 修复PROJ库版本冲突问题
def fix_proj_environment():
    # 修复PROJ环境变量，避免版本冲突
    # 优先使用系统的PROJ库（通过pyproj），避免使用打包的旧版本
    
    # 首先尝试使用系统的pyproj PROJ数据目录（避免版本冲突）
    try:
        import pyproj
        # 获取pyproj的数据目录（这是系统安装的，版本兼容）
        proj_data_dir = pyproj.datadir.get_data_dir()
        if proj_data_dir and os.path.exists(proj_data_dir):
            # 检查proj.db文件是否存在且版本正确
            proj_db_path = os.path.join(proj_data_dir, 'proj.db')
            if os.path.exists(proj_db_path):
                # 设置PROJ数据目录环境变量（优先级最高）
                os.environ['PROJ_LIB'] = proj_data_dir
                if getattr(sys, 'frozen', False):
                    print(f"[PROJ] 使用系统PROJ数据目录: {proj_data_dir} (避免版本冲突)")
                return
    except ImportError:
        pass
    except Exception as e:
        if getattr(sys, 'frozen', False):
            print(f"[PROJ] 无法获取系统PROJ目录: {e}")
    
    # 如果系统PROJ不可用，才尝试使用打包的PROJ数据（向后兼容）
    if getattr(sys, 'frozen', False):
        # 打包后的程序
        if hasattr(sys, '_MEIPASS'):
            base_dir = sys._MEIPASS
        else:
            base_dir = os.path.dirname(sys.executable)
            if os.path.basename(base_dir) == '_internal':
                base_dir = os.path.dirname(base_dir)
        
        # 尝试设置osgeo中的PROJ数据目录（仅作为后备方案）
        osgeo_proj_dir = os.path.join(base_dir, 'osgeo', 'data', 'proj')
        if os.path.exists(osgeo_proj_dir):
            os.environ['PROJ_LIB'] = osgeo_proj_dir
            print(f"[PROJ] 警告: 使用打包的PROJ数据（可能版本较旧）: {osgeo_proj_dir}")
            return

# 在导入rasterio之前修复PROJ环境
fix_proj_environment()

try:
    import rasterio
    from rasterio.warp import transform_bounds, transform as warp_transform, reproject
    from rasterio import CRS, Affine
    from rasterio.coords import BoundingBox
    from rasterio.enums import Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    # 定义CRS为None，避免类型注解错误
    CRS = None
    # 不在这里打印警告，让调用者决定是否打印

import cv2
from typing import Tuple, Optional, Dict, Any


class GeoTIFFProcessor:
    # 处理带地理坐标的TIFF文件
    
    def __init__(self):
        if not HAS_RASTERIO:
            raise ImportError("需要安装 rasterio: pip install rasterio")
    
    def read_tiff_with_geo(self, tiff_path: str) -> Dict[str, Any]:

        # 读取TIFF文件并获取地理坐标信息



        with rasterio.open(tiff_path) as src:
            # 读取图像数据
            image = src.read()  # (C, H, W)
            
            print(f"原始读取尺寸: {image.shape} (C, H, W)")
            
            # 转换为 (H, W, C) 格式
            if len(image.shape) == 3:
                image = np.transpose(image, (1, 2, 0))
            
            # 如果是单通道，添加维度
            if len(image.shape) == 2:
                image = np.expand_dims(image, axis=2)
            
            # 如果是多光谱，只取RGB前3个波段
            if image.shape[2] > 3:
                image = image[:, :, :3]
            
            # 转换为uint8
            if image.dtype != np.uint8:
                # 归一化到0-255
                if image.max() > 255:
                    image = (image / image.max() * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            
            # 获取CRS - 完全参考check_tiff_geo.py的逻辑
            crs_raw = src.crs
            
            # 处理CRS（与check_tiff_geo.py保持一致）
            crs = None
            if crs_raw is not None:
                try:
                    # 如果已经是CRS对象，直接使用
                    if isinstance(crs_raw, CRS):
                        crs = crs_raw
                    else:
                        # 尝试从字符串或其他格式创建CRS对象（与check_tiff_geo.py完全一致）
                        crs = CRS.from_string(str(crs_raw))
                    
                    # 验证CRS对象是否有效（尝试访问其属性）
                    # 只要能转换为字符串或访问is_geographic属性，就认为有效
                    _ = str(crs)
                    if hasattr(crs, 'is_geographic'):
                        _ = crs.is_geographic  # 测试属性是否可访问
                    
                except Exception as e:
                    # 如果转换失败，但原始值不为空，仍然使用原始值
                    # 这在某些特殊情况下（如自定义CRS）可能有效
                    crs_str = str(crs_raw).strip()
                    if crs_str and crs_str.lower() != 'none' and len(crs_str) > 0:
                        # 保留原始值，可能rasterio后续会处理
                        crs = crs_raw
                    else:
                        crs = None
            
            # 构建geo_info
            geo_info = {
                'image': image,
                'transform': src.transform,
                'crs': crs,  # 使用处理后的CRS
                'bounds': src.bounds,
                'width': src.width,
                'height': src.height,
                'resolution': (abs(src.transform[0]), abs(src.transform[4]))  # X和Y方向的分辨率
            }
            
            # 验证CRS是否有效（与check_tiff_geo.py的判断逻辑一致）
            if geo_info['crs'] is None:
                raise ValueError(
                    f"TIFF文件缺少地理坐标信息（CRS）: {tiff_path}\n"
                    f"该文件可能不是GeoTIFF格式。请确保文件包含地理坐标信息。\n"
                    f"提示: 使用 'python check_tiff_geo.py {tiff_path}' 检查文件信息"
                )
            
            # 最终验证：确保CRS对象可以正常使用
            try:
                crs_test = geo_info['crs']
                # 测试CRS是否可用
                if isinstance(crs_test, CRS):
                    # CRS对象，测试是否能转换为字符串
                    crs_str = str(crs_test)
                else:
                    # 字符串或其他格式，测试是否为空
                    crs_str = str(crs_test).strip()
                    if not crs_str or crs_str.lower() == 'none':
                        raise ValueError("CRS字符串为空")
            except Exception as e:
                raise ValueError(
                    f"TIFF文件的CRS信息无效: {tiff_path}\n"
                    f"CRS值: {geo_info['crs']}\n"
                    f"错误: {e}"
                )
            
            return geo_info
    
    def crop_big_tiff_by_small_tiff_bounds(self, big_tiff_path: str, 
                                           small_tiff_info: Dict[str, Any]) -> Dict[str, Any]:

        # 根据小TIFF的边界裁剪大TIFF



        # 读取大TIFF
        big_info = self.read_tiff_with_geo(big_tiff_path)
        
        # 获取小TIFF的边界（UTM坐标）
        small_bounds = small_tiff_info['bounds']
        small_crs = small_tiff_info['crs']
        big_crs = big_info['crs']
        
        # 添加调试信息
        print(f"[调试] 小TIFF CRS: {small_crs} (类型: {type(small_crs)})")
        print(f"[调试] 大TIFF CRS: {big_crs} (类型: {type(big_crs)})")
        
        # 验证CRS - 更宽松的检查
        # 有时CRS可能是字符串或其他格式，需要转换
        from rasterio import CRS as CRSClass
        
        # 如果CRS不是None但也不是CRS对象，尝试转换
        if small_crs is not None and not isinstance(small_crs, CRSClass):
            try:
                small_crs = CRSClass.from_string(str(small_crs))
                print(f"[调试] 小TIFF CRS已转换: {small_crs}")
            except:
                pass
        
        if big_crs is not None and not isinstance(big_crs, CRSClass):
            try:
                big_crs = CRSClass.from_string(str(big_crs))
                print(f"[调试] 大TIFF CRS已转换: {big_crs}")
            except:
                pass
        
        # 验证CRS
        if small_crs is None:
            raise ValueError(
                f"小TIFF文件缺少地理坐标信息（CRS）。无法进行地理坐标裁剪。\n"
                f"读取到的CRS值: {small_tiff_info.get('crs')}"
            )
        if big_crs is None:
            raise ValueError(
                f"大TIFF文件缺少地理坐标信息（CRS）。无法进行地理坐标裁剪。\n"
                f"大TIFF文件: {big_tiff_path}\n"
                f"读取到的CRS值: {big_info.get('crs')}"
            )
        
        # 如果坐标系不同，需要转换
        # 注意：即使CRS对象看起来相同，也可能需要转换（因为可能存在精度差异）
        crs_equal = False
        try:
            # 尝试比较CRS（可能抛出异常）
            if hasattr(small_crs, 'to_epsg') and hasattr(big_crs, 'to_epsg'):
                small_epsg = small_crs.to_epsg()
                big_epsg = big_crs.to_epsg()
                if small_epsg and big_epsg and small_epsg == big_epsg:
                    crs_equal = True
                elif small_epsg is None and big_epsg is None:
                    # 都没有EPSG代码，比较字符串表示
                    crs_equal = (str(small_crs) == str(big_crs))
                else:
                    crs_equal = False
            else:
                crs_equal = (str(small_crs) == str(big_crs))
        except:
            # 如果比较失败，尝试直接比较
            crs_equal = (small_crs == big_crs)
        
        if not crs_equal:
            try:
                # 确保CRS是有效的CRS对象（在调用transform_bounds之前）
                from rasterio import CRS as CRSClass
                
                # 转换CRS对象（如果需要）
                if not isinstance(small_crs, CRSClass):
                    if small_crs is not None:
                        small_crs = CRSClass.from_string(str(small_crs))
                    else:
                        raise ValueError("小TIFF的CRS为None，无法进行坐标转换")
                
                if not isinstance(big_crs, CRSClass):
                    if big_crs is not None:
                        big_crs = CRSClass.from_string(str(big_crs))
                    else:
                        raise ValueError("大TIFF的CRS为None，无法进行坐标转换")
                
                # 最终验证
                if small_crs is None or big_crs is None:
                    raise ValueError(
                        f"CRS验证失败：小TIFF CRS={small_crs}, 大TIFF CRS={big_crs}"
                    )
                
                print(f"[调试] 准备转换坐标系:")
                print(f"  从: {small_crs}")
                print(f"  到: {big_crs}")
                
                # 转换小TIFF边界到大TIFF的坐标系
                min_x, min_y, max_x, max_y = transform_bounds(
                    small_crs, big_crs,
                    small_bounds.left, small_bounds.bottom,
                    small_bounds.right, small_bounds.top
                )
                print(f"[调试] 转换完成: ({min_x:.2f}, {min_y:.2f}, {max_x:.2f}, {max_y:.2f})")
            except Exception as e:
                # 更详细的错误信息
                error_msg = str(e)
                if "CRS is invalid" in error_msg or "None" in error_msg:
                    raise RuntimeError(
                        f"坐标系转换失败 - CRS验证错误\n"
                        f"这可能是因为某个CRS对象在传递过程中变成了None\n"
                        f"小TIFF CRS类型: {type(small_tiff_info.get('crs'))}, 值: {small_crs}\n"
                        f"大TIFF CRS类型: {type(big_info.get('crs'))}, 值: {big_crs}\n"
                        f"小TIFF边界: {small_bounds}\n"
                        f"原始错误: {e}"
                    )
                raise RuntimeError(
                    f"坐标系转换失败\n"
                    f"小TIFF CRS类型: {type(small_crs)}, 值: {small_crs}\n"
                    f"大TIFF CRS类型: {type(big_crs)}, 值: {big_crs}\n"
                    f"小TIFF边界: {small_bounds}\n"
                    f"错误: {e}\n"
                    f"错误类型: {type(e).__name__}"
                )
        else:
            min_x, min_y, max_x, max_y = (
                small_bounds.left, small_bounds.bottom,
                small_bounds.right, small_bounds.top
            )
        
        # ====== 关键改进：使用小TIFF的尺寸和分辨率作为目标（仿照C++代码的逻辑）======
        # 获取小TIFF的分辨率和尺寸
        small_width = small_tiff_info['width']
        small_height = small_tiff_info['height']
        small_resolution = small_tiff_info['resolution']  # (res_x, res_y)
        small_transform = small_tiff_info['transform']
        
        print(f"小TIFF尺寸: {small_width}x{small_height}, 分辨率: {small_resolution}")
        
        # 计算目标GeoTransform（基于小TIFF的范围和分辨率）
        # GeoTransform格式: [左上角X, X方向像素大小, 0, 左上角Y, 0, -Y方向像素大小]
        target_transform = Affine.translation(min_x, max_y) * Affine.scale(small_resolution[0], -small_resolution[1])
        
        print(f"目标范围: X[{min_x:.2f}, {max_x:.2f}], Y[{min_y:.2f}, {max_y:.2f}]")
        print(f"目标尺寸: {small_width}x{small_height}")
        
        # 使用rasterio的warp进行重采样裁剪（类似GDAL的GDALCreateWarpedVRT）
        # 从大TIFF读取为(C, H, W)格式用于reproject
        with rasterio.open(big_tiff_path) as src_ds:
            # 创建临时数组用于重采样
            source_array = src_ds.read()  # (C, H, W)
            
            # 分配目标数组
            destination_array = np.zeros((source_array.shape[0], small_height, small_width), 
                                         dtype=source_array.dtype)
            
            # 执行重采样
            reproject(
                source=source_array,
                destination=destination_array,
                src_transform=big_info['transform'],
                src_crs=big_crs,
                dst_transform=target_transform,
                dst_crs=big_crs,  # 同坐标系
                resampling=Resampling.bilinear
            )
            
            # 转换回 (H, W, C) 格式
            if len(destination_array.shape) == 3:
                cropped_image = np.transpose(destination_array, (1, 2, 0))
            
            # 如果是单通道，添加维度
            if len(cropped_image.shape) == 2:
                cropped_image = np.expand_dims(cropped_image, axis=2)
            
            # 如果是多光谱，只取RGB前3个波段
            if cropped_image.shape[2] > 3:
                cropped_image = cropped_image[:, :, :3]
            
            # 转换为uint8
            if cropped_image.dtype != np.uint8:
                if cropped_image.max() > 255:
                    cropped_image = (cropped_image / cropped_image.max() * 255).astype(np.uint8)
                else:
                    cropped_image = cropped_image.astype(np.uint8)
        
        # 更新边界
        new_bounds = BoundingBox(
            left=min_x,
            bottom=min_y,
            right=max_x,
            top=max_y
        )
        
        cropped_info = {
            'image': cropped_image,
            'transform': target_transform,
            'crs': big_crs,
            'bounds': new_bounds,
            'width': small_width,
            'height': small_height,
            'crop_offset': None,  # 重采样后使用None（空间聚类需要特殊处理）
            'use_warp': True  # 标记使用了重采样而非简单裁剪
        }
        
        print(f"重采样后尺寸: {cropped_image.shape[1]} x {cropped_image.shape[0]} (像素)")
        
        return cropped_info
    
    def pixel_to_utm(self, row: int, col: int, transform, crs) -> Tuple[float, float]:

        # 将像素坐标转换为UTM地理坐标



        # 像素坐标转地理坐标
        x, y = transform * (col, row)
        
        # 如果坐标系不是UTM，转换到UTM
        if crs is None:
            # 没有坐标系信息，返回原始坐标
            return float(x), float(y)
        
        if crs.is_geographic:
            # 是地理坐标系（WGS84），需要转换到UTM
            # 计算UTM带号
            utm_zone = int((x + 180) / 6) + 1
            
            # 确定北半球还是南半球
            if y >= 0:
                epsg_code = 32600 + utm_zone  # 北半球
            else:
                epsg_code = 32700 + utm_zone  # 南半球
            
            # 创建UTM坐标系
            utm_crs = CRS.from_epsg(epsg_code)
            
            # 转换坐标
            utm_coords = warp_transform(crs, utm_crs, [x], [y])
            utm_x, utm_y = utm_coords[0][0], utm_coords[1][0]
            return float(utm_x), float(utm_y)
        else:
            # 已经是投影坐标系，可能是UTM或其他投影
            # 直接返回（假设已经是UTM或类似的投影坐标系）
            return float(x), float(y)
    
    def pixel_to_lonlat(self, row: int, col: int, transform, crs) -> Tuple[float, float]:
        """
        将像素坐标转换为经纬度（WGS84 EPSG:4326）

        Args:
            row: 像素行坐标
            col: 像素列坐标
            transform: 地理变换矩阵
            crs: 坐标系

        Returns:
            (longitude, latitude): 经纬度坐标
        """
        # 像素坐标转地理坐标
        x, y = transform * (col, row)

        # 如果坐标系是WGS84（经纬度），直接返回
        if crs is None:
            # 没有坐标系信息，返回原始坐标
            return float(x), float(y)

        if crs.is_geographic:
            # 已经是地理坐标系（WGS84），直接返回
            return float(x), float(y)
        else:
            # 是投影坐标系（如UTM），需要转换到WGS84
            wgs84_crs = CRS.from_epsg(4326)  # WGS84 EPSG:4326

            # 转换坐标到WGS84
            lonlat_coords = warp_transform(crs, wgs84_crs, [x], [y])
            lon, lat = lonlat_coords[0][0], lonlat_coords[1][0]
            return float(lon), float(lat)

    def pixels_to_lonlat_batch(self, pixels: list, transform, crs) -> list:
        """
        批量将像素坐标转换为经纬度（WGS84 EPSG:4326）
        大幅提升性能，特别是处理大量坐标点时

        Args:
            pixels: 像素坐标列表 [(row1, col1), (row2, col2), ...]
            transform: 地理变换矩阵
            crs: 坐标系

        Returns:
            经纬度坐标列表 [[lon1, lat1], [lon2, lat2], ...]
        """
        if not pixels:
            return []

        # 批量转换像素坐标为地理坐标
        cols = [col for row, col in pixels]
        rows = [row for row, col in pixels]

        # 使用向量化的仿射变换
        xs = [transform[0] * col + transform[1] * row + transform[2] for col, row in zip(cols, rows)]
        ys = [transform[3] * col + transform[4] * row + transform[5] for col, row in zip(cols, rows)]

        # 如果坐标系是WGS84（经纬度），直接返回
        if crs is None:
            return [[float(x), float(y)] for x, y in zip(xs, ys)]

        if crs.is_geographic:
            # 已经是地理坐标系（WGS84），直接返回
            return [[float(x), float(y)] for x, y in zip(xs, ys)]
        else:
            # 是投影坐标系（如UTM），需要转换到WGS84
            wgs84_crs = CRS.from_epsg(4326)  # WGS84 EPSG:4326

            # 批量转换坐标到WGS84
            lonlat_coords = warp_transform(crs, wgs84_crs, xs, ys)
            lons, lats = lonlat_coords[0], lonlat_coords[1]
            return [[float(lon), float(lat)] for lon, lat in zip(lons, lats)]
    
    def bbox_pixel_to_lonlat(self, bbox: Tuple[int, int, int, int], 
                             transform, crs) -> Tuple[float, float, float, float]:
        """
        将边界框从像素坐标转换为经纬度（WGS84）
        
        Args:
            bbox: 边界框 (min_row, min_col, max_row, max_col)
            transform: 地理变换矩阵
            crs: 坐标系
            
        Returns:
            (min_lon, min_lat, max_lon, max_lat): 经纬度边界框
        """
        min_row, min_col, max_row, max_col = bbox
        
        # 四个角点转换为经纬度
        corners = [
            (min_row, min_col),  # 左上
            (min_row, max_col),  # 右上
            (max_row, min_col),  # 左下
            (max_row, max_col),  # 右下
        ]
        
        lonlat_coords = []
        for row, col in corners:
            lon, lat = self.pixel_to_lonlat(row, col, transform, crs)
            lonlat_coords.append((lon, lat))
        
        # 计算边界框
        lons = [c[0] for c in lonlat_coords]
        lats = [c[1] for c in lonlat_coords]
        
        return (min(lons), min(lats), max(lons), max(lats))
    
    def bbox_pixel_to_utm(self, bbox: Tuple[int, int, int, int], 
                         transform, crs) -> Tuple[float, float, float, float]:

        # 将边界框从像素坐标转换为UTM坐标



        min_row, min_col, max_row, max_col = bbox
        
        # 四个角点转换为UTM
        corners = [
            (min_row, min_col),  # 左上
            (min_row, max_col),  # 右上
            (max_row, min_col),  # 左下
            (max_row, max_col),  # 右下
        ]
        
        utm_coords = []
        for row, col in corners:
            utm_x, utm_y = self.pixel_to_utm(row, col, transform, crs)
            utm_coords.append((utm_x, utm_y))
        
        # 计算边界框
        utm_xs = [c[0] for c in utm_coords]
        utm_ys = [c[1] for c in utm_coords]
        
        return (min(utm_xs), min(utm_ys), max(utm_xs), max(utm_ys))
    
    def get_utm_crs_from_bounds(self, bounds, original_crs) -> 'CRS':

        # 根据边界确定UTM坐标系
        # CRS已在模块级导入
        
        # 计算中心点
        center_x = (bounds.left + bounds.right) / 2
        center_y = (bounds.bottom + bounds.top) / 2
        
        # 如果是地理坐标，转换
        if original_crs and original_crs.is_geographic:
            lon, lat = center_x, center_y
        else:
            # 需要反投影到地理坐标
            if original_crs:
                from rasterio.warp import transform as transform_coords
                coords = transform_coords(original_crs, CRS.from_epsg(4326), [center_x], [center_y])
                lon, lat = coords[0][0], coords[1][0]
            else:
                lon, lat = center_x, center_y
        
        # 计算UTM带号（1-60）
        utm_zone = int((lon + 180) / 6) + 1
        
        # 确定北半球还是南半球
        epsg_code = 32600 + utm_zone if lat >= 0 else 32700 + utm_zone
        
        return CRS.from_epsg(epsg_code)

