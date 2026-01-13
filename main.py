# DINO v2 变化检测主程序
# 使用 DINOv2 进行图像变化检测

import argparse
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image

# 修复Windows终端中文乱码问题 - 必须在导入其他模块之前设置
if sys.platform == 'win32':
    # 首先设置Windows控制台代码页为UTF-8
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        # 设置控制台输出代码页为UTF-8 (65001)
        kernel32.SetConsoleOutputCP(65001)
        # 设置控制台输入代码页为UTF-8
        kernel32.SetConsoleCP(65001)
    except Exception:
        pass  # 如果设置失败，继续尝试其他方法
    
    # 设置标准输出和标准错误为UTF-8编码
    try:
        # 对于Python 3.7+，设置标准输出编码
        if hasattr(sys.stdout, 'reconfigure'):
            if sys.stdout.encoding != 'utf-8':
                sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'reconfigure'):
            if sys.stderr.encoding != 'utf-8':
                sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        # 对于旧版Python或失败的情况，使用环境变量
        try:
            import io
            if sys.stdout.encoding != 'utf-8':
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
            if sys.stderr.encoding != 'utf-8':
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
        except Exception:
            pass
    
    # 设置环境变量（对某些库有效）
    os.environ['PYTHONIOENCODING'] = 'utf-8'

# 修复PROJ库版本冲突问题
# 确保使用Python包中的PROJ数据，而不是PostgreSQL/PostGIS中的旧版本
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
            # PyInstaller单文件或目录模式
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

# 在导入地理坐标相关模块之前修复PROJ环境
fix_proj_environment()

from dino_feature_extractor import DINOv2FeatureExtractor
from change_detector import ChangeDetector
from visualizer import ChangeVisualizer

# 导入torch用于检测GPU
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    torch = None

# 尝试导入地理坐标工具
try:
    from geo_utils import GeoTIFFProcessor
    HAS_GEO = True
except ImportError:
    HAS_GEO = False
    print("提示: 如需处理TIFF地理坐标，请安装 rasterio: pip install rasterio")

# SAM3 相关配置和导入
# 优先查找打包后的路径，然后查找环境变量，最后使用默认路径
def get_sam3_code_path():
    """获取SAM3代码路径，优先查找打包后的路径"""
    # 1. 检查打包后的路径（相对于exe文件）
    if getattr(sys, 'frozen', False):
        # 打包后的exe模式
        # 在目录模式下，数据文件在exe所在目录，不在_MEIPASS
        # 所以优先使用exe所在目录
        exe_dir = os.path.dirname(sys.executable) if hasattr(sys, 'executable') else os.getcwd()
        packaged_path = os.path.join(exe_dir, 'sam3_code')
        if os.path.exists(packaged_path):
            return packaged_path
        
        # 如果exe目录找不到，尝试_MEIPASS（单文件模式或临时目录）
        if hasattr(sys, '_MEIPASS'):
            packaged_path = os.path.join(sys._MEIPASS, 'sam3_code')
            if os.path.exists(packaged_path):
                return packaged_path
    
    # 2. 检查当前目录下的sam3_code（开发模式）
    local_path = os.path.join(os.path.dirname(__file__), 'sam3_code')
    if os.path.exists(local_path):
        return local_path
    
    # 3. 使用环境变量
    if 'SAM3_CODE_PATH' in os.environ:
        env_path = os.environ['SAM3_CODE_PATH']
        if os.path.exists(env_path):
            return env_path
    
    # 4. 使用默认路径
    return r"D:\BaiduNetdiskDownload\sam3\sam3代码"

def get_sam3_weights_path():
    """获取SAM3权重路径，优先查找打包后的路径"""
    # 1. 检查打包后的路径（相对于exe文件）
    if getattr(sys, 'frozen', False):
        # 打包后的exe模式
        # 在目录模式下，数据文件在exe所在目录，不在_MEIPASS
        # 所以优先使用exe所在目录
        exe_dir = os.path.dirname(sys.executable) if hasattr(sys, 'executable') else os.getcwd()
        packaged_path = os.path.join(exe_dir, 'sam3_weights')
        if os.path.exists(packaged_path):
            return packaged_path
        
        # 如果exe目录找不到，尝试_MEIPASS（单文件模式或临时目录）
        if hasattr(sys, '_MEIPASS'):
            packaged_path = os.path.join(sys._MEIPASS, 'sam3_weights')
            if os.path.exists(packaged_path):
                return packaged_path
    
    # 2. 检查当前目录下的sam3_weights（开发模式）
    local_path = os.path.join(os.path.dirname(__file__), 'sam3_weights')
    if os.path.exists(local_path):
        return local_path
    
    # 3. 使用环境变量
    if 'SAM3_WEIGHTS_PATH' in os.environ:
        env_path = os.environ['SAM3_WEIGHTS_PATH']
        if os.path.exists(env_path):
            return env_path
    
    # 4. 使用默认路径
    return r"D:\BaiduNetdiskDownload\sam3\权重"

SAM3_CODE_PATH = get_sam3_code_path()
SAM3_WEIGHTS_PATH = get_sam3_weights_path()
HAS_SAM3 = False
SAM3_PROCESSOR = None

# SAM3 文本提示词汇库（用于语义分类）
SAM3_PROMPT_VOCAB = {
    'road': [
        'a road',
        'a street',
        'a highway',
        'a pavement',
        'a roadway',
        'a lane',
        'a path',
        'road surface',
        'asphalt road',
        'concrete road'
    ],
    'bridge': [
        'a bridge',
        'a viaduct',
        'an overpass',
        'a footbridge',
        'a bridge structure',
        'bridge deck',
        'bridge span'
    ],
    'building': [
        'a building',
        'a house',
        'a structure',
        'a construction',
        'a building structure',
        'a residential building',
        'a commercial building',
        'a building roof',
        'a building facade'
    ],
    'other': [
        'an object',
        'something',
        'a structure',
        'a feature'
    ]
}

def patch_triton_import():
    """如果triton不可用，运行补丁脚本修改edt.py"""
    try:
        import triton
        return False  # triton可用，不需要patch
    except ImportError:
        try:
            import patch_triton
            if patch_triton.patch_edt():
                return True
            else:
                return False
        except Exception:
            return False

def init_sam3(sam3_code_path=None, sam3_weights_path=None, device=None, use_fp16=False, use_cpu_offload=False):
    """初始化 SAM3 模型和处理器
    
    Args:
        sam3_code_path: SAM3代码路径
        sam3_weights_path: SAM3权重路径
        device: 设备 ('cuda' 或 'cpu')
        use_fp16: 是否使用FP16量化（可减少约50%显存占用）
        use_cpu_offload: 是否使用CPU offloading（将部分层放在CPU上）
    """
    global HAS_SAM3, SAM3_PROCESSOR
    
    if SAM3_PROCESSOR is not None:
        return SAM3_PROCESSOR
    
    code_path = sam3_code_path or SAM3_CODE_PATH
    weights_path = sam3_weights_path or SAM3_WEIGHTS_PATH
    
    # 检查路径（添加详细调试信息）
    print(f"[SAM3] 检查代码路径: {code_path}")
    print(f"[SAM3] 路径是否存在: {os.path.exists(code_path)}")
    if os.path.exists(code_path):
        # 检查sam3子目录
        sam3_subdir = os.path.join(code_path, 'sam3')
        print(f"[SAM3] sam3子目录是否存在: {os.path.exists(sam3_subdir)}")
        if os.path.exists(sam3_subdir):
            init_file = os.path.join(sam3_subdir, '__init__.py')
            print(f"[SAM3] sam3/__init__.py是否存在: {os.path.exists(init_file)}")
    
    if not os.path.exists(code_path):
        print(f"[SAM3] 警告: SAM3代码路径不存在: {code_path}")
        print(f"[SAM3] 当前工作目录: {os.getcwd()}")
        print(f"[SAM3] 可执行文件路径: {sys.executable if hasattr(sys, 'executable') else 'N/A'}")
        if getattr(sys, 'frozen', False):
            if hasattr(sys, '_MEIPASS'):
                print(f"[SAM3] _MEIPASS: {sys._MEIPASS}")
        return None
    
    if not os.path.exists(weights_path):
        print(f"[SAM3] 警告: SAM3权重路径不存在: {weights_path}")
        print(f"[SAM3] 当前工作目录: {os.getcwd()}")
        print(f"[SAM3] 可执行文件路径: {sys.executable if hasattr(sys, 'executable') else 'N/A'}")
        if getattr(sys, 'frozen', False):
            if hasattr(sys, '_MEIPASS'):
                print(f"[SAM3] _MEIPASS: {sys._MEIPASS}")
        return None
    
    # 添加SAM3代码路径
    if code_path not in sys.path:
        sys.path.insert(0, code_path)
        print(f"[SAM3] 已将代码路径添加到sys.path: {code_path}")
    else:
        print(f"[SAM3] 代码路径已在sys.path中: {code_path}")
    
    # 检查triton
    try:
        import triton
        triton_available = True
    except ImportError:
        triton_available = False
        print("[SAM3] Triton未安装，尝试应用补丁...")
        if not patch_triton_import():
            print("[SAM3] 警告: 无法应用triton补丁，SAM3可能无法正常工作")
    
    # 导入SAM3
    try:
        import sam3
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        print("[SAM3] 模块导入成功")
    except Exception as e:
        print(f"[SAM3] 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # 查找BPE文件
    try:
        sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")
        bpe_path = os.path.join(sam3_root, "assets", "bpe_simple_vocab_16e6.txt.gz")
        if not os.path.exists(bpe_path):
            bpe_path = os.path.join(code_path, "assets", "bpe_simple_vocab_16e6.txt.gz")
        if not os.path.exists(bpe_path):
            print(f"[SAM3] 错误: 找不到BPE文件: {bpe_path}")
            return None
    except Exception as e:
        print(f"[SAM3] 查找BPE文件失败: {e}")
        return None
    
    # 构建模型
    try:
        # 在构建模型之前，彻底清理显存
        if device == "cuda" and torch and torch.cuda.is_available():
            print("[SAM3] 彻底清理CUDA缓存以释放显存...")
            
            # 设置环境变量以减少显存碎片化（如果未设置）
            if 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
                os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
                print("[SAM3] 已设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 以减少碎片化")
            
            # 强制垃圾回收
            import gc
            gc.collect()
            
            # 关键：重置CUDA内存分配器以消除碎片化
            # 这会释放所有保留但未使用的显存
            try:
                # 尝试重置内存统计（如果支持）
                torch.cuda.reset_peak_memory_stats()
            except:
                pass
            
            # 清空CUDA缓存
            torch.cuda.empty_cache()
            # 同步所有CUDA操作
            torch.cuda.synchronize()
            # 再次清空缓存
            torch.cuda.empty_cache()
            
            # 显示清理后的显存状态
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            free = total - reserved
            print(f"[SAM3] 清理后显存: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB, 可用={free:.2f}GB, 总计={total:.2f}GB")
            
            # SAM3模型约3.2GB，但加载时需要：
            # 1. 模型权重本身：3.2GB
            # 2. 临时缓冲区（加载时）：可能还需要2-3GB
            # 3. 位置编码等中间计算：约500MB-1GB
            # 总计需要约5-6GB连续显存
            # 如果用户指定使用GPU但显存不足，给出警告但不自动切换
            if device != "cpu" and free < 5.0:
                print(f"[SAM3] 警告: 可用显存不足5GB ({free:.2f}GB)")
                print("[SAM3] 说明: SAM3模型虽然只有3.2GB，但加载时需要:")
                print("  - 模型权重: 3.2GB")
                print("  - 临时缓冲区(加载时): 2-3GB")
                print("  - 位置编码等中间计算: 0.5-1GB")
                print("  - 总计需要: 约5-6GB连续显存")
                print("[SAM3] 将尝试在GPU上加载，如果失败请使用 --device cpu 强制使用CPU")
            elif device != "cpu" and free < 6.0:
                print(f"[SAM3] 警告: 可用显存仅{free:.2f}GB，可能不足以加载3.2GB模型")
                print("[SAM3] 说明: 由于显存碎片化，即使总可用显存足够，也可能无法分配连续空间")
                print("[SAM3] 将尝试在GPU上加载，如果失败请使用 --device cpu 强制使用CPU")
        
        # 查找权重文件
        weight_files = [f for f in os.listdir(weights_path) 
                       if f.endswith(('.pt', '.pth', '.safetensors'))]
        
        checkpoint_path = None
        if weight_files:
            for ext in ['.pt', '.pth', '.safetensors']:
                for f in weight_files:
                    if f.endswith(ext):
                        checkpoint_path = os.path.join(weights_path, f)
                        print(f"[SAM3] 使用权重文件: {f}")
                        break
                if checkpoint_path:
                    break
        
        # 尝试构建模型
        # 注意：SAM3的build_sam3_image_model内部会自动调用model.cuda()
        # 即使我们想用CPU，SAM3也会先尝试把模型放到GPU上
        # 这就是为什么8GB显存可能无法加载3.2GB模型的原因：
        # 1. 模型权重：3.2GB
        # 2. 加载时的临时缓冲区：可能还需要2-3GB（用于解压、转换等）
        # 3. 位置编码等中间计算：约500MB-1GB
        # 4. 显存碎片化：虽然总可用显存有6.5GB，但可能没有连续的20-32MB空间
        # 总计需要约5-6GB连续显存，这就是为什么8GB显存可能不够的原因
        
        try:
            if checkpoint_path:
                print(f"[SAM3] 正在加载模型权重（这可能需要几分钟，请耐心等待）...")
                print(f"[SAM3] 权重文件路径: {checkpoint_path}")
                print(f"[SAM3] 权重文件是否存在: {os.path.exists(checkpoint_path)}")
                if os.path.exists(checkpoint_path):
                    print(f"[SAM3] 权重文件大小: {os.path.getsize(checkpoint_path) / 1024**3:.2f} GB")
                print(f"[SAM3] BPE文件路径: {bpe_path}")
                print(f"[SAM3] BPE文件是否存在: {os.path.exists(bpe_path)}")
                if device == "cpu":
                    print("[SAM3] 用户指定使用CPU模式")
                else:
                    print("[SAM3] 将尝试在GPU上加载模型（优先使用GPU）")
                
                # 在加载前清理显存，确保有足够的连续空间
                if device != "cpu" and torch and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                
                print(f"[SAM3] 调用build_sam3_image_model...")
                print(f"[SAM3] 参数: bpe_path={bpe_path}, checkpoint_path={checkpoint_path}, load_from_HF=False")
                model = build_sam3_image_model(
                    bpe_path=bpe_path,
                    checkpoint_path=checkpoint_path,
                    load_from_HF=False
                )
                print("[SAM3] 模型权重加载完成")
            else:
                print("[SAM3] 警告: 未找到本地权重文件，尝试从Hub下载")
                print("[SAM3] 正在从HuggingFace Hub下载模型（这可能需要较长时间）...")
                print(f"[SAM3] 调用build_sam3_image_model...")
                print(f"[SAM3] 参数: bpe_path={bpe_path}, load_from_HF=True")
                model = build_sam3_image_model(
                    bpe_path=bpe_path,
                    load_from_HF=True
                )
                print("[SAM3] 模型下载并加载完成")
        except RuntimeError as mem_err:
            error_str = str(mem_err).lower()
            if "out of memory" in error_str or "cuda" in error_str or "not enough memory" in error_str:
                if device == "cpu":
                    # 用户指定CPU但加载失败，可能是系统内存不足
                    print(f"[SAM3] ✗ CPU内存不足: {mem_err}")
                    print("\n" + "="*70)
                    print("[SAM3] CPU内存不足问题")
                    print("="*70)
                    print("原因: 加载3.2GB模型需要至少4-5GB可用系统内存")
                    print("\n解决方案:")
                    print("  - 关闭其他占用内存的程序（浏览器、IDE等）")
                    print("  - 重启Python进程，释放内存碎片")
                    print("  - 增加系统虚拟内存（页面文件）")
                    print("="*70 + "\n")
                    raise
                else:
                    # GPU显存不足，报错并提示用户
                    print(f"[SAM3] ✗ GPU显存不足: {mem_err}")
                    print("\n" + "="*70)
                    print("[SAM3] GPU显存不足问题分析")
                    print("="*70)
                    print("原因分析:")
                    print("  1. SAM3模型加载需要额外显存:")
                    print("     - 模型权重本身: 3.2GB")
                    print("     - 加载时的临时缓冲区: 2-3GB (用于解压、转换等)")
                    print("     - 位置编码等中间计算: 0.5-1GB")
                    print("     - 总计需要: 约5-6GB连续显存")
                    print("  2. 显存碎片化: 虽然总可用显存足够，但可能没有连续的连续空间")
                    print("  3. PyTorch显存管理: 已保留但未分配的显存无法立即使用")
                    print("\n解决方案:")
                    print("  - 方案1: 重启程序，确保显存完全释放")
                    print("  - 方案2: 关闭其他占用显存的程序")
                    print("  - 方案3: 如果必须使用CPU，请明确指定: --device cpu")
                    print("  - 方案4: 使用更大的GPU (至少12GB显存)")
                    print("="*70 + "\n")
                    # 不自动切换到CPU，直接报错
                    raise RuntimeError(f"GPU显存不足，无法加载SAM3模型。如需使用CPU，请明确指定 --device cpu")
            else:
                print(f"[SAM3] ✗ 模型构建失败: {mem_err}")
                import traceback
                traceback.print_exc()
                raise
        except Exception as e:
            print(f"[SAM3] 模型构建时发生未知错误: {e}")
            import traceback
            traceback.print_exc()
            print("[SAM3] 初始化失败，跳过语义分类")
            return None
        
        # 创建Processor
        if device is None:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
        
        # 检查模型当前所在的设备
        # 注意：build_sam3_image_model 内部可能会自动将模型移动到GPU
        # 我们需要根据用户指定的device进行调整
        try:
            current_device = next(model.parameters()).device
            print(f"[SAM3] 模型当前设备: {current_device}")
            
            # 如果用户指定了CPU，但模型在GPU上，需要先移动到CPU
            if device == "cpu" and current_device.type == "cuda":
                print("[SAM3] 用户指定使用CPU，正在将模型从GPU移动到CPU...")
                model = model.to("cpu")
                # 清理GPU缓存
                if torch and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            # 如果用户指定了GPU，但模型在CPU上，需要先移动到GPU
            elif device == "cuda" and current_device.type == "cpu":
                print("[SAM3] 正在将模型从CPU移动到GPU...")
                # 在移动到GPU之前，清理CUDA缓存以减少碎片化
                if torch and torch.cuda.is_available():
                    print("[SAM3] 清理CUDA缓存以优化显存...")
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    # 显示当前显存使用情况
                    allocated = torch.cuda.memory_allocated() / 1024**3
                    reserved = torch.cuda.memory_reserved() / 1024**3
                    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                    free = total - reserved
                    print(f"[SAM3] 显存状态: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB, 可用={free:.2f}GB, 总计={total:.2f}GB")
                model = model.to("cuda")
            # 如果模型已经在正确的设备上，不需要移动
            else:
                print(f"[SAM3] 模型已在目标设备: {device}")
        except Exception as e:
            print(f"[SAM3] 警告: 无法确定模型设备，将尝试移动到指定设备: {e}")
            # 如果无法确定设备，直接尝试移动到指定设备
            if device == "cuda" and torch and torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            model = model.to(device)
        
        try:
            # 关键优化：应用FP16量化，可以大幅减少显存占用
            # 注意：FP16量化应该在GPU上进行，如果用户指定了CPU，则不进行FP16量化
            if use_fp16 and device != "cpu":
                print("[SAM3] 应用FP16量化以减少显存占用（约减少50%，从3.2GB降至约1.6GB）...")
                print("[SAM3] 注意: FP16可能会略微降低精度，但通常不影响语义分类任务")
                try:
                    # 确保模型在GPU上
                    if next(model.parameters()).device.type != "cuda":
                        print("[SAM3] 警告: 模型不在GPU上，无法进行FP16量化")
                        model = model.float()
                    else:
                        # 直接在GPU上转换为FP16
                        model = model.half()
                        print("[SAM3] ✓ FP16量化完成，显存占用约减少50%")
                        print("[SAM3] 量化后模型大小: 约1.6GB (原3.2GB)")
                except Exception as e:
                    print(f"[SAM3] 警告: FP16量化失败，使用FP32: {e}")
                    import traceback
                    traceback.print_exc()
                    model = model.float()
            else:
                # 确保模型是FP32
                if device == "cpu" or not use_fp16:
                    model = model.float()
            
            # CPU Offloading（如果启用）
            if use_cpu_offload and device == "cuda":
                print("[SAM3] 启用CPU Offloading（将部分层放在CPU上以节省显存）...")
                print("[SAM3] 注意: CPU Offloading会降低推理速度，但可以进一步减少显存占用")
                try:
                    # 尝试将模型的一部分层移到CPU
                    # 由于SAM3的结构可能不同，我们尝试一个通用的方法
                    if hasattr(model, 'image_encoder'):
                        # SAM3可能有image_encoder，将其部分层移到CPU
                        print("[SAM3] 检测到image_encoder，尝试部分CPU Offloading...")
                        # 注意：这需要根据实际模型结构调整
                        # 当前先移到GPU，后续可以优化
                        model = model.to(device)
                        print("[SAM3] 注意: CPU Offloading需要根据模型结构定制，当前使用标准模式")
                    else:
                        # 通用方法：先移到GPU，然后尝试将部分参数移到CPU
                        model = model.to(device)
                        print("[SAM3] 注意: CPU Offloading需要根据模型结构定制，当前使用标准模式")
                except Exception as e:
                    print(f"[SAM3] 警告: CPU Offloading失败: {e}")
                    model = model.to(device)
            
            # 设置为评估模式并禁用梯度计算
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            
            # 检查模型是否是FP16
            model_is_fp16 = False
            try:
                first_param = next(model.parameters())
                if first_param.dtype == torch.float16:
                    model_is_fp16 = True
            except:
                pass
            
            print("[SAM3] 正在创建处理器...")
            # 降低置信度阈值以提高检测率（从0.5降到0.3）
            processor = Sam3Processor(model, confidence_threshold=0.3)
            
            # 将模型精度信息存储在processor上，以便后续使用
            processor._model_is_fp16 = model_is_fp16
            
            # 如果模型是FP16，monkey-patch set_image方法以确保输入也使用FP16
            if model_is_fp16 and device != "cpu" and torch:
                # 确保processor的模型是FP16
                def get_processor_model():
                    """获取processor的模型"""
                    if hasattr(processor, 'model'):
                        return processor.model
                    elif hasattr(processor, '_model'):
                        return processor._model
                    elif hasattr(processor, 'sam_model'):
                        return processor.sam_model
                    return None
                
                def set_processor_model(new_model):
                    """设置processor的模型"""
                    if hasattr(processor, 'model'):
                        processor.model = new_model
                    elif hasattr(processor, '_model'):
                        processor._model = new_model
                    elif hasattr(processor, 'sam_model'):
                        processor.sam_model = new_model
                
                model_to_fix = get_processor_model()
                if model_to_fix is not None:
                    try:
                        first_param = next(model_to_fix.parameters())
                        if first_param.dtype != torch.float16:
                            model_to_fix = model_to_fix.half()
                            set_processor_model(model_to_fix)
                        print("[SAM3] 已确保processor模型为FP16")
                    except Exception as e:
                        print(f"[SAM3] 警告: 无法确保processor模型为FP16: {e}")
                
                # Monkey-patch set_image方法以确保输入也使用FP16
                original_set_image = processor.set_image
                def fp16_set_image(image):
                    """包装set_image方法，确保输入图像转换为FP16"""
                    # 在调用原始方法之前，确保processor的模型是FP16
                    current_model = get_processor_model()
                    if current_model is not None:
                        try:
                            first_param = next(current_model.parameters())
                            if first_param.dtype != torch.float16:
                                # 确保整个模型都是FP16
                                current_model = current_model.half()
                                set_processor_model(current_model)
                                # 如果模型有backbone，也确保backbone是FP16
                                if hasattr(current_model, 'backbone'):
                                    if hasattr(current_model.backbone, 'half'):
                                        current_model.backbone = current_model.backbone.half()
                        except:
                            pass
                    
                    # 调用原始方法
                    try:
                        inference_state = original_set_image(image)
                        # 如果inference_state有features或image_embeddings，确保它们是FP16
                        if hasattr(inference_state, 'features') and inference_state.features is not None:
                            if isinstance(inference_state.features, torch.Tensor):
                                if inference_state.features.dtype != torch.float16:
                                    inference_state.features = inference_state.features.half()
                        if hasattr(inference_state, 'image_embeddings') and inference_state.image_embeddings is not None:
                            if isinstance(inference_state.image_embeddings, torch.Tensor):
                                if inference_state.image_embeddings.dtype != torch.float16:
                                    inference_state.image_embeddings = inference_state.image_embeddings.half()
                        return inference_state
                    except RuntimeError as e:
                        # 如果出现类型不匹配错误，尝试强制转换模型
                        if "Input type" in str(e) and "weight type" in str(e):
                            print("[SAM3] 检测到类型不匹配，尝试强制转换整个模型为FP16...")
                            try:
                                current_model = get_processor_model()
                                if current_model is not None:
                                    # 强制转换整个模型为FP16
                                    current_model = current_model.half()
                                    set_processor_model(current_model)
                                    # 确保backbone也是FP16
                                    if hasattr(current_model, 'backbone'):
                                        if hasattr(current_model.backbone, 'half'):
                                            current_model.backbone = current_model.backbone.half()
                                    # 重试
                                    inference_state = original_set_image(image)
                                    return inference_state
                            except Exception as retry_err:
                                print(f"[SAM3] 重试失败: {retry_err}")
                                import traceback
                                traceback.print_exc()
                        raise
                processor.set_image = fp16_set_image
            
            HAS_SAM3 = True
            SAM3_PROCESSOR = processor
            
            # 显示显存占用信息
            if device == "cuda" and torch and torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                print(f"[SAM3] ✓ 初始化成功 (设备: {device})")
                print(f"[SAM3] 显存占用: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB")
                if use_fp16 or model_is_fp16:
                    print("[SAM3] 已启用FP16量化，显存占用约减少50%")
            else:
                print(f"[SAM3] ✓ 初始化成功 (设备: {device})")
            
            return processor
        except RuntimeError as e:
            error_str = str(e).lower()
            if "out of memory" in error_str or "cuda" in error_str or "not enough memory" in error_str:
                if device == "cpu":
                    print(f"[SAM3] ✗ CPU内存不足: {e}")
                    print("\n" + "="*70)
                    print("[SAM3] CPU内存不足问题")
                    print("="*70)
                    print("原因: 加载3.2GB模型需要至少4-5GB可用系统内存")
                    print("\n解决方案:")
                    print("  - 关闭其他占用内存的程序（浏览器、IDE等）")
                    print("  - 重启Python进程，释放内存碎片")
                    print("  - 增加系统虚拟内存（页面文件）")
                    print("="*70 + "\n")
                    raise
                else:
                    print(f"[SAM3] ✗ GPU显存不足: {e}")
                    print("\n" + "="*70)
                    print("[SAM3] GPU显存不足问题分析")
                    print("="*70)
                    print("原因分析:")
                    print("  1. SAM3模型在FP16量化或移动到GPU时需要额外显存")
                    print("  2. 显存碎片化: 虽然总可用显存足够，但可能没有连续空间")
                    print("  3. PyTorch显存管理: 已保留但未分配的显存无法立即使用")
                    print("\n解决方案:")
                    print("  - 方案1: 重启程序，确保显存完全释放")
                    print("  - 方案2: 关闭其他占用显存的程序")
                    print("  - 方案3: 如果必须使用CPU，请明确指定: --device cpu")
                    print("  - 方案4: 使用更大的GPU (至少12GB显存)")
                    print("="*70 + "\n")
                    raise RuntimeError(f"GPU显存不足，无法完成SAM3模型初始化。如需使用CPU，请明确指定 --device cpu")
            else:
                print(f"[SAM3] ✗ 模型初始化失败: {e}")
                import traceback
                traceback.print_exc()
                raise
        
    except KeyboardInterrupt:
        print("\n[SAM3] 用户中断，退出...")
        return None
    except Exception as e:
        print(f"[SAM3] ✗ 模型构建失败: {e}")
        import traceback
        traceback.print_exc()
        print("[SAM3] 初始化失败，跳过语义分类")
        return None

def reset_sam3_image_cache(processor, inference_state=None, verbose=False):
    """显式重置SAM3图像特征缓存，释放GPU显存
    
    根据SAM3的内存管理机制，每次调用set_image()后会生成256x64x64的特征张量（约8MB），
    这些特征默认存储在GPU内存中，需要显式释放以避免显存线性增长。
    
    Args:
        processor: SAM3处理器
        inference_state: 推理状态对象（如果提供，会尝试清理）
        verbose: 是否显示详细信息
    """
    try:
        # 方法1: 如果processor有reset_image方法，直接调用
        if hasattr(processor, 'reset_image'):
            processor.reset_image()
            if verbose:
                print("[SAM3显存管理] 已调用reset_image()释放特征缓存")
        # 方法2: 如果processor有features属性，手动设置为None
        elif hasattr(processor, 'features'):
            processor.features = None
            if verbose:
                print("[SAM3显存管理] 已手动释放processor.features")
        # 方法3: 清理inference_state（如果它是对象）
        if inference_state is not None:
            if hasattr(inference_state, 'features'):
                inference_state.features = None
            if hasattr(inference_state, 'image_embeddings'):
                inference_state.image_embeddings = None
            del inference_state
            if verbose:
                print("[SAM3显存管理] 已清理inference_state")
        
        # 强制垃圾回收和CUDA缓存清理
        import gc
        gc.collect()
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
    except Exception as e:
        if verbose:
            print(f"[SAM3显存管理] 清理缓存时出错: {e}")

def classify_regions_with_sam3(processor, image, regions, classes=None, vocab=None, verbose=False):
    """使用SAM3文本提示对变化区域进行语义分类
    
    使用文本提示替代YOLO进行分类，对每个区域尝试不同的类别提示词，
    选择匹配度最高的类别。
    """
    if processor is None:
        return regions
    
    if classes is None:
        classes = ['road', 'bridge', 'building']
    
    if vocab is None:
        vocab = SAM3_PROMPT_VOCAB
    
    if verbose:
        print(f"[SAM3] 开始对 {len(regions)} 个区域进行语义分类...")
    
    # 将图像转换为PIL格式（SAM3需要PIL图像）
    from PIL import Image
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(image).convert('RGB')
    else:
        pil_image = image
    
    classified_regions = []
    for idx, region in enumerate(regions):
        try:
            min_row, min_col, max_row, max_col = region['bbox']
            
            # 扩展边界以获得上下文
            padding = 20
            min_row = max(0, min_row - padding)
            min_col = max(0, min_col - padding)
            max_row = min(image.shape[0], max_row + padding)
            max_col = min(image.shape[1], max_col + padding)
            
            # 裁剪区域
            region_crop = image[min_row:max_row, min_col:max_col]
            if region_crop.size == 0:
                classified_regions.append(region)
                continue
            
            # 转换为PIL格式
            if isinstance(region_crop, np.ndarray):
                if region_crop.dtype != np.uint8:
                    region_crop = (region_crop * 255).astype(np.uint8) if region_crop.max() <= 1.0 else region_crop.astype(np.uint8)
                if len(region_crop.shape) == 3 and region_crop.shape[2] == 3:
                    crop_pil = Image.fromarray(region_crop)
                else:
                    crop_pil = Image.fromarray(region_crop).convert('RGB')
            else:
                crop_pil = region_crop
            
            # 使用SAM3文本提示进行分类
            best_category = 'other'
            best_score = 0.0
            category_scores = {}
            
            try:
                # 使用torch.no_grad()减少显存占用
                with torch.no_grad():
                    # 如果模型是FP16，确保processor的模型也是FP16
                    if hasattr(processor, '_model_is_fp16') and processor._model_is_fp16:
                        model_to_fix = None
                        if hasattr(processor, 'model'):
                            model_to_fix = processor.model
                        elif hasattr(processor, '_model'):
                            model_to_fix = processor._model
                        elif hasattr(processor, 'sam_model'):
                            model_to_fix = processor.sam_model
                        
                        if model_to_fix is not None:
                            try:
                                first_param = next(model_to_fix.parameters())
                                if first_param.dtype != torch.float16:
                                    model_to_fix = model_to_fix.half()
                                    if hasattr(processor, 'model'):
                                        processor.model = model_to_fix
                                    elif hasattr(processor, '_model'):
                                        processor._model = model_to_fix
                                    elif hasattr(processor, 'sam_model'):
                                        processor.sam_model = model_to_fix
                            except:
                                pass
                    
                    # 1. 设置图像
                    inference_state = processor.set_image(crop_pil)
                    
                    # 2. 对每个类别尝试文本提示
                    for category in classes:
                        if category not in vocab:
                            continue
                        
                        category_max_score = 0.0
                        # 尝试该类别的所有提示词
                        for prompt in vocab[category]:
                            try:
                                # 在每个提示词处理前清理显存
                                if torch and torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                
                                output = processor.set_text_prompt(
                                    state=inference_state,
                                    prompt=prompt
                                )
                                
                                # 提取结果
                                if isinstance(output, dict):
                                    masks = output.get("masks", [])
                                    scores = output.get("scores", [])
                                else:
                                    masks = []
                                    scores = []
                                
                                # 获取最高分
                                if len(scores) > 0:
                                    max_score = float(max(scores))
                                    category_max_score = max(category_max_score, max_score)
                                elif len(masks) > 0:
                                    # 如果没有scores，使用mask面积作为参考
                                    mask_areas = [m.sum() if hasattr(m, 'sum') else len(m[m > 0]) if isinstance(m, np.ndarray) else 0 for m in masks]
                                    if mask_areas:
                                        max_area = max(mask_areas)
                                        # 归一化面积分数（粗略估计）
                                        category_max_score = max(category_max_score, min(1.0, max_area / (region_crop.shape[0] * region_crop.shape[1])))
                                
                                # 清理显存（每个提示词处理后）
                                if torch and torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                
                            except RuntimeError as e:
                                if "out of memory" in str(e).lower() or "CUDA" in str(e):
                                    if verbose:
                                        print(f"  [SAM3] 区域 {idx+1} 类别 {category} 提示词 '{prompt}' 显存不足: {e}")
                                    # 清理显存后继续
                                    if torch and torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                                        import gc
                                        gc.collect()
                                        torch.cuda.empty_cache()
                                    continue
                                else:
                                    if verbose:
                                        print(f"  [SAM3] 类别 {category} 提示词 '{prompt}' 失败: {e}")
                                    continue
                            except Exception as e:
                                if verbose:
                                    print(f"  [SAM3] 类别 {category} 提示词 '{prompt}' 失败: {e}")
                                continue
                        
                        category_scores[category] = category_max_score
                        if category_max_score > best_score:
                            best_score = category_max_score
                            best_category = category
                    
                    # 关键步骤：每个区域处理完后，显式释放图像特征缓存
                    reset_sam3_image_cache(processor, inference_state, verbose=False)
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "CUDA" in str(e):
                    if verbose:
                        print(f"[SAM3] 区域 {idx+1} 分类时显存不足: {e}")
                    # 清理显存
                    if torch and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                else:
                    if verbose:
                        print(f"[SAM3] 区域 {idx+1} 分类失败: {e}")
                classified_regions.append(region)
                continue
            except Exception as e:
                if verbose:
                    print(f"[SAM3] 区域 {idx+1} 分类失败: {e}")
                classified_regions.append(region)
                continue
            
            # 更新区域信息
            refined_region = region.copy()
            refined_region['category'] = best_category
            refined_region['sam3_probs'] = category_scores
            refined_region['sam3_score'] = best_score
            classified_regions.append(refined_region)
            
            if verbose and idx < 5:  # 只显示前5个区域的详细信息
                print(f"  区域 {idx+1}: {best_category} (得分: {best_score:.3f})")
                
        except Exception as e:
            if verbose:
                print(f"[SAM3] 区域 {idx+1} 处理失败: {e}")
            classified_regions.append(region)
    
    if verbose:
        print(f"[SAM3] 语义分类完成，处理了 {len(classified_regions)} 个区域")
    
    return classified_regions

def find_roi_with_sam3(processor, image, target_classes=None, vocab=None, verbose=False, max_size=1024):
    """使用SAM3语义查询找到感兴趣区域（ROI）
    
    在图像中查找指定类别的目标（如道路、桥梁、建筑），
    生成ROI掩码，用于后续的变化检测。
    
    Args:
        processor: SAM3处理器
        image: 输入图像 (numpy array或PIL Image)
        target_classes: 目标类别列表，如 ['road', 'bridge', 'building']
        vocab: SAM3提示词词汇表
        verbose: 是否显示详细信息
        max_size: 最大图像尺寸（长边），超过此尺寸会自动降采样，默认2048
    
    Returns:
        roi_mask: ROI掩码 (H, W) bool数组，True表示感兴趣区域
        roi_info: ROI信息字典，包含每个类别的检测结果
    """
    if processor is None:
        print("[SAM3预筛选] SAM3处理器未初始化，跳过ROI筛选")
        return None, None
    
    if target_classes is None:
        target_classes = ['road', 'bridge', 'building']
    
    if vocab is None:
        vocab = SAM3_PROMPT_VOCAB
    
    if verbose:
        print(f"[SAM3预筛选] 开始查找ROI区域，目标类别: {target_classes}")
    
    # 将图像转换为PIL格式
    from PIL import Image
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(image).convert('RGB')
    else:
        pil_image = image
    
    original_size = pil_image.size  # (width, height)
    h_orig, w_orig = original_size[1], original_size[0]
    
    # 如果图像太大，进行降采样以减少显存占用
    scale_factor = 1.0
    if max(w_orig, h_orig) > max_size:
        scale_factor = max_size / max(w_orig, h_orig)
        new_w = int(w_orig * scale_factor)
        new_h = int(h_orig * scale_factor)
        if verbose:
            print(f"[SAM3预筛选] 图像过大 ({w_orig}x{h_orig})，降采样至 {new_w}x{new_h} 以节省显存")
        pil_image = pil_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    h, w = pil_image.size[1], pil_image.size[0]  # PIL的size是(width, height)
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_info = {
        'classes': {},
        'total_pixels': h * w,
        'roi_pixels': 0,
        'original_size': (w_orig, h_orig),
        'processed_size': (w, h),
        'scale_factor': scale_factor
    }
    
    try:
        # 检查CUDA显存并清理
        if torch and torch.cuda.is_available():
            # 清理显存碎片
            torch.cuda.empty_cache()
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            free = total - reserved
            if verbose:
                print(f"[SAM3预筛选] 显存状态: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB, 可用={free:.2f}GB")
        
        # 使用torch.no_grad()减少显存占用
        with torch.no_grad():
            # 如果模型是FP16，确保processor的模型也是FP16
            # 这可以避免"Input type (FloatTensor) and weight type (HalfTensor) should be the same"错误
            if hasattr(processor, '_model_is_fp16') and processor._model_is_fp16:
                # 尝试多种方式访问processor的模型
                model_to_fix = None
                if hasattr(processor, 'model'):
                    model_to_fix = processor.model
                elif hasattr(processor, '_model'):
                    model_to_fix = processor._model
                elif hasattr(processor, 'sam_model'):
                    model_to_fix = processor.sam_model
                
                if model_to_fix is not None:
                    try:
                        # 检查模型是否是FP16
                        first_param = next(model_to_fix.parameters())
                        if first_param.dtype != torch.float16:
                            # 如果模型不是FP16，转换为FP16
                            model_to_fix = model_to_fix.half()
                            # 更新processor中的模型引用
                            if hasattr(processor, 'model'):
                                processor.model = model_to_fix
                            elif hasattr(processor, '_model'):
                                processor._model = model_to_fix
                            elif hasattr(processor, 'sam_model'):
                                processor.sam_model = model_to_fix
                            if verbose:
                                print("[SAM3预筛选] 已将processor模型转换为FP16以匹配输入")
                    except Exception as e:
                        if verbose:
                            print(f"[SAM3预筛选] 警告: 无法转换模型为FP16: {e}")
            
            # 设置图像
            inference_state = processor.set_image(pil_image)
            
            # 对每个类别进行查询
            for category in target_classes:
                if category not in vocab:
                    continue
                
                if verbose:
                    print(f"  [SAM3预筛选] 查找类别: {category}")
                
                category_mask = np.zeros((h, w), dtype=bool)
                category_scores = []
                
                # 尝试该类别的所有提示词
                for prompt in vocab[category]:
                    try:
                        # 在每个提示词处理前清理显存
                        if torch and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                        output = processor.set_text_prompt(
                            state=inference_state,
                            prompt=prompt
                        )
                        
                        # 提取结果
                        if isinstance(output, dict):
                            masks = output.get("masks", [])
                            scores = output.get("scores", [])
                        else:
                            masks = []
                            scores = []
                        
                        # 调试信息：显示每个提示词的检测结果
                        if verbose:
                            print(f"    提示词 '{prompt}': 找到 {len(masks)} 个mask, scores={scores[:3] if len(scores) > 0 else '无'}")
                        
                        # 合并所有mask（不过滤置信度，让所有结果都参与）
                        for i, mask in enumerate(masks):
                            mask_np = None
                            
                            # 处理不同类型的mask
                            if isinstance(mask, np.ndarray):
                                mask_np = mask
                            elif torch and isinstance(mask, torch.Tensor):
                                # torch.Tensor类型，转换为numpy
                                try:
                                    # 确保在CPU上
                                    if mask.is_cuda:
                                        mask_np = mask.cpu().numpy()
                                    else:
                                        mask_np = mask.numpy()
                                    # 如果mask有batch维度，去掉
                                    if len(mask_np.shape) > 2:
                                        mask_np = mask_np.squeeze()
                                    # 确保是2D数组
                                    if len(mask_np.shape) > 2:
                                        mask_np = mask_np[0] if mask_np.shape[0] == 1 else mask_np
                                except Exception as e:
                                    if verbose:
                                        print(f"    警告: 无法转换torch.Tensor mask: {e}, shape={mask.shape if hasattr(mask, 'shape') else 'unknown'}")
                                    continue
                            elif hasattr(mask, 'cpu') and callable(getattr(mask, 'cpu', None)):
                                # 其他可能有cpu()方法的类型
                                try:
                                    mask_np = mask.cpu().numpy()
                                except:
                                    try:
                                        mask_np = mask.cpu().detach().numpy()
                                    except Exception as e:
                                        if verbose:
                                            print(f"    警告: 无法处理mask类型: {type(mask)}, 错误: {e}")
                                        continue
                            else:
                                if verbose:
                                    print(f"    警告: 未知的mask类型: {type(mask)}")
                                continue
                            
                            # 处理mask_np（确保尺寸和类型正确）
                            if mask_np is not None:
                                try:
                                    # 确保是2D数组
                                    if len(mask_np.shape) > 2:
                                        mask_np = mask_np.squeeze()
                                        if len(mask_np.shape) > 2:
                                            # 如果是(H, W, 1)或(1, H, W)，取第一个通道或第一个切片
                                            if mask_np.shape[2] == 1:
                                                mask_np = mask_np[:, :, 0]
                                            elif mask_np.shape[0] == 1:
                                                mask_np = mask_np[0]
                                    
                                    # 转换为bool类型
                                    if mask_np.dtype != bool:
                                        # 如果是浮点数，大于0.5为True
                                        if mask_np.dtype in [np.float32, np.float64]:
                                            mask_np = mask_np > 0.5
                                        else:
                                            mask_np = mask_np > 0
                                    
                                    # 确保尺寸匹配
                                    if mask_np.shape[:2] != (h, w):
                                        mask_np = cv2.resize(mask_np.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                    
                                    # 合并到category_mask
                                    category_mask |= mask_np
                                    
                                    # 记录score
                                    if i < len(scores):
                                        # scores也可能是torch.Tensor
                                        score = scores[i]
                                        if torch and isinstance(score, torch.Tensor):
                                            score = float(score.cpu().item() if score.is_cuda else score.item())
                                        else:
                                            score = float(score)
                                        category_scores.append(score)
                                except Exception as e:
                                    if verbose:
                                        print(f"    警告: 处理mask时出错: {e}, mask shape={mask_np.shape if mask_np is not None else 'None'}")
                                    continue
                        
                        # 清理显存（每个提示词处理后）
                        if torch and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                    except RuntimeError as e:
                        if "out of memory" in str(e).lower() or "CUDA" in str(e):
                            if verbose:
                                print(f"    [SAM3预筛选] 提示词 '{prompt}' 显存不足: {e}")
                            # 清理显存后重试一次
                            if torch and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                                import gc
                                gc.collect()
                                torch.cuda.empty_cache()
                            continue
                        else:
                            if verbose:
                                print(f"    [SAM3预筛选] 提示词 '{prompt}' 失败: {e}")
                            continue
                    except Exception as e:
                        if verbose:
                            print(f"    [SAM3预筛选] 提示词 '{prompt}' 失败: {e}")
                        continue
                
                # 记录该类别的信息
                category_pixels = category_mask.sum()
                roi_info['classes'][category] = {
                    'pixels': int(category_pixels),
                    'percentage': float(category_pixels / (h * w) * 100),
                    'avg_score': float(np.mean(category_scores)) if category_scores else 0.0,
                    'num_detections': len(category_scores)
                }
                
                # 合并到总ROI掩码
                roi_mask |= category_mask
                
                if verbose:
                    print(f"    [SAM3预筛选] {category}: {category_pixels} 像素 ({category_pixels/(h*w)*100:.2f}%)")
                
                # 每个类别处理后清理显存
                if torch and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    import gc
                    gc.collect()
            
            # 关键步骤：处理完图像后，显式释放图像特征缓存
            reset_sam3_image_cache(processor, inference_state, verbose=verbose)
        
        # 如果进行了降采样，需要将ROI掩码上采样回原始尺寸
        if scale_factor < 1.0:
            if verbose:
                print(f"[SAM3预筛选] 将ROI掩码上采样回原始尺寸 ({w_orig}x{h_orig})")
            roi_mask = cv2.resize(roi_mask.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
            h, w = h_orig, w_orig
        
        roi_info['roi_pixels'] = int(roi_mask.sum())
        roi_info['roi_percentage'] = float(roi_mask.sum() / (h * w) * 100)
        
        if verbose:
            print(f"[SAM3预筛选] ROI区域: {roi_info['roi_pixels']} 像素 ({roi_info['roi_percentage']:.2f}%)")
        
        return roi_mask, roi_info
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            print(f"[SAM3预筛选] CUDA显存不足: {e}")
            print("[SAM3预筛选] 建议: 1) 使用更小的max_size参数 2) 使用CPU模式 3) 关闭其他占用显存的程序")
        else:
            print(f"[SAM3预筛选] 错误: {e}")
        import traceback
        traceback.print_exc()
        # 清理显存
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None, None
    except Exception as e:
        print(f"[SAM3预筛选] 错误: {e}")
        import traceback
        traceback.print_exc()
        # 清理显存
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None, None

def refine_regions_with_sam3(processor, image, regions, verbose=False, target_classes=None):
    """使用SAM3对变化区域进行精细分割
    
    使用点提示（区域中心点）对每个变化区域进行精细分割，
    以获得更精确的边界。
    
    Args:
        processor: SAM3处理器
        image: 输入图像
        regions: 变化区域列表
        verbose: 是否输出详细信息
        target_classes: 目标类别列表，如果提供，只处理这些类别的区域，过滤掉'other'类别
    """
    if processor is None:
        return regions
    
    # 如果指定了目标类别，先过滤掉非目标类别的区域（包括'other'）
    if target_classes is not None and len(target_classes) > 0:
        target_classes_set = set(c.lower() for c in target_classes)
        original_count = len(regions)
        regions = [r for r in regions if r.get('category', 'other').lower() in target_classes_set]
        if verbose and len(regions) != original_count:
            filtered_count = original_count - len(regions)
            print(f"[SAM3精细分割] 过滤了 {filtered_count} 个非目标类别区域（只保留: {', '.join(target_classes)}）")
    
    if verbose:
        print(f"[SAM3] 开始对 {len(regions)} 个区域进行精细分割...")
    
    # 将图像转换为PIL格式（SAM3需要PIL图像）
    from PIL import Image
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(image).convert('RGB')
    else:
        pil_image = image
    
    refined_regions = []
    
    # 优化：所有区域来自同一张图像，只需调用一次set_image
    # 使用torch.no_grad()减少显存占用
    with torch.no_grad():
        # 如果模型是FP16，确保processor的模型也是FP16
        if hasattr(processor, '_model_is_fp16') and processor._model_is_fp16:
            model_to_fix = None
            if hasattr(processor, 'model'):
                model_to_fix = processor.model
            elif hasattr(processor, '_model'):
                model_to_fix = processor._model
            elif hasattr(processor, 'sam_model'):
                model_to_fix = processor.sam_model
            
            if model_to_fix is not None:
                try:
                    first_param = next(model_to_fix.parameters())
                    if first_param.dtype != torch.float16:
                        model_to_fix = model_to_fix.half()
                        if hasattr(processor, 'model'):
                            processor.model = model_to_fix
                        elif hasattr(processor, '_model'):
                            processor._model = model_to_fix
                        elif hasattr(processor, 'sam_model'):
                            processor.sam_model = model_to_fix
                except:
                    pass
        
        # 1. 设置图像（只调用一次）
        inference_state = processor.set_image(pil_image)
        
        for idx, region in enumerate(regions):
            try:
                min_row, min_col, max_row, max_col = region['bbox']
                
                # 计算区域中心点（原图坐标）
                center_row = (min_row + max_row) // 2
                center_col = (min_col + max_col) // 2
                
                # 边界检查
                center_row = max(0, min(center_row, image.shape[0] - 1))
                center_col = max(0, min(center_col, image.shape[1] - 1))
                
                # 使用SAM3进行分割
                # 注意：SAM3 API可能支持点提示，这里尝试使用点提示
                try:
                    # 2. 尝试使用点提示或bbox提示进行分割
                    # 注意：根据SAM3的实际API，可能需要调整
                    # SAM3可能支持点提示或bbox提示，这里尝试多种方式
                    output = None
                    
                    # 方式1: 尝试使用点提示（如果API支持）
                    if hasattr(processor, 'set_point_prompt'):
                        try:
                            output = processor.set_point_prompt(
                                state=inference_state,
                                points=[[center_col, center_row]],  # [x, y] 格式
                                point_labels=[1]  # 前景点
                            )
                        except Exception:
                            pass
                    
                    # 方式2: 如果点提示不存在，尝试bbox提示
                    if output is None and hasattr(processor, 'set_box_prompt'):
                        try:
                            bbox = [min_col, min_row, max_col, max_row]  # [x1, y1, x2, y2]
                            output = processor.set_box_prompt(
                                state=inference_state,
                                box=bbox
                            )
                        except Exception:
                            pass
                    
                    # 方式3: 如果都不支持，尝试使用文本提示（通用提示）
                    if output is None and hasattr(processor, 'set_text_prompt'):
                        try:
                            # 使用通用的文本提示
                            output = processor.set_text_prompt(
                                state=inference_state,
                                prompt="an object"
                            )
                        except Exception:
                            pass
                    
                    # 如果所有方式都失败，跳过此区域
                    if output is None:
                        refined_regions.append(region)
                        continue
                    
                    # 3. 提取结果
                    if isinstance(output, dict):
                        masks = output.get("masks", [])
                        scores = output.get("scores", [])
                    else:
                        masks = []
                        scores = []
                    
                    # 4. 选择最佳掩码
                    if len(masks) > 0:
                        if len(scores) > 0:
                            best_idx = np.argmax(scores)
                            best_mask = masks[best_idx]
                            best_score = float(scores[best_idx])
                    else:
                        # 如果没有scores，选择最大的mask
                        mask_areas = [m.sum() if hasattr(m, 'sum') else len(m[m > 0]) if isinstance(m, np.ndarray) else 0 for m in masks]
                        best_idx = np.argmax(mask_areas) if mask_areas else 0
                        best_mask = masks[best_idx] if best_idx < len(masks) else None
                        best_score = 0.5
                    
                    if best_mask is not None:
                        refined_region = region.copy()
                        # 保存SAM3分割掩码
                        refined_region['sam3_mask'] = best_mask
                        refined_region['sam3_score'] = best_score
                        refined_regions.append(refined_region)
                    else:
                        refined_regions.append(region)
                        
                except Exception as e:
                    if verbose:
                        print(f"[SAM3] 区域 {idx+1} 分割失败: {e}")
                    refined_regions.append(region)
                    
            except Exception as e:
                if verbose:
                    print(f"[SAM3] 区域 {idx+1} 处理失败: {e}")
                refined_regions.append(region)
        
        # 关键步骤：所有区域处理完后，显式释放图像特征缓存
        reset_sam3_image_cache(processor, inference_state, verbose=verbose)
    
    if verbose:
        print(f"[SAM3] 精细分割完成，处理了 {len(refined_regions)} 个区域")
    
    return refined_regions

# 提前测试open_clip导入（确保打包后能正确加载）
# 注意：已禁用open_clip检查，避免不必要的初始化
if False and getattr(sys, 'frozen', False):  # 禁用open_clip检查
    try:
        import open_clip
        # 尝试导入关键子模块，确保它们都被正确初始化
        import open_clip.factory
        import open_clip.model
        import open_clip.transformer
        import open_clip.tokenizer
        import open_clip.transform
        import open_clip.constants  # constants模块可能包含配置信息
        # 关键：强制导入pretrained模块，确保模型配置字典被初始化
        import open_clip.pretrained
        # 强制访问_PRETRAINED字典，确保它被初始化
        try:
            _ = open_clip.pretrained._PRETRAINED
        except:
            pass
        # 详细验证pretrained模块是否正常工作
        if hasattr(open_clip.pretrained, '_PRETRAINED'):
            pretrained_dict = open_clip.pretrained._PRETRAINED
            model_count = len(pretrained_dict) if pretrained_dict else 0
            
            print(f"[初始化] open_clip.pretrained模块检查:")
            print(f"  _PRETRAINED属性存在: True")
            print(f"  字典是否为None: {pretrained_dict is None}")
            print(f"  字典长度: {model_count}")
            
            if model_count > 0:
                # 检查是否包含常用的模型配置
                has_vitb32 = 'ViT-B-32' in pretrained_dict
                sample_keys = list(pretrained_dict.keys())[:5] if model_count >= 5 else list(pretrained_dict.keys())
                print(f"  包含ViT-B-32: {has_vitb32}")
                print(f"  示例配置键: {sample_keys}")
                print(f"[初始化] ✓ pretrained字典验证通过，可用模型配置: {model_count} 个")
            else:
                print("[警告] open_clip.pretrained模块未正确初始化，字典为空")
                print("[初始化] 尝试强制重新加载...")
                # 尝试强制重新加载
                try:
                    import importlib
                    importlib.reload(open_clip.constants)
                    importlib.reload(open_clip.pretrained)
                    
                    pretrained_dict_retry = open_clip.pretrained._PRETRAINED
                    model_count_retry = len(pretrained_dict_retry) if pretrained_dict_retry else 0
                    print(f"[初始化] 重新加载后字典长度: {model_count_retry}")
                    
                    if model_count_retry > 0:
                        has_vitb32_retry = 'ViT-B-32' in pretrained_dict_retry
                        print(f"[初始化] ✓ 重新加载后pretrained字典已可用")
                        print(f"  模型配置数量: {model_count_retry} 个")
                        print(f"  包含ViT-B-32: {has_vitb32_retry}")
                    else:
                        print("[警告] ✗ 重新加载后pretrained字典仍为空")
                        print("[初始化] 尝试手动重建字典...")
                        # 尝试从semantic_classifier_offline导入重建函数
                        try:
                            from semantic_classifier_offline import _rebuild_pretrained_dict
                            if _rebuild_pretrained_dict(open_clip.pretrained):
                                final_dict = open_clip.pretrained._PRETRAINED
                                final_count = len(final_dict) if final_dict else 0
                                has_vitb32_final = 'ViT-B-32' in final_dict if final_dict else False
                                if final_count > 0 and has_vitb32_final:
                                    print(f"[初始化] ✓ 手动重建后pretrained字典已可用")
                                    print(f"  模型配置数量: {final_count} 个")
                                    print(f"  包含ViT-B-32: {has_vitb32_final}")
                                else:
                                    print("[警告] ✗ 手动重建后字典仍不完整")
                            else:
                                print("[警告] ✗ 无法手动重建pretrained字典")
                        except ImportError:
                            print("[警告] 无法导入重建函数，CLIP功能可能无法使用")
                        print("[警告] CLIP功能可能无法正常使用")
                except Exception as reload_err:
                    print(f"[警告] 重新加载失败: {reload_err}")
                    import traceback
                    traceback.print_exc()
        else:
            print("[警告] ✗ open_clip.pretrained模块缺少_PRETRAINED属性")
            print("[警告] CLIP功能可能无法正常使用")
    except Exception as e:
        print(f"[警告] open_clip模块加载失败（打包模式）: {e}")
        print("[提示] CLIP功能可能无法使用，但其他功能不受影响")
        import traceback
        traceback.print_exc()


def parse_args():
    # 解析命令行参数
    parser = argparse.ArgumentParser(
        description='使用 DINOv2 进行图像变化检测',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  单文件模式:
    python main.py --image1 before.jpg --image2 after.jpg
    python main.py --image1 before.jpg --image2 after.jpg --model large --threshold 0.3
  
  批量模式（处理文件夹中的多个小TIFF）:
    python main.py --big_tiff base.tif --small_tiff_dir ./small_tiffs/ --use_geo
    python main.py --big_tiff base.tif --small_tiff_dir ./small_tiffs/ --use_geo --output batch_results/
        """
    )
    
    parser.add_argument('--image1', type=str, default=None,
                       help='第一张图像路径（变化前，单文件模式必需）')
    parser.add_argument('--image2', type=str, default=None,
                       help='第二张图像路径（变化后，单文件模式必需）')
    parser.add_argument('--output', type=str, default='output_sam1',
                       help='输出目录（默认: output_sam1/）')
    parser.add_argument('--model', type=str, default='base',
                       choices=['small', 'base', 'large', 'giant'],
                       help='DINOv2 模型大小（默认: base）')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='变化检测阈值，0-1之间（默认: 0.5）')
    parser.add_argument('--min_area', type=int, default=100,
                       help='最小变化区域面积（像素）（默认: 100）')
    parser.add_argument('--smooth', type=float, default=2.0,
                       help='高斯平滑sigma值（默认: 2.0）')
    parser.add_argument('--filter_deformation', action='store_true', default=True,
                       help='过滤图像变形导致的误检（默认: True）')
    parser.add_argument('--no_filter_deformation', dest='filter_deformation', action='store_false',
                       help='禁用图像变形过滤')
    parser.add_argument('--edge_margin_ratio', type=float, default=0.05,
                       help='边缘区域比例，用于过滤边缘变形（默认: 0.05）')
    parser.add_argument('--use_sam3_roi', action='store_true',
                       help='使用SAM3预筛选ROI区域（先用SAM3找到感兴趣区域，再在这些区域进行变化检测）')
    parser.add_argument('--sam3_roi_classes', type=str, default='road,bridge,building',
                       help='SAM3 ROI筛选的目标类别，逗号分隔（默认: road,bridge,building）')
    parser.add_argument('--sam3_roi_max_size', type=int, default=1024,
                       help='SAM3 ROI预筛选时的最大图像尺寸（长边），超过此尺寸会自动降采样以减少显存占用（默认: 1024，8GB显存建议1024-1536）')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu'],
                       help='计算设备（默认: 自动检测）')
    parser.add_argument('--no_detailed_report', action='store_true',
                       help='不生成详细报告')
    # 默认启用 CLIP，可用 --no_clip 关闭
    parser.add_argument('--use_yolo', action='store_true', default=True,
                       help='使用 YOLO 对变化区域进行语义分类（默认启用；使用 --no_yolo 关闭）')
    parser.add_argument('--no_yolo', action='store_true',
                       help='关闭 YOLO 语义分类（默认开启）')
    parser.add_argument('--yolo_model', type=str, default='yolov8n.pt',
                       help='YOLO 检测模型文件名（默认: yolov8n.pt，使用COCO预训练模型，支持 yolov8n/s/m/l/x.pt）。如果找到自定义训练的best.pt，将优先使用自定义模型')
    parser.add_argument('--yolo_model_path', type=str, default=None,
                       help='自定义训练的YOLO模型完整路径（优先级最高，如果提供则直接使用此路径，忽略--yolo_model）。训练脚本保存路径为 {project}/{name}/weights/best.pt')
    parser.add_argument('--yolo_classes', type=str, default='road,bridge,building',
                       help='逗号分隔的类别列表（默认: road,bridge,building，需与训练模型类别顺序一致）')
    parser.add_argument('--use_geo', action='store_true', default=False,
                       help='启用地理坐标支持（TIFF文件）')
    parser.add_argument('--big_tiff', type=str, default=None,
                       help='大TIFF文件路径（底图，如果提供则根据小TIFF范围裁剪）')
    parser.add_argument('--small_tiff_dir', type=str, default=None,
                       help='小TIFF文件文件夹路径（批量处理多张图片）')
    parser.add_argument('--batch_mode', action='store_true', default=False,
                       help='批量处理模式（自动检测文件夹中的TIFF文件）')
    parser.add_argument('--cluster_distance', type=float, default=50.0,
                       help='空间聚类距离阈值（米），相邻变化区域在此距离内会被合并（默认: 50.0）')
    parser.add_argument('--max_size', type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'), default=None,
                       help='图像最大尺寸限制 (高度 宽度)，超过此尺寸会先快速缩放（例如: --max_size 4000 4000）')
    parser.add_argument('--fast_resize', action='store_true', default=False,
                       help='使用快速插值方法（BILINEAR），速度更快但质量稍低（适用于大图像加速预处理）')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='批量处理时的并行线程数（默认: 自动检测CPU核心数，GPU模式建议设为2-4）')
    parser.add_argument('--tile_size', type=int, default=2048,
                       help='大图模式的分块尺寸（默认: 2048，建议设置为patch_size的倍数）')
    parser.add_argument('--use_sam3', action='store_true', default=False,
                       help='使用SAM3对检测到的变化区域进行精细分割（需要配置SAM3路径）')
    parser.add_argument('--sam3_code_path', type=str, default=None,
                       help='SAM3代码路径（默认: 使用环境变量SAM3_CODE_PATH或默认路径）')
    parser.add_argument('--sam3_weights_path', type=str, default=None,
                       help='SAM3权重路径（默认: 使用环境变量SAM3_WEIGHTS_PATH或默认路径）')
    parser.add_argument('--sam3_fp16', action='store_true', default=False,
                       help='使用FP16量化SAM3模型（可减少约50%%显存占用，从3.2GB降至约1.6GB，推荐8GB显存使用）')
    parser.add_argument('--sam3_cpu_offload', action='store_true', default=False,
                       help='启用CPU Offloading（将部分SAM3层放在CPU上，进一步减少显存占用，但会降低推理速度）')
    parser.add_argument('--skip_visualization', action='store_true', default=False,
                       help='跳过可视化步骤以节省显存（只保存JSON和掩码文件）')
    
    return parser.parse_args()


def validate_inputs(args):
    # 验证输入参数
    # 批量模式验证
    if args.batch_mode or args.small_tiff_dir:
        if not args.big_tiff:
            print("错误: 批量模式需要指定 --big_tiff（大TIFF底图）")
            sys.exit(1)
        if args.small_tiff_dir and not os.path.exists(args.small_tiff_dir):
            print(f"错误: 找不到路径: {args.small_tiff_dir}")
            sys.exit(1)
        # 如果 small_tiff_dir 是文件，给出提示（允许，因为 find_tiff_files 会处理）
        if args.small_tiff_dir and os.path.isfile(args.small_tiff_dir):
            if not args.small_tiff_dir.lower().endswith(('.tif', '.tiff')):
                print(f"警告: {args.small_tiff_dir} 不是TIFF文件格式（.tif 或 .tiff），批量处理可能失败")
        return  # 批量模式不需要验证 image1 和 image2
    
    # 单文件模式验证
    if not args.image1:
        print("错误: 单文件模式需要指定 --image1")
        sys.exit(1)
    if not args.image2:
        print("错误: 单文件模式需要指定 --image2")
        sys.exit(1)
    
    if not os.path.exists(args.image1):
        print(f"错误: 找不到图像文件: {args.image1}")
        sys.exit(1)
    
    if not os.path.exists(args.image2):
        print(f"错误: 找不到图像文件: {args.image2}")
        sys.exit(1)
    
    if args.threshold < 0 or args.threshold > 1:
        print(f"错误: 阈值必须在0-1之间，当前值: {args.threshold}")
        sys.exit(1)
    
    if args.min_area < 0:
        print(f"错误: 最小区域面积必须大于等于0，当前值: {args.min_area}")
        sys.exit(1)


def find_tiff_files(directory):
    """查找文件夹中的所有TIFF文件，如果输入是文件则返回该文件本身"""
    tiff_files = []
    if not os.path.exists(directory):
        return tiff_files
    
    # 检查输入是文件还是目录
    if os.path.isfile(directory):
        # 如果是文件，检查是否是TIFF文件
        if directory.lower().endswith(('.tif', '.tiff')):
            return [directory]
        else:
            print(f"警告: {directory} 不是TIFF文件")
            return []
    elif not os.path.isdir(directory):
        # 既不是文件也不是目录
        print(f"错误: {directory} 既不是文件也不是目录")
        return []
    
    # 如果是目录，查找其中的所有TIFF文件
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        # 只处理文件，跳过子目录
        if os.path.isfile(filepath) and filename.lower().endswith(('.tif', '.tiff')):
            tiff_files.append(filepath)
    
    return sorted(tiff_files)


def ensure_uint8_image(image: np.ndarray) -> np.ndarray:
    """
    将输入图像转换为uint8格式，并确保具有3个通道。
    Args:
        image: numpy数组，形状 (H, W, C) 或 (H, W)
    Returns:
        转换后的uint8图像，形状 (H, W, 3)
    """
    if image.ndim == 2:
        image = np.repeat(image[:, :, np.newaxis], 3, axis=2)
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    elif image.shape[2] > 3:
        image = image[:, :, :3]

    if image.dtype == np.uint16:
        image = (image / 256).clip(0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        max_val = image.max()
        if max_val == 0:
            image = np.zeros_like(image, dtype=np.uint8)
        elif max_val <= 255:
            image = image.clip(0, 255).astype(np.uint8)
        else:
            image = (image / max_val * 255.0).clip(0, 255).astype(np.uint8)
    return image




def detect_changes_with_tiles(feature_extractor,
                              detector,
                              image1: np.ndarray,
                              image2: np.ndarray,
                              tile_size: int,
                              fast_resize: bool,
                              brightness_thresh: int = 8,
                              num_workers: int = 1,
                              show_progress: bool = False,
                              roi_mask: np.ndarray = None):
    """
    使用分块方式对两幅图像进行变化检测，返回全局掩码与差异图。
    
    Args:
        roi_mask: 可选的ROI掩码，如果提供，只在此区域内进行变化检测
    """
    height, width = image1.shape[:2]
    global_mask = np.zeros((height, width), dtype=bool)
    global_difference = np.zeros((height, width), dtype=np.float32)

    patch_size = feature_extractor.patch_size
    tile_size = max(patch_size, (tile_size // patch_size) * patch_size)

    def process_tile(row: int, col: int):
        win_height = min(tile_size, height - row)
        win_width = min(tile_size, width - col)

        # 如果提供了ROI掩码，检查当前tile是否在ROI区域内
        if roi_mask is not None:
            tile_roi = roi_mask[row:row + win_height, col:col + win_width]
            if not np.any(tile_roi):
                # 当前tile不在ROI区域内，跳过检测
                return row, col, win_height, win_width, np.zeros((win_height, win_width), dtype=bool), np.zeros((win_height, win_width), dtype=np.float32)

        tile1 = image1[row:row + win_height, col:col + win_width]
        tile2 = image2[row:row + win_height, col:col + win_width]

        tile1 = ensure_uint8_image(tile1)
        tile2 = ensure_uint8_image(tile2)

        valid_mask = (
            (tile1.mean(axis=2) > brightness_thresh) &
            (tile2.mean(axis=2) > brightness_thresh)
        )
        if not np.any(valid_mask):
            return row, col, win_height, win_width, np.zeros_like(tile1[:, :, 0], dtype=bool), np.zeros_like(tile1[:, :, 0], dtype=np.float32)

        target_h = ((win_height + patch_size - 1) // patch_size) * patch_size
        target_w = ((win_width + patch_size - 1) // patch_size) * patch_size
        pad_h = target_h - win_height
        pad_w = target_w - win_width

        if pad_h or pad_w:
            tile1 = np.pad(tile1,
                           ((0, pad_h), (0, pad_w), (0, 0)),
                           mode='constant',
                           constant_values=0)
            tile2 = np.pad(tile2,
                           ((0, pad_h), (0, pad_w), (0, 0)),
                           mode='constant',
                           constant_values=0)
            valid_mask = np.pad(valid_mask,
                                ((0, pad_h), (0, pad_w)),
                                mode='constant',
                                constant_values=False)

        tensor1, processed_tile1, _ = feature_extractor.preprocess_image(
            None,
            target_size=tile1.shape[:2],
            image_array=tile1,
            fast_resize=fast_resize
        )
        tensor2, processed_tile2, _ = feature_extractor.preprocess_image(
            None,
            target_size=tile2.shape[:2],
            image_array=tile2,
            fast_resize=fast_resize
        )

        features1 = feature_extractor.extract_features(tensor1)
        features2 = feature_extractor.extract_features(tensor2)
        similarity_map = feature_extractor.compute_similarity(features1, features2)
        change_mask, difference_map = detector.detect_changes(similarity_map)
        change_mask_resized = detector.upsample_mask(
            change_mask,
            processed_tile1.shape[:2]
        )

        import cv2
        difference_map_resized = cv2.resize(
            difference_map,
            (processed_tile1.shape[1], processed_tile1.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

        change_mask_resized = change_mask_resized[:win_height, :win_width]
        difference_map_resized = difference_map_resized[:win_height, :win_width]
        valid_mask_trimmed = valid_mask[:win_height, :win_width]

        local_mask = np.zeros((win_height, win_width), dtype=bool)
        local_diff = np.zeros((win_height, win_width), dtype=np.float32)
        local_mask[:win_height, :win_width] = change_mask_resized & valid_mask_trimmed
        local_diff[:win_height, :win_width] = difference_map_resized * valid_mask_trimmed.astype(np.float32)

        del tensor1, tensor2, features1, features2, similarity_map, change_mask, difference_map
        if feature_extractor.device == 'cuda':
            torch.cuda.empty_cache()
        return row, col, win_height, win_width, local_mask, local_diff

    tasks = [(r, c) for r in range(0, height, tile_size)
             for c in range(0, width, tile_size)]

    for idx, (row, col) in enumerate(tasks, start=1):
        if show_progress:
            print(f"[单图] 处理瓦片 {idx}/{len(tasks)} - Window(row={row}, col={col})")
        _, _, win_h, win_w, loc_mask, loc_diff = process_tile(row, col)
        global_mask[row:row + win_h, col:col + win_w] |= loc_mask[:win_h, :win_w]
        global_difference[row:row + win_h, col:col + win_w] = np.where(
            loc_mask[:win_h, :win_w],
            loc_diff[:win_h, :win_w],
            global_difference[row:row + win_h, col:col + win_w]
        )

    return global_mask, global_difference


def mosaic_small_tiffs(big_tiff_path: str, small_tiff_paths: list[str], output_path: str):
    """
    将小TIFF拼接到与大TIFF同尺寸与坐标的栅格上。
    Args:
        big_tiff_path: 大TIFF路径
        small_tiff_paths: 小TIFF列表
        output_path: 输出拼接结果路径
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    if len(small_tiff_paths) == 0:
        raise ValueError("未提供任何小TIFF文件用于拼接")

    if os.path.exists(output_path):
        os.remove(output_path)

    with rasterio.open(big_tiff_path) as big_src:
        big_profile = big_src.profile.copy()
        if big_profile.get('count', 0) < 3:
            raise ValueError("大TIFF缺少足够的波段（至少需要3个波段用于RGB拼接）")
        big_profile.update(
            driver='GTiff',
            count=3,
            compress='lzw',
            tiled=True,
            blockxsize=512,
            blockysize=512,
            dtype=big_src.dtypes[0]
        )
        with rasterio.open(output_path, 'w', **big_profile) as dst:
            pass  # 创建文件

    with rasterio.open(output_path, 'r+') as dst:
        for idx, small_path in enumerate(small_tiff_paths, start=1):
            print(f"[拼接] 处理小TIFF {idx}/{len(small_tiff_paths)}: {os.path.basename(small_path)}")
            with rasterio.open(small_path) as src:
                band_count = min(3, src.count, dst.count)
                for band_idx in range(1, band_count + 1):
                    reproject(
                        source=rasterio.band(src, band_idx),
                        destination=rasterio.band(dst, band_idx),
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst.transform,
                        dst_crs=dst.crs,
                        resampling=Resampling.nearest,
                        dst_nodata=0,
                        init_dest_nodata=False
                    )
    print(f"[拼接] 完成拼接，输出: {output_path}")


def process_large_tiff_with_tiles(args,
                                  big_tiff_path: str,
                                  mosaic_path: str,
                                  output_dir: str,
                                  yolo_classifier=None,
                                  classes=None):
    """
    对大TIFF与拼接后的TIFF进行分块变化检测，避免显存不足。
    注意：yolo_classifier 参数保留用于向后兼容，但实际使用SAM3进行分类
    """
    """
    对大TIFF与拼接后的TIFF进行分块变化检测，避免显存不足。
    """
    import rasterio
    from rasterio.windows import Window

    # 批量模式：直接加载DINO模型进行变化检测（不进行ROI预筛选）
    with rasterio.open(big_tiff_path) as big_ds, rasterio.open(mosaic_path) as new_ds:
        if big_ds.crs is None or new_ds.crs is None:
            raise ValueError("大TIFF或拼接TIFF缺少CRS信息，无法进行地理分析")
        if big_ds.crs != new_ds.crs:
            raise ValueError("大TIFF与拼接TIFF的CRS不一致，请检查数据")

        height, width = big_ds.height, big_ds.width
        print(f"[分块检测] 图像尺寸: {width}x{height}")
    
    # 加载DINO模型进行变化检测
    print("\n[模型加载] 开始加载DINOv2预训练模型...")
    feature_extractor = DINOv2FeatureExtractor(model_name='dinov2_vits14',
                                               device=args.device)
    detector = ChangeDetector(threshold=args.threshold,
                              min_area=args.min_area,
                              smooth_sigma=args.smooth,
                              cluster_distance=args.cluster_distance,
                              filter_deformation=getattr(args, 'filter_deformation', True),
                              edge_margin_ratio=getattr(args, 'edge_margin_ratio', 0.05))

    tile_size = max(feature_extractor.patch_size,
                    (args.tile_size // feature_extractor.patch_size) * feature_extractor.patch_size)
    print(f"[分块检测] tile_size={tile_size}")

    # 重新打开文件进行分块变化检测
    with rasterio.open(big_tiff_path) as big_ds, rasterio.open(mosaic_path) as new_ds:
        if big_ds.crs is None or new_ds.crs is None:
            raise ValueError("大TIFF或拼接TIFF缺少CRS信息，无法进行地理分析")
        if big_ds.crs != new_ds.crs:
            raise ValueError("大TIFF与拼接TIFF的CRS不一致，请检查数据")

        height, width = big_ds.height, big_ds.width
        global_mask = np.zeros((height, width), dtype=bool)
        global_difference = np.zeros((height, width), dtype=np.float32)

        rows = list(range(0, height, tile_size))
        cols = list(range(0, width, tile_size))
        total_tiles = len(rows) * len(cols)
        tile_index = 0

        # 分块改为串行处理，避免线程池偶发任务丢失导致程序中断

        def process_tile(row: int, col: int, win_height: int, win_width: int):
            local_mask = np.zeros((win_height, win_width), dtype=bool)
            local_diff = np.zeros((win_height, win_width), dtype=np.float32)

            base_tile = big_ds.read(indexes=list(range(1, min(3, big_ds.count) + 1)),
                                    window=Window(col_off=col, row_off=row, width=win_width, height=win_height))
            new_tile = new_ds.read(indexes=list(range(1, min(3, new_ds.count) + 1)),
                                   window=Window(col_off=col, row_off=row, width=win_width, height=win_height))

            base_tile = np.transpose(base_tile, (1, 2, 0))
            new_tile = np.transpose(new_tile, (1, 2, 0))

            base_tile = ensure_uint8_image(base_tile)
            new_tile = ensure_uint8_image(new_tile)

            # 黑色区域过滤：同时检查前后图像，避免背景误检
            brightness_thresh = 8  # 亮度阈值，可视需要调整
            valid_mask = (
                (base_tile.mean(axis=2) > brightness_thresh) &
                (new_tile.mean(axis=2) > brightness_thresh)
            )
            if not np.any(valid_mask):
                return row, col, win_height, win_width, local_mask, local_diff

            tile_h, tile_w = base_tile.shape[:2]
            patch = feature_extractor.patch_size
            target_h = ((tile_h + patch - 1) // patch) * patch
            target_w = ((tile_w + patch - 1) // patch) * patch
            pad_h = target_h - tile_h
            pad_w = target_w - tile_w

            if pad_h or pad_w:
                base_padded = np.pad(base_tile,
                                     ((0, pad_h), (0, pad_w), (0, 0)),
                                     mode='constant',
                                     constant_values=0)
                new_padded = np.pad(new_tile,
                                    ((0, pad_h), (0, pad_w), (0, 0)),
                                    mode='constant',
                                    constant_values=0)
                valid_mask = np.pad(valid_mask,
                                    ((0, pad_h), (0, pad_w)),
                                    mode='constant',
                                    constant_values=False)
            else:
                base_padded = base_tile
                new_padded = new_tile

            tensor1, processed_img1, _ = feature_extractor.preprocess_image(
                None,
                target_size=base_padded.shape[:2],
                image_array=base_padded,
                fast_resize=args.fast_resize
            )
            tensor2, processed_img2, _ = feature_extractor.preprocess_image(
                None,
                target_size=new_padded.shape[:2],
                image_array=new_padded,
                fast_resize=args.fast_resize
            )

            features1 = feature_extractor.extract_features(tensor1)
            features2 = feature_extractor.extract_features(tensor2)
            similarity_map = feature_extractor.compute_similarity(features1, features2)
            change_mask, difference_map = detector.detect_changes(similarity_map)
            
            # 批量模式：不进行ROI筛选，直接使用所有变化区域
            change_mask_resized = detector.upsample_mask(
                change_mask,
                processed_img1.shape[:2]
            )

            import cv2
            difference_map_resized = cv2.resize(
                difference_map,
                (processed_img1.shape[1], processed_img1.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )

            if pad_h or pad_w:
                change_mask_resized = change_mask_resized[:tile_h, :tile_w]
                difference_map_resized = difference_map_resized[:tile_h, :tile_w]
                valid_mask = valid_mask[:tile_h, :tile_w]
            else:
                valid_mask = valid_mask[:tile_h, :tile_w]

            local_mask[:tile_h, :tile_w] = change_mask_resized & valid_mask
            local_diff[:tile_h, :tile_w] = difference_map_resized * valid_mask.astype(np.float32)

            del tensor1, tensor2, features1, features2, similarity_map, change_mask, difference_map
            if feature_extractor.device == 'cuda':
                torch.cuda.empty_cache()

            return row, col, tile_h, tile_w, local_mask, local_diff
        
        for row in rows:
            for col in cols:
                tile_index += 1
                win_height = min(tile_size, height - row)
                win_width = min(tile_size, width - col)
                print(f"[分块检测] 处理瓦片 {tile_index}/{total_tiles} - Window(row={row}, col={col}, h={win_height}, w={win_width})")
                _, _, tile_h, tile_w, local_mask, local_diff = process_tile(row, col, win_height, win_width)
                global_mask[row:row + tile_h, col:col + tile_w] = local_mask[:tile_h, :tile_w]
                global_difference[row:row + tile_h, col:col + tile_w] = local_diff[:tile_h, :tile_w]

        print("[调试] 所有瓦片处理完成，开始分析变化区域...")
        change_info = detector.analyze_changes(
            global_mask,
            (height, width),
            geo_transform=big_ds.transform,
            geo_crs=big_ds.crs
        )
        change_info = detector.classify_regions(change_info)
        print(f"[调试] 分析完成，检测到 {change_info['num_regions']} 个变化区域")

        # 生成可视化和报告
        print("[调试] 开始生成可视化与报告...")
        big_image_full = ensure_uint8_image(
            np.transpose(
                big_ds.read(indexes=list(range(1, min(3, big_ds.count) + 1))),
                (1, 2, 0)
            )
        )
        mosaic_image_full = ensure_uint8_image(
            np.transpose(
                new_ds.read(indexes=list(range(1, min(3, new_ds.count) + 1))),
                (1, 2, 0)
            )
        )

        # 使用SAM3文本提示进行分类（替代YOLO）
        if getattr(args, 'use_sam3', False) and change_info['num_regions'] > 0:
            print("[SAM3] 开始对检测区域进行语义分类（使用文本提示）...")
            
            # 在加载SAM3之前，彻底清理显存
            if torch and torch.cuda.is_available():
                print("[显存管理] 释放DINOv2模型以腾出显存...")
                # 释放feature_extractor模型
                if 'feature_extractor' in locals():
                    del feature_extractor
                # 强制垃圾回收
                import gc
                gc.collect()
                # 清理CUDA缓存
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                
                # 显示清理后的显存状态
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                free = total - reserved
                print(f"[显存管理] 清理后显存: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB, 可用={free:.2f}GB")
                
                # 优先使用GPU，只有在用户明确指定CPU时才使用CPU
                if free < 2.0:
                    print(f"[SAM3] 警告: 可用显存不足2GB ({free:.2f}GB)")
                    print("[SAM3] 将尝试在GPU上运行，如果失败请使用 --device cpu")
                sam3_device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                # 没有GPU可用，使用CPU
                sam3_device = args.device if args.device else 'cpu'
            
            try:
                sam3_processor = init_sam3(
                    sam3_code_path=getattr(args, 'sam3_code_path', None),
                    sam3_weights_path=getattr(args, 'sam3_weights_path', None),
                    device=sam3_device,
                    use_fp16=getattr(args, 'sam3_fp16', False),
                    use_cpu_offload=getattr(args, 'sam3_cpu_offload', False)
                )
                if sam3_processor is not None:
                    # 使用SAM3文本提示进行分类
                    if classes is None:
                        classes = [x.strip() for x in getattr(args, 'yolo_classes', 'road,bridge,building').split(',') if x.strip()]
                    
                    change_info['regions'] = classify_regions_with_sam3(
                        sam3_processor,
                        mosaic_image_full,
                        change_info['regions'],
                        classes=classes,
                        vocab=SAM3_PROMPT_VOCAB,
                        verbose=True
                    )
                    
                    # 统计类别数量
                    category_counts = {cls: 0 for cls in classes}
                    category_counts.update({'other': 0})
                    for region in change_info['regions']:
                        cat = region.get('category', 'other')
                        if cat not in category_counts:
                            category_counts['other'] = category_counts.get('other', 0) + 1
                        else:
                            category_counts[cat] += 1
                    change_info['category_counts'] = category_counts
                    print("[SAM3] 语义分类完成")
                else:
                    print("[SAM3] 初始化失败，跳过语义分类")
            except Exception as e:
                print(f"[SAM3] 语义分类失败: {e}")
                import traceback
                traceback.print_exc()
        
        # 可选：使用 SAM3 进行精细分割（在变化区域内分割地物）
        if getattr(args, 'use_sam3', False) and change_info['num_regions'] > 0:
            print("[SAM3] 开始对变化区域进行精细分割...")
            try:
                # 如果SAM3还未初始化，重新初始化
                if 'sam3_processor' not in locals() or sam3_processor is None:
                    sam3_device = args.device if args.device else ('cuda' if torch and torch.cuda.is_available() else 'cpu')
                    sam3_processor = init_sam3(
                        sam3_code_path=getattr(args, 'sam3_code_path', None),
                        sam3_weights_path=getattr(args, 'sam3_weights_path', None),
                        device=sam3_device,
                        use_fp16=getattr(args, 'sam3_fp16', False),
                        use_cpu_offload=getattr(args, 'sam3_cpu_offload', False)
                    )
                
                if sam3_processor is not None:
                    # 获取目标类别（优先使用yolo_classes，如果没有则使用sam3_roi_classes）
                    target_classes = None
                    if hasattr(args, 'yolo_classes') and args.yolo_classes:
                        target_classes = [x.strip() for x in args.yolo_classes.split(',') if x.strip()]
                    elif hasattr(args, 'sam3_roi_classes') and args.sam3_roi_classes:
                        target_classes = [x.strip() for x in args.sam3_roi_classes.split(',') if x.strip()]
                    
                    change_info['regions'] = refine_regions_with_sam3(
                        sam3_processor, 
                        mosaic_image_full, 
                        change_info['regions'],
                        verbose=True,
                        target_classes=target_classes  # 只处理参数中提供的类别，过滤others
                    )
                    print("[SAM3] 精细分割完成")
                else:
                    print("[SAM3] 初始化失败，跳过精细分割")
            except Exception as e:
                print(f"[SAM3] 精细分割失败: {e}")
                import traceback
                traceback.print_exc()

        # 对于大图，如果检测到0个变化区域，可以跳过热图生成以节省内存
        heatmap = None
        if change_info['num_regions'] > 0 or height * width < 100000000:  # 小于1亿像素才生成热图
            try:
                heatmap = detector.compute_change_heatmap(
                    global_difference,
                    target_shape=(height, width)
                )
            except MemoryError:
                print("[警告] 内存不足，跳过热图生成（图像过大）")
                heatmap = None
        else:
            print("[提示] 未检测到变化区域且图像过大，跳过热图生成以节省内存")

        visualizer = ChangeVisualizer(output_dir=output_dir)
        
        # 如果跳过可视化，只保存必要的数据文件
        if getattr(args, 'skip_visualization', False):
            print("[提示] 跳过可视化步骤以节省显存")
            visualizer.save_semantic_report(change_info)
            visualizer.print_statistics(change_info)
        else:
            try:
                if heatmap is not None:
                    visualizer.create_comparison_plot(
                        big_image_full,
                        mosaic_image_full,
                        heatmap,
                        global_mask,
                        change_info
                    )
                else:
                    # 如果没有热图，创建一个简单的对比图
                    print("[提示] 生成简化对比图（无热图）")
                    visualizer.create_comparison_plot(
                        big_image_full,
                        mosaic_image_full,
                        None,  # 无热图
                        global_mask,
                        change_info
                    )
                visualizer.save_semantic_report(change_info)
                visualizer.create_detailed_report(
                    big_image_full,
                    mosaic_image_full,
                    change_info,
                    filename='detailed_report.png'
                )
                visualizer.print_statistics(change_info)
                visualizer.create_semantic_overlay(
                    mosaic_image_full,
                    global_mask,
                    change_info,
                    filename='enhanced_comparison.png'
                )
            except Exception as viz_err:
                print(f"[警告] 生成可视化时出错: {viz_err}")
                print("[提示] 建议使用 --skip_visualization 参数跳过可视化以节省显存")
                import traceback
                traceback.print_exc()

        visualizer.save_mask(global_mask, 'big_tiff_change_mask.png')

        import json
        summary_path = os.path.join(output_dir, 'big_tiff_change_info.json')
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(change_info, f, indent=2, ensure_ascii=False)
        print(f"[结果] 变化信息已保存到: {summary_path}")

        # 保存检测区域裁剪图像
        crops_dir = os.path.join(output_dir, 'change_crops')
        if change_info['num_regions'] > 0:
            os.makedirs(crops_dir, exist_ok=True)
            for idx, region in enumerate(change_info['regions'], start=1):
                min_row, min_col, max_row, max_col = region['bbox']
                crop = mosaic_image_full[min_row:max_row, min_col:max_col]
                crop_path = os.path.join(crops_dir, f"region_{idx:03d}_{region.get('category','other')}.png")
                import cv2
                cv2.imwrite(crop_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            print(f"[结果] 变化区域裁剪已保存到: {crops_dir}")

        print("[调试] 分块模式全部完成，返回结果")
        return change_info


def process_single_pair(args, image1_path, image2_path, output_dir, geo_transform=None, geo_crs=None, return_results=False, skip_visualization=False, feature_extractor=None, clip_classifier=None):
    # 处理单对图像的变化检测
    
    # 映射模型名称
    model_map = {
        'small': 'dinov2_vits14',
        'base': 'dinov2_vitb14',
        'large': 'dinov2_vitl14',
        'giant': 'dinov2_vitg14'
    }
    model_name = model_map[args.model]
    
    # 初始化模块（如果未提供则创建）
    verbose = not skip_visualization  # 批量模式时减少输出
    if verbose:
        print("\n" + "-"*70)
        print("步骤 1/4: 数据准备")
        print("-"*70)
    if feature_extractor is None:
        if verbose:
            print("\n" + "-"*70)
            print("步骤 1/5: 初始化模型")
            print("-"*70)
        
        start_time = time.time()
        feature_extractor = DINOv2FeatureExtractor(model_name=model_name,
                                                   device=args.device)
        if verbose:
            print(f"模型初始化完成 (耗时: {time.time() - start_time:.2f}秒)")
    # else:
    #     if verbose:
    #         print("\n" + "-"*70)
    #         print("步骤 1/5: 使用已加载的模型")
    #         print("-"*70)
    
    # 处理地理坐标（如果是TIFF文件）
    image1_geo_info = None
    image2_geo_info = None
    final_geo_transform = geo_transform
    final_geo_crs = geo_crs
    processed_img1 = None
    original_img1 = None
    crop_offset = None  # 记录裁剪偏移量，用于后续空间聚类
    detector = ChangeDetector(threshold=args.threshold,
                              min_area=args.min_area,
                              smooth_sigma=args.smooth,
                              cluster_distance=args.cluster_distance,
                              filter_deformation=getattr(args, 'filter_deformation', True),
                              edge_margin_ratio=getattr(args, 'edge_margin_ratio', 0.05))
    
    if args.use_geo or args.big_tiff:
        if not HAS_GEO:
            print("错误: 需要安装 rasterio 来处理地理坐标")
            print("运行: pip install rasterio")
            sys.exit(1)
        
        geo_processor = GeoTIFFProcessor()
        
        # 读取小TIFF（新图）的地理信息
        if image2_path.lower().endswith(('.tif', '.tiff')):
            if verbose:
                print("\n检测到TIFF文件，读取地理坐标信息...")
            try:
                image2_geo_info = geo_processor.read_tiff_with_geo(image2_path)
                final_geo_crs = image2_geo_info['crs']
                
                if image2_geo_info['crs'] is None:
                    raise ValueError(
                        f"小TIFF文件缺少地理坐标信息（CRS）: {os.path.basename(image2_path)}\n"
                        f"该文件可能不是GeoTIFF格式。\n"
                        f"提示: 需要使用GeoTIFF格式的文件，或确保文件包含地理坐标信息"
                    )
                
                print(f"图像2坐标系: {final_geo_crs}")
                print(f"图像2边界: {image2_geo_info['bounds']}")
            except ValueError as e:
                if "CRS" in str(e) or "地理坐标" in str(e):
                    raise ValueError(
                        f"处理图像2 ({os.path.basename(image2_path)}) 时出错:\n{e}"
                    )
                raise
        
        # 如果提供了大TIFF，根据小TIFF范围裁剪
        if args.big_tiff and args.big_tiff.lower().endswith(('.tif', '.tiff')):
            print(f"\n根据小TIFF范围裁剪大TIFF: {args.big_tiff}")
            
            # 确保小TIFF有CRS信息
            if image2_geo_info is None or image2_geo_info.get('crs') is None:
                raise ValueError(
                    f"小TIFF文件 ({os.path.basename(image2_path)}) 缺少地理坐标信息（CRS），\n"
                    f"无法进行地理坐标裁剪。\n"
                    f"请确保小TIFF文件是GeoTIFF格式，包含有效的CRS信息"
                )
            
            try:
                image1_geo_info = geo_processor.crop_big_tiff_by_small_tiff_bounds(
                    args.big_tiff, image2_geo_info
                )
            except ValueError as e:
                if "CRS" in str(e) or "地理坐标" in str(e):
                    raise ValueError(
                        f"地理坐标错误: {e}\n"
                        f"请确保所有TIFF文件都是GeoTIFF格式，包含有效的CRS信息"
                    )
                raise
            final_geo_transform = image1_geo_info['transform']
            final_geo_crs = image1_geo_info['crs']
            crop_offset = image1_geo_info.get('crop_offset')  # 保存裁剪偏移量
            print(f"裁剪后坐标系: {final_geo_crs}")
            print(f"裁剪后边界: {image1_geo_info['bounds']}")
            # 使用裁剪后的图像
            processed_img1 = image1_geo_info['image']
            original_img1 = image1_geo_info['image']
        elif image1_path and image1_path.lower().endswith(('.tif', '.tiff')):
            # 图像1也是TIFF，读取地理信息
            image1_geo_info = geo_processor.read_tiff_with_geo(image1_path)
            final_geo_transform = image1_geo_info['transform']
            final_geo_crs = image1_geo_info['crs']
    
    # 提取特征（优化：使用批量提取加速）
    verbose = not skip_visualization  # 批量模式时减少输出
    if verbose:
        print("\n" + "-"*70)
        print("步骤 2/5: 提取图像特征")
        print("-"*70)
    
    # 预处理两张图像
    start_time = time.time()
    
    if image1_geo_info is not None:
        _, processed_img1, _ = feature_extractor.preprocess_image(
            None,
            target_size=None,
            image_array=image1_geo_info['image'],
            max_size=tuple(args.max_size) if args.max_size else None,
            fast_resize=args.fast_resize
        )
    else:
        _, processed_img1, _ = feature_extractor.preprocess_image(
            image1_path,
            target_size=None,
            max_size=tuple(args.max_size) if args.max_size else None,
            fast_resize=args.fast_resize
        )
    processed_img1 = ensure_uint8_image(processed_img1)
    
    if verbose:
        print(f"[单图] 图像1准备完成: {image1_path if image1_path else '（从大TIFF裁剪）'} - 尺寸: {processed_img1.shape[1]}x{processed_img1.shape[0]}")
    
    # 处理图像2，确保尺寸一致
    if image2_geo_info is not None:
        _, processed_img2, _ = feature_extractor.preprocess_image(
            None,
            target_size=processed_img1.shape[:2],
            image_array=image2_geo_info['image'],
            max_size=tuple(args.max_size) if args.max_size else None,
            fast_resize=args.fast_resize
        )
    else:
        _, processed_img2, _ = feature_extractor.preprocess_image(
            image2_path,
            target_size=processed_img1.shape[:2],
            max_size=tuple(args.max_size) if args.max_size else None,
            fast_resize=args.fast_resize
        )
    processed_img2 = ensure_uint8_image(processed_img2)
    
    if verbose:
        print(f"[单图] 图像2准备完成: {image2_path} - 尺寸: {processed_img2.shape[1]}x{processed_img2.shape[0]}")
        print("\n" + "-"*70)
        print("步骤 2/4: 分块变化检测")
        print("-"*70)
    
    # SAM3预筛选ROI区域（如果启用）- 在变化检测之前进行
    roi_mask = None
    if getattr(args, 'use_sam3_roi', False) and getattr(args, 'use_sam3', False):
        if verbose:
            print("\n" + "-"*70)
            print("步骤 1.5/5: SAM3 ROI预筛选")
            print("-"*70)
            print("[SAM3预筛选] 开始使用SAM3查找ROI区域...")
        try:
            # 初始化SAM3
            sam3_roi_classes = [x.strip() for x in getattr(args, 'sam3_roi_classes', 'road,bridge,building').split(',') if x.strip()]
            sam3_device = args.device if args.device else ('cuda' if torch and torch.cuda.is_available() else 'cpu')
            sam3_processor = init_sam3(
                sam3_code_path=getattr(args, 'sam3_code_path', None),
                sam3_weights_path=getattr(args, 'sam3_weights_path', None),
                device=sam3_device,
                use_fp16=getattr(args, 'sam3_fp16', False),
                use_cpu_offload=getattr(args, 'sam3_cpu_offload', False)
            )
            
            if sam3_processor is not None:
                # 在两张图上分别查找ROI，然后取并集
                sam3_roi_max_size = getattr(args, 'sam3_roi_max_size', 1024)
                roi_mask1, roi_info1 = find_roi_with_sam3(
                    sam3_processor, processed_img1, 
                    target_classes=sam3_roi_classes,
                    vocab=SAM3_PROMPT_VOCAB,
                    verbose=verbose,
                    max_size=sam3_roi_max_size
                )
                roi_mask2, roi_info2 = find_roi_with_sam3(
                    sam3_processor, processed_img2,
                    target_classes=sam3_roi_classes,
                    vocab=SAM3_PROMPT_VOCAB,
                    verbose=verbose,
                    max_size=sam3_roi_max_size
                )
                
                # 取并集（两张图中任一有ROI的区域都保留）
                if roi_mask1 is not None and roi_mask2 is not None:
                    roi_mask = roi_mask1 | roi_mask2
                    h, w = processed_img1.shape[:2]
                    if verbose:
                        print(f"[SAM3预筛选] ROI区域合并完成: {roi_mask.sum()} 像素 ({roi_mask.sum()/(h*w)*100:.2f}%)")
                elif roi_mask1 is not None:
                    roi_mask = roi_mask1
                    h, w = processed_img1.shape[:2]
                    if verbose:
                        print(f"[SAM3预筛选] 使用图1的ROI: {roi_mask.sum()} 像素 ({roi_mask.sum()/(h*w)*100:.2f}%)")
                elif roi_mask2 is not None:
                    roi_mask = roi_mask2
                    h, w = processed_img1.shape[:2]
                    if verbose:
                        print(f"[SAM3预筛选] 使用图2的ROI: {roi_mask.sum()} 像素 ({roi_mask.sum()/(h*w)*100:.2f}%)")
                else:
                    if verbose:
                        print("[SAM3预筛选] 未找到ROI区域，将在全图进行变化检测")
            else:
                if verbose:
                    print("[SAM3预筛选] SAM3初始化失败，将在全图进行变化检测")
        except Exception as e:
            if verbose:
                print(f"[SAM3预筛选] 错误: {e}")
                import traceback
                traceback.print_exc()
                print("[SAM3预筛选] 将在全图进行变化检测")
    
    # 批量提取特征（同时处理两张图像，GPU利用率更高）
    # 尝试使用GPU，没有则使用CPU
    device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    feature_extractor.device = device
    if verbose:
        print(f"[单图] 使用设备: {feature_extractor.device}")

    # 瓦片检测支持并发（如果启用了ROI预筛选，将在检测函数内部使用roi_mask）
    global_mask, global_difference = detect_changes_with_tiles(
        feature_extractor,
        detector,
        processed_img1,
        processed_img2,
        args.tile_size,
        args.fast_resize,
        brightness_thresh=8,
        num_workers=max(1, args.num_workers or 2),
        show_progress=verbose,
        roi_mask=roi_mask  # 传入ROI掩码，限制检测区域
    )

    if verbose:
        print("\n" + "-"*70)
        print("步骤 3/4: 变化区域分析")
        print("-"*70)

    if image2_geo_info is not None and final_geo_transform is None:
        final_geo_transform = image2_geo_info['transform']
        final_geo_crs = image2_geo_info['crs']
    
    # 分析变化（传入地理坐标信息）
    change_info = detector.analyze_changes(
        global_mask,
        processed_img1.shape[:2],
        geo_transform=final_geo_transform,
        geo_crs=final_geo_crs
    )

    # 语义分类（道路/桥梁/建筑/其他） - 先用启发式
    change_info = detector.classify_regions(change_info)

    if verbose:
        print("\n" + "-"*70)
        print("步骤 4/4: SAM3语义分类与可视化")
        print("-"*70)

    # 使用 SAM3 文本提示进行语义分类（替代YOLO）
    if getattr(args, 'use_sam3', False) and change_info['num_regions'] > 0:
        try:
            if verbose:
                print("[SAM3] 开始对检测区域进行语义分类（使用文本提示）...")
            
            # 在加载SAM3之前，彻底清理显存
            if torch and torch.cuda.is_available():
                if verbose:
                    print("[显存管理] 释放DINOv2模型以腾出显存...")
                # 释放feature_extractor模型
                if 'feature_extractor' in locals():
                    del feature_extractor
                # 强制垃圾回收
                import gc
                gc.collect()
                # 清理CUDA缓存
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                
                # 显示清理后的显存状态
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                free = total - reserved
                if verbose:
                    print(f"[显存管理] 清理后显存: 已分配={allocated:.2f}GB, 已保留={reserved:.2f}GB, 可用={free:.2f}GB")
                
                # 优先使用GPU，只有在用户明确指定CPU时才使用CPU
                if free < 2.0:
                    if verbose:
                        print(f"[SAM3] 警告: 可用显存不足2GB ({free:.2f}GB)")
                        print("[SAM3] 将尝试在GPU上运行，如果失败请使用 --device cpu")
                sam3_device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                # 没有GPU可用，使用CPU
                sam3_device = args.device if args.device else 'cpu'
            
            # 确定SAM3使用的设备 - 优先使用GPU（如果前面已经确定，这里不再重复设置）
            # 注意：上面的逻辑已经确定了sam3_device，这里不需要再次设置
            # 但如果需要再次检查显存状态，可以在这里添加警告
            
            sam3_processor = init_sam3(
                sam3_code_path=getattr(args, 'sam3_code_path', None),
                sam3_weights_path=getattr(args, 'sam3_weights_path', None),
                device=sam3_device
            )
            if sam3_processor is not None:
                # 获取类别列表
                classes = [x.strip() for x in getattr(args, 'yolo_classes', 'road,bridge,building').split(',') if x.strip()]
                
                # 使用SAM3文本提示进行分类
                change_info['regions'] = classify_regions_with_sam3(
                    sam3_processor,
                    processed_img2,
                    change_info['regions'],
                    classes=classes,
                    vocab=SAM3_PROMPT_VOCAB,
                    verbose=verbose
                )
                
                # 重新统计类别数量
                category_counts = {cls: 0 for cls in classes}
                category_counts.update({'other': 0})
                for r in change_info['regions']:
                    cat = r.get('category', 'other')
                    if cat not in category_counts:
                        category_counts['other'] += 1
                    else:
                        category_counts[cat] += 1
                change_info['category_counts'] = category_counts
                
                if verbose:
                    print("[SAM3] 语义分类完成")
            else:
                if verbose:
                    print("[SAM3] 初始化失败，跳过语义分类")
        except Exception as e:
            if verbose:
                print(f"[SAM3] 语义分类失败: {e}")
                import traceback
                traceback.print_exc()
    
    # 可选：使用 SAM3 进行精细分割
    if getattr(args, 'use_sam3', False) and change_info['num_regions'] > 0:
        if verbose:
            print("\n" + "-"*70)
            print("步骤 4.5/5: SAM3精细分割")
            print("-"*70)
        try:
            # 确定SAM3使用的设备 - 优先使用GPU
            if torch and torch.cuda.is_available():
                # 检查可用显存
                allocated = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
                total = torch.cuda.get_device_properties(0).total_memory / 1024**3
                free = total - reserved
                if free < 2.0:
                    if verbose:
                        print(f"[SAM3] 警告: 可用显存不足2GB ({free:.2f}GB)")
                        print("[SAM3] 将尝试在GPU上运行，如果失败请使用 --device cpu")
                # 优先使用GPU，只有在用户明确指定CPU时才使用CPU
                sam3_device = args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
            else:
                # 没有GPU可用，使用CPU
                sam3_device = args.device if args.device else 'cpu'
            
            sam3_processor = init_sam3(
                sam3_code_path=getattr(args, 'sam3_code_path', None),
                sam3_weights_path=getattr(args, 'sam3_weights_path', None),
                device=sam3_device
            )
            if sam3_processor is not None:
                # 获取目标类别（优先使用yolo_classes，如果没有则使用sam3_roi_classes）
                target_classes = None
                if hasattr(args, 'yolo_classes') and args.yolo_classes:
                    target_classes = [x.strip() for x in args.yolo_classes.split(',') if x.strip()]
                elif hasattr(args, 'sam3_roi_classes') and args.sam3_roi_classes:
                    target_classes = [x.strip() for x in args.sam3_roi_classes.split(',') if x.strip()]
                
                change_info['regions'] = refine_regions_with_sam3(
                    sam3_processor, 
                    processed_img2, 
                    change_info['regions'],
                    verbose=verbose,
                    target_classes=target_classes  # 只处理参数中提供的类别，过滤others
                )
                if verbose:
                    print("[SAM3] 精细分割完成")
            else:
                if verbose:
                    print("[SAM3] 初始化失败，跳过精细分割")
        except Exception as e:
            if verbose:
                print(f"[SAM3] 精细分割失败: {e}")
                import traceback
                traceback.print_exc()
    
    # 可视化（批量处理时跳过）
    if not skip_visualization:
        print("\n" + "-"*70)
        print("步骤 5/5: 生成可视化结果")
        print("-"*70)
        
        visualizer = ChangeVisualizer(output_dir=output_dir)
        
        # 生成热图（仅用于对比图，不单独保存）
        heatmap = detector.compute_change_heatmap(global_difference,
                                                 target_shape=processed_img1.shape[:2])
        
        # 生成对比图
        visualizer.create_comparison_plot(processed_img1, processed_img2, 
                                         heatmap, global_mask, 
                                         change_info)

        # 保存语义变化报告
        visualizer.save_semantic_report(change_info)
        
        # 打印统计信息
        visualizer.print_statistics(change_info)
        
        print("="*70)
        print(f"处理完成! 结果已保存到: {output_dir}")
        print("="*70 + "\n")
    else:
        # 批量处理模式，只打印简要信息，不保存文件
        print(f"  [OK] 检测完成 - 变化区域: {change_info['num_regions']} 个, 变化率: {change_info['change_percentage']:.2f}%")
    
    # 如果需要在批量处理中使用，返回结果（只保留必要数据以减少内存）
    if return_results:
        result = {
            'change_mask': global_mask,
            'change_info': change_info,
            'image2_geo_info': image2_geo_info,
            'crop_offset': crop_offset,
            # 不返回大图像和difference_map以节省内存
            # 'difference_map': difference_map,
            # 'processed_img1': processed_img1,
            # 'processed_img2': processed_img2
        }
        
        return result
    
    return None


def main():
    # 主函数
    # 解析参数
    args = parse_args()
    
    # 验证输入
    validate_inputs(args)
    
    # 批量处理模式
    if args.batch_mode or args.small_tiff_dir:
        # 批量处理时自动启用快速插值以加速
        if not args.fast_resize:
            args.fast_resize = True
            print("[提示] 批量处理模式：已自动启用快速插值模式以提升速度")
        
        print("\n" + "="*70)
        print(" "*20 + "批量处理模式")
        print("="*70)
        
        # 确定小TIFF文件夹或文件路径
        if args.small_tiff_dir:
            small_tiff_path = args.small_tiff_dir
        elif args.image2:
            # 如果指定了 image2，使用 image2 路径（可能是文件或目录）
            small_tiff_path = args.image2
        else:
            print("错误: 批量模式需要指定 --small_tiff_dir 或 --image2")
            sys.exit(1)
        
        # 验证路径是否存在
        if not os.path.exists(small_tiff_path):
            print(f"错误: 路径不存在: {small_tiff_path}")
            sys.exit(1)
        
        # 查找所有TIFF文件（如果输入是文件，会返回该文件本身；如果是目录，查找其中的TIFF文件）
        tiff_files = find_tiff_files(small_tiff_path)
        
        if len(tiff_files) == 0:
            if os.path.isfile(small_tiff_path):
                print(f"错误: {small_tiff_path} 不是TIFF文件（应该是 .tif 或 .tiff 格式）")
            else:
                print(f"错误: 在路径 {small_tiff_path} 中未找到TIFF文件")
            sys.exit(1)
        
        print(f"\n找到 {len(tiff_files)} 个TIFF文件:")
        for i, f in enumerate(tiff_files, 1):
            print(f"  {i}. {os.path.basename(f)}")
        
        print(f"\n大TIFF底图: {args.big_tiff}")
        print(f"输出目录: {args.output}")
        print(f"将处理 {len(tiff_files)} 个文件\n")
        
        # 创建输出根目录
        os.makedirs(args.output, exist_ok=True)
        
        # 拼接小TIFF为大图
        mosaic_output_path = os.path.join(args.output, 'after_mosaic.tif')
        mosaic_small_tiffs(args.big_tiff, tiff_files, mosaic_output_path)

        # 获取类别列表（用于SAM3分类，不再使用YOLO）
        classes = [x.strip() for x in args.yolo_classes.split(',') if x.strip()]

        # 对大TIFF进行分块变化检测（使用SAM3文本提示进行分类，不再使用YOLO）
        change_info = process_large_tiff_with_tiles(
            args,
            args.big_tiff,
            mosaic_output_path,
            args.output,
            yolo_classifier=None,  # 不再使用YOLO
            classes=classes
        )

        print("\n" + "="*70)
        print("批量模式处理完成")
        print("="*70)
        print(f"变化区域数量: {change_info['num_regions']}")
        print(f"变化率: {change_info['change_percentage']:.2f}%")
        print(f"结果目录: {args.output}")
        print("="*70 + "\n")
        
        return
    
    # 单文件处理模式
    print("\n" + "="*70)
    print(" "*20 + "DINO v3 变化检测系统")
    print("="*70)
    
    # 显示配置
    print("\n配置信息:")
    print(f"  图像1: {args.image1}")
    print(f"  图像2: {args.image2}")
    print(f"  输出目录: {args.output}")
    print(f"  模型大小: {args.model}")
    print(f"  检测阈值: {args.threshold}")
    print(f"  最小区域面积: {args.min_area} 像素")
    print(f"  平滑参数: {args.smooth}")
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    # 处理单对图像
    process_single_pair(args, args.image1, args.image2, args.output)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

