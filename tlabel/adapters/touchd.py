"""
ToucHD适配器 — 将AnyTouch2的ToucHD-Force数据转换为TLabelData

数据来源: AnyTouch 2 (ICLR 2026), GeWu-Lab + BAAI
数据格式: JSON元数据 + PNG触觉帧
层级: Tier 1 (Touch-Force Paired Data) — 含3D接触力标签

数据目录结构:
    ToucHD-Force/
    ├── all_data_direction.json    ← 元数据(含image_id, Fx, Fy, Fz, action)
    ├── obj{N}_speed{S}.zip       ← 压缩包(需先解压)
    ├── obj{N}_speed{S}/
    │   ├── digit/     image_{id}.png        ← 单路（实测）
    │   ├── gelsight/  image_{id}.png        ← 单路（实测）
    │   ├── duragel/   image_{id}.png        ← 单路（实测）
    │   ├── biotip/    image_{id}_l.png
    │   │              image_{id}_r.png      ← 双路，唯一带左右手后缀的传感器
    │   ├── gelsight/
    │   ├── duragel/
    │   └── dm/                   ← 双模态(无JSON映射，暂不支持)
    │   ├── *data.csv             ← 辅助CSV数据
    │   └── *tactile.csv

JSON结构:
    {
        "obj{N}_speed{S}": {
            "sensor_name": [
                [image_id, Fx, Fy, Fz, action_label],
                ...
            ]
        }
    }

传感器: digit, biotip, gelsight, duragel
力标签: 3D接触力 (Fx, Fy, Fz)，按传感器归一化
动作标签: press, slide等
图片命名: digit/gelsight/duragel 是 image_{id}.png；biotip 是 image_{id}_l.png / _r.png。
官方 data/downstream_dataset.py:280 拼的是 image_{id}.png（只覆盖单路三种），
biotip 的 _l/_r 由本 adapter 的 fallback 逻辑处理

引用:
    @inproceedings{fenganytouch2,
        title={AnyTouch 2: General Optical Tactile Representation Learning
               For Dynamic Tactile Perception},
        author={Feng, Ruoxuan and Zhou, Yuxuan and Mei, Siyu and
                Zhou, Dongzhan and Wang, Pengwei and Cui, Shaowei and
                Fang, Bin and Yao, Guocai and Hu, Di},
        booktitle={The Fourteenth International Conference on Learning Representations},
        year={2026}
    }
"""

import json
import math
import re

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Union

from tlabel.adapters.base import BaseAdapter
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# ── 传感器力归一化参数 (来自AnyTouch2源码) ──
MAX_FORCE_ABS_XYZ = {
    "digit": [5.25, 10.61, 14.14],
    "gelsight": [6.84, 9.87, 8.52],
    "duragel": [3.92, 3.64, 7.89],
    "biotip": [2.98, 3.91, 5.68],
}

SUPPORTED_SENSORS = ["digit", "biotip", "gelsight", "duragel"]

# 训练/测试物体划分 (来自AnyTouch2源码)
TRAIN_OBJ_IDS = [6, 41, 52, 53, 59, 69, 70]
TEST_OBJ_IDS = [18, 22, 61]


def _decode_image(image_path: str):
    """读取PNG触觉帧"""
    if not HAS_CV2:
        return None
    try:
        img = cv2.imread(image_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    except Exception:
        return None


def _get_background_from_dir(sensor_dir: Path, sample_size: int = 50,
                               hand: str = "r"):
    """从传感器目录采样计算背景"""
    if not sensor_dir.exists():
        return None
    # 图片命名按传感器分（2026-12-03 实测 obj006_speed1）：
    #   digit / gelsight / duragel → image_{id}.png（单路）
    #   biotip                     → image_{id}_l.png / image_{id}_r.png（双路）
    # AnyTouch2 官方 data/downstream_dataset.py:280 直接拼 image_{id}.png，
    # 只覆盖单路那三种。这里先按单路找，找不到再退回 _{hand} 后缀。
    png_files = sorted(sensor_dir.glob("image_*.png"))
    png_files = [
        p for p in png_files
        if not re.search(r"_(l|r)\.png$", p.name)
    ] or sorted(sensor_dir.glob(f"image_*_{hand}.png"))
    if not png_files:
        return None
    np.random.seed(42)
    sample_idx = np.random.choice(
        len(png_files), min(sample_size, len(png_files)), replace=False
    )
    sample_imgs = []
    for idx in sample_idx:
        img = _decode_image(str(png_files[idx]))
        if img is not None:
            sample_imgs.append(img.astype(np.float32))
    if not sample_imgs:
        return None
    return np.median(np.stack(sample_imgs, axis=0), axis=0)


def _bg_subtract(img, bg):
    """背景减除"""
    if bg is None:
        return img.astype(np.float32) if img is not None else None
    return img.astype(np.float32) - bg


def _compute_normal_field(diff_img):
    """计算法向场特征"""
    if diff_img is None or diff_img.size == 0:
        return 0.0, 0.0
    normal_mag = float(np.sqrt(np.mean(
        diff_img[:, :, 0]**2 + diff_img[:, :, 1]**2 + diff_img[:, :, 2]**2
    )))
    gray = np.mean(diff_img, axis=2)
    if gray.shape[0] > 2 and gray.shape[1] > 2:
        gy, gx = np.gradient(gray)
        grad_mag = np.sqrt(gx**2 + gy**2)
        normal_var = float(np.var(grad_mag))
    else:
        normal_var = 0.0
    return normal_mag, normal_var


def _compute_shear_field(diff_img):
    """计算剪切场特征"""
    if diff_img is None or diff_img.size == 0:
        return 0.0, 0.0
    if diff_img.shape[0] < 3 or diff_img.shape[1] < 3:
        return 0.0, 0.0
    r_ch = diff_img[:, :, 0]
    g_ch = diff_img[:, :, 1]
    r_gy, r_gx = np.gradient(r_ch)
    g_gy, g_gx = np.gradient(g_ch)
    shear_x = float(np.mean(np.abs(r_gx)))
    shear_y = float(np.mean(np.abs(g_gy)))
    shear_mag = np.sqrt(shear_x**2 + shear_y**2)
    shear_dir = float(np.degrees(np.arctan2(shear_y, shear_x)))
    return shear_mag, shear_dir


def _extract_tlabel_v2(diff_img, is_contact, prev_diff_img=None,
                        optical_flow_mag=0.0, optical_flow_dir=0.0,
                        temporal_deform_rate=0.0, contact_transition=0.0,
                        force_xyz=None, force_scale=None):
    """
    从背景减除后的图像提取TLabel v2 22维特征

    ToucHD特有: force_xyz和force_scale直接来自3D力传感器标注，
    可用于力相关维度的ground truth验证
    """
    empty = {k: 0.0 for k in [
        "contact", "deformation_magnitude", "force_magnitude", "force_peak",
        "force_direction", "slip_entropy", "slip_event", "texture_energy",
        "edge_density", "contact_area", "centroid_x",
        "normal_field_magnitude", "normal_field_variance",
        "shear_field_magnitude", "shear_field_direction",
        "delta_force_normal", "delta_force_shear", "friction_cone_ratio",
        "optical_flow_magnitude", "optical_flow_direction",
        "temporal_deformation_rate", "contact_transition",
    ]}

    if diff_img is None or diff_img.size == 0:
        if force_xyz is not None:
            fz = abs(force_xyz[2])
            empty["contact"] = 1.0 if fz > 0.01 else 0.0
            # 这里 force_xyz 已经是归一化值（load() 传的是 norm_force），
            # 不能再乘 scale —— 那会把归一化值抬成「假牛顿」，而下游
            # extract_schema 又只认牛顿。力相关的核心字段一律由
            # extract_schema 从 force_xyz_raw_N 取，这里只做接触判定。
            empty["force_magnitude"] = min(fz, 1.0)
        return empty

    gray = np.mean(diff_img, axis=2)

    contact = float(is_contact)
    deformation_mag = float(np.sqrt(np.mean(diff_img**2)))

    # 优先使用力传感器的ground truth
    if force_xyz is not None:
        fz = abs(force_xyz[2])
        # force_xyz 是归一化值，量级 0~1；这里只产出无量纲的「接触强度」，
        # 核心字段 force_magnitude / force_vector 由 extract_schema 从
        # force_xyz_raw_N 取牛顿真值。V2 在这里写了
        # `min(fz * scale[2] / max(scale[2], 1e-6), 1.0)` —— 分子分母同一个
        # scale，恒等于 min(fz, 1.0)，是一行什么都不做的代码。
        force_mag = min(fz, 1.0)
    else:
        # 无 3D 力真值时的回落值 —— 无量纲（图像强度 RMS），不是牛顿。
        # v3.0：extract_schema 不再拿它填 force_magnitude，只进 sensor_specific。
        force_mag = deformation_mag

    force_peak = float(np.max(np.abs(gray)))

    if gray.max() > gray.min():
        gy, gx = np.gradient(gray)
        weight = np.abs(gray)
        total_w = weight.sum()
        if total_w > 0:
            mean_gx = np.sum(gx * weight) / total_w
            mean_gy = np.sum(gy * weight) / total_w
            force_dir = float(np.degrees(np.arctan2(mean_gy, mean_gx)))
        else:
            force_dir = 0.0

        hist, _ = np.histogram(gray.ravel(), bins=32, density=True)
        hist += 1e-10
        slip_ent = float(-np.sum(hist * np.log(hist)))

        grad_angle = np.arctan2(gy, gx)
        angle_var = np.var(grad_angle)
        slip_ev = min(float(angle_var) / 100.0, 1.0)
    else:
        force_dir = 0.0
        slip_ent = 0.0
        slip_ev = 0.0

    texture_e = float(np.mean(gray**2))
    edges = np.abs(np.gradient(gray))
    edge_d = float(np.mean(edges > np.percentile(edges, 90))) if edges.max() > 0 else 0.0

    std_val = np.std(gray)
    threshold = std_val * 2 if std_val > 0 else 1
    contact_a = float(np.mean(np.abs(gray) > threshold))

    col_sums = np.sum(np.abs(gray), axis=0)
    centroid_x = float(np.average(np.arange(gray.shape[1]), weights=col_sums)) / gray.shape[1] if col_sums.sum() > 0 else 0.5
    # v3.0：y 分量。此前只算了 x，y 在出口处被硬编码成常数，二维位置退化成
    # 一维。图像有行维度，y 是能算的，只是模板里漏了。
    row_sums = np.sum(np.abs(gray), axis=1)
    centroid_y = float(np.average(np.arange(gray.shape[0]), weights=row_sums)) / gray.shape[0] if row_sums.sum() > 0 else 0.5

    nf_mag, nf_var = _compute_normal_field(diff_img)
    sf_mag, sf_dir = _compute_shear_field(diff_img)

    if prev_diff_img is not None:
        prev_gray = np.mean(prev_diff_img, axis=2)
        delta_fn = float(np.sqrt(np.mean((gray - prev_gray)**2)))
        prev_sf = _compute_shear_field(prev_diff_img)[0]
        delta_fs = abs(sf_mag - prev_sf)
    else:
        delta_fn = 0.0
        delta_fs = 0.0

    friction_ratio = sf_mag / nf_mag if nf_mag > 1e-6 else 0.0

    return {
        "contact": contact,
        "deformation_magnitude": round(deformation_mag, 4),
        "force_magnitude": round(force_mag, 4),
        "force_peak": round(force_peak, 4),
        "force_direction": round(force_dir, 2),
        "slip_entropy": round(slip_ent, 4),
        "slip_event": round(slip_ev, 4),
        "texture_energy": round(texture_e, 4),
        "edge_density": round(edge_d, 4),
        "contact_area": round(contact_a, 4),
        "centroid_x": round(centroid_x, 4),
        "centroid_y": round(centroid_y, 4),
        "normal_field_magnitude": round(nf_mag, 4),
        "normal_field_variance": round(nf_var, 4),
        "shear_field_magnitude": round(sf_mag, 4),
        "shear_field_direction": round(sf_dir, 2),
        "delta_force_normal": round(delta_fn, 4),
        "delta_force_shear": round(delta_fs, 4),
        "friction_cone_ratio": round(min(friction_ratio, 10.0), 4),
        "optical_flow_magnitude": round(optical_flow_mag, 4),
        "optical_flow_direction": round(optical_flow_dir, 2),
        "temporal_deformation_rate": round(temporal_deform_rate, 4),
        "contact_transition": round(contact_transition, 4),
    }


def _infer_phases(frames_info):
    """从接触状态推断操作阶段"""
    phases = []
    current = "idle"
    for fi in frames_info:
        ic, is_slip = fi["is_contact"], fi["is_slip"]
        if current == "idle":
            if ic:
                current = "initial_contact"
        elif current == "initial_contact":
            if is_slip:
                current = "slip"
            elif ic:
                current = "stable_contact"
        elif current == "stable_contact":
            if is_slip:
                current = "slip"
            elif not ic:
                current = "release"
        elif current == "slip":
            if not is_slip and ic:
                current = "stable_contact"
            elif not ic:
                current = "release"
        elif current == "release":
            if ic:
                current = "re_contact"
            else:
                current = "idle"
        elif current == "re_contact":
            if is_slip:
                current = "slip"
            elif ic:
                current = "stable_contact"
        phases.append(current)
    return phases


def _detect_slip_from_force(force_xyz, prev_force_xyz=None, threshold=0.3):
    """
    从3D力数据检测滑移事件

    ToucHD特有优势: 有真实Fx/Fy剪切力，可从力信号检测滑移
    简单启发式: 剪切力占比 > threshold × 法向力 → 滑移
    """
    if force_xyz is None:
        return False
    fz = abs(force_xyz[2])
    fxy = np.sqrt(force_xyz[0]**2 + force_xyz[1]**2)
    if fz < 1e-6:
        return fxy > 0.01
    return (fxy / fz) > threshold


class ToucHDAdapter(BaseAdapter):
    """
    ToucHD-Force → TLabelData

    将AnyTouch2的ToucHD Tier 1力数据转换为TLabel统一标注格式。
    支持4种传感器(digit/biotip/gelsight/duragel)，71个压头。

    用法:
        from tlabel.core.loader import load
        data = load("ToucHD-Force/", format="touchd", sensor="gelsight")
        data.review()

    高级用法:
        # 加载特定物体和传感器
        data = load("ToucHD-Force/", format="touchd",
                     sensor="digit", obj_id=6)

        # 选择左手或右手图像
        data = load("ToucHD-Force/", format="touchd",
                     sensor="digit", hand="l")

        # 加载所有传感器的所有物体
        data = load("ToucHD-Force/", format="touchd", sensor="all")
    """

    def detect_image_shape(self, file_path: Optional[str] = None):
        """检测ToucHD触觉图像形状

        从数据目录中读取第一张PNG图像确定形状。
        不同传感器分辨率可能不同，需从实际数据确认。

        已知典型分辨率:
          - digit: (120, 160, 3)
          - gelsight: (240, 320, 3)
          - biotip/duragel: 各有差异

        Returns:
            (height, width, channels) 或 None
        """
        if file_path is None:
            return None

        root = Path(file_path)
        if not root.exists():
            return None

        # 尝试查找JSON元数据
        json_path = root / "all_data_direction.json"
        if not json_path.exists():
            return None

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)

            # 遍历找到第一个有图像的传感器目录
            for obj_speed_name, obj_data in json_data.items():
                for sensor_name in SUPPORTED_SENSORS:
                    if sensor_name not in obj_data or not obj_data[sensor_name]:
                        continue
                    sensor_dir = root / obj_speed_name / sensor_name
                    if not sensor_dir.exists():
                        continue
                    # 找第一张PNG。命名按传感器分：单路 image_{id}.png，
                    # biotip 是 image_{id}_l/_r.png。先找单路，再退后缀。
                    pngs = [
                        q for q in sorted(sensor_dir.glob("image_*.png"))
                        if not re.search(r"_(l|r)\.png$", q.name)
                    ]
                    if not pngs:
                        pngs = sorted(sensor_dir.glob("image_*_r.png"))
                    if not pngs:
                        pngs = sorted(sensor_dir.glob("image_*_l.png"))
                    if pngs:
                        img = _decode_image(str(pngs[0]))
                        if img is not None:
                            return img.shape
        except Exception:
            pass

        return None

    # Compliance Level L3 — ToucHD-Force 提供腕部力传感器实测的 3D 力
    # (Fx, Fy, Fz)，单位牛顿，可直接填 force_vector，满足 L3 的字段要求。
    # 注意：等级是 capabilities + field_status 的函数（TL-10.2-4），必须
    # 固定取这个类属性，不得按帧改 —— V2 写成「有 force_vector 就 L3」，
    # 一旦某帧力缺失就掉到 L2，同一条 episode 里等级会跳。
    default_compliance_level: str = "L3"

    @property
    def name(self) -> str:
        return "touchd"

    @property
    def supported_extensions(self):
        return [".json"]

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        ToucHD-Force 提供腕部力传感器实测的 3D 力（Fx, Fy, Fz，牛顿），
        force_vector / force_magnitude 取牛顿真值。

        slip_velocity 声明 False：TL-5.7-1 要求 mm/s，而数据侧只有连续帧
        图像，能算出的光流幅值单位是「像素/帧」，缺传感器像素物理尺寸与
        帧率→接触面几何映射，换不成毫米。V2 曾把像素数当 mm/s 填进核心
        字段，已改为恒 None，光流移入 sensor_specific。
        """
        return {
            "contact": True,
            # v3.0：False。只有归一化坐标，转不了 mm（TL-5.2-2 / TL-5.2-7）
            "contact_centroid": False,
            "contact_region": False,
            # v3.0：法向分量（fz），来自 3D 力真值。不是 norm(force_vector)
            "force_magnitude": True,
            "force_vector": True,  # 传感器 3D 力 ground truth
            "torque_vector": False,
            "slip_event": True,
            # False：光流是像素/帧，换算不成 mm/s（TL-5.7-1）
            "slip_velocity": False,
            "manipulation_phase": True,
            "texture_class": False,
            # v3.0：False。deformation_magnitude 是图像强度 RMS（无量纲），
            # object_deformation 的单位是 mm
            "object_deformation": False,
            "temperature": False,
            "confidence": True,
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "type": "vision-based_tactile",
            "source": "ToucHD-Force (AnyTouch 2, ICLR 2026)",
            "manufacturers": [
                "Meta FAIR (DIGIT)",
                "GelSight Inc. (GelSight)",
                "Custom (DuraGel)",
                "Custom (BioTip)",
            ],
        }

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: 每一条都对应 `extract_schema` / `load` 里的真实代码路径，不是按规范
    #: 倒推的。写的时候遵循一个原则：**代码里怎么算的，就怎么写**——
    #: 改算法必须同步改这里，否则来源声明会变成一句过期的谎话。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        # contact 不是传感器直接输出的通道，是从归一化力信号的 z 分量
        # 按阈值判出来的（load() 里 `norm_force[2] > 0.01`）。
        # 阈值作用在归一化值上，不是牛顿——所以 input_refs 写的是归一化量，
        # 不是 force_vector。这两者数量级差一两个量级，写错会让复现者
        # 用错阈值。
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["force_xyz_normalized.z"],
            "method_id": "touchd_contact_fz_threshold",
            "method_params": {"threshold": 0.01, "input_scale": "normalized"},
        },
        # force_vector 直接取传感器 ground truth 的牛顿值（force_xyz_raw_N），
        # 没有二次推算，属于测量通道的直接输出（TL-9.3-3）。
        "force_vector": {
            "type": "direct_measurement",
            "sensor_or_channel_id": "touchd/force_xyz_raw_N",
        },
        # normal_force = fz，即从 force_vector 取 z 分量。取分量是确定性计算，
        # 所以是 derived 不是 direct。TL-5.3-2 禁止用模长，这里也写清楚是
        # 分量不是模长。
        "normal_force": {
            "type": "derived_measurement",
            "input_refs": ["force_vector"],
            "method_id": "normal_component_of_force_vector",
            "method_params": {"axis": "z", "abs": True},
            # TL-9.4-1：normal_force 非 null 必须声明法向基准。
            # sensor_surface_nominal 的含义是「法向 = 坐标系里
            # 声明为 nominal_surface_normal 的那个轴」，即下面
            # FRAMES_OF_REFERENCE 的 z 轴。校验器据此复算 |F·n| 与
            # normal_force 比对（TL-5.3-3），所以两边必须一致——
            # 坐标系 z 轴改名了，这里也要跟着改。
            "normal_reference": "sensor_surface_nominal",
        },
        # slip_event 由图像梯度角方差判定：slip_ev = min(var(atan2(gy,gx))/100, 1)，
        # 再 >0.5 转 bool。TL-5.6-1 强制它不能是 direct_measurement——
        # 滑移不是可直接观测的物理量，任何判定都是推断。
        "slip_event": {
            "type": "derived_measurement",
            "input_refs": ["diff_image"],
            "method_id": "touchd_slip_gradient_angle_variance",
            "method_params": {"divisor": 100.0, "bool_threshold": 0.5},
        },
    }

    #: 坐标系声明（V3 TL-8.1-2）。ToucHD 是「传感器固定底座 + 机械臂末端
    #: 装 indenter 按压」，力读数在传感器自身坐标系下，z 轴即下压方向。
    #:
    #: 只声明一个 3D 坐标系：`_resolve_field_frames` 按维度唯一性把它赋给
    #: force_vector / torque_vector。不声明 2D 坐标系——contact_centroid
    #: 恒为 None（没有物理尺寸，转不了 mm），声明一个没人引用的坐标系
    #: 只会让下游以为这里有可用的平面位置。
    FRAMES_OF_REFERENCE: List[Dict[str, Any]] = [
        {
            "frame_id": "touchd_sensor_surface",
            "dimension": 3,
            "frame_type": "sensor_local",
            "handedness": "right",
            "axes": {
                "x": "tangential_in_plane_1",
                "y": "tangential_in_plane_2",
                "z": "nominal_surface_normal",
            },
            "reference_object": "ToucHD-Force sensor contact surface",
        },
    ]

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """ToucHD 是唯一有完整 3D 力真值的数据集，四个核心字段的来源都能说清。

        `contact_centroid` / `slip_velocity` / `object_deformation` /
        `temperature` 没有条目——它们恒为 None（能力声明也是 False），
        没有值就不需要来源。
        """
        return self.FIELD_PROVENANCE

    def get_frames_of_reference(self) -> List[Dict[str, Any]]:
        """坐标系声明。随数据走，桥接层据此给 force_vector 填 frame 引用。"""
        return self.FRAMES_OF_REFERENCE

    def extract_schema(self, raw_frame_data: Union[TLabelFrame, Dict]) -> TLabelSchemaV2:
        """将原始数据帧转换为 TLabel Schema V2 (14维结构化)

        ToucHD适配器策略（L3 — 唯一拥有完整3D力标签的数据集）:
          - contact: 从tlabel_v2.contact推断
          - contact_centroid: 从centroid_x估算 [cx, cy]
          - force_magnitude: norm(force_vector)，从3D力标签直接计算
          - force_vector: [Fx, Fy, Fz] 直接从传感器ground truth取
          - compliance_level: L3（始终有完整3D力矢量）

        Args:
            raw_frame_data: TLabelFrame实例或tlabel_v2字典

        Returns:
            TLabelSchemaV2 — 14维结构化标注
        """
        # 统一获取 tlabel_v2 字典和 sensor_specific
        if isinstance(raw_frame_data, TLabelFrame):
            v2_dict = raw_frame_data.schema_v2.to_dict() if hasattr(raw_frame_data, 'schema_v2') and raw_frame_data.schema_v2 is not None else raw_frame_data
            sensor_specific = raw_frame_data.sensor_specific or {}
        elif isinstance(raw_frame_data, dict):
            v2_dict = raw_frame_data
            sensor_specific = raw_frame_data.get("sensor_specific", {})
        else:
            raise TypeError(f"raw_frame_data 类型不支持: {type(raw_frame_data)}")

        # 基础字段：复用 from_tlabel_v1 通用映射
        v1_dict = dict(v2_dict)
        v1_dict["confidence"] = v2_dict.get("confidence", 1.0)
        schema = TLabelSchemaV2.from_tlabel_v1(v1_dict)

        # --- ToucHD特有增强: 直接使用3D力标签 ---

        # 1. force_vector: 直接从sensor_specific中取3D力标注
        #    ToucHD数据中有 force_xyz_normalized 和 force_xyz_raw_N
        # 必须取牛顿真值 force_xyz_raw_N。V2 优先取 force_xyz_normalized，
        # 那是 0~1 的归一化数（load() 里除以 MAX_FORCE_ABS_XYZ 得到），
        # 填进 force_vector / force_magnitude 等于把归一化值冒充牛顿 ——
        # 下游按 N 读会小一到两个数量级。这是单位造假，不是精度问题。
        force_xyz = None
        _force_src = None
        if "force_xyz_raw_N" in sensor_specific:
            force_xyz = sensor_specific["force_xyz_raw_N"]
            _force_src = "measured"
        elif "force_xyz_normalized" in sensor_specific:
            # 兜底：只有归一化值时，必须能还原成牛顿才用；还原不了就置 None
            _norm = sensor_specific["force_xyz_normalized"]
            _scale = sensor_specific.get("force_scale_N")
            if _scale and len(_scale) == 3:
                force_xyz = [
                    float(_norm[i]) * float(_scale[i]) for i in range(3)
                ]
                _force_src = "derived"

        if force_xyz is not None and len(force_xyz) == 3:
            # force_xyz: [Fx, Fy, Fz]（Fz已取绝对值，正值=下压）
            fx, fy, fz = float(force_xyz[0]), float(force_xyz[1]), float(force_xyz[2])
            schema.force_vector = [round(fx, 4), round(fy, 4), round(fz, 4)]

            # 2. force_magnitude: 法向分量，不是模长。
            #    v3.0：TL-5.3-2 禁止 ‖F‖ = √(Fx²+Fy²+Fz²)。上面注释已写明
            #    「Fz 已取绝对值，正值 = 下压」，即 z 轴就是法向，所以法向力
            #    就是 fz 本身。模长会把剪切分量算进去，切向力越大偏差越大。
            schema.force_magnitude = round(fz, 4)
        else:
            # v3.0：不再回落到图像估算值。
            # `_extract_features` 在无 3D 力真值时用 deformation_mag（图像强度
            # RMS，无量纲）当 force_mag —— 那是无量纲数，V3 的 normal_force
            # 单位是 N（TL-5.3），填进去等于让下游把 RMS 当牛顿读。
            # 没有 3D 真值就是没有力测量，恒 None。
            schema.force_magnitude = None
            schema.force_vector = None

        # 3. contact_centroid: v3.0 起置 None。
        #    原实现是 [centroid_x, 0.0] —— y 硬编码成 0，二维退化成一维。
        #    而且只有归一化坐标、没有物理尺寸，转不了 mm（TL-5.2-2），
        #    按 TL-5.2-7 必须置 null。归一化坐标在 sensor_specific 里。
        schema.contact_centroid = None

        # 4. object_deformation: v3.0 起恒 None。
        #    deformation_magnitude 是图像强度 RMS（`sqrt(mean(diff²))`，
        #    无量纲），而 object_deformation 的单位是 mm、语义是「物体被
        #    压下去多少」。原值留在 raw_sensor_values 并标明单位。
        # from_tlabel_v1 会把 deformation_magnitude 映射成
        # object_deformation，所以必须显式覆盖回 None —— 那个值是图像
        # 强度 RMS（无量纲），字段单位是 mm。只把它搬进 raw_sensor_values
        # 而不清空核心字段，validate(capabilities) 会直接报
        # "declared False, so the field must be None"。
        schema.object_deformation = None
        deform = v2_dict.get("deformation_magnitude")
        if deform is not None and deform > 0:
            schema.raw_sensor_values = {
                "deformation_magnitude": round(float(deform), 4),
                "deformation_magnitude_unit": "image intensity RMS (dimensionless)",
            }

        # 5. slip_velocity: 恒 None。
        #    TL-5.7-1 要求单位是 mm/s。这里的光流幅值单位是「像素/帧」——
        #    既没有传感器像素尺寸，也没有帧率与接触面的几何映射，像素位移
        #    换不成毫米。V2 直接把 of_mag 当 mm/s 填进去，等于拿像素数冒充
        #    速度。光流值保留在 sensor_specific（光学流像素位移，无量纲），
        #    核心字段一律置 None。slip_event 仍由力序列判定（合法）。
        schema.slip_velocity = None

        # 6. slip_event: 图像没解码成功时必须置 None。
        #    `_extract_tlabel_v2` 在 `diff_img is None` 时返回全 0 的 empty
        #    字典，`slip_event` 因此是 0.0，`from_tlabel_v1` 会把它转成
        #    False —— 下游读成「确定没滑移」。实际是「图像文件缺失，看不到
        #    滑移」。用 0/false 表示未观测是 TL-4.5-2 禁止的伪造。
        #    置 None 后由 `load()` 声明 `not_acquired`，语义才完整。
        #
        #    注意：`contact` 不受影响 —— 它由 3D 力标签（`is_contact`）判定，
        #    不依赖图像（见 load() 里 `tlabel_v2["contact"] = ...` 的覆盖）。
        if not sensor_specific.get("image_decoded", True):
            schema.slip_event = None

        # 7. compliance_level: 固定取 self.default_compliance_level。
        #    V2 写成「有 force_vector 就 L3，否则 L2，再否则 L1」——按帧变。
        #    等级是 capabilities 与 field_status 的函数（TL-10.2-4），
        #    MUST NOT 从存储字段读，更不能逐帧抖。正本 §10.2 点名的
        #    「两个真相源」反例就是这一类。这里统一取类属性。
        schema.compliance_level = self.default_compliance_level

        return schema

    def load(self, file_path: str,
             trajectory_id: Optional[int] = None,
             sensor: str = "gelsight",
             obj_id: Optional[int] = None,
             hand: str = "r",
             direction: Optional[str] = None,
             num_frames: int = 4,
             stride: int = 2,
             max_objects: Optional[int] = None,
             **kwargs) -> TLabelData:
        """
        加载ToucHD-Force数据

        Args:
            file_path: ToucHD-Force数据集根目录路径
            trajectory_id: 未使用(兼容接口)
            sensor: 传感器名 "digit"/"biotip"/"gelsight"/"duragel"/"all"
            obj_id: 指定物体ID(如6, 18等)，None=加载所有
            hand: 手侧 "l"/"r"，默认 "r"。**只有 biotip 分左右手**。
                ToucHD-Force 是「传感器固定底座 + 机械臂末端装 indenter
                按压」，图片命名按传感器分（2026-12-03 实测 obj006_speed1）：
                  - digit / gelsight / duragel → image_{id}.png（单路）
                  - biotip                     → image_{id}_l.png / _r.png
                官方 data/downstream_dataset.py:280 拼死 image_{id}.png，
                只覆盖单路那三种，跑 biotip 会找不到图。这里按「单路优先 +
                _{hand} 后缀 fallback」处理，四种传感器都能命中；`hand`
                只在 biotip 上产生实际差异。
            direction: 指定滑动方向(None=全部)
            num_frames: 每个样本的帧数
            stride: 帧间步长
            max_objects: 最多加载的物体数(调试用)

        Returns:
            TLabelData — 统一标注容器
        """
        root = Path(file_path)
        json_path = root / "all_data_direction.json"

        if not json_path.exists():
            raise FileNotFoundError(
                f"ToucHD元数据文件不存在: {json_path}\n"
                f"请先从HuggingFace下载ToucHD-Force数据集:\n"
                f"  huggingface-cli download --repo-type dataset "
                f"BAAI/ToucHD-Force --local-dir {root}"
            )

        with open(json_path, "r", encoding="utf-8") as f:
            json_data = json.load(f)

        # 验证传感器参数
        if sensor not in SUPPORTED_SENSORS and sensor != "all":
            raise ValueError(
                f"不支持的传感器: {sensor}，可选: "
                f"{'/'.join(SUPPORTED_SENSORS)}/all"
            )

        if hand not in ("l", "r"):
            raise ValueError(f"hand参数只接受 'l' 或 'r'，收到: {hand}")

        sensors_to_load = (
            SUPPORTED_SENSORS if sensor == "all" else [sensor]
        )

        all_tlabel_frames = []
        episode_objects = []
        total_force_samples = 0
        action_counts = {}

        for obj_speed_name in json_data.keys():
            obj_speed_data = json_data[obj_speed_name]

            # 解析物体ID: "obj006_speed1" -> 6
            obj_name = obj_speed_name.split("_speed")[0]
            obj_name_id = int(obj_name.replace("obj", ""))

            # 过滤物体
            if obj_id is not None and obj_name_id != obj_id:
                continue

            # 限制物体数
            if max_objects is not None and len(episode_objects) >= max_objects:
                break

            for sensor_name in sensors_to_load:
                if sensor_name not in obj_speed_data:
                    continue

                sensor_data = obj_speed_data[sensor_name]
                if not sensor_data:
                    continue

                # 传感器目录: obj006_speed1/digit/
                sensor_dir = root / obj_speed_name / sensor_name
                if not sensor_dir.exists():
                    # 数据可能未解压，跳过
                    continue

                # 预计算背景（单路优先，biotip 走 _{hand} 后缀）
                background = _get_background_from_dir(
                    sensor_dir, sample_size=30, hand=hand
                )

                # 获取力归一化参数
                force_scale = MAX_FORCE_ABS_XYZ.get(
                    sensor_name, [10.0, 10.0, 10.0]
                )

                # 传感器步长调整
                this_stride = stride
                if sensor_name == "gelsight":
                    this_stride = max(1, stride // 2)

                # 遍历帧序列
                for i in range(
                    num_frames * this_stride - 1, len(sensor_data)
                ):
                    frame_list = []
                    force_list = []

                    for j in range(num_frames):
                        now_index = (
                            i - (num_frames - 1) * this_stride
                            + j * this_stride
                        )
                        if now_index >= len(sensor_data):
                            break
                        entry = sensor_data[now_index]

                        # JSON格式: [image_id, Fx, Fy, Fz, action_label]
                        image_id = int(entry[0])
                        # Fz 符号（2026-12-03 实测 obj006 四传感器 6875 帧）：
                        # 原始 Fz 恒为负（digit -11.03~0.03 / biotip -2.78~-0.01 /
                        # gelsight -5.84~0.08 / duragel -2.74~-0.04），
                        # 只有 2 帧微正（最大 0.0297 N，属噪声）。
                        # 所以 `abs(Fz)` 与官方 `-Fz` 在本数据上等价。
                        # 保留 abs：出现微正噪声时 abs 给出正压力，`-Fz` 会
                        # 给出负的「法向力」，物理上不成立。
                        # 原始带符号值仍存进 force_xyz_raw_N_signed 供复核。
                        _raw_fz = float(entry[3])
                        force_xyz = [
                            float(entry[1]),
                            float(entry[2]),
                            abs(_raw_fz),
                        ]
                        action = str(entry[4]) if len(entry) > 4 else "unknown"
                        action_counts[action] = action_counts.get(action, 0) + 1

                        # 图片路径。实测 obj006_speed1：
                        #   digit / gelsight / duragel → image_{id}.png（单路）
                        #   biotip                     → image_{id}_l.png / _r.png
                        # AnyTouch2 官方 data/downstream_dataset.py:280 拼死
                        # image_{id}.png，只覆盖单路的三种传感器。
                        # V2 对所有传感器一律拼 _{hand}，导致 digit/gelsight/
                        # duragel 全部找不到图。这里按单路优先 + 后缀 fallback，
                        # 四种传感器都能命中。
                        img_path = sensor_dir / f"image_{image_id}.png"
                        if not img_path.exists():
                            for _sfx in ("_r", "_l"):
                                _alt = sensor_dir / f"image_{image_id}{_sfx}.png"
                                if _alt.exists():
                                    img_path = _alt
                                    break
                        frame_list.append({
                            "image_id": image_id,
                            "img_path": str(img_path),
                            "force_xyz": force_xyz,
                            # 原始带符号 Fz，供核对 abs() 是否等价于官方的 -Fz
                            "force_xyz_signed": [
                                float(entry[1]),
                                float(entry[2]),
                                _raw_fz,
                            ],
                            "action": action,
                        })
                        force_list.append(force_xyz)

                    if len(frame_list) < num_frames:
                        continue

                    # 只标注最后一帧（与AnyTouch2训练一致）
                    last_frame = frame_list[-1]
                    last_force = force_list[-1]
                    prev_force = (
                        force_list[-2] if len(force_list) > 1 else None
                    )

                    # 归一化力
                    norm_force = [
                        last_force[0] / force_scale[0],
                        last_force[1] / force_scale[1],
                        min(max(last_force[2] / force_scale[2], 0.0), 1.0),
                    ]

                    # 判断接触和滑移
                    is_contact = norm_force[2] > 0.01
                    is_slip = _detect_slip_from_force(last_force, prev_force)

                    # 读取图像并计算特征
                    img = _decode_image(last_frame["img_path"])
                    diff_img = (
                        _bg_subtract(img, background)
                        if img is not None else None
                    )

                    # 光流计算(简化版)
                    optical_flow_mag = 0.0
                    optical_flow_dir = 0.0
                    if len(frame_list) >= 2 and HAS_CV2:
                        prev_img_path = frame_list[-2]["img_path"]
                        prev_img = _decode_image(prev_img_path)
                        if prev_img is not None and img is not None:
                            try:
                                prev_gray = cv2.cvtColor(
                                    prev_img, cv2.COLOR_RGB2GRAY
                                )
                                curr_gray = cv2.cvtColor(
                                    img, cv2.COLOR_RGB2GRAY
                                )
                                flow = cv2.calcOpticalFlowFarneback(
                                    prev_gray, curr_gray, None,
                                    0.5, 3, 15, 3, 5, 1.2, 0
                                )
                                mag, ang = cv2.cartToPolar(
                                    flow[..., 0], flow[..., 1]
                                )
                                optical_flow_mag = float(np.mean(mag))
                                optical_flow_dir = float(
                                    np.degrees(np.mean(ang))
                                )
                            except Exception:
                                pass

                    # 力的时间变化
                    temp_deform_rate = 0.0
                    if prev_force is not None:
                        df = np.array(last_force) - np.array(prev_force)
                        temp_deform_rate = float(np.linalg.norm(df))

                    contact_trans = min(
                        1.0, temp_deform_rate / max(force_scale[2], 1e-6)
                    )

                    # 计算TLabel v2特征
                    tlabel_v2 = _extract_tlabel_v2(
                        diff_img, is_contact,
                        force_xyz=norm_force,
                        force_scale=force_scale,
                        optical_flow_mag=optical_flow_mag,
                        optical_flow_dir=optical_flow_dir,
                        temporal_deform_rate=temp_deform_rate,
                        contact_transition=contact_trans,
                    )

                    # 用力数据修正 contact 和 force_magnitude。
                    # force_magnitude 必须是牛顿：字段语义是力（TL-5.3-2 明确
                    # 只标法向分量，不标 ‖F‖），V2 填的是 norm_force[2]，
                    # 即 fz/scale 的 0~1 归一化值 —— 无量纲数冒充牛顿。
                    tlabel_v2["contact"] = 1.0 if is_contact else 0.0
                    tlabel_v2["force_magnitude"] = abs(float(last_force[2]))

                    # 传感器特定数据 — 保留原始3D力标注
                    sensor_specific = {
                        # 这一帧的触觉图像是否真的解码成功。
                        #
                        # 为什么要显式记录：`_extract_tlabel_v2` 在图像缺失时
                        # 返回全 0 的 `empty` 字典，`slip_event` 因此变成 0.0，
                        # 经 `from_tlabel_v1` 转成 `False` —— 下游读成「确定
                        # 没滑移」。实际是「图像文件缺失，不知道」。用 0 表示
                        # 未测量正是 TL-4.5-2 明令禁止的。
                        #
                        # 有了这个标记，`extract_schema` 能把 slip_event 置回
                        # None，`load()` 能声明 `not_acquired`，下游就能区分
                        # 「没滑移」和「没看到」。
                        "image_decoded": img is not None,
                        "centroid_normalized_2d": [
                            round(float(tlabel_v2.get("centroid_x", 0.5)), 4),
                            round(float(tlabel_v2.get("centroid_y", 0.5)), 4),
                        ],
                        "centroid_normalized_unit": "fraction of sensor width/height (0-1), not mm",
                        "force_xyz_normalized": [
                            round(f, 4) for f in norm_force
                        ],
                        "force_xyz_raw_N": [
                            round(f, 4) for f in last_force
                        ],
                        # 原始带符号 Fz。官方取 -Fz，V2 取 abs(Fz)；真实数据
                        # 到手后比这两个值，就能判定 abs 是否在滑动段翻错符号。
                        "force_xyz_raw_N_signed": [
                            round(v, 4)
                            for v in last_frame["force_xyz_signed"]
                        ],
                        "force_scale_N": force_scale,
                        # 光流幅值单位是像素/帧，不是 mm/s。缺像素尺寸 + 帧率
                        # + 接触面几何映射，无法换算，故不进 slip_velocity。
                        "optical_flow_px_per_frame": round(
                            float(tlabel_v2.get("optical_flow_magnitude", 0.0)), 4
                        ),
                        "optical_flow_direction_deg": round(
                            float(tlabel_v2.get("optical_flow_direction", 0.0)), 2
                        ),
                        "object_id": obj_name_id,
                        "obj_speed_name": obj_speed_name,
                        "sensor_name": sensor_name,
                        "image_id": last_frame["image_id"],
                        "hand": hand,
                        "action_label": last_frame["action"],
                    }

                    # 置信度
                    confidence = 0.95 if is_contact else 0.9

                    # 阶段推断
                    phase = "idle"
                    if is_contact and is_slip:
                        phase = "slip"
                    elif is_contact:
                        phase = "stable_contact"

                    # extract_schema 需要同时看到 22 维特征和 sensor_specific
                    # （force_xyz_raw_N 在后者里）。只传 tlabel_v2 会让它取不到牛顿
                    # 真值，force_vector / force_magnitude 全变成 None。
                    # 2026-12-03 真实数据第一次跑通就撞上这个。
                    tlabel_v2["sensor_specific"] = sensor_specific

                    # V3 的 field_status：声明这一帧「为什么没有值」。
                    #
                    # 桥接层（``v3/serialize.py``）在 adapter 没声明时会按
                    # capabilities 推断，但推断只能给出 ``unsupported`` /
                    # ``not_acquired`` 两种——它分不清「采到了但无效」和
                    # 「这一帧本来就没意义」。adapter 是唯一知道真相的人，
                    # 所以由 adapter 说话，桥接只兜底。
                    #
                    # 目前只声明一条：图像没解码成功时，滑移看不到。
                    # 这不是「没滑移」（0），是「没看到」（not_acquired）。
                    _v3_status = {}
                    if not sensor_specific.get("image_decoded", True):
                        _v3_status["slip_event"] = "not_acquired"

                    frame = TLabelFrame(
                        frame_idx=total_force_samples,
                        timestamp_s=round(total_force_samples / 30.0, 4),
                        # 走 extract_schema 而不是裸 from_tlabel_v1：ToucHD 是唯一
                        # 带真实 3D 力 ground truth 的数据集，裸 from_tlabel_v1 会把
                        # force_vector 合成成 Fy=0 的假值并丢掉 L3 增强。
                        schema_v2=self.extract_schema(tlabel_v2),
                        manipulation_phase=phase,
                        confidence=confidence,
                        sensor_specific=sensor_specific,
                        v3_field_status=_v3_status,
                    )
                    all_tlabel_frames.append(frame)
                    total_force_samples += 1

            episode_objects.append(obj_name_id)

        if not all_tlabel_frames:
            raise ValueError(
                f"未找到任何有效数据。请检查:\n"
                f"  1. 数据目录: {root}\n"
                f"  2. 传感器: {sensor} "
                f"(可用: {'/'.join(SUPPORTED_SENSORS)})\n"
                f"  3. zip文件是否已解压 (需unzip *.zip)"
            )

        # 统一推断阶段
        # v0.26（D8）：三态字段，`None > 0.5` 会抛 TypeError，且未知不能当作「没有」。
        frames_info = []
        for f in all_tlabel_frames:
            frames_info.append({
                "is_contact": f.contact is True,
                "is_slip": f.slip_event is True,
            })
        phases = _infer_phases(frames_info)
        for f, phase in zip(all_tlabel_frames, phases):
            f.manipulation_phase = phase

        # 统计
        contact_count = sum(
            1 for f in all_tlabel_frames
            if f.contact is True
        )
        slip_count = sum(
            1 for f in all_tlabel_frames
            if f.slip_event is True
        )

        sensor_info = {
            "type": "vision-based_tactile",
            "source": "ToucHD-Force",
            "paper": "AnyTouch 2 (ICLR 2026)",
            "sensors_loaded": sensors_to_load,
            "tier": "Tier 1 — Physical Dynamics (Touch-Force Paired)",
            "layout": {
                "type": "multi_sensor",
                "sensors": sensors_to_load,
                "num_indenters": 71,
                "hand": hand,
                "image_suffix": "image_{id}.png",
            }
        }

        episode_info = {
            "source": "BAAI/ToucHD-Force",
            "url": "https://huggingface.co/datasets/BAAI/ToucHD-Force",
            "objects_loaded": sorted(set(episode_objects)),
            "num_objects": len(set(episode_objects)),
            "train_obj_ids": TRAIN_OBJ_IDS,
            "test_obj_ids": TEST_OBJ_IDS,
            "action_distribution": action_counts,
            "stats": {
                "total_samples": total_force_samples,
                "contact_frames": contact_count,
                "contact_ratio": round(
                    contact_count / max(total_force_samples, 1), 4
                ),
                "slip_frames": slip_count,
                "slip_ratio": round(
                    slip_count / max(total_force_samples, 1), 4
                ),
            },
            "pyramid_reference": {
                "framework": "Tactile Dynamic Pyramid",
                "tier": 1,
                "description": "3D contact force (Fx, Fy, Fz) paired with tactile frames",
            }
        }

        calibration_params = {
            "force_normalization": MAX_FORCE_ABS_XYZ,
            "note": "Fz: abs(raw_Fz) / scale clipped [0,1]; "
                    "Fx/Fy: raw / scale; "
                    "raw Fz < 0 means pressing down",
        }

        return TLabelData(
            frames=all_tlabel_frames,
            sensor_info=sensor_info,
            episode_info=episode_info,
            capabilities=self.get_capabilities(),
            sensor_id=sensor,
            calibration_params=calibration_params,
            # v3.0：字段级来源与坐标系随数据一起走。桥接层
            # （`v3/serialize.from_tlabel_data`）会自动读取这两个，
            # 调用方不用再记着传一遍。
            field_provenance=self.get_field_provenance(),
            frames_of_reference=self.get_frames_of_reference(),
        )
