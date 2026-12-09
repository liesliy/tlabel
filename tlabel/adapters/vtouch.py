"""
白虎-VTouch 适配器 — 将VTouch HDF5数据转换为TLabelData

白虎-VTouch数据集是全球首个跨本体视触觉多模态数据集，
包含视触觉传感器数据（GelSight风格RGB图）、RGB-D数据、关节位姿数据等。

数据来源: https://ai.atomgit.com/openloong/visuo-tactile
论文: arXiv 2604.20444

支持的机器人构型: Qingloong(双足), Wheelloong M1(轮臂), Pika(手持)
"""

import json
import math
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Union

from tlabel.adapters.base import BaseAdapter
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _detect_robot_type(hf) -> str:
    """从HDF5结构推断机器人构型"""
    # Qingloong有leg关节数据
    if 'joints' in hf:
        state = hf['joints'].get('state', {})
        if 'leg' in state:
            return 'qingloong'
        if 'robot' in state:
            return 'wheelloong'
    # Pika有fisheye相机
    if 'cameras' in hf:
        cams = hf['cameras']
        if 'fisheye_left' in cams or 'fisheye_right' in cams:
            return 'pika'
    return 'unknown'


def _get_tactile_sensors(hf) -> List[Dict]:
    """
    发现所有触觉传感器路径
    返回: [{"path": "tactile/hand_left/left", "hand": "left", "side": "left"}, ...]
    """
    sensors = []
    if 'tactile' not in hf:
        return sensors
    tactile = hf['tactile']
    for hand in ['hand_left', 'hand_right']:
        if hand not in tactile:
            continue
        hand_grp = tactile[hand]
        for side in ['left', 'right']:
            if side in hand_grp and 'data' in hand_grp[side]:
                sensors.append({
                    "path": f"tactile/{hand}/{side}",
                    "hand": hand.replace('hand_', ''),
                    "side": side,
                })
    return sensors


def _decode_jpeg_from_h5(raw_bytes) -> Optional[np.ndarray]:
    """从HDF5中解码JPEG图像"""
    if not HAS_CV2:
        return None
    try:
        if isinstance(raw_bytes, bytes):
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        elif isinstance(raw_bytes, np.ndarray):
            if raw_bytes.ndim == 3 and raw_bytes.shape[2] == 3:
                # 已经是RGB numpy数组
                return raw_bytes
            arr = raw_bytes.astype(np.uint8).ravel()
        else:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _decode_tactile_frame(tactile_data, frame_idx: int) -> Optional[np.ndarray]:
    """
    从HDF5 tactile数据集中解码单帧触觉图像

    VTouch的触觉数据存储格式可能是:
    1. N×H×W×3 numpy数组 (直接RGB)
    2. N个JPEG压缩帧的变长数组
    3. 单帧就是H×W×3
    """
    try:
        item = tactile_data[frame_idx]

        if isinstance(item, np.ndarray):
            if item.ndim == 3 and item.shape[2] in (3, 4):
                # 直接RGB/RGBA数组
                return item[:, :, :3] if item.shape[2] == 4 else item
            elif item.ndim == 2:
                # 灰度图 → RGB
                return np.stack([item, item, item], axis=-1)
            elif item.dtype == np.uint8 and item.size > 1000:
                # 可能是JPEG编码的字节流
                img = _decode_jpeg_from_h5(item)
                if img is not None:
                    return img

        if isinstance(item, (bytes, np.bytes_)):
            return _decode_jpeg_from_h5(bytes(item))

        # h5py特殊类型: 变长字节
        if hasattr(item, 'decode'):
            return _decode_jpeg_from_h5(item)

    except Exception:
        pass

    return None


def _get_background(tactile_data, n_frames: int, sample_size: int = 50) -> Optional[np.ndarray]:
    """从触觉数据采样计算背景"""
    if not HAS_CV2 or n_frames == 0:
        return None

    np.random.seed(42)
    sample_idx = np.random.choice(n_frames, min(sample_size, n_frames), replace=False)
    sample_imgs = []

    for idx in sample_idx:
        img = _decode_tactile_frame(tactile_data, idx)
        if img is not None:
            sample_imgs.append(img.astype(np.float32))

    if not sample_imgs:
        return None

    return np.median(np.stack(sample_imgs, axis=0), axis=0)


def _bg_subtract(img: np.ndarray, bg: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """背景减除"""
    if bg is None:
        return img.astype(np.float32) if img is not None else None
    return img.astype(np.float32) - bg


def _extract_tlabel_v2(diff_img, is_contact,
                        optical_flow_magnitude: float = 0.0,
                        optical_flow_direction: float = 0.0,
                        temporal_deformation_rate: float = 0.0,
                        contact_transition: float = 0.0) -> Dict[str, float]:
    """
    从背景减除后的图像提取TLabel v2 22维特征

    复用GelSight适配器的核心特征提取逻辑，
    因为VTouch触觉传感器同样是vision-based tactile (GelSight系)。
    """
    empty = {k: 0.0 for k in [
        "contact", "deformation_magnitude", "force_peak",
        "force_direction", "slip_entropy", "slip_event", "texture_energy",
        "edge_density", "contact_area", "centroid_x",
        "normal_field_magnitude", "normal_field_variance",
        "shear_field_magnitude", "shear_field_direction",
        "delta_force_normal", "delta_force_shear", "friction_cone_ratio",
        "optical_flow_magnitude", "optical_flow_direction",
        "temporal_deformation_rate", "contact_transition",
    ]}

    if diff_img is None or diff_img.size == 0:
        # 图像缺失时 `contact` 不能是 0.0。0.0 经 `> 0.5` 变成 False，
        # 下游读成「确定没接触」——实际是「图像缺失，看不到」。
        # TL-4.5-2 禁止用 0/false 表示未测量。
        empty["contact"] = None if is_contact is None else float(is_contact)
        return empty

    gray = np.mean(diff_img, axis=2) if diff_img.ndim == 3 else diff_img

    contact = None if is_contact is None else float(is_contact)
    deformation_mag = float(np.sqrt(np.mean(diff_img**2)))
    # P9/T0-8：删掉 force_mag = deformation_mag 的别名。图像形变 RMS 不是力。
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

    # normal field
    if diff_img.ndim == 3 and diff_img.shape[0] > 2 and diff_img.shape[1] > 2:
        nf_mag = float(np.sqrt(np.mean(
            diff_img[:, :, 0]**2 + diff_img[:, :, 1]**2 + diff_img[:, :, 2]**2
        )))
        nf_var = float(np.var(np.sqrt(gx**2 + gy**2)))
    else:
        nf_mag = deformation_mag
        nf_var = 0.0

    # shear field
    if diff_img.ndim == 3 and diff_img.shape[0] > 2 and diff_img.shape[1] > 2:
        r_ch = diff_img[:, :, 0]
        g_ch = diff_img[:, :, 1]
        r_gy, r_gx = np.gradient(r_ch)
        g_gy, g_gx = np.gradient(g_ch)
        sf_mag = float(np.sqrt(float(np.mean(np.abs(r_gx)))**2 + float(np.mean(np.abs(g_gy)))**2))
        sf_dir = float(np.degrees(np.arctan2(float(np.mean(np.abs(g_gy))), float(np.mean(np.abs(r_gx))))))
    else:
        sf_mag = 0.0
        sf_dir = 0.0

    friction_ratio = sf_mag / nf_mag if nf_mag > 1e-6 else 0.0

    return {
        "contact": contact,
        "deformation_magnitude": round(deformation_mag, 4),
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
        "delta_force_normal": 0.0,  # 需要prev帧，在load中计算
        "delta_force_shear": 0.0,
        "friction_cone_ratio": round(min(friction_ratio, 10.0), 4),
        "optical_flow_magnitude": round(optical_flow_magnitude, 4),
        "optical_flow_direction": round(optical_flow_direction, 2),
        "temporal_deformation_rate": round(temporal_deformation_rate, 4),
        "contact_transition": round(contact_transition, 4),
    }


def _infer_phases(contacts: List[bool], slips: List[bool]) -> List[str]:
    """从接触状态推断操作阶段"""
    phases = []
    current = "idle"
    for ic, is_slip in zip(contacts, slips):
        if current == "idle":
            if ic: current = "initial_contact"
        elif current == "initial_contact":
            if is_slip: current = "slip"
            elif ic: current = "stable_contact"
        elif current == "stable_contact":
            if is_slip: current = "slip"
            elif not ic: current = "release"
        elif current == "slip":
            if not is_slip and ic: current = "stable_contact"
            elif not ic: current = "release"
        elif current == "release":
            if ic: current = "re_contact"
            else: current = "idle"
        elif current == "re_contact":
            if is_slip: current = "slip"
            elif ic: current = "stable_contact"
        phases.append(current)
    return phases


def _is_vtouch_hdf5(file_path: str) -> bool:
    """判断HDF5文件是否为白虎-VTouch格式（与PaXini区分）"""
    if not HAS_H5PY:
        return False
    try:
        with h5py.File(file_path, 'r') as hf:
            # VTouch有tactile/hand_left结构, PaXini有dataset/observation结构
            return 'tactile' in hf or 'cameras' in hf
    except Exception:
        return False


class VTouchAdapter(BaseAdapter):
    """白虎-VTouch HDF5 → TLabelData

    支持三种机器人构型: Qingloong(双足), Wheelloong M1(轮臂), Pika(手持)
    每个构型有4个GelSight风格视触觉传感器
    """

    def detect_image_shape(self, file_path: Optional[str] = None):
        """检测VTouch触觉图像形状

        从HDF5文件中读取第一帧触觉图像确定形状。
        VTouch使用GelSight风格传感器，典型分辨率约(120, 160, 3)。

        Returns:
            (height, width, channels) 或 None
        """
        if file_path is None or not HAS_H5PY:
            return None

        try:
            with h5py.File(file_path, 'r') as hf:
                sensors = _get_tactile_sensors(hf)
                if not sensors:
                    return None

                # 读取第一个传感器的第一帧
                sensor_path = sensors[0]['path']
                tactile_data = hf[f"{sensor_path}/data"]

                img = _decode_tactile_frame(tactile_data, 0)
                if img is not None:
                    return img.shape
        except Exception:
            pass

        return None

    # P9/T0-8：原为 L2 —— 靠"从图像估算 force_magnitude"勉强满足 L2 的字段必填，
    # 但那是形变 RMS 冒充牛顿值。VTouch 无力标定数据，实际能力是 L1。
    default_compliance_level: str = "L1"

    @property
    def name(self) -> str:
        return "vtouch"

    @property
    def supported_extensions(self):
        return [".h5", ".hdf5"]

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: VTouch 是纯视觉触觉（只有形变图，数据集不带力标定），所以三个字段
    #: 全部是从**同一张差分图**派生的，没有一个是传感器直读。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["diff_image"],
            "method_id": "vtouch_image_diff_rms_threshold",
            "method_params": {"statistic": "rms_of_background_subtracted_image", "threshold": 5.0},
        },
        "slip_event": {
            "type": "derived_measurement",
            "input_refs": ["diff_image"],
            "method_id": "vtouch_slip_gradient_angle_variance",
            "method_params": {"divisor": 100.0, "clamp_max": 1.0},
        },
        # slip_velocity = optical flow 的二维像素位移率。**不进 Schema**：
        # TL-5.7-1 要求 mm/s，像素到毫米要相机标定（分辨率 + 工作距离 +
        # 镜头畸变），数据集没给。值留在
        # sensor_specific.slip_velocity_pixel_per_frame，做相对比较仍可用。
    }

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        return self.FIELD_PROVENANCE

    # `sensor_specific` 每个键的元数据（TL-9.5-3）。
    #
    # VTouch 给的是 RGB / RGB-D 图 + 机器人状态，没有力标定也没有相机标定。
    # 所以形变量是 "1"、滑移速度是 pixel/frame、关节量是数据集原始值——
    # 全部不能直接参与力学或运动学计算。
    SENSOR_SPECIFIC_META = {
        "centroid_normalized_2d": {"unit": "1",
                "definition": "接触质心按传感器图像宽高归一化的二维坐标 [0,1]²，"
                              "不是 mm",
                "method_id": "vtouch_image_centroid_normalized"},
        "centroid_normalized_unit": {"unit": "1",
                "definition": "上一键的坐标口径说明（说明性字符串，不是测量值）",
                "method_id": "vtouch_unit_annotation"},
        "slip_velocity_pixel_per_frame": {"unit": "1",
                "definition": "光流法估的滑移速度 [vx, vy]，单位 pixel/frame，"
                              "未做相机标定，不能当 mm/s 用",
                "method_id": "vtouch_optical_flow_velocity_px_per_frame"},
        "slip_velocity_pixel_per_frame_unit": {"unit": "1",
                "definition": "上一键的单位口径说明（说明性字符串，不是测量值）",
                "method_id": "vtouch_unit_annotation"},
        "deformation_image_rms": {"unit": "1",
                "definition": "帧差图像的强度均方根，无量纲",
                "method_id": "vtouch:frame_diff_rms_v2",
                "namespace": "image_intensity"},
        "image_decoded": {"unit": "1",
                "definition": "该帧图像是否成功解码（布尔，1=成功）；"
                              "False 时接触与滑移均为 not_acquired",
                "method_id": "vtouch_image_decode_status"},
        "joint_positions": {"unit": "1",
                "definition": "关节位置原始值，维度与单位由数据集定义",
                "method_id": "vtouch_joint_positions_raw"},
        "joint_efforts": {"unit": "1",
                "definition": "关节力矩原始值，维度与单位由数据集定义",
                "method_id": "vtouch_joint_efforts_raw"},
        "gripper_positions": {"unit": "1",
                "definition": "夹爪开度原始值，单位由数据集定义",
                "method_id": "vtouch_gripper_positions_raw"},
    }

    def get_sensor_specific_meta(self) -> Dict[str, Dict[str, Any]]:
        return self.SENSOR_SPECIFIC_META

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        VTouch（L1）。无力标定数据；slip_velocity 由 optical flow 换算。

        P9/T0-8：``force_magnitude`` 为 False —— 图像形变 RMS 不是力，
        数据集不提供标定系数。
        """
        return {
            "contact": True,
            # v3.0：False。只有归一化坐标，转不了 mm（TL-5.2-2 / TL-5.2-7）
            "contact_centroid": False,
            "contact_region": False,
            "force_magnitude": False,  # P9/T0-8：形变 RMS 不是力，无标定数据
            "force_vector": False,
            "torque_vector": False,
            "slip_event": True,
            # V3 的 slip_velocity 单位是 mm/s（TL-5.7-1）。optical flow 给的是
            # 像素/帧，像素到毫米要相机标定，数据集没给。像素位移率保留在
            # sensor_specific.slip_velocity_pixel_per_frame。
            "slip_velocity": False,
            "manipulation_phase": True,
            "texture_class": False,
            # v0.26（V3.0 对齐）：图像 RMS 不是毫米，不再声明形变能力。
            # 原值见 sensor_specific.deformation_image_rms（unit="1"）。
            "object_deformation": False,
            "temperature": False,
            "confidence": True,
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "type": "vision-based_tactile",
            "manufacturer": "纬钛科技 (Weitai/VTouch)",
            "model": "GelSight-style VTouch Sensor",
        }

    def extract_schema(self, raw_frame_data: Union[TLabelFrame, Dict],
                       sensor_specific: Optional[Dict[str, Any]] = None
                       ) -> TLabelSchemaV2:
        """将原始数据帧转换为 TLabel Schema V2 (14维结构化)

        VTouch适配器策略（L1）:
          - contact: 从tlabel_v2.contact推断
          - contact_centroid: 从centroid_x估算 [cx, cy]
          - force_magnitude: 恒 None（P9/T0-8：形变 RMS 不是力）
          - force_vector: None（VTouch无力矢量数据）
          - object_deformation: 从deformation_magnitude提取（图像 RMS，非 mm）
          - compliance_level: L1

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

        # --- VTouch特有增强 ---

        # 1. contact_centroid: v3.0 起置 None。
        #    原实现是 [centroid_x, 0.0] —— y 硬编码成 0，二维退化成一维。
        #    只有归一化坐标、没有物理尺寸，转不了 mm（TL-5.2-2），
        #    按 TL-5.2-7 必须置 null。归一化坐标在 sensor_specific 里。
        schema.contact_centroid = None

        # 2. force_magnitude: 恒 None（P9/T0-8）
        #
        # 此前从 deformation 估算（GelSight 风格背景减除），把图像强度 RMS
        # 填进单位 N 的字段。VTouch 数据集不提供力标定系数，形变程度不是力。
        # 这里显式置 None 也顺带挡住 from_tlabel_v1 用 force_magnitude +
        # force_direction 合成 force_vector 的隐式路径。
        schema.force_magnitude = None

        # 3. force_vector: VTouch无力矢量数据，保持None
        schema.force_vector = None

        # 4. object_deformation: 恒为 None。
        #    v0.26（V3.0 对齐）：以前这里填图像强度 RMS —— 无量纲，而
        #    object_deformation 的单位是 mm、语义是「物体形变」。相机看到的是
        #    弹性体亮度变化，不是物体被压下去多少毫米。原值保留在
        #    raw_sensor_values，并由帧级 sensor_specific.deformation_image_rms
        #    携带单位与方法标识。
        deform = v2_dict.get("deformation_magnitude")
        if deform is not None and deform > 0:
            schema.raw_sensor_values = {
                "deformation_magnitude": round(float(deform), 4),
                "deformation_magnitude_unit": "image intensity RMS (dimensionless)",
            }

        # 5. slip_velocity：核心字段留 null，像素位移率进 sensor_specific。
        #
        # optical_flow_magnitude 的单位是**像素/帧**。像素到毫米要相机标定
        # （分辨率 + 工作距离 + 镜头畸变），数据集没给。TL-5.7-1 要求 mm/s，
        # 把像素/帧填进去，下游会当毫米/秒用——误差取决于标定，从数据本身
        # 完全看不出来。
        #
        # 这个值不是垃圾：它是有方向的位移率，做相对比较仍然有用。所以放
        # sensor_specific，键名和单位写清楚，谁要谁自己换算。
        if schema.slip_event:
            of_mag = v2_dict.get("optical_flow_magnitude", 0.0)
            of_dir = v2_dict.get("optical_flow_direction", 0.0)
            if of_mag > 1e-6 and sensor_specific is not None:
                of_rad = math.radians(of_dir)
                sensor_specific["slip_velocity_pixel_per_frame"] = [
                    round(of_mag * math.cos(of_rad), 4),
                    round(of_mag * math.sin(of_rad), 4),
                ]
                sensor_specific["slip_velocity_pixel_per_frame_unit"] = (
                    "pixel/frame (uncalibrated optical flow, not mm/s)")

        # 6. compliance_level: VTouch始终 L1（P9/T0-8）
        schema.compliance_level = self.default_compliance_level

        return schema

    def load(self, file_path: str,
             trajectory_id: Optional[int] = None,
             hand: str = "left",
             sensor_side: str = "left",
             **kwargs) -> TLabelData:
        """
        加载VTouch HDF5文件，转换为TLabelData

        参数:
            file_path: HDF5文件路径
            trajectory_id: 保留参数（VTouch每文件一个episode）
            hand: 选择哪只手的数据 "left"/"right"
            sensor_side: 选择哪侧触觉传感器 "left"/"right"
            **kwargs: 额外参数

        返回:
            TLabelData — 统一标注容器
        """
        if not HAS_H5PY:
            raise ImportError("VTouch适配器需要h5py: pip install h5py")

        hf = h5py.File(file_path, 'r')
        try:
            return self._parse(hf, file_path, hand=hand, sensor_side=sensor_side, **kwargs)
        finally:
            hf.close()

    def _parse(self, hf, file_path: str, hand: str = "left",
               sensor_side: str = "left", **kwargs) -> TLabelData:
        """解析VTouch HDF5文件"""

        # 检测机器人构型
        robot_type = _detect_robot_type(hf)

        # 读取metadata
        metadata = {}
        try:
            meta_raw = hf['metadata.json']
            if isinstance(meta_raw, h5py.Dataset):
                meta_bytes = meta_raw[()]
                if isinstance(meta_bytes, bytes):
                    metadata = json.loads(meta_bytes.decode('utf-8'))
                else:
                    metadata = json.loads(str(meta_bytes))
        except Exception:
            pass

        # 发现触觉传感器
        sensors = _get_tactile_sensors(hf)
        if not sensors:
            raise ValueError(
                f"未找到VTouch触觉传感器数据\n"
                f"请确认HDF5文件包含 tactile/hand_left 或 tactile/hand_right 路径\n"
                f"当前文件顶层keys: {list(hf.keys())}"
            )

        # 选择目标传感器
        target_hand = f"hand_{hand}"
        target_sensor = None
        for s in sensors:
            if s['hand'] == hand and s['side'] == sensor_side:
                target_sensor = s
                break

        if target_sensor is None:
            # 降级到第一个可用传感器
            target_sensor = sensors[0]
            hand = target_sensor['hand']
            sensor_side = target_sensor['side']
            target_hand = f"hand_{hand}"

        # 加载触觉图像序列
        tactile_data = hf[f"{target_sensor['path']}/data"]
        n_frames = tactile_data.shape[0] if hasattr(tactile_data, 'shape') else len(tactile_data)

        # 采样率（从metadata或默认30Hz）
        sample_rate = metadata.get('camera_fps', 30.0)
        if isinstance(sample_rate, (list, np.ndarray)):
            sample_rate = float(sample_rate[0])
        dt = 1.0 / sample_rate

        # 计算背景
        background = _get_background(tactile_data, n_frames, sample_size=100)

        # 加载关节数据（可选）
        joint_positions = None
        joint_efforts = None
        gripper_positions = None
        try:
            if 'joints' in hf:
                state = hf['joints'].get('state', {})
                action = hf['joints'].get('action', {})

                # 关节位置
                arm_state = state.get('arm', {})
                if 'position' in arm_state:
                    joint_positions = arm_state['position'][:]

                # 关节力矩
                if 'effort' in arm_state:
                    joint_efforts = arm_state['effort'][:]

                # 夹爪
                effector = state.get('effector', action.get('effector', {}))
                if 'position' in effector:
                    gripper_positions = effector['position'][:]
        except Exception:
            pass

        # 逐帧提取特征
        frames_info = []
        all_diff_imgs = []

        for i in range(n_frames):
            img = _decode_tactile_frame(tactile_data, i)
            diff_img = _bg_subtract(img, background) if img is not None else None

            # 判断接触: deformation > 阈值
            #
            # 图像没解码成功时保持 None，不是 False。False 是「确定没接触」，
            # None 是「看不到，无从判断」。混用等于用未观测伪造观测
            # （TL-4.5-2）。下游用 `if fi["is_contact"]` 的地方，None 当假值
            # 处理——那只是「不判滑移」，不会断言接触状态。
            is_contact = None
            if diff_img is not None:
                deformation = float(np.sqrt(np.mean(diff_img**2)))
                is_contact = deformation > 5.0  # 与GelSight适配器一致的阈值

            frames_info.append({
                "is_contact": is_contact,
                "diff_img": diff_img,
            })
            all_diff_imgs.append(diff_img)

        # 滑移检测
        slips = []
        for i, fi in enumerate(frames_info):
            is_slip = False
            if i > 0 and fi["is_contact"] and frames_info[i-1]["is_contact"]:
                curr = frames_info[i]["diff_img"]
                prev = frames_info[i-1]["diff_img"]
                if curr is not None and prev is not None:
                    frame_diff = float(np.sqrt(np.mean((curr - prev)**2)))
                    is_slip = frame_diff > 3.0  # 帧间差异阈值
            slips.append(is_slip)

        # 推断操作阶段
        contacts = [fi["is_contact"] for fi in frames_info]
        phases = _infer_phases(contacts, slips)

        # 构建TLabelFrame列表
        tlabel_frames = []
        prev_img = None
        prev_deformation = 0.0
        prev_contact = 0.0
        prev_contact_area = 0.0

        for i, fi in enumerate(frames_info):
            diff_img = fi["diff_img"]

            # 时序4维计算
            optical_flow_mag = 0.0
            optical_flow_dir = 0.0
            temp_deform_rate = 0.0
            contact_trans = 0.0

            # 光流计算
            if HAS_CV2 and i > 0:
                prev_img_decoded = _decode_tactile_frame(tactile_data, i - 1)
                curr_img_decoded = _decode_tactile_frame(tactile_data, i)
                if prev_img_decoded is not None and curr_img_decoded is not None:
                    try:
                        prev_gray = cv2.cvtColor(prev_img_decoded, cv2.COLOR_BGR2GRAY)
                        curr_gray = cv2.cvtColor(curr_img_decoded, cv2.COLOR_BGR2GRAY)
                        flow = cv2.calcOpticalFlowFarneback(
                            prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                        )
                        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                        optical_flow_mag = float(np.mean(mag))
                        optical_flow_dir = float(np.degrees(np.mean(ang)))
                    except Exception:
                        pass

            # temporal_deformation_rate
            if diff_img is not None:
                curr_deformation = float(np.sqrt(np.mean(diff_img**2)))
                if prev_deformation > 0 and dt > 0:
                    temp_deform_rate = abs(curr_deformation - prev_deformation) / dt
                prev_deformation = curr_deformation

            # contact_transition
            curr_contact_val = 1.0 if fi["is_contact"] else 0.0
            curr_contact_area = 0.0
            if diff_img is not None:
                gray = np.mean(diff_img, axis=2) if diff_img.ndim == 3 else diff_img
                std_val = np.std(gray)
                threshold = std_val * 2 if std_val > 0 else 1
                curr_contact_area = float(np.mean(np.abs(gray) > threshold))
            contact_trans = min(1.0, abs(curr_contact_val - prev_contact) +
                               abs(curr_contact_area - prev_contact_area) * 5.0)

            # delta_force计算
            delta_fn = 0.0
            delta_fs = 0.0
            if i > 0 and all_diff_imgs[i-1] is not None and diff_img is not None:
                prev_gray = np.mean(all_diff_imgs[i-1], axis=2) if all_diff_imgs[i-1].ndim == 3 else all_diff_imgs[i-1]
                curr_gray = np.mean(diff_img, axis=2) if diff_img.ndim == 3 else diff_img
                delta_fn = float(np.sqrt(np.mean((curr_gray - prev_gray)**2)))

                # shear delta
                if diff_img.ndim == 3 and all_diff_imgs[i-1].ndim == 3:
                    from tlabel.adapters.gelsight import _compute_shear_field
                    prev_sf = _compute_shear_field(all_diff_imgs[i-1])[0]
                    curr_sf = _compute_shear_field(diff_img)[0]
                    delta_fs = abs(curr_sf - prev_sf)

            # 提取22维特征
            tlabel_v2 = _extract_tlabel_v2(
                diff_img, fi["is_contact"],
                optical_flow_magnitude=optical_flow_mag,
                optical_flow_direction=optical_flow_dir,
                temporal_deformation_rate=temp_deform_rate,
                contact_transition=contact_trans,
            )

            # 填充delta值
            tlabel_v2["delta_force_normal"] = round(delta_fn, 4)
            tlabel_v2["delta_force_shear"] = round(delta_fs, 4)

            # 置信度
            confidence = 0.95
            if fi["is_contact"] and slips[i]:
                confidence = 0.5
            elif fi["is_contact"]:
                confidence = 0.8

            # 传感器特有数据
            sensor_specific = {}
            sensor_specific["centroid_normalized_2d"] = [
                round(float(tlabel_v2.get("centroid_x", 0.5)), 4),
                round(float(tlabel_v2.get("centroid_y", 0.5)), 4),
            ]
            sensor_specific["centroid_normalized_unit"] = "fraction of sensor width/height (0-1), not mm"
            if joint_positions is not None and i < len(joint_positions):
                sensor_specific["joint_positions"] = [round(float(x), 4) for x in joint_positions[i]]
            if joint_efforts is not None and i < len(joint_efforts):
                sensor_specific["joint_efforts"] = [round(float(x), 4) for x in joint_efforts[i]]
            if gripper_positions is not None and i < len(gripper_positions):
                sensor_specific["gripper_positions"] = [round(float(x), 4) for x in gripper_positions[i]]

            schema_v2 = self.extract_schema(tlabel_v2, sensor_specific=sensor_specific)

            # 图像没解码成功时，滑移代理没有输入。`_extract_tlabel_v2` 返回
            # 全 0 的 empty 字典，`slip_event` 因此是 0.0 → from_tlabel_v1
            # 转成 False → 下游读成「确定没滑移」。实际是「看不到」。
            # TL-4.5-2 禁止用 0/false 表示未测量。
            _image_ok = diff_img is not None and getattr(diff_img, "size", 0) > 0
            sensor_specific["image_decoded"] = _image_ok
            if not _image_ok:
                schema_v2.slip_event = None

            # v0.26（V3.0 对齐）：图像强度 RMS 搬进 sensor_specific。
            # 它是派生特征而非原始读数，所以不进 raw_sensor_values 当原始值；
            # 但它确实是有用的滑动信号，直接丢是浪费。unit="1" 表明无量纲。
            _rms = (schema_v2.raw_sensor_values or {}).get("deformation_magnitude")
            if _rms is not None:
                sensor_specific["deformation_image_rms"] = {
                    "value": _rms,
                    "unit": "1",
                    "method_id": "vtouch:frame_diff_rms_v2",
                    "namespace": "image_intensity",
                }

            # V3 field_status：图像没解码成功 → 接触和滑移都无从判断。
            # `contact` 由图像形变阈值判定（deformation > 5.0），图像缺失时
            # `_extract_tlabel_v2` 返回 None，这里必须声明原因，否则桥接层
            # 会按 capabilities 猜成 `not_acquired`——猜的碰巧对，但那是运气，
            # 不是声明。
            _v3_status = {}
            if not _image_ok:
                _v3_status["contact"] = "not_acquired"
                _v3_status["slip_event"] = "not_acquired"

            frame = TLabelFrame(
                frame_idx=i,
                timestamp_s=round(i * dt, 4),
                # 走 extract_schema 而不是裸 from_tlabel_v1：后者会丢掉
                # slip_velocity 提取和 compliance_level（恒写 L1）等增强。
                schema_v2=schema_v2,
                manipulation_phase=phases[i],
                confidence=confidence,
                sensor_specific=sensor_specific,
                v3_field_status=_v3_status,
            )
            tlabel_frames.append(frame)
            prev_contact = curr_contact_val
            prev_contact_area = curr_contact_area

        # 统计
        contact_count = sum(1 for c in contacts if c)
        slip_count = sum(1 for s in slips if s)

        # 任务名称（从文件路径提取）
        file_name = Path(file_path).stem
        parent_name = Path(file_path).parent.name

        sensor_info = {
            "type": "vision-based_tactile",
            "model": "GelSight-style VTouch",
            "manufacturer": "纬钛科技 (Weitai)",
            "modality": "vision-based_tactile",
            "layout": {
                "type": "dual_hand_dual_sensor",
                "hand": hand,
                "sensor_side": sensor_side,
                "robot_type": robot_type,
                "total_sensors": len(sensors),
                "available_sensors": [f"{s['hand']}_{s['side']}" for s in sensors],
                "sampling_rate_hz": round(sample_rate, 1),
            }
        }

        episode_info = {
            "source": "baihu-vtouch",
            "file": file_name,
            "task": parent_name,
            "robot_type": robot_type,
            "metadata": metadata,
            "total_frames": n_frames,
            "contact_frames": contact_count,
            "slip_frames": slip_count,
        }

        return TLabelData(
            frames=tlabel_frames,
            sensor_info=sensor_info,
            episode_info=episode_info,
            capabilities=self.get_capabilities(),
            field_provenance=self.get_field_provenance(),
            # v3.0：sensor_specific 元数据随数据走，桥接层按它把裸值
            # 包装成 TL-9.5-3 要求的五键结构。
            sensor_specific_meta=self.get_sensor_specific_meta(),
            sensor_id=f"vtouch_{hand}_{sensor_side}",
        )
