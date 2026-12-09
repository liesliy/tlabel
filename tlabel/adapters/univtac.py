"""
UniVTAC 适配器 — 将 UniVTAC HDF5 数据转换为 TLabelData

UniVTAC (https://github.com/univtac/UniVTAC) 跨数据集触觉基准：
  - 双 GelSight Mini (左右各一), 240x320 depth + 1200 marker
  - 9个操作任务, 800 episodes
  - HDF5 格式: tactile/{side}/{depth,marker,pose,rgb,rgb_marker}

依赖: pip install tlabel[univtac]  (需要 h5py)
"""

import json
import logging
import hashlib
import math
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List, Union

import numpy as np

from tlabel.adapters.base import BaseAdapter
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

logger = logging.getLogger(__name__)

# ======================== 传感器配置 ========================

SENSOR_CONFIG = {
    'left_gsmini': {
        'name': 'GelSight Mini Left',
        'type': 'vision_based',
        'description': 'GelSight Mini left finger tactile sensor, resolution 240x320, 30Hz',
        'resolution': [240, 320],
        'frame_rate': 30.0,
        'marker_count': 1200,
    },
    'right_gsmini': {
        'name': 'GelSight Mini Right',
        'type': 'vision_based',
        'description': 'GelSight Mini right finger tactile sensor, resolution 240x320, 30Hz',
        'resolution': [240, 320],
        'frame_rate': 30.0,
        'marker_count': 1200,
    },
    # v0.23: new-format UniVTAC recordings use left_tactile/right_tactile keys
    'left_tactile': {
        'name': 'GelSight Mini Left',
        'type': 'vision_based',
        'description': 'GelSight Mini left finger tactile sensor (new-format key), resolution 240x320, 30Hz',
        'resolution': [240, 320],
        'frame_rate': 30.0,
        'marker_count': 63,
    },
    'right_tactile': {
        'name': 'GelSight Mini Right',
        'type': 'vision_based',
        'description': 'GelSight Mini right finger tactile sensor (new-format key), resolution 240x320, 30Hz',
        'resolution': [240, 320],
        'frame_rate': 30.0,
        'marker_count': 63,
    }
}

# ======================== 标签映射 ========================

TAG_TO_PHASE = {
    b'approach': 'approach',
    b'grasp':    'grasp',
    b'lift':     'lift',
    b'hold':     'hold',
    b'place':    'place',
    b'release':  'release',
    b'insert':   'insert',
    b'idle':     'idle',
    b'contact':  'initial_contact',
    b'delay':    'hold',
    b'move':     'grasp',
}


class UniVTACAdapter(BaseAdapter):
    """UniVTAC HDF5 → TLabelData 适配器

    支持 UniVTAC 跨数据集触觉基准的 HDF5 格式。
    默认加载左侧 GelSight Mini，可通过 sensor_id 参数选择右侧。
    """

    # v0.17: Compliance Level L2-L3 — UniVTAC有depth估算force_magnitude(L2)，
    # 有marker位移可推算shear方向，在shear信息足够时可升级L3
    default_compliance_level: str = "L2"

    @property
    def name(self) -> str:
        return "univtac"

    @property
    def supported_extensions(self) -> list:
        return [".hdf5", ".h5"]

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: UniVTAC 是仿真平台：depth 来自渲染、marker 是仿真贴图，没有真实
    #: 传感器通道。四个字段全部是派生量。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["depth"],
            "method_id": "univtac_depth_median_ratio_threshold",
            "method_params": {
                "baseline": "median_of_depth_frame",
                "deviation_ratio": 0.05,
                "contact_pixel_ratio": 0.01,
            },
        },
        # contact_centroid 的**已知单位缺口**：_compute_centroid 返回的是
        # **像素坐标**（0..width, 0..height），这里直接当 mm 填。像素到毫米
        # 需要深度相机内参和深度值，仿真里能拿到但本适配器没取。TL-5.2-2
        # 要求 mm，所以故意**不声明 2D 坐标系**——声明了会让像素坐标看起来
        # 合规，比报错更坏。桥接后 FRAME_NOT_DECLARED 会把它拦在 structural。
        "slip_event": {
            "type": "derived_measurement",
            "input_refs": ["marker"],
            "method_id": "univtac_marker_slip_detection",
            "method_params": {"input": "simulated_marker_positions"},
        },
        # slip_velocity = optical flow 的二维像素位移率。**不进 Schema**：
        # TL-5.7-1 要求 mm/s，像素到毫米要深度相机内参和深度值，本适配器
        # 没取。值留在 sensor_specific.slip_velocity_pixel_per_frame。
    }

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        return self.FIELD_PROVENANCE

    # `sensor_specific` 每个键的元数据（TL-9.5-3）。
    #
    # 这里的单位问题最典型：UniVTAC 给的是 depth 图和 marker 位移，**没有**
    # depth→牛顿的标定系数。所以 `force_estimate_dimensionless` 的单位只能是
    # "1"，`deformation_image_rms` 也只能是 "1"。写成 N 会让下游直接拿它
    # 做力控——这是本适配器在 v3.0 把 force_magnitude 撤成 null 的同一个原因。
    SENSOR_SPECIFIC_META = {
        "force_estimate_dimensionless": {"unit": "1",
                "definition": "由 depth 变化量换算的力估计，无量纲；数据集未提供"
                              "depth→牛顿的标定系数，不能当牛顿值用",
                "method_id": "univtac_depth_delta_force_estimate"},
        "force_estimate_unit": {"unit": "1",
                "definition": "上一键的单位口径说明（说明性字符串，不是测量值）",
                "method_id": "univtac_unit_annotation"},
        "deformation_image_rms": {"unit": "1",
                "definition": "形变图像的强度均方根，无量纲",
                "method_id": "univtac_deformation_image_rms"},
        "deformation_image_rms_unit": {"unit": "1",
                "definition": "上一键的单位口径说明（说明性字符串，不是测量值）",
                "method_id": "univtac_unit_annotation"},
        "deformation_magnitude_peak": {"unit": "1",
                "definition": "形变图像的峰值强度，无量纲",
                "method_id": "univtac_deformation_peak"},
        "centroid_y": {"unit": "1",
                "definition": "接触质心在图像 y 方向的分量，像素坐标，未标定",
                "method_id": "univtac_centroid_y_pixel"},
        "pose": {"unit": "1",
                "definition": "该触觉传感器在数据集中的位姿原始值"
                              "（tactile/{side}/pose），维度与单位由数据集定义",
                "method_id": "univtac_sensor_pose_raw"},
        "ee_pose": {"unit": "1",
                "definition": "末端执行器位姿原始值（embodiment/ee），"
                              "维度与单位由数据集定义",
                "method_id": "univtac_ee_pose_raw"},
        "joint_states": {"unit": "1",
                "definition": "关节状态原始值（embodiment/joint），"
                              "维度与单位由数据集定义",
                "method_id": "univtac_joint_states_raw"},
    }

    def get_sensor_specific_meta(self) -> Dict[str, Dict[str, Any]]:
        return self.SENSOR_SPECIFIC_META

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        UniVTAC。force_vector 由 shear 场合成；manipulation_phase 来自数据集
        atom/tag 真值标签（TAG_TO_PHASE），是旧适配器里唯一的真标注。
        """
        return {
            "contact": True,
            # V3 的 contact_centroid 单位是 mm（TL-5.2-2）。_compute_centroid
            # 返回的是像素坐标（0..width, 0..height），像素到毫米要深度相机
            # 内参和深度值，本适配器没取。像素坐标保留在
            # sensor_specific.contact_centroid_pixel_2d。
            "contact_centroid": False,
            "contact_region": False,
            # v3.0：False。depth delta 估算无量纲，不是牛顿值（TL-5.3）
            "force_magnitude": False,
            # v3.0：False。原实现是合成向量，不是测量的三维力（TL-5.4）
            "force_vector": False,
            "torque_vector": False,
            "slip_event": True,
            # V3 的 slip_velocity 单位是 mm/s（TL-5.7-1）。optical flow 给的是
            # 像素/帧，像素到毫米要深度相机内参，本适配器没取。像素位移率
            # 保留在 sensor_specific.slip_velocity_pixel_per_frame。
            "slip_velocity": False,
            "manipulation_phase": True,  # 数据集 atom/tag 真值标签映射
            "texture_class": False,
            # v3.0：False。deformation_magnitude 是图像 RMS（无量纲），
            # object_deformation 单位是 mm
            "object_deformation": False,
            "temperature": False,
            "confidence": True,
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "type": "vision-based_tactile",
            "manufacturer": "GelSight Inc.",
            "modality": "dual_gsmini",
            "layout": {
                "type": "bimanual",
                "sensors": ["left_gsmini", "right_gsmini"],
                "resolution": "240x320",
                "marker_count": 1200,
                "sampling_rate_hz": 30.0,
            }
        }

    def extract_schema(self, raw_frame_data: Union[TLabelFrame, Dict],
                       out_extras: Optional[Dict[str, Any]] = None
                       ) -> TLabelSchemaV2:
        """将原始数据帧转换为 TLabel Schema V2 (14维结构化)

        UniVTAC适配器策略:
          - contact: 从tlabel_v2.contact推断
          - contact_centroid: 从centroid_x和centroid_y组合 [cx, cy]
          - force_magnitude: 从depth delta估算（_compute_force_direction已计算）
          - force_vector: 如果有shear+force信息可合成 [Fx, Fy, Fz]，否则None
          - object_deformation: 从deformation_magnitude提取
          - compliance_level: 默认L2，shear信息足够时升级L3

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
            # _convert_frame 传进来的是 tlabel_v2 flat dict，centroid_y 不在
            # 22 维里（它只存在于 sensor_specific）。不补这一步，下面
            # contact_centroid 的 y 分量会永远拿不到、被兜底成 0.0。
            if "centroid_y" not in sensor_specific and raw_frame_data.get("centroid_y") is not None:
                sensor_specific = dict(sensor_specific, centroid_y=raw_frame_data["centroid_y"])
        else:
            raise TypeError(f"raw_frame_data 类型不支持: {type(raw_frame_data)}")

        # 基础字段：复用 from_tlabel_v1 通用映射
        v1_dict = dict(v2_dict)
        v1_dict["confidence"] = v2_dict.get("confidence", 1.0)
        schema = TLabelSchemaV2.from_tlabel_v1(v1_dict)

        # --- UniVTAC特有增强 ---

        # 1. contact_centroid：核心字段强制 null，像素坐标进 out_extras。
        #
        # `_compute_centroid` 返回的是**像素坐标**（0..width, 0..height）。
        # 像素到毫米要深度相机内参和深度值，仿真里能拿到但本适配器没取。
        # V3 要求 mm（TL-5.2-2）。capability 已声明 False。
        #
        # `from_tlabel_v1` 会把 centroid_x 自动映射成 contact_centroid[0]，
        # 所以这里必须显式清回 None——否则就是 capability=False 却有值。
        #
        # 缺 x 或 y 都不是合法点，不兜底 0.0（P9 同型问题）。
        schema.contact_centroid = None
        centroid_x = v2_dict.get("centroid_x")
        centroid_y = sensor_specific.get("centroid_y")
        if (centroid_x is not None and centroid_y is not None
                and schema.contact and out_extras is not None):
            out_extras["contact_centroid_pixel_2d"] = [
                float(centroid_x), float(centroid_y)]
            out_extras["contact_centroid_pixel_2d_unit"] = (
                "pixel (image coords, uncalibrated)")

        # 2. force_magnitude: v3.0 起置 None。
        #
        #    这个值是 `depth delta` 的换算结果，**无量纲** —— 数据集没有提供
        #    depth 到牛顿的标定系数。V3 的 normal_force 单位是 N（TL-5.3），
        #    把无量纲数填进去，下游会把它当牛顿值用，而单位从字段名无法看出。
        #    原值仍在 tlabel_v2["force_magnitude"]，也留在 sensor_specific。
        schema.force_magnitude = None

        # 3. force_vector: v3.0 起置 None。
        #
        #    原实现从 `force_magnitude + shear_field_direction` **合成**
        #    [Fx, Fy, Fz]，然后把 compliance_level 提到 L3 —— 等于宣称
        #    「我有标定三维力」。但三个分量没有一个是测出来的：fz 是
        #    depth delta 估算的无量纲数，fx/fy 是 shear magnitude 乘三角函数。
        #    TL-5.4 要求 force_vector 是测量的三维力。合成向量不是测量。
        schema.force_vector = None
        schema.compliance_level = self.default_compliance_level

        # 4. object_deformation: v3.0 起置 None。
        #    deformation_magnitude 是图像强度 RMS（无量纲），而
        #    object_deformation 的单位是 mm、语义是「物体被压下去多少」。
        schema.object_deformation = None

        # 5. slip_velocity：核心字段留 null，像素位移率进 out_extras。
        #
        # optical_flow_magnitude 是**像素/帧**。像素到毫米要深度相机内参和
        # 深度值，本适配器没取。TL-5.7-1 要求 mm/s。
        if schema.slip_event:
            of_mag = v2_dict.get("optical_flow_magnitude", 0.0)
            of_dir = v2_dict.get("optical_flow_direction", 0.0)
            if of_mag > 1e-6 and out_extras is not None:
                of_rad = math.radians(of_dir)
                out_extras["slip_velocity_pixel_per_frame"] = [
                    round(of_mag * math.cos(of_rad), 4),
                    round(of_mag * math.sin(of_rad), 4),
                ]
                out_extras["slip_velocity_pixel_per_frame_unit"] = (
                    "pixel/frame (uncalibrated optical flow, not mm/s)")

        return schema

    def load(self, file_path: str,
             trajectory_id: Optional[int] = None,
             sensor_id: str = "left_gsmini",
             **kwargs) -> TLabelData:
        """加载 UniVTAC HDF5 文件并转换为 TLabelData

        Args:
            file_path: HDF5 文件路径
            trajectory_id: 未使用（UniVTAC 每个文件即一个 episode）
            sensor_id: 选择传感器，"left_gsmini" 或 "right_gsmini"
            **kwargs: 预留扩展

        Returns:
            TLabelData — 统一标注容器
        """
        if not HAS_H5PY:
            raise ImportError(
                "UniVTAC 适配器需要 h5py: pip install tlabel[univtac]"
            )

        h5_path = Path(file_path)
        if not h5_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 运行时状态
        depth_prev = {}
        marker_prev = {}
        contact_state_prev = {}

        frames = []

        with h5py.File(h5_path, 'r') as f:
            T = self._get_num_frames(f)

            # v0.23: enumerate sensors via the tactile subgroup directly.
            # (Membership checks against the root group with a full path like
            # 'tactile/<key>' are unreliable across h5py/HDF5 versions and the
            # check must run while the file is still open.)
            tactile_group = f['tactile'] if 'tactile' in f else None
            sensor_ids = [k for k in SENSOR_CONFIG
                          if tactile_group is not None and k in tactile_group]

            # 验证传感器存在
            if tactile_group is None or sensor_id not in tactile_group:
                raise ValueError(
                    f"传感器 '{sensor_id}' 不存在，可用: {sensor_ids}"
                )

            # v0.23: infer marker_count from the actual marker dataset
            # shape (T, 2, marker_size, 2); fall back to SENSOR_CONFIG.
            marker_count = self._detect_marker_count(f, sensor_id)
            if marker_count is None:
                marker_count = SENSOR_CONFIG[sensor_id]['marker_count']

            for t in range(T):
                frame = self._convert_frame(
                    f, t, T, sensor_id,
                    depth_prev, marker_prev, contact_state_prev
                )
                if frame is not None:
                    frames.append(frame)

        # 构建 TLabelData
        sensor_cfg = SENSOR_CONFIG[sensor_id]
        # v0.26（D8）：三态字段，只有明确的 True 才算接触帧。
        contact_count = sum(
            1 for fr in frames if fr.contact is True
        )

        sensor_info = {
            "type": "vision-based_tactile",
            "model": sensor_cfg['name'],
            "manufacturer": "GelSight Inc.",
            "modality": "vision-based_tactile",
            "layout": {
                "type": "single_sensor",
                "sensor_id": sensor_id,
                "resolution": f"{sensor_cfg['resolution'][0]}x{sensor_cfg['resolution'][1]}",
                "marker_count": int(marker_count),
                "sampling_rate_hz": sensor_cfg['frame_rate'],
            }
        }

        episode_info = {
            "source": "univtac/UniVTAC",
            "source_file": h5_path.name,
            "total_frames": len(frames),
            "original_frames": T,
            "sensor_ids": sensor_ids,
        }

        return TLabelData(
            frames=frames,
            sensor_info=sensor_info,
            episode_info=episode_info,
            capabilities=self.get_capabilities(),
            field_provenance=self.get_field_provenance(),
            # v3.0：sensor_specific 元数据随数据走，桥接层按它把裸值
            # 包装成 TL-9.5-3 要求的五键结构。
            sensor_specific_meta=self.get_sensor_specific_meta(),
        )

    # ======================== 帧转换 ========================

    def _convert_frame(self, f, t, T, sensor_id,
                       depth_prev, marker_prev, contact_state_prev):
        """转换单帧 HDF5 → TLabelFrame"""
        sensor_path = f'tactile/{sensor_id}'
        timestamp = float(f['step'][t]) if 'step' in f else float(t)

        # 获取 pose
        pose = None
        if f'{sensor_path}/pose' in f:
            p = f[f'{sensor_path}/pose'][t]
            pose = [float(v) for v in p]

        # 计算 22 维特征
        tlabel_v2, extras = self._compute_all_features(
            f, sensor_path, sensor_id, t, T,
            depth_prev, marker_prev, contact_state_prev
        )

        # 操作阶段
        phase = self._get_phase(f, t)

        # 置信度：基于接触状态
        confidence = self._compute_confidence(tlabel_v2)

        # sensor_specific: 额外信息
        sensor_specific = {}
        # v3.0：force_magnitude 与 object_deformation 已从标准字段撤下
        # （无量纲估算 / 图像 RMS），原值留在这里，标明它是什么。
        if tlabel_v2.get('force_magnitude') is not None:
            sensor_specific['force_estimate_dimensionless'] = round(
                float(tlabel_v2['force_magnitude']), 4)
            sensor_specific['force_estimate_unit'] = (
                'arbitrary (depth-delta derived), not newtons')
        if tlabel_v2.get('deformation_magnitude') is not None:
            sensor_specific['deformation_image_rms'] = round(
                float(tlabel_v2['deformation_magnitude']), 4)
            sensor_specific['deformation_image_rms_unit'] = '1 (image intensity RMS)'
        if pose:
            sensor_specific['pose'] = pose
        if extras.get('deformation_magnitude_peak') is not None:
            sensor_specific['deformation_magnitude_peak'] = extras['deformation_magnitude_peak']
        if extras.get('centroid_y') is not None:
            sensor_specific['centroid_y'] = extras['centroid_y']
        if f'actor' in f:
            # 物体位姿。键名带物体名，所以直接在产出处写成结构化条目——
            # 动态键无法在 SENSOR_SPECIFIC_META 里预先声明（TL-9.5-3 要求
            # 五键齐全，桥接层对没声明的裸值只能原样带过并报错）。
            for obj_name in f['actor'].keys():
                if f'actor/{obj_name}' in f:
                    obj_pose = f[f'actor/{obj_name}'][t]
                    sensor_specific[f'actor_{obj_name}'] = {
                        "value": [float(v) for v in obj_pose],
                        "unit": "1",
                        "definition": f"被操作物体 {obj_name} 的位姿原始值，"
                                      f"维度与单位由数据集定义",
                        "method_id": "univtac_actor_pose_raw",
                        "namespace": "univtac",
                    }
                    break  # 只取第一个物体的位姿

        # 末端执行器
        if 'embodiment/ee' in f:
            ee = f['embodiment/ee'][t]
            sensor_specific['ee_pose'] = [float(v) for v in ee]
        if 'embodiment/joint' in f:
            joint = f['embodiment/joint'][t]
            sensor_specific['joint_states'] = [float(v) for v in joint]

        return TLabelFrame(
            frame_idx=t,
            timestamp_s=timestamp,
            # 走 extract_schema 而不是裸 from_tlabel_v1：后者会丢掉
            # shear 合成 force_vector、slip_velocity 和 compliance_level 增强。
            schema_v2=self.extract_schema(
                self._v2_for_schema(tlabel_v2, extras),
                out_extras=sensor_specific,
            ),
            manipulation_phase=phase,
            confidence=confidence,
            sensor_specific=sensor_specific if sensor_specific else None,
        )

    @staticmethod
    def _v2_for_schema(tlabel_v2: Dict, extras: Dict) -> Dict:
        """把 sensor_specific 里的 centroid_y 附到 flat dict 上再交给 extract_schema。

        centroid_y 是二维质心的第二分量，但它不在 22 维 tlabel_v2 里（22 维只有
        centroid_x）。extract_schema 的 dict 分支读不到 sensor_specific，
        所以在这里显式带过去。
        """
        d = dict(tlabel_v2)
        d["centroid_y"] = extras.get("centroid_y")
        return d

    # ======================== 22维特征计算 ========================

    def _compute_all_features(self, f, sensor_path, sensor_id, t, T,
                               depth_prev, marker_prev, contact_state_prev):
        """计算完整 22 维 TLabel v2 特征 + 额外字段"""
        tlabel_v2 = {
            "contact": 0.0, "deformation_magnitude": 0.0,
            "force_magnitude": 0.0, "force_peak": 0.0,
            "force_direction": 0.0, "slip_entropy": 0.0,
            "slip_event": 0.0, "texture_energy": 0.0,
            "edge_density": 0.0, "contact_area": 0.0,
            "centroid_x": 0.0,
            "normal_field_magnitude": 0.0, "normal_field_variance": 0.0,
            "shear_field_magnitude": 0.0, "shear_field_direction": 0.0,
            "delta_force_normal": 0.0, "delta_force_shear": 0.0,
            "friction_cone_ratio": 0.0,
            "optical_flow_magnitude": 0.0, "optical_flow_direction": 0.0,
            "temporal_deformation_rate": 0.0, "contact_transition": 0.0,
        }
        extras = {"deformation_magnitude_peak": None, "centroid_y": None}

        # ---- 从 depth 计算 ----
        depth = self._read_depth(f, sensor_path, t)
        if depth is not None:
            # contact
            contact = self._compute_contact(depth)
            tlabel_v2['contact'] = float(contact['contact_binary'])
            in_contact = bool(contact['in_contact'])

            # deformation
            defo = self._compute_deformation(depth)
            tlabel_v2['deformation_magnitude'] = defo['magnitude']
            extras['deformation_magnitude_peak'] = defo['peak']

            # contact_area
            area = self._compute_contact_area(depth)
            tlabel_v2['contact_area'] = area['pixel_count']

            # normal field
            nf = self._compute_normal_field(depth)
            tlabel_v2['normal_field_magnitude'] = nf['magnitude']
            tlabel_v2['normal_field_variance'] = nf['variance']

            # centroid
            cent = self._compute_centroid(depth)
            tlabel_v2['centroid_x'] = cent['x']
            extras['centroid_y'] = cent['y']

            # edge_density & texture_energy
            edge = self._compute_edge_density(depth)
            tlabel_v2['edge_density'] = edge['density']
            tlabel_v2['texture_energy'] = edge['energy']

            # 保存状态
            contact_state_prev[sensor_id] = in_contact

            # ---- 帧间特征 (需要上一帧 depth) ----
            depth_prev_frame = None
            if t > 0:
                depth_prev_frame = self._read_depth(f, sensor_path, t - 1)

            if depth_prev_frame is not None:
                # force direction from depth delta
                fd = self._compute_force_direction(depth, depth_prev_frame)
                tlabel_v2['force_magnitude'] = fd['force_magnitude']
                tlabel_v2['force_peak'] = fd['force_peak']
                tlabel_v2['force_direction'] = fd['force_direction']

                # delta forces
                dd = self._compute_delta_force(depth, depth_prev_frame)
                tlabel_v2['delta_force_normal'] = dd['normal']
                tlabel_v2['delta_force_shear'] = dd['shear']
                tlabel_v2['temporal_deformation_rate'] = dd['temporal_rate']

                # friction_cone_ratio
                fm = tlabel_v2['force_magnitude']
                sm = 0.0  # 下面 marker 计算后会更新
                if sm > 1e-6:
                    tlabel_v2['friction_cone_ratio'] = fm / sm

                # contact_transition
                prev_contact = contact_state_prev.get(sensor_id, False)
                ct = self._contact_transition(prev_contact, in_contact)
                tlabel_v2['contact_transition'] = ct

            depth_prev[sensor_id] = depth

        # ---- 从 marker 计算 ----
        marker = self._read_marker(f, sensor_path, t)
        if marker is not None:
            # slip
            slip = self._compute_slip(marker, marker_prev.get(sensor_id))
            tlabel_v2['slip_event'] = float(slip['event'])
            tlabel_v2['slip_entropy'] = slip['entropy']

            # optical flow
            of = self._compute_optical_flow(marker, marker_prev.get(sensor_id))
            tlabel_v2['optical_flow_magnitude'] = of['magnitude']
            tlabel_v2['optical_flow_direction'] = of['direction']

            # shear
            sh = self._compute_shear(marker, marker_prev.get(sensor_id))
            tlabel_v2['shear_field_magnitude'] = sh['magnitude']
            tlabel_v2['shear_field_direction'] = sh['direction']

            # 更新 friction_cone_ratio (现在有 shear 了)
            if t > 0 and depth is not None:
                fm = tlabel_v2['force_magnitude']
                sm = sh['magnitude']
                nm = tlabel_v2['normal_field_magnitude']
                if nm > 1e-6:
                    tlabel_v2['friction_cone_ratio'] = min(fm / nm, 10.0)
                elif sm > 1e-6:
                    tlabel_v2['friction_cone_ratio'] = float('inf')
                # 否则保持 0.0

            marker_prev[sensor_id] = marker

        return tlabel_v2, extras

    # ======================== Depth 特征方法 ========================

    def _compute_contact(self, depth):
        baseline = np.median(depth)
        threshold = baseline * 0.05
        contact_pixels = np.sum(depth > (baseline + threshold))
        ratio = contact_pixels / depth.size
        return {
            'contact_binary': 1 if ratio > 0.01 else 0,
            'in_contact': ratio > 0.01,
        }

    def _compute_deformation(self, depth):
        baseline = np.median(depth)
        deformation = np.maximum(depth - baseline, 0)
        return {
            'magnitude': round(float(np.mean(deformation)), 4),
            'peak': round(float(np.max(deformation)), 4),
        }

    def _compute_contact_area(self, depth):
        baseline = np.median(depth)
        threshold = baseline * 0.05
        mask = depth > (baseline + threshold)
        return {'pixel_count': float(np.sum(mask))}

    def _compute_normal_field(self, depth):
        gy, gx = np.gradient(depth)
        normal_mag = np.sqrt(gx**2 + gy**2)
        return {
            'magnitude': round(float(np.mean(normal_mag)), 4),
            'variance': round(float(np.var(normal_mag)), 4),
        }

    def _compute_centroid(self, depth):
        baseline = np.median(depth)
        threshold = baseline * 0.05
        mask = (depth > (baseline + threshold)).astype(float)
        total = np.sum(mask)
        if total < 1:
            # 没有任何像素超过阈值 = 形变未知，不是「形变在原点」（P9 同型）
            return {'x': None, 'y': None}
        y_coords, x_coords = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
        cx = float(np.sum(x_coords * mask) / total)
        cy = float(np.sum(y_coords * mask) / total)
        return {'x': round(cx, 2), 'y': round(cy, 2)}

    def _compute_edge_density(self, depth):
        gy, gx = np.gradient(depth)
        edges = np.sqrt(gx**2 + gy**2)
        threshold = np.percentile(edges, 90)
        density = float(np.sum(edges > threshold)) / edges.size
        energy = float(np.sum(edges**2)) / edges.size
        return {'density': round(density, 4), 'energy': round(energy, 4)}

    def _compute_force_direction(self, depth_curr, depth_prev):
        delta = depth_curr - depth_prev
        force_mag = float(np.sqrt(np.sum(delta**2)))
        force_peak = float(np.max(np.abs(delta)))
        gy, gx = np.gradient(delta)
        direction = float(np.degrees(np.arctan2(np.sum(gy), np.sum(gx))))
        return {
            'force_magnitude': round(force_mag, 4),
            'force_peak': round(force_peak, 4),
            'force_direction': round(direction, 2),
        }

    def _compute_delta_force(self, depth_curr, depth_prev):
        delta = depth_curr - depth_prev
        normal = float(np.mean(np.abs(delta)))
        gy, gx = np.gradient(delta)
        shear = float(np.mean(np.sqrt(gx**2 + gy**2)))
        temporal_rate = float(np.mean(delta))
        return {
            'normal': round(normal, 4),
            'shear': round(shear, 4),
            'temporal_rate': round(temporal_rate, 4),
        }

    def _contact_transition(self, prev, curr):
        if not prev and curr:
            return 1.0
        elif prev and not curr:
            return -1.0
        elif prev and curr:
            return 0.5
        return 0.0

    # ======================== Marker 特征方法 ========================

    def _compute_slip(self, marker, prev_marker):
        if prev_marker is None:
            return {'event': 0, 'entropy': 0.0}
        curr_pos = marker[1]   # (1200, 2) 当前帧
        prev_pos = prev_marker[1] if prev_marker.ndim == 3 else marker[0]  # 上一帧
        displacement = curr_pos - prev_pos
        distances = np.sqrt(np.sum(displacement**2, axis=1))
        slip_threshold = 2.0
        slip_markers = distances > slip_threshold
        event = 1 if np.sum(slip_markers) > 10 else 0
        if np.sum(slip_markers) > 0:
            slip_dist = distances[slip_markers]
            hist, _ = np.histogram(slip_dist, bins=10, density=True)
            hist = hist[hist > 0]
            hist = hist / np.sum(hist)
            entropy = -float(np.sum(hist * np.log2(hist + 1e-10)))
        else:
            entropy = 0.0
        return {'event': event, 'entropy': round(entropy, 4)}

    def _compute_optical_flow(self, marker, prev_marker):
        if prev_marker is None:
            return {'magnitude': 0.0, 'direction': 0.0}
        curr_pos = marker[1]
        prev_pos = prev_marker[1] if prev_marker.ndim == 3 else marker[0]
        disp = curr_pos - prev_pos
        mags = np.sqrt(np.sum(disp**2, axis=1))
        mean_mag = float(np.mean(mags))
        valid = mags > 1e-6
        if np.any(valid):
            angles = np.arctan2(disp[valid, 1], disp[valid, 0])
            direction = float(np.degrees(np.arctan2(
                np.mean(np.sin(angles)), np.mean(np.cos(angles))
            )))
        else:
            direction = 0.0
        return {'magnitude': round(mean_mag, 4), 'direction': round(direction, 2)}

    def _compute_shear(self, marker, prev_marker):
        if prev_marker is None:
            return {'magnitude': 0.0, 'direction': 0.0}
        curr_pos = marker[1]
        prev_pos = prev_marker[1] if prev_marker.ndim == 3 else marker[0]
        disp = curr_pos - prev_pos
        mags = np.sqrt(np.sum(disp**2, axis=1))
        shear_mag = float(np.mean(mags))
        valid = mags > 1e-6
        if np.any(valid):
            angles = np.arctan2(disp[valid, 1], disp[valid, 0])
            shear_dir = float(np.degrees(np.arctan2(
                np.mean(np.sin(angles)), np.mean(np.cos(angles))
            )))
        else:
            shear_dir = 0.0
        return {'magnitude': round(shear_mag, 4), 'direction': round(shear_dir, 2)}

    # ======================== 辅助方法 ========================

    def _get_num_frames(self, f):
        if 'step' in f:
            return len(f['step'])
        for key in f.keys():
            ds = f[key]
            if isinstance(ds, h5py.Dataset) and ds.ndim >= 1:
                return ds.shape[0]
        return 0

    def _get_phase(self, f, t):
        if 'atom/tag' not in f:
            return 'idle'
        tag = f['atom/tag'][t]
        if isinstance(tag, bytes):
            return TAG_TO_PHASE.get(tag, tag.decode('utf-8', errors='replace'))
        return TAG_TO_PHASE.get(tag, str(tag))

    def _read_depth(self, f, sensor_path, t):
        path = f'{sensor_path}/depth'
        if path in f:
            data = f[path][t]
            if data.ndim == 2:
                return data
        return None

    def _read_marker(self, f, sensor_path, t):
        path = f'{sensor_path}/marker'
        if path in f:
            data = f[path][t]
            if data.ndim == 3:
                return data
        return None

    def _detect_marker_count(self, f, sensor_id):
        """v0.23: infer marker count from the marker dataset shape.

        UniVTAC marker datasets have shape (T, 2, marker_size, 2); the number
        of markers is shape[2]. Returns None when the dataset is missing or
        the shape does not match, so callers can fall back to SENSOR_CONFIG.
        """
        path = f'tactile/{sensor_id}/marker'
        if path in f:
            shape = f[path].shape
            if len(shape) == 4:
                return int(shape[2])
        return None

    def _compute_confidence(self, tlabel_v2):
        contact = tlabel_v2.get('contact', 0)
        slip = tlabel_v2.get('slip_event', 0)
        if contact < 0.5 and slip < 0.5:
            return 0.95
        if contact > 0.5 and slip < 0.5:
            return 0.85
        if contact > 0.5 and slip > 0.5:
            return 0.6
        return 0.75

