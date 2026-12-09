"""
GelSight/DIGIT 适配器 — 将force pkl数据转换为TLabelData

复用gelsight_adapter.py的核心逻辑，封装为BaseAdapter接口。
DIGIT与GelSight共用此适配器（force数据集schema一致）。
"""

import pickle
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List

from tlabel.adapters.base import BaseAdapter
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _decode_jpeg(raw_bytes):
    if not HAS_CV2:
        return None
    try:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except:
        return None


def _get_background(images_list, sample_size=50):
    n = len(images_list)
    if n == 0:
        return None
    np.random.seed(42)
    sample_idx = np.random.choice(n, min(sample_size, n), replace=False)
    sample_imgs = []
    for idx in sample_idx:
        img = _decode_jpeg(images_list[idx])
        if img is not None:
            sample_imgs.append(img.astype(np.float32))
    if not sample_imgs:
        return None
    return np.median(np.stack(sample_imgs, axis=0), axis=0)


def _bg_subtract(img, bg):
    if bg is None:
        return img.astype(np.float32) if img is not None else None
    return img.astype(np.float32) - bg


def _compute_normal_field(diff_img):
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


def _extract_tlabel_v2(diff_img, is_contact, delta_mag_shear=None,
                        delta_mag_normal=None, coef_friction=None,
                        prev_diff_img=None,
                        # --- 时序4维新参数 ---
                        optical_flow_magnitude=0.0,
                        optical_flow_direction=0.0,
                        temporal_deformation_rate=0.0,
                        contact_transition=0.0):
    """从单帧背景减除后的图像提取TLabel v2 22维特征"""
    empty = {k: 0.0 for k in [
        "contact", "deformation_magnitude", "force_peak",
        "force_direction", "slip_entropy", "slip_event", "texture_energy",
        "edge_density", "contact_area", "centroid_x",
        "normal_field_magnitude", "normal_field_variance",
        "shear_field_magnitude", "shear_field_direction",
        "delta_force_normal", "delta_force_shear", "friction_cone_ratio",
        # --- 时序4维 ---
        "optical_flow_magnitude", "optical_flow_direction",
        "temporal_deformation_rate", "contact_transition",
        # --- v0.7: force_magnitude 诚实替代 ---
        "deformation_magnitude_peak",
    ]}

    if diff_img is None or diff_img.size == 0:
        # even no_contact frames need global stats for classifier
        return empty

    gray = np.mean(diff_img, axis=2)

    contact = float(is_contact)
    deformation_mag = float(np.sqrt(np.mean(diff_img**2)))
    # P9/T0-7：删掉 force_mag = deformation_mag 的别名。图像形变 RMS 不是力，
    # 保留这个别名只会诱导下游把它当力用。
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
    # v3.0：y 分量。此前这个适配器只算了 x（沿列加权），y 在出口处被硬编码成
    # 0.5 —— 于是二维位置退化成一维。图像本身有行维度，y 是能算的，只是模板里
    # 漏了。补上之后 sensor_specific 里有一份真正的二维归一化坐标。
    row_sums = np.sum(np.abs(gray), axis=1)
    centroid_y = float(np.average(np.arange(gray.shape[0]), weights=row_sums)) / gray.shape[0] if row_sums.sum() > 0 else 0.5

    nf_mag, nf_var = _compute_normal_field(diff_img)
    sf_mag, sf_dir = _compute_shear_field(diff_img)

    if delta_mag_normal is not None:
        delta_fn = float(delta_mag_normal)
    elif prev_diff_img is not None:
        prev_gray = np.mean(prev_diff_img, axis=2)
        delta_fn = float(np.sqrt(np.mean((gray - prev_gray)**2)))
    else:
        delta_fn = 0.0

    if delta_mag_shear is not None:
        delta_fs = float(delta_mag_shear)
    elif prev_diff_img is not None:
        prev_sf = _compute_shear_field(prev_diff_img)[0]
        delta_fs = abs(sf_mag - prev_sf)
    else:
        delta_fs = 0.0

    friction_ratio = sf_mag / nf_mag if nf_mag > 1e-6 else 0.0

    return {
        "contact": contact,
        "deformation_magnitude": round(deformation_mag, 4),
        # TODO(阶段2)：此值当前等于 deformation_magnitude（RMS），并非真正的
        # 峰值，命名与值不符。改值会改动 22 维特征数值、影响既有 classifier
        # 训练一致性，阶段 0 只做标记不改数值。
        "deformation_magnitude_peak": round(deformation_mag, 4),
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
        # --- 时序4维 ---
        "optical_flow_magnitude": round(optical_flow_magnitude, 4),
        "optical_flow_direction": round(optical_flow_direction, 2),
        "temporal_deformation_rate": round(temporal_deformation_rate, 4),
        "contact_transition": round(contact_transition, 4),
    }


def _infer_phases(frames_info):
    """从接触状态推断操作阶段"""
    phases = []
    current = "idle"
    for fi in frames_info:
        ic, is_slip = fi["is_contact"], fi["is_slip"]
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


class GelSightAdapter(BaseAdapter):
    """GelSight/DIGIT force pkl → TLabelData

    Compliance Level: L3（有标定力向量，`load()` 正常路径）/ L1（无标定数据）

    P9/T0-7 修正：此前 ``force_magnitude`` 填的是 ``deformation_magnitude``
    （图像强度 RMS，无量纲），而数据集本身就带标定力向量 ``traj["forces"]``
    —— 放着真力数据不用，反而拿形变冒充力。现在改为：

    - 有 ``force_vector_N``：``force_magnitude`` = 力向量 **z 分量**（真实 SI
      牛顿值；取分量而非模长，见 TL-5.3-2），``compliance_level`` = L3
    - 无：``force_magnitude`` = None，``compliance_level`` = L1
    """

    default_compliance_level: str = "L1"

    @property
    def name(self) -> str:
        return "gelsight"

    @property
    def supported_extensions(self):
        return [".pkl", ".pickle"]

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: GelSight/DIGIT 是视觉触觉：图像本身不是力，力是数据集另给的。所以
    #: 这里有一条特别需要说清的边界 —— `contact` 和 `force_vector` **不是**
    #: 本适配器从图像算出来的，而是 pkl 里原样带的标注/标定值。我们只是搬运，
    #: 不知道上游怎么得到的，所以两者都声明 `externally_supplied` 而不是
    #: `direct_measurement`。说成「直接测量」会把上游的未知方法伪装成我们的
    #: 已知通道，那是造假。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        # contact 来自 pkl 的 `in_contact` 数组（load() 里
        # `ic = bool(in_contact[gidx])`）。数据集怎么判出这个布尔值的，
        # 适配器没有依据——可能是力阈值，也可能是人工标注。不猜，按外部
        # 供给记录。要升级成 derived 或 human_annotation，得先找到数据集
        # 的标注说明。
        "contact": {
            "type": "externally_supplied",
            "source_id": "facebook/digit-force-estimation:in_contact",
        },
        # force_vector 来自 pkl 的 `traj["forces"]`，是数据集用外部力传感器
        # 同步采集的标定真值（这正是这个数据集存在的意义：给图像配真力）。
        # 对本适配器而言是外部供给——我们没有测力通道，只读了别人的结果。
        "force_vector": {
            "type": "externally_supplied",
            "source_id": "facebook/digit-force-estimation:trajectories.forces",
        },
        # normal_force = |Fz|，从 force_vector 取 z 分量再取绝对值。
        # TL-5.3-2 禁止用模长，这里取分量。abs 是因为法向力方向由
        # normal_reference 定义，符号没有信息量（按压 vs 拉扯在视觉触觉里
        # 不可分）。
        "normal_force": {
            "type": "derived_measurement",
            "input_refs": ["force_vector"],
            "method_id": "normal_component_of_force_vector",
            "method_params": {"axis": "z", "abs": True},
            # TL-9.4-1 / TL-5.3-3：法向基准。含义是「法向 = 坐标系里声明为
            # nominal_surface_normal 的那个轴」，即下面 FRAMES_OF_REFERENCE
            # 的 z 轴。校验器据此复算 |F·n| 与 normal_force 比对，两边必须一致。
            "normal_reference": "sensor_surface_nominal",
        },
        # slip_event 直接取 pkl 里数据集标注的 `slip_label`，是外部提供的
        # 真实滑移标注，不是本适配器推出来的。TL-5.6-1 允许 externally_supplied
        # （只禁止 direct_measurement）。
        #
        # 原实现用的是图像梯度角方差代理 var(atan2(gy,gx))/100 > 0.5，但该
        # 代理量上界只有 0.0987，恒 False；数据集标注一直躺在 sensor_specific
        # 里没被用上。代理量本身仍留在 sensor_specific.slip_label 旁边供参考。
        "slip_event": {
            "type": "externally_supplied",
            "source_id": "gelsight/slip_label",
        },
    }

    #: 坐标系声明（V3 TL-8.1-2）。力向量来自 pkl 的 [Fx, Fy, Fz]，定义在
    #: 传感器局部坐标系，z 轴垂直于 DIGIT/GelSight 凝胶表面（数据集的力
    #: 就是按这个约定标定的，见 `delta_mag_normal` / `delta_mag_shear`
    #: 对法向/切向的区分）。
    #:
    #: 只声明 3D。contact_centroid 恒 None（caps 里就是 False，没有物理
    #: 尺寸转不了 mm），不声明 2D 坐标系。
    FRAMES_OF_REFERENCE: List[Dict[str, Any]] = [
        {
            "frame_id": "gelsight_sensor_surface",
            "dimension": 3,
            "frame_type": "sensor_local",
            "handedness": "right",
            "axes": {
                "x": "tangential_in_plane_1",
                "y": "tangential_in_plane_2",
                "z": "nominal_surface_normal",
            },
            "reference_object": "GelSight/DIGIT gel surface",
        },
    ]

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """四个字段的来源。

        `contact` / `force_vector` 是外部供给（数据集原样带的标注与标定力），
        `normal_force` / `slip_event` 是本适配器派生的。`contact_centroid`
        等恒 None 的字段不写条目。
        """
        return self.FIELD_PROVENANCE

    def get_frames_of_reference(self) -> List[Dict[str, Any]]:
        """坐标系声明。随数据走，桥接层据此给 force_vector 填 frame 引用。"""
        return self.FRAMES_OF_REFERENCE

    def extract_schema(self, raw_frame_data) -> TLabelSchemaV2:
        """将原始数据帧转换为 TLabel Schema V2（14维）

        参数:
            raw_frame_data: dict，包含以下键：
                - diff_img: ndarray 或 None 背景减除后的图像
                - is_contact: bool 是否接触
                - force_vector_N: list[float] 或 None [Fx,Fy,Fz] 标定力向量
                - slip_label: bool 或 None 数据集标注的滑移标签（slip_event 来源）
                - delta_mag_shear: float 或 None
                - delta_mag_normal: float 或 None
                - coef_friction: float 或 None
                - prev_diff_img: ndarray 或 None 上一帧背景减除图像
                - optical_flow_magnitude: float（默认0.0）
                - optical_flow_direction: float（默认0.0）
                - temporal_deformation_rate: float（默认0.0）
                - contact_transition: float（默认0.0）

        返回:
            TLabelSchemaV2 — L3（有标定力向量时）或 L1（无），
            force_magnitude 取力向量 z 分量（无标定数据时为 None；不用模长，
            见 TL-5.3-2），
            object_deformation 恒为 None（图像强度 RMS 无量纲，不是毫米；
            原值见帧级 sensor_specific.deformation_image_rms）
        """
        # 复用现有模块级 _extract_tlabel_v2 函数获取22维dict
        tlabel_v2 = _extract_tlabel_v2(
            diff_img=raw_frame_data["diff_img"],
            is_contact=raw_frame_data["is_contact"],
            delta_mag_shear=raw_frame_data.get("delta_mag_shear"),
            delta_mag_normal=raw_frame_data.get("delta_mag_normal"),
            coef_friction=raw_frame_data.get("coef_friction"),
            prev_diff_img=raw_frame_data.get("prev_diff_img"),
            optical_flow_magnitude=raw_frame_data.get("optical_flow_magnitude", 0.0),
            optical_flow_direction=raw_frame_data.get("optical_flow_direction", 0.0),
            temporal_deformation_rate=raw_frame_data.get("temporal_deformation_rate", 0.0),
            contact_transition=raw_frame_data.get("contact_transition", 0.0),
        )

        contact = float(tlabel_v2["contact"]) > 0.5
        centroid_x = tlabel_v2.get("centroid_x", 0.5)
        centroid_y = tlabel_v2.get("centroid_y", 0.5)
        deformation = float(tlabel_v2["deformation_magnitude"])

        # 判断是否有标定力向量 → 动态升级 compliance_level
        force_vector_N = raw_frame_data.get("force_vector_N")
        if force_vector_N is not None and len(force_vector_N) == 3:
            compliance_level = "L3"
            force_vector = [float(v) for v in force_vector_N]
            # force_magnitude 取力向量的 **z 分量**，不是模长。
            #
            # TL-5.3-2 明确禁止用 ‖F‖ = √(Fx²+Fy²+Fz²) 当法向力：只要 F 有
            # 切向分量，模长就严格大于法向分量，而这个偏大的数看起来永远
            # 合理，下游无从察觉。此前这里填的正是模长（P9/T0-7 把
            # deformation_magnitude 换成模长，只解决了「用形变冒充力」，
            # 没解决「用合力冒充法向力」）。
            #
            # 取 z 的依据：pkl 的 forces 是 [Fx, Fy, Fz]（见 extract_schema
            # 的 raw_frame_data 说明），数据集出自 facebook/digit-force-
            # estimation（Meta FAIR），其力向量定义在传感器局部坐标系、
            # z 轴垂直于 DIGIT/GelSight 传感面。若换成轴序不同的数据集，
            # 这里和 FIELD_PROVENANCE 的 normal_reference、以及
            # FRAMES_OF_REFERENCE 的 z 轴语义必须同步改。
            force_magnitude = abs(float(force_vector[2]))
        else:
            compliance_level = self.default_compliance_level
            force_vector = None
            # P9/T0-7：无标定力数据时必须是 None。图像形变 RMS 不是力，
            # 填进单位 N 的字段等于让下游把无量纲读数当牛顿值。
            force_magnitude = None

        # slip_event 用 pkl 里数据集标注的 slip_label（真实标注）。
        # 原实现是 `var(arctan2(gy,gx)) / 100 > 0.5`，而该代理量的值域上界
        # 是 π²/100 ≈ 0.0987（arctan2 落在 [−π, π]，Popoviciu 界 (2π)²/4），
        # 数学上不可能超过 0.5 —— 声明了能力却恒 False，是静默失效。
        # 数据集没给标注时置 None（看不到 ≠ 确定没滑，TL-4.5-2）。
        _slip_label = raw_frame_data.get("slip_label")
        _slip_event = (bool(_slip_label)
                       if isinstance(_slip_label, (bool, np.bool_)) else None)

        return TLabelSchemaV2(
            contact=contact,
            # v3.0：TL-5.2-2 要求毫米。这里只有 0-1 归一化坐标，pkl 里也没有
            # 敏感面的物理尺寸，转不了 mm。TL-5.2-7 规定转不了就必须置 null
            # 并标 unsupported，归一化坐标留在 sensor_specific。
            # 原实现是 [centroid_x, 0.5] —— y 硬编码，二维退化成一维。
            contact_centroid=None,
            contact_region=None,
            force_magnitude=force_magnitude,
            force_vector=force_vector,
            torque_vector=None,
            slip_event=_slip_event,
            slip_velocity=None,
            manipulation_phase=None,
            texture_class=None,
            # v0.26（V3.0 对齐）：这里以前填的是图像强度 RMS —— 无量纲，
            # 而 object_deformation 的单位是 mm，语义是「物体形变」。
            # 相机看到的是传感器弹性体的亮度变化，不是物体被压下去多少毫米。
            # 填进去等于把无量纲读数当长度交给下游。原值移到
            # sensor_specific.deformation_image_rms，并带上单位与方法标识。
            object_deformation=None,
            temperature=None,
            confidence=0.8 if contact else 0.95,
            compliance_level=compliance_level,
            raw_sensor_values={
                "deformation_magnitude": round(deformation, 4),
                "deformation_magnitude_unit": "image intensity RMS (dimensionless)",
            },
        )

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        视觉触觉（GelSight / DIGIT）。

        P9/T0-7：``force_magnitude`` 与 ``force_vector`` 都是**条件能力** ——
        仅当 pkl 携带标定 ``force_vector_N`` 时产出（此时 force_magnitude 取
        力向量的 z 分量，不是模长）。``load()`` 正常路径总是带标定力，故声明为 True；
        裸调 ``extract_schema()`` 且无标定数据时会退化为 None。
        """
        return {
            "contact": True,
            # v3.0：False。只有 0-1 归一化坐标，没有物理尺寸，转不了 mm
            # （TL-5.2-2 / TL-5.2-7）。归一化值在 sensor_specific 里。
            "contact_centroid": False,
            "contact_region": False,
            "force_magnitude": True,  # 条件：由 force_vector_N 的 z 分量算出（非模长）
            "force_vector": True,  # 条件：pkl 含 force_vector_N 时产出 3D 力
            "torque_vector": False,
            # 条件能力：pkl 含数据集标注 slip_label 时产出（load 正常路径总是有）
            "slip_event": True,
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
            "manufacturer": "GelSight Inc.",
        }

    def load(self, file_path: str,
             trajectory_id: Optional[int] = None,
             **kwargs) -> TLabelData:
        pkl_path = Path(file_path)

        # 检测传感器类型
        is_digit = "digit" in str(pkl_path).lower()
        sensor_model = "DIGIT" if is_digit else "GelSight Mini"
        sensor_res = "160x120" if is_digit else "240x320"
        sample_rate = 60 if is_digit else 25

        # 加载标签数据
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        if "trajectories" not in data or "in_contact" not in data:
            raise ValueError("不是有效的GelSight/DIGIT force数据格式")

        in_contact = data["in_contact"]
        trajectories = data["trajectories"]
        traj_keys = sorted(trajectories.keys(), key=lambda x: int(x) if isinstance(x, str) else x)

        if not traj_keys:
            raise ValueError("数据中没有轨迹")

        selected_key = trajectory_id if trajectory_id is not None else traj_keys[0]
        if selected_key not in trajectories:
            raise ValueError(f"轨迹 {selected_key} 不存在")

        traj = trajectories[selected_key]
        indexes = traj["indexes"]
        forces = traj["forces"]
        slip_label = traj["slip_label"]
        poses = traj.get("poses", None)
        delta_mag_shear = traj.get("delta_mag_shear", None)
        delta_mag_normal = traj.get("delta_mag_normal", None)
        coef_friction = traj.get("coef_friction", None)

        n_frames = min(len(indexes), len(forces), len(slip_label))

        # 加载图像数据（同目录下的dataset_gelsight_XX.pkl）
        image_dir = pkl_path.parent
        all_images = []
        for i in ["00", "01", "02", "03"]:
            img_file = image_dir / f"dataset_gelsight_{i}.pkl"
            if not img_file.exists():
                # 也试试digit
                img_file = image_dir / f"dataset_digit_{i}.pkl"
            if not img_file.exists():
                continue
            with open(img_file, "rb") as f:
                batch = pickle.load(f)
            if isinstance(batch, np.ndarray):
                batch = list(batch)
            all_images.extend(batch)

        # 计算背景
        background = _get_background(all_images, sample_size=100) if all_images else None

        # 构建帧信息
        frames_info = []
        for i in range(n_frames):
            gidx = indexes[i]
            ic = bool(in_contact[gidx]) if gidx < len(in_contact) else False
            frames_info.append({
                "global_idx": gidx,
                "is_contact": ic,
                "is_slip": bool(slip_label[i]),
                "delta_mag_shear": float(delta_mag_shear[i]) if delta_mag_shear is not None and i < len(delta_mag_shear) else None,
                "delta_mag_normal": float(delta_mag_normal[i]) if delta_mag_normal is not None and i < len(delta_mag_normal) else None,
                "coef_friction": float(coef_friction) if coef_friction is not None else None,
            })

        phases = _infer_phases(frames_info)

        # 提取TLabel v2特征
        tlabel_frames = []
        prev_diff = None
        prev_img = None
        prev_contact = 0.0
        prev_contact_area = 0.0
        prev_deformation = 0.0
        dt = 1.0 / sample_rate  # 帧间隔

        for i, fi in enumerate(frames_info):
            gidx = fi["global_idx"]

            if gidx < len(all_images):
                img = _decode_jpeg(all_images[gidx])
                diff_img = _bg_subtract(img, background) if img is not None else None
            else:
                img = None
                diff_img = None

            # --- 时序4维计算 ---
            optical_flow_mag = 0.0
            optical_flow_dir = 0.0
            temp_deform_rate = 0.0
            contact_trans = 0.0

            if HAS_CV2 and prev_img is not None and img is not None:
                # Farneback光流计算
                prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)
                curr_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                try:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    optical_flow_mag = float(np.mean(mag))
                    optical_flow_dir = float(np.degrees(np.mean(ang)))
                except Exception:
                    pass  # 光流计算失败则保持0

            # temporal_deformation_rate: 帧间deformation差分
            if prev_deformation > 0 and diff_img is not None:
                curr_deform = float(np.sqrt(np.mean(diff_img**2)))
                temp_deform_rate = abs(curr_deform - prev_deformation) / dt

            # contact_transition: 帧间contact + contact_area变化
            curr_contact = 1.0 if fi["is_contact"] else 0.0
            curr_contact_area = temp_deform_rate  # HACK: 用diff_img范数近似
            contact_trans = min(1.0, abs(curr_contact - prev_contact) +
                               abs(curr_contact_area - prev_contact_area) * 5.0)

            tlabel_v2 = _extract_tlabel_v2(
                diff_img, fi["is_contact"],
                delta_mag_shear=fi["delta_mag_shear"],
                delta_mag_normal=fi["delta_mag_normal"],
                coef_friction=fi["coef_friction"],
                prev_diff_img=prev_diff,
                optical_flow_magnitude=optical_flow_mag,
                optical_flow_direction=optical_flow_dir,
                temporal_deformation_rate=temp_deform_rate,
                contact_transition=contact_trans,
            )

            # 计算置信度
            confidence = self._compute_confidence(fi, tlabel_v2)

            # 这一帧的触觉图像是否真的解码成功。图像缺失时 slip_event
            # 在 extract_schema 里已经置 None，这里记下原因供 V3 声明用。
            _image_ok = diff_img is not None and getattr(diff_img, "size", 0) > 0

            sensor_specific = {
                "image_decoded": _image_ok,
                "force_vector_N": [round(float(forces[i][j]), 4) for j in range(3)],
                "slip_label": fi["is_slip"],
                # v3.0：contact_centroid 因为转不了 mm 而置 null（TL-5.2-7），
                # 但归一化坐标本身有信息价值，留在这里并标明单位。
                "centroid_normalized_2d": [
                    round(float(tlabel_v2.get("centroid_x", 0.5)), 4),
                    round(float(tlabel_v2.get("centroid_y", 0.5)), 4),
                ],
                "centroid_normalized_unit": "fraction of sensor width/height (0-1), not mm",
            }
            if poses is not None and i < len(poses):
                sensor_specific["pose"] = [round(float(poses[i][j]), 4) for j in range(len(poses[i]))]
            if fi["coef_friction"] is not None:
                sensor_specific["coef_friction"] = fi["coef_friction"]

            # 构造 raw_frame_data 用于 extract_schema，让真实力向量进入标准字段
            raw_frame_for_schema = {
                "diff_img": diff_img,
                "is_contact": fi["is_contact"],
                "force_vector_N": [round(float(forces[i][j]), 4) for j in range(3)],
                "delta_mag_shear": fi["delta_mag_shear"],
                "delta_mag_normal": fi["delta_mag_normal"],
                "coef_friction": fi["coef_friction"],
                "slip_label": fi["is_slip"],
                "prev_diff_img": prev_diff,
                "optical_flow_magnitude": optical_flow_mag,
                "optical_flow_direction": optical_flow_dir,
                "temporal_deformation_rate": temp_deform_rate,
                "contact_transition": contact_trans,
            }

            schema_v2 = self.extract_schema(raw_frame_for_schema)

            # v0.26（V3.0 对齐）：图像强度 RMS 搬进 sensor_specific。
            # 它是派生特征（不是原始读数），所以不能进 raw_sensor_values 当原始值；
            # 但它确实是有用的滑动/形变信号，直接丢掉是浪费。
            # unit="1" 明确它是无量纲，method_id 让复现者知道怎么算出来的。
            _rms = (schema_v2.raw_sensor_values or {}).get("deformation_magnitude")
            if _rms is not None:
                sensor_specific["deformation_image_rms"] = {
                    "value": _rms,
                    "unit": "1",
                    "method_id": "gelsight:frame_diff_rms_v2",
                    "namespace": "image_intensity",
                }

            # V3 field_status：没有数据集滑移标注 → 看不到，不是「没滑移」。
            # （_image_ok 已不再影响 slip_event —— 它现在取真实标注。）
            _v3_status = {}
            if schema_v2.slip_event is None:
                _v3_status["slip_event"] = "not_acquired"

            frame = TLabelFrame(
                frame_idx=gidx,
                timestamp_s=round(gidx / sample_rate, 4),  # 修复: 用实际采样率替代硬编码 30.0
                schema_v2=schema_v2,
                manipulation_phase=phases[i],
                confidence=confidence,
                sensor_specific=sensor_specific,
                image=img,  # v0.12: 保留原始图像用于可视化
                v3_field_status=_v3_status,
            )
            tlabel_frames.append(frame)
            # 更新prev状态
            prev_diff = diff_img
            prev_img = img
            prev_contact = 1.0 if fi["is_contact"] else 0.0
            prev_contact_area = curr_contact_area
            prev_deformation = float(np.sqrt(np.mean(diff_img**2))) if diff_img is not None else 0.0

        contact_count = sum(1 for fi in frames_info if fi["is_contact"])
        slip_count = sum(1 for fi in frames_info if fi["is_slip"])

        sensor_info = {
            "type": "DIGIT" if is_digit else "GelSight",
            "model": sensor_model,
            "manufacturer": "Meta FAIR" if is_digit else "GelSight Inc.",
            "modality": "vision-based_tactile",
            "layout": {
                "type": "single_sensor",
                "resolution": sensor_res,
                "sampling_rate_hz": sample_rate,
            }
        }

        episode_info = {
            "source": f"facebook/{'digit' if is_digit else 'gelsight'}-force-estimation",
            "total_trajectories": len(traj_keys),
            "selected_trajectory": selected_key,
            "trajectory_ids": [int(k) if isinstance(k, str) else k for k in traj_keys],
        }

        return TLabelData(
            frames=tlabel_frames,
            sensor_info=sensor_info,
            episode_info=episode_info,
            capabilities=self.get_capabilities(),
            sensor_id="gelsight_main",  # 默认传感器ID，用户可覆盖
            # v3.0：来源声明与坐标系随数据走，桥接层自动读取
            field_provenance=self.get_field_provenance(),
            frames_of_reference=self.get_frames_of_reference(),
        )

    def detect_image_shape(self, file_path: Optional[str] = None):
        """检测GelSight/DIGIT触觉图像形状

        根据传感器型号返回已知分辨率：
          - DIGIT: (120, 160, 3)
          - GelSight Mini: (240, 320, 3)

        如果提供 file_path，尝试从数据文件中读取第一帧确认。

        Returns:
            (height, width, channels) 或 None
        """
        # 尝试从文件路径推断传感器类型
        if file_path is not None:
            path_str = str(file_path).lower()
            if "digit" in path_str:
                return (120, 160, 3)
            elif "gelsight" in path_str:
                return (240, 320, 3)

            # 尝试从pkl文件读取第一帧
            try:
                pkl_path = Path(file_path)
                if pkl_path.exists():
                    # 查找同目录下的图像pkl
                    image_dir = pkl_path.parent
                    for prefix in ["dataset_gelsight_", "dataset_digit_"]:
                        for suffix in ["00.pkl", "01.pkl"]:
                            img_file = image_dir / f"{prefix}{suffix}"
                            if img_file.exists():
                                with open(img_file, "rb") as f:
                                    batch = pickle.load(f)
                                if isinstance(batch, np.ndarray) and len(batch) > 0:
                                    img = _decode_jpeg(batch[0])
                                    if img is not None:
                                        return img.shape
                                elif isinstance(batch, list) and len(batch) > 0:
                                    img = _decode_jpeg(batch[0])
                                    if img is not None:
                                        return img.shape
            except Exception:
                pass

        # 默认返回GelSight Mini分辨率
        return (240, 320, 3)

    def _compute_confidence(self, frame_info, tlabel_v2):
        """计算标注置信度"""
        # 简单启发式：接触=0且slip=0 → 高置信度
        # 接触过渡帧 → 低置信度
        if not frame_info["is_contact"] and not frame_info["is_slip"]:
            return 0.95
        if frame_info["is_contact"] and not frame_info["is_slip"]:
            return 0.8
        # 滑移帧最不确定
        if frame_info["is_slip"]:
            return 0.5
        return 0.7
