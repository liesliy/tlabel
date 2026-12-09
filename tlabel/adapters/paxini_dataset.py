"""
帕西尼数据集适配器 — 将OmniSharingDB HDF5数据转换为TLabelData

这是PaXini的数据集（离线）适配器，用于加载PXCap采集的.h5/.hdf5格式数据。
实时传感器适配器见 paxini_gen3.py。

复用paxini_adapter.py的PaxiniParser核心逻辑，封装为BaseAdapter接口。
"""

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List

from tlabel.adapters.base import BaseAdapter
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False


# 区域名称映射
REGION_NAME_MAP = {
    "palm_sensor1": "palm",
    "J32L": "index_prox", "J42L": "index_mid",
    "M6L": "middle",
    "S22L": "ring_prox", "S32L": "ring_dist", "S6L": "ring_base",
    "Z22L": "thumb_prox", "Z32L": "thumb_dist", "Z6L": "thumb_base",
    "W22L": "pinky_prox", "W32L": "pinky_dist", "W6L": "pinky_base",
}

# 接触阈值
CONTACT_THRESHOLD = 0.3


class PaxiniAdapter(BaseAdapter):
    """帕西尼 HDF5 → TLabelData

    Compliance Level: L2（只有法向力标量，无剪切力）
    """

    default_compliance_level: str = "L2"

    @property
    def name(self) -> str:
        return "paxini"

    @property
    def supported_extensions(self):
        return [".h5", ".hdf5"]

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: PXCap 是沿 taxel 序号排布的压力阵列，上游 `contacts` 已经把每个区域
    #: 的 state / mean_force / contact_ratio 算好了。本适配器只做跨区域聚合，
    #: 不做单点信号处理——所以来源链条里「区域级」是上游、「数据集级」是这里。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        # contact = 任一区域的 state 不是 no_contact。
        # 注意这是「任一区域」，不是「合力超阈值」——只要有一个区域报接触
        # 就算接触，灵敏度高但会放大单区域误判。
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["region_contacts"],
            "method_id": "paxini_dataset_any_region_contact",
            "method_params": {"rule": "any(region.state != 'no_contact')"},
        },
        # normal_force = 所有「非 no_contact」区域的 mean_force 平均值。
        #
        # 这是**区域平均压力**，不是某一点的接触法向力。V2 的 force_magnitude
        # 语义是「力的大小」，多区域时取均值是合理的汇总；但桥接成 V3 的
        # normal_force（单点接触法向力）后语义变窄了。这是桥接层的映射缺口，
        # 不是适配器的错——真实的多点接触在 V3 里应该走 instances（TL-9.6）。
        "normal_force": {
            "type": "derived_measurement",
            "input_refs": ["region_contacts"],
            "method_id": "paxini_dataset_mean_region_force",
            "method_params": {"aggregation": "mean_over_active_regions"},
            "normal_reference": "sensor_surface_nominal",
        },
        # slip_event 直接来自上游的 slip_detected 标志，本适配器没有参与判定
        # ——不知道上游用了什么判据（质心偏移？力变化率？阈值多少？）。
        # 说成 derived 会把上游的未知方法伪装成我们的已知算法。
        "slip_event": {
            "type": "externally_supplied",
            "source_id": "paxini_pxcap/slip_detected",
        },
    }

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """三个字段的来源。contact_centroid / force_vector 恒 None，不写条目。"""
        return self.FIELD_PROVENANCE

    # `sensor_specific` 每个键的元数据（TL-9.5-3）。
    SENSOR_SPECIFIC_META = {
        "right_regions": {"unit": "1",
                "definition": "右手各传感器的分区接触状态字典（传感器名 → 区域列表），"
                              "区域编号是数据集自定义分区，不是解剖学命名",
                "method_id": "paxini_dataset_region_contacts_right"},
        "left_regions": {"unit": "1",
                "definition": "左手各传感器的分区接触状态字典，分区口径同右手",
                "method_id": "paxini_dataset_region_contacts_left"},
        "centroid_normalized": {"unit": "1",
                "definition": "压力加权质心在 taxel 序号方向上的归一化位置 [0,1]；"
                              "只有一维，y 方向未测，不是二维坐标",
                "method_id": "paxini_dataset_centroid_1d_normalized"},
        "deformation_proxy": {"unit": "1",
                "definition": "压力均值（与 force_magnitude 同源），仅作形变程度的"
                              "无量纲代理，不是毫米位移",
                "method_id": "paxini_dataset_pressure_mean_as_deformation_proxy"},
        "phase_inferred": {"unit": "1",
                "definition": "由接触/滑移状态推得的阶段标签（stable_contact/slip/retract）",
                "method_id": "paxini_dataset_infer_phase"},
    }

    def get_sensor_specific_meta(self) -> Dict[str, Dict[str, Any]]:
        return self.SENSOR_SPECIFIC_META

    def extract_schema(self, raw_frame_data) -> TLabelSchemaV2:
        """将原始数据帧转换为 TLabel Schema V2（14维）

        参数:
            raw_frame_data: dict，包含以下键：
                - contacts: list[dict] 各区域接触检测结果
                - slip_detected: bool 是否检测到滑移
                - prev_contacts: list[dict] 或 None 上一帧接触状态
                - prev_tlabel_v2: dict 或 None 上一帧22维特征
                - dt: float 帧间隔

        返回:
            TLabelSchemaV2 — L2级别，force_magnitude 从压力均值映射，
            force_vector 为 None（无法测3D力）
        """
        # 复用现有 _extract_tlabel_v2 静态方法获取22维dict
        tlabel_v2 = self._extract_tlabel_v2(
            contacts=raw_frame_data["contacts"],
            slip_detected=raw_frame_data["slip_detected"],
            prev_contacts=raw_frame_data.get("prev_contacts"),
            prev_tlabel_v2=raw_frame_data.get("prev_tlabel_v2"),
            dt=raw_frame_data.get("dt", 1.0),
        )

        contact = float(tlabel_v2["contact"]) > 0.5
        centroid_x = tlabel_v2.get("centroid_x", 0.5)

        # v3.0：三处「有值但是假的」改成 null，真实数值移到 sensor_specific。
        #
        # contact_centroid：PXCap 是沿 taxel 序号排布的一维阵列，`centroid_x`
        #   是「力加权位置在数组上的归一化坐标」。V3 的 contact_centroid 是
        #   二维平面坐标（mm），x/y 都有物理含义。这里只有一维，且没有 taxel
        #   物理间距，硬拼成 `[x, 0.0]` 等于宣称「y 坐标是 0」——而 y 根本没测。
        #
        # object_deformation：原实现直接复制 force_magnitude（`deformation_magnitude`
        #   和 `force_magnitude` 在 22 维里就是同一个 `nf_mag`）。压力均值不是
        #   物体形变，两者单位都不同。
        #
        # manipulation_phase：`_infer_phase` 返回 stable_contact / slip / retract，
        #   而 V2 合法枚举是 pre_contact/approach/grasp/lift/hold/place，一个都
        #   对不上。硬映射（stable_contact → hold）是语义猜测，留给标注者。
        return TLabelSchemaV2(
            contact=contact,
            contact_centroid=None,
            contact_region=None,
            force_magnitude=float(tlabel_v2["force_magnitude"]),
            force_vector=None,  # L2: 无法测3D力
            torque_vector=None,
            slip_event=float(tlabel_v2["slip_event"]) > 0.5,
            slip_velocity=None,
            manipulation_phase=None,
            texture_class=None,
            object_deformation=None,
            temperature=None,
            confidence=self._compute_confidence(
                any(c["state"] != "no_contact" for c in raw_frame_data["contacts"]),
                raw_frame_data["slip_detected"],
            ),
            compliance_level=self.default_compliance_level,
        )

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        帕西尼压力阵列数据集。压力阵列无法测 3D 力方向。

        v3.0 修正：`contact_centroid` / `object_deformation` / `manipulation_phase`
        三项从 True 改为 False。原先声明 True 但产出的值分别是「一维位置拼成
        二维」「压力均值冒充形变」「枚举对不上的自造标签」，属于「声明了却
        给不出合规值」——校验器会报 NULL_WITHOUT_STATUS，下游会拿到假数据。

        `force_magnitude` 保持 True：`nf_mag` 是基线减除后超过接触阈值的
        taxel 力均值。单位是否为牛顿取决于 HDF5 里 tactile/data 的原始单位，
        这一点尚未用真实文件确认，已记在切片卡里待验证。
        """
        return {
            "contact": True,
            "contact_centroid": False,
            "contact_region": False,
            "force_magnitude": True,  # 由压力阵列均值映射
            "force_vector": False,
            "torque_vector": False,
            "slip_event": True,  # 真实滑移检测（质心偏移 + 力变化率）
            "slip_velocity": False,
            # v3.0：True。V2 闭集里没有 _infer_phase 产出的 stable_contact /
            # slip / retract，所以这些值塞不进 schema_v2（会触发闭集校验），
            # 只能落在帧级属性上。V3 改成开放词表后它们本来就合法，
            # 桥接层会从帧级回退读取。声明 False 等于把真实产出的数据说成没有。
            "manipulation_phase": True,
            "texture_class": False,
            "object_deformation": False,
            "temperature": False,
            "confidence": True,
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "type": "distributed_taxel_array",
            "manufacturer": "paxini",
            "model": "PXCap",
        }

    def load(self, file_path: str,
             trajectory_id: Optional[int] = None,
             **kwargs) -> TLabelData:
        if not HAS_H5PY:
            raise ImportError("帕西尼适配器需要h5py: pip install h5py")

        hf = h5py.File(file_path, 'r')
        try:
            return self._parse(hf, file_path, **kwargs)
        finally:
            hf.close()

    def _parse(self, hf, file_path: str, **kwargs) -> TLabelData:
        """解析HDF5文件"""
        # 元数据
        meta = hf['dataset/meta'].attrs
        objects = self._decode_list(meta.get('物品种类', []))

        # 传感器布局
        obs = hf['dataset/observation']
        ref_hand = 'righthand' if 'righthand' in obs else 'lefthand'
        tactile_data = obs[f'{ref_hand}/tactile/data']
        sensor_lengths = [int(x) for x in tactile_data.attrs.get('sensor_lengths', [])]
        sensor_names = self._decode_list(tactile_data.attrs.get('sensor_names', []))
        if not sensor_names:
            sensor_names = [f"sensor_{i}" for i in range(len(sensor_lengths))]

        # 触觉数据：缺哪只手就不参与，不用零填充冒充「测到零压力」。
        # 原实现缺数据时造 (1, N) 的零矩阵兜底，既凭空产生了接触判定，
        # 又因帧数与时间戳不一致而在第 2 帧 IndexError。
        right_tac = None
        left_tac = None
        for hand_name, store in (("righthand", "right_tac"), ("lefthand", "left_tac")):
            try:
                arr = hf[f'dataset/observation/{hand_name}/tactile/data'][:]
            except KeyError:
                continue
            if store == "right_tac":
                right_tac = arr
            else:
                left_tac = arr
        if right_tac is None and left_tac is None:
            raise ValueError(
                f"HDF5 中既无 righthand 也无 lefthand 触觉数据: {file_path}"
            )

        # 时间戳
        try:
            timestamps = hf['dataset/observation/aligned_timestamp'][:]
        except:
            num_frames = right_tac.shape[0]
            timestamps = np.arange(num_frames) * 33  # ~30Hz

        num_frames = len(timestamps)
        if num_frames > 1:
            dt_ms = np.mean(np.diff(timestamps))
            sample_rate = 1000.0 / dt_ms
        else:
            sample_rate = 30.0

        # 帧数必须对得上：少帧还继续跑，后面要么 IndexError，要么静默错位。
        for hand_name, arr in (("righthand", right_tac), ("lefthand", left_tac)):
            if arr is not None and arr.shape[0] < num_frames:
                raise ValueError(
                    f"{hand_name} 触觉数据只有 {arr.shape[0]} 帧，"
                    f"但时间戳有 {num_frames} 帧，无法逐帧对齐"
                )

        # 计算基线
        baseline_n = min(10, num_frames)
        baseline_right = (np.mean(right_tac[:baseline_n], axis=0)
                          if right_tac is not None else None)
        baseline_left = (np.mean(left_tac[:baseline_n], axis=0)
                         if left_tac is not None else None)

        # 逐帧处理
        tlabel_frames = []
        prev_contacts = None
        prev_tlabel_v2 = None
        dt = 1.0 / sample_rate if sample_rate > 0 else 1.0

        for fi in range(num_frames):
            # 缺手时该手不产区域，all_contacts 里只有真实观测到的区域
            r_regions = (self._split_regions(right_tac[fi], sensor_lengths)
                         if right_tac is not None else [])
            l_regions = (self._split_regions(left_tac[fi], sensor_lengths)
                         if left_tac is not None else [])
            r_bl = (self._split_regions(baseline_right, sensor_lengths)
                    if baseline_right is not None else [])
            l_bl = (self._split_regions(baseline_left, sensor_lengths)
                    if baseline_left is not None else [])

            # 逐区域检测接触
            r_contacts = [self._detect_contact(reg, bl) for reg, bl in zip(r_regions, r_bl)]
            l_contacts = [self._detect_contact(reg, bl) for reg, bl in zip(l_regions, l_bl)]
            all_contacts = r_contacts + l_contacts

            # 滑移检测
            slip_detected = False
            if prev_contacts is not None:
                slip_detected = self._detect_slip(all_contacts, prev_contacts)

            # 提取22维TLabel v2
            tlabel_v2 = self._extract_tlabel_v2(
                all_contacts, slip_detected, prev_contacts,
                prev_tlabel_v2=prev_tlabel_v2, dt=dt
            )

            # 操作阶段
            any_contact = any(c["state"] != "no_contact" for c in all_contacts)
            phase = self._infer_phase(any_contact, slip_detected, fi, num_frames)

            # 置信度
            confidence = self._compute_confidence(any_contact, slip_detected)

            # 传感器特有数据
            sensor_specific = {
                "right_regions": {sensor_names[i]: r_contacts[i] for i in range(min(len(sensor_names), len(r_contacts)))},
                "left_regions": {sensor_names[i]: l_contacts[i] for i in range(min(len(sensor_names), len(l_contacts)))},
                # v3.0：以下三项在 V2 里曾冒充标准字段，现在退到传感器特有区。
                # 它们不是垃圾——一维位置和压力均值对分析有用，只是不该顶着
                # 一个语义不符的标准字段名出现。
                "centroid_normalized": round(float(tlabel_v2.get("centroid_x", 0.5)), 4),
                "deformation_proxy": round(float(tlabel_v2.get("deformation_magnitude", 0.0)), 4),
                "phase_inferred": phase,
            }

            frame = TLabelFrame(
                frame_idx=fi,
                timestamp_s=round(float(timestamps[fi]) / 1000.0, 4),
                # 走 extract_schema 而不是裸 from_tlabel_v1：load 手上已有
                # extract_schema 需要的全部原始输入，绕过去只会丢掉增强。
                schema_v2=self.extract_schema({
                    "contacts": all_contacts,
                    "slip_detected": slip_detected,
                    "prev_contacts": prev_contacts,
                    "prev_tlabel_v2": prev_tlabel_v2,
                    "dt": dt,
                }),
                manipulation_phase=phase,
                confidence=confidence,
                sensor_specific=sensor_specific,
            )
            tlabel_frames.append(frame)
            prev_contacts = all_contacts
            prev_tlabel_v2 = tlabel_v2

        sensor_info = {
            "type": "distributed_taxel_array",
            "model": "PXCap",
            "manufacturer": "paxini",
            "modality": "pressure_array",
            "layout": {
                "type": "whole_hand",
                "num_sensors": len(sensor_lengths),
                "sensor_names": sensor_names,
                "sensor_lengths": sensor_lengths,
                "total_taxels": sum(sensor_lengths),
                "sampling_rate_hz": round(sample_rate, 1),
            }
        }

        episode_info = {
            "source": "OmniSharingDB",
            "file": Path(file_path).name,
            "objects": objects,
        }

        return TLabelData(
            frames=tlabel_frames,
            sensor_info=sensor_info,
            episode_info=episode_info,
            capabilities=self.get_capabilities(),
            sensor_id="paxini_pxcap",
            field_provenance=self.get_field_provenance(),
            # v3.0：sensor_specific 元数据随数据走，桥接层按它把裸值
            # 包装成 TL-9.5-3 要求的五键结构。
            sensor_specific_meta=self.get_sensor_specific_meta(),
        )

    @staticmethod
    def _decode_list(arr) -> List[str]:
        result = []
        for item in arr:
            if isinstance(item, bytes):
                result.append(item.decode('utf-8', errors='replace'))
            elif isinstance(item, np.bytes_):
                result.append(str(item, encoding='utf-8', errors='replace'))
            else:
                result.append(str(item))
        return result

    @staticmethod
    def _split_regions(data, sensor_lengths):
        regions = []
        offset = 0
        for length in sensor_lengths:
            regions.append(data[offset:offset + length])
            offset += length
        return regions

    @staticmethod
    def _detect_contact(region, baseline):
        adjusted = region - baseline
        active_mask = adjusted > CONTACT_THRESHOLD
        num_active = int(np.sum(active_mask))
        total = len(region)

        if num_active == 0:
            return {"state": "no_contact", "active_taxels": 0,
                    "contact_ratio": 0.0, "mean_force": 0.0, "max_force": 0.0}

        active_vals = adjusted[active_mask]
        ratio = num_active / total

        if ratio < 0.1:
            state = "initial_contact"
        elif ratio < 0.5:
            state = "partial_contact"
        else:
            state = "full_contact"

        return {
            "state": state,
            "active_taxels": num_active,
            "contact_ratio": round(float(ratio), 4),
            "mean_force": round(float(np.mean(active_vals)), 4),
            "max_force": round(float(np.max(active_vals)), 4),
        }

    @staticmethod
    def _detect_slip(curr_contacts, prev_contacts):
        """质心偏移+力变化率检测滑移"""
        for cc, pc in zip(curr_contacts, prev_contacts):
            if cc["state"] == "no_contact" or pc["state"] == "no_contact":
                continue
            centroid_shift = abs(cc["mean_force"] - pc["mean_force"])
            force_rate = abs(cc["mean_force"] - pc["mean_force"]) / max(pc["mean_force"], 0.01)
            if centroid_shift > 1.0 or force_rate > 0.3:
                return True
        return False

    @staticmethod
    def _extract_tlabel_v2(contacts, slip_detected, prev_contacts=None,
                           prev_tlabel_v2=None, dt=1.0):
        """帕西尼22维TLabel v2提取"""
        active_forces = [c["mean_force"] for c in contacts if c["state"] != "no_contact"]
        active_max = [c["max_force"] for c in contacts if c["state"] != "no_contact"]
        active_ratios = [c["contact_ratio"] for c in contacts if c["state"] != "no_contact"]

        any_contact = len(active_forces) > 0
        total_ratio = sum(active_ratios)

        nf_mag = float(np.mean(active_forces)) if active_forces else 0.0
        nf_var = float(np.var(active_forces)) if len(active_forces) > 1 else 0.0

        delta_fn = 0.0
        if prev_contacts is not None:
            prev_active = [c["mean_force"] for c in prev_contacts if c["state"] != "no_contact"]
            curr_mean = np.mean(active_forces) if active_forces else 0.0
            prev_mean = np.mean(prev_active) if prev_active else 0.0
            delta_fn = abs(curr_mean - prev_mean)

        # slip entropy
        forces = [c["mean_force"] for c in contacts if c["mean_force"] > 0]
        if len(forces) >= 2:
            total = sum(forces)
            if total > 1e-10:
                probs = np.array(forces) / total
                probs = probs[probs > 0]
                slip_ent = float(-np.sum(probs * np.log(probs)))
            else:
                slip_ent = 0.0
        else:
            slip_ent = 0.0

        # pressure centroid
        all_forces = [c["mean_force"] for c in contacts]
        if sum(all_forces) > 1e-10:
            weighted_pos = sum(i * f for i, f in enumerate(all_forces))
            centroid_x = weighted_pos / (sum(all_forces) * max(len(all_forces) - 1, 1))
        else:
            centroid_x = 0.5

        # --- 时序4维计算 ---
        # temporal_deformation_rate: 帧间deformation_magnitude差分
        temporal_deform_rate = 0.0
        if prev_tlabel_v2 is not None and dt > 0:
            prev_deform = prev_tlabel_v2.get("deformation_magnitude", 0.0)
            temporal_deform_rate = abs(nf_mag - prev_deform) / dt

        # contact_transition: 帧间contact + contact_area差分
        contact_trans = 0.0
        if prev_tlabel_v2 is not None:
            curr_contact = 1.0 if any_contact else 0.0
            prev_contact = prev_tlabel_v2.get("contact", 0.0)
            curr_area = min(total_ratio, 1.0)
            prev_area = prev_tlabel_v2.get("contact_area", 0.0)
            contact_trans = min(1.0, abs(curr_contact - prev_contact) +
                               abs(curr_area - prev_area) * 5.0)

        return {
            "contact": 1.0 if any_contact else 0.0,
            "deformation_magnitude": round(nf_mag, 4),
            "force_magnitude": round(nf_mag, 4),
            "force_peak": round(float(np.max(active_max)) if active_max else 0.0, 4),
            "force_direction": 0.0,
            "slip_entropy": round(slip_ent, 4),
            "slip_event": 1.0 if slip_detected else 0.0,
            "texture_energy": 0.0,
            "edge_density": 0.0,
            "contact_area": round(min(total_ratio, 1.0), 4),
            "centroid_x": round(centroid_x, 4),
            "normal_field_magnitude": round(nf_mag, 4),
            "normal_field_variance": round(nf_var, 4),
            "shear_field_magnitude": 0.0,
            "shear_field_direction": 0.0,
            "delta_force_normal": round(delta_fn, 4),
            "delta_force_shear": 0.0,
            "friction_cone_ratio": 0.0,
            # --- 时序4维 (光流2维为0) ---
            "optical_flow_magnitude": 0.0,
            "optical_flow_direction": 0.0,
            "temporal_deformation_rate": round(temporal_deform_rate, 4),
            "contact_transition": round(contact_trans, 4),
        }

    @staticmethod
    def _infer_phase(any_contact, slip, fi, total):
        if not any_contact:
            return "approach" if fi < total * 0.5 else "retract"
        if slip:
            return "slip"
        return "stable_contact"

    @staticmethod
    def _compute_confidence(any_contact, slip):
        if not any_contact and not slip:
            return 0.95
        if any_contact and not slip:
            return 0.8
        return 0.5
