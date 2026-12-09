"""
TLabel Format v2 数据结构 — 统一触觉标注容器

所有适配器输出此格式，review阶段交互完全统一。

v0.17 Breaking Change: 彻底移除旧 tlabel_v2 字典格式兼容逻辑，
所有数据只使用 Schema V2 (14维结构化) 路径。
"""

import json
import math
from pathlib import Path
from typing import Optional, List, Dict, Any

from tlabel.core.schema import TLabelSchemaV2, SCHEMA_V2_FIELD_NAMES, _tristate
from tlabel.core.capabilities import (
    normalize_capabilities,
    warn_if_invalid_capabilities,
)


def _sv2_scalar(frame: "TLabelFrame", field: str, missing: Optional[float]) -> Optional[float]:
    """从 frame.schema_v2 获取标量字段值。

    ``missing`` 是**必填**参数（P9/T0-2）：调用方必须显式声明"字段缺失时返回
    什么"，不能依赖一个隐式默认值。此前默认值是 ``0.0``，等于把所有缺失值
    静默伪装成"测得零值"，统计摘要、事件判定和训练特征都无法再区分两者。

    调用方的缺失策略分两类：

    - **统计 / 差分 / 事件判定 / 阈值比较**：传 ``None``，由调用方过滤掉缺失
      帧。绝不传 ``0.0`` —— 否则会凭空生成事件（例如无力数据的传感器被判为
      "抓握稳定"）或拉低均值方差。
    - **模型特征提取**：可传 ``0.0`` 作为特征填充，但必须在该处注明这是
      "特征约定"而非"测量值"。这类填充仍是技术债，待阶段 2 引入 valid mask。

    Args:
        frame: 目标帧。
        field: schema_v2 上的字段名。
        missing: 字段缺失或不可标量化（向量/枚举）时的返回值。

    Returns:
        标量 ``float``；布尔转 1.0/0.0；缺失或不可标量化时返回 ``missing``。

    Raises:
        ValueError: ``frame.schema_v2`` 为 None（v0.17 起要求 Schema V2 数据）。
    """
    sv2 = frame.schema_v2
    if sv2 is None:
        raise ValueError(
            f"frame.schema_v2 is None — v0.17 requires Schema V2 data. "
            f"Field '{field}' cannot be accessed."
        )
    val = getattr(sv2, field, None)
    if val is None:
        return missing
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    # 向量/列表/枚举 — 不可标量化
    return missing


class TLabelFrame:
    """
    单帧标注数据 — v0.17 Breaking Change

    所有数据通过 schema_v2 (TLabelSchemaV2) 访问，不再使用 tlabel_v2 字典。
    """
    __slots__ = [
        "frame_idx", "timestamp_s", "manipulation_phase",
        "confidence", "sensor_specific", "patches",
        "image", "image_path",  # v0.12: 原始图像数据（numpy数组）或图像路径
        "primitive_label",  # v0.13: primitive名称，如 'wrap', 'lift', 'grasp'
        "primitive_confidence",  # v0.13: AI预标注的置信度 0.0-1.0
        "schema_v2",  # v0.17: Schema V2.1 结构化标注 (TLabelSchemaV2) — 必填
        "v3_field_status",  # V3 的 field_status 原样保留（仅在读 V3 文件时非空）
        "instance_id",  # v3.0: 多实例数据集里这一帧属于哪个传感器实例
    ]

    def __init__(self, frame_idx: int, timestamp_s: float,
                 schema_v2: TLabelSchemaV2,
                 manipulation_phase: str = "idle",
                 confidence: float = 1.0,
                 sensor_specific: Optional[Dict] = None,
                 image: Optional[Any] = None,
                 image_path: Optional[str] = None,
                 primitive_label: Optional[str] = None,
                 primitive_confidence: float = 1.0,
                 v3_field_status: Optional[Dict[str, str]] = None,
                 instance_id: Optional[str] = None):
        if schema_v2 is None:
            raise ValueError(
                "schema_v2 is required since v0.17 (Breaking Change). "
                "Construct with TLabelSchemaV2 instead of tlabel_v2 dict."
            )
        self.frame_idx = frame_idx
        self.timestamp_s = timestamp_s
        self.schema_v2 = schema_v2
        self.manipulation_phase = manipulation_phase
        self.confidence = confidence
        self.sensor_specific = sensor_specific or {}
        self.patches = []
        self.image = image  # numpy数组，用于可视化
        self.image_path = image_path  # 图像文件路径，用于懒加载
        self.primitive_label = primitive_label  # v0.13: primitive名称
        self.primitive_confidence = primitive_confidence  # v0.13: 置信度
        # V3 的 field_status：回答「这个物理量为什么没有值」。
        # 读 V3 文件时原样保留——它是 V3 最核心的语义（区分「没测」和
        # 「测到零」），转成 V2 的 None 就丢了。写 V2 文件时不输出。
        self.v3_field_status = v3_field_status or {}
        # v3.0：多实例数据集里这一帧属于哪个传感器实例（TL-9.6-1）。
        # 单传感器数据保持 None——不是空字符串，也不是 "default"：
        # 空值会被校验器当成「声明了但没写名字」，而 None 表示「没有这个概念」。
        #
        # 为什么放在帧上而不是靠 episode 级推断：一个 episode 里两个指位
        # 同时接触时，帧序列是交错的。没有帧级标签就没法把数据拆回各个传感器。
        self.instance_id = instance_id

    @property
    def contact(self) -> Optional[bool]:
        """接触状态。True / False / None（未知）。

        v0.26（D8）：None 与 False 是两件事。None 表示该数据集或该帧
        无法给出接触判断；把它读成 False 等于凭空断言「没有接触」。
        """
        return self.schema_v2.contact

    @property
    def slip_event(self) -> Optional[bool]:
        """滑移状态。True / False / None（未知）。语义同 contact。"""
        return self.schema_v2.slip_event

    @property
    def force_magnitude(self) -> Optional[float]:
        """法向接触力 (N)，未提供时为 None。

        P9 修复：此前 ``None`` 被转成 ``0.0``，把"没有这个值"伪装成"测得零力"。
        两者语义不同 —— 0.0 是有效测量，None 是缺失。填充 0.0 会让统计摘要、
        训练特征和质量评分把缺失当成零测量，且无法再区分。
        """
        return self.schema_v2.force_magnitude

    @property
    def is_modified(self) -> bool:
        return len(self.patches) > 0

    def to_schema_v2(self) -> TLabelSchemaV2:
        """返回 schema_v2 对象（v0.17 便捷方法）"""
        return self.schema_v2

    def patch(self, field: str, new_value: Any, cascade: bool = True):
        """修正单帧标注，支持联动 — 操作 schema_v2 字段"""
        sv2 = self.schema_v2
        old_value = getattr(sv2, field, None)
        patch_record = {
            "field": field,
            "old_value": old_value,
            "new_value": new_value,
        }
        # 写入 schema_v2 字段。
        # v0.26（D8）：三态字段先归一化，并让级联看到**真正落库的值**。
        # 否则 patch("contact", 0.0) 会写入 False，而级联拿到的是 0.0，
        # `0.0 is False` 不成立，级联被静默跳过。
        stored = new_value
        if field == "contact":
            stored = _tristate(new_value)
            sv2.contact = stored
        elif field == "slip_event":
            stored = _tristate(new_value)
            sv2.slip_event = stored
        elif field in ("force_magnitude", "object_deformation", "temperature", "confidence"):
            setattr(sv2, field, new_value)
        else:
            setattr(sv2, field, new_value)

        cascades = []
        if cascade:
            cascades = self._apply_cascade(field, stored)

        patch_record["cascade"] = cascades
        self.patches.append(patch_record)
        return patch_record

    def _apply_cascade(self, field: str, new_value: Any) -> List[Dict]:
        """联动规则 — 物理一致性约束（Schema V2 字段）"""
        sv2 = self.schema_v2
        cascades = []

        if field == "contact":
            # v0.26（D8）：只有明确的 False 才代表「接触结束」。
            # None 是「不知道有没有接触」——此时清零力值等于凭空造数据。
            if new_value is False:
                # 接触结束 → 力度 / 形变不再有有效值
                #
                # P9/T0-4 修正：这里不再写 0.0。
                # 0.0 是"测得零力"，None 是"没有有效值"。无接触帧上力本来就不可测，
                # 写成 0.0 会让下游把"测不到"读成"测到零"，与 LeRobot stats.json
                # 被 0.0 污染是同型错误。缺失必须能表达为缺失。
                for zf in ("force_magnitude", "object_deformation"):
                    old_val = getattr(sv2, zf, None)
                    if old_val is not None and old_val != 0:
                        setattr(sv2, zf, None)
                        cascades.append({
                            "field": zf, "old_value": old_val, "new_value": None,
                        })
                # v0.26（D8）：接触结束后滑移状态不再有意义，但也不能断言
                # 「没滑」——置 None 表示不适用/未知，而不是填一个假的 False。
                if sv2.slip_event is True:
                    sv2.slip_event = None
                    cascades.append({
                        "field": "slip_event", "old_value": True, "new_value": None,
                    })
                # force_vector 归零
                if sv2.force_vector is not None:
                    old_fv = sv2.force_vector
                    sv2.force_vector = None
                    cascades.append({"field": "force_vector", "old_value": old_fv, "new_value": None})
                if self.manipulation_phase in ("initial_contact", "stable_contact", "slip", "grasp", "hold"):
                    old_phase = self.manipulation_phase
                    self.manipulation_phase = "idle"
                    cascades.append({"field": "manipulation_phase", "old_value": old_phase, "new_value": "idle"})

        elif field == "slip_event":
            if new_value and not sv2.contact:
                # 滑移必须发生在接触状态 → 联动设置contact
                old_contact = sv2.contact
                sv2.contact = True
                cascades.append({"field": "contact", "old_value": old_contact, "new_value": True})
                if self.manipulation_phase == "idle":
                    old_phase = self.manipulation_phase
                    self.manipulation_phase = "slip"
                    cascades.append({"field": "manipulation_phase", "old_value": old_phase, "new_value": "slip"})

        elif field == "force_magnitude":
            if new_value is not None and new_value > 0 and not sv2.contact:
                # 有力必须有接触 → 联动设置contact
                old_contact = sv2.contact
                sv2.contact = True
                cascades.append({"field": "contact", "old_value": old_contact, "new_value": True})

        return cascades

    def to_dict(self, is_first: bool = False, is_last: bool = False) -> Dict:
        d = {
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 4),
            "is_first": is_first,
            "is_last": is_last,
            "schema_v2": self.schema_v2.to_dict(),
            "manipulation_phase": self.manipulation_phase,
            "confidence": round(self.confidence, 2),
        }
        if self.sensor_specific:
            d["sensor_specific"] = self.sensor_specific
        if self.patches:
            d["patches"] = self.patches
        if self.primitive_label is not None:
            d["primitive_label"] = self.primitive_label
            d["primitive_confidence"] = round(self.primitive_confidence, 4)
        return d


class TLabelData:
    """
    统一触觉标注容器 — 所有适配器的输出

    v0.17 Breaking Change: 所有数据通过 Schema V2 (14维) 访问。

    用法:
        data = tlabel.load("file.pkl")
        data.review()        # Jupyter彩色面板
        data.export("out")   # 导出
    """

    def __init__(self, frames: List[TLabelFrame],
                 sensor_info: Dict,
                 episode_info: Dict,
                 capabilities: Dict,
                 schema_version: str = "0.17.0",
                 sensor_id: Optional[str] = None,
                 calibration_params: Optional[Dict] = None,
                 sensor_profile: Optional[Dict] = None,
                 streamed: bool = False,
                 aggregate_stats: Optional[Dict] = None,
                 frames_of_reference: Optional[List[Dict]] = None,
                 field_provenance: Optional[Dict[str, Dict]] = None,
                 provenance: Optional[Dict] = None,
                 sensor_specific_meta: Optional[Dict[str, Dict]] = None,
                 instances: Optional[List[Dict]] = None):
        self.frames = frames
        self.sensor_info = sensor_info
        self.episode_info = episode_info
        self.capabilities = capabilities
        # v0.23.3：capabilities 合规性检查（仅告警，不改写输出；
        # 0.24.0 起改为出口归一化）。详见 tlabel/core/capabilities.py。
        warn_if_invalid_capabilities(capabilities, source="TLabelData")
        self.schema_version = schema_version
        self.sensor_id = sensor_id
        self.calibration_params = calibration_params or {}
        self.sensor_profile = self._apply_sensor_profile_defaults(sensor_profile, sensor_info)
        self._predict_results = None
        self.primitive_annotations = []
        self.tactile_events = []
        # v0.25.0：流式加载标记。streamed=True 时 frames 未完整保留，
        # 帧数与时长改由 aggregate_stats 提供，避免下游把 num_frames=0 误判为空数据。
        self.streamed = streamed
        self.aggregate_stats = aggregate_stats or {}
        # v3.0：坐标系声明（TL-8.1-2）。V2 没有坐标系概念，所以这是新增的
        # 可选字段——默认空列表，不影响任何现有构造调用。
        #
        # 为什么放在数据对象上而不是让导出方另传参数：坐标系是传感器几何的
        # 属性，只有 adapter 知道自己的 taxel 间距和轴向。让它随数据一起走，
        # 比让每个调用方记得再传一遍更不容易漏。
        self.frames_of_reference = frames_of_reference or []
        # v3.0：字段级来源声明（TL-9.2-1）。形如
        #   {"normal_force": {"type": "derived_measurement",
        #                     "input_refs": ["force_vector"],
        #                     "method_id": "normal_component_z"}}
        # 这是**字段级**，不是帧级（TL-9.1 的分层：设备级→字段级→帧级）。
        # 只有极少数帧会覆盖字段级声明，那种情况在桥接时逐帧传。
        #
        # 为什么默认 None 而不是空 dict：None 表示「这个适配器没说」，
        # 桥接层据此不填 field_provenance，校验器报 VALUE_WITHOUT_PROVENANCE。
        # 空 dict 看起来像「说过了，但没有字段有来源」，两者在下游表现一样，
        # 但日志和排查时的含义完全不同。
        #
        # 为什么不从 capabilities 推断：capability=true 只说明「能测」，
        # 不说明「这次是怎么测的」。推断出来的来源是编的。
        self.field_provenance = field_provenance
        # v3.0：**数据集级**来源声明（TL-9.2-3）。与上面的 field_provenance
        # 不同层：field_provenance 说「这个字段的值怎么来的」，provenance 说
        # 「这份数据整体怎么来的」（设备型号/固件/标定/采集方法）。
        #
        # 校验器只有在字段级没写时才回退到这一层，而且必须带 `type`
        # （五类之一）加该类的必填项，否则解析不出来源（TL-9.3-2）。
        # 同样默认 None：不编来源。
        self.provenance = provenance
        # v3.0：`sensor_specific` 每个键的元数据（TL-9.5-3）。形如
        #   {"grid_region": {"unit": "1",
        #                    "definition": "6x6 taxel grid 上的一块 3x3 子区",
        #                    "method_id": "grabette_grid_partition_by_max_taxel",
        #                    "namespace": "grabette"}}
        # 桥接层（`v3/serialize._structure_sensor_specific`）拿它把各适配器
        # 产出的裸值包装成 TL-9.5-3 要求的 5 键结构。
        #
        # 为什么元数据放数据对象而不是逐处改产出代码：同一个键可能在 load()
        # 的多条分支里被写（例如有 Tac3D 和没 Tac3D 两条路径），逐处改要
        # 重复写同样的 unit/definition，改漏一处就少一个键。集中一份元数据，
        # 产出代码一个字不用动。
        #
        # 默认 None：表示「这个适配器没写元数据」，桥接层原样带过，
        # 校验器按 TL-9.5-3 报 SENSOR_SPECIFIC_UNSTRUCTURED——不假装包装。
        self.sensor_specific_meta = sensor_specific_meta
        # v3.0：多实例声明（TL-9.6-1）。形如
        #   [{"instance_id": "cam_left_hand_indexFinger",
        #     "sensor_id": "daimon_taclaw_left_index",
        #     "capabilities": {...}},
        #    ...]
        # 单传感器数据集保持 None/空列表（TL-9.6-2 允许省略）。
        #
        # 只有适配器知道自己的数据里到底有几个物理传感器、它们各自的
        # capabilities 是什么。让这件事随数据一起走，比让导出方去数
        # 帧里的 instance_id 再反推更可靠——反推不出 capabilities。
        self.instances = instances or []

    @staticmethod
    def _apply_sensor_profile_defaults(sensor_profile: Optional[Dict],
                                        sensor_info: Optional[Dict]) -> Optional[Dict]:
        """为sensor_profile填充弹性体刚度默认值"""
        from tlabel.predict.force_estimator import get_default_stiffness

        if sensor_profile is None:
            sensor_profile = {}

        elastomer = sensor_profile.get("elastomer", {})
        if not elastomer:
            elastomer = {}

        if "stiffness_n_m" not in elastomer or elastomer["stiffness_n_m"] is None:
            sensor_type = (sensor_info or {}).get("type", "")
            elastomer["stiffness_n_m"] = get_default_stiffness(sensor_type)

        sensor_profile["elastomer"] = elastomer
        return sensor_profile

    @property
    def num_frames(self) -> int:
        if self.streamed:
            n = self.aggregate_stats.get("num_frames")
            if n is not None:
                return int(n)
        return len(self.frames)

    @property
    def duration_s(self) -> float:
        if self.streamed:
            d = self.aggregate_stats.get("duration_s")
            if d is not None:
                return float(d)
        if not self.frames:
            return 0.0
        return self.frames[-1].timestamp_s - self.frames[0].timestamp_s

    @property
    def sensor_type(self) -> str:
        return self.sensor_info.get("type", "unknown")

    @property
    def dimension_keys(self) -> List[str]:
        """返回14维 Schema V2.1 字段名列表"""
        return list(SCHEMA_V2_FIELD_NAMES)

    @property
    def modified_count(self) -> int:
        return sum(1 for f in self.frames if f.is_modified)

    def get_frame(self, frame_idx: int, logical: bool = False) -> Optional[TLabelFrame]:
        """按帧索引获取帧数据"""
        if logical:
            if 0 <= frame_idx < len(self.frames):
                return self.frames[frame_idx]
            return None
        for f in self.frames:
            if f.frame_idx == frame_idx:
                return f
        return None

    def batch_patch(self, start_frame: int, end_frame: int,
                    field: str, new_value: Any, cascade: bool = True) -> int:
        """批量修正帧区间"""
        count = 0
        for f in self.frames:
            if start_frame <= f.frame_idx <= end_frame:
                old = getattr(f.schema_v2, field, None)
                if old != new_value:
                    f.patch(field, new_value, cascade=cascade)
                    count += 1
        return count

    # ============================================================
    # v0.13.0: Motor Primitive 标注
    # ============================================================

    def add_primitive(self, name: str, start_frame: int, end_frame: int,
                    confidence: float = 1.0, source: str = 'manual') -> None:
        """添加 Motor Primitive 标注"""
        from tlabel.core.primitive import PrimitiveAnnotation
        self.primitive_annotations.append(
            PrimitiveAnnotation(name, start_frame, end_frame, confidence, source)
        )

    def predict_primitives(self, taxonomy=None, min_confidence: float = 0.4) -> int:
        """自动预标注 Motor Primitive"""
        from tlabel.predict.engine import PredictEngine
        engine = PredictEngine()
        annotations = engine.predict_primitives(self, taxonomy=taxonomy)
        count = 0
        for ann in annotations:
            if ann['confidence'] >= min_confidence:
                try:
                    self.add_primitive(
                        name=ann['primitive_name'],
                        start_frame=ann['start_frame'],
                        end_frame=ann['end_frame'],
                        confidence=ann['confidence'],
                        source=ann.get('source', 'ai_predicted'),
                    )
                    count += 1
                except ValueError:
                    pass
        return count

    def get_primitive_timeline(self) -> List:
        """返回 primitive 时间线"""
        return [(p.primitive_name, p.start_frame, p.end_frame)
                for p in self.primitive_annotations]

    def get_primitive_at_frame(self, frame_idx: int) -> Optional[str]:
        """获取某帧对应的 primitive 名称"""
        for p in self.primitive_annotations:
            if p.contains_frame(frame_idx):
                return p.primitive_name
        return None

    # ============================================================
    # v0.14.0: Tactile Event 标注
    # ============================================================

    def add_event(self, event_type: str, frame_idx: int,
                  confidence: float = 1.0, source: str = "manual",
                  start_frame: Optional[int] = None, end_frame: Optional[int] = None,
                  metadata: Optional[Dict] = None) -> None:
        """添加触觉事件标注"""
        from tlabel.core.events import TactileEvent
        te = TactileEvent(
            event_type=event_type,
            frame_idx=frame_idx,
            confidence=confidence,
            source=source,
            start_frame=start_frame,
            end_frame=end_frame,
            metadata=metadata,
        )
        self.tactile_events.append(te)

    def get_events_at_frame(self, frame_idx: int) -> List:
        """获取某帧对应的所有触觉事件"""
        return [e for e in self.tactile_events if e.contains_frame(frame_idx)]

    def get_events_by_type(self, event_type: str) -> List:
        """按类型获取事件列表"""
        return [e for e in self.tactile_events if e.event_type == event_type]

    def detect_events(self, min_confidence: float = 0.5) -> int:
        """自动检测触觉事件并应用"""
        from tlabel.predict.engine import PredictEngine
        engine = PredictEngine()
        return engine.apply_events(self, min_confidence=min_confidence)

    # ============================================================
    # v0.18.0: Primitive + Event 标注工具集成
    # ============================================================

    def validate_annotations(self) -> Dict:
        """校验 primitive/event 标注一致性

        检查项:
        - Primitive 名称有效性
        - 帧范围合法性
        - Event 类型有效性
        - confidence/source 合法性

        Returns:
            dict: {valid: bool, errors: list, warnings: list, stats: dict}
        """
        from tlabel.core.annotation import validate_annotations
        return validate_annotations(self)

    def annotate_from_taxonomy(self, taxonomy=None, min_confidence: float = 0.4,
                                clear_existing: bool = False) -> int:
        """批量应用 taxonomy 规则进行 primitive 预标注

        Args:
            taxonomy: TaxonomyConfig，None 使用默认
            min_confidence: 最低置信度阈值
            clear_existing: 是否清除已有标注

        Returns:
            新增标注数量
        """
        from tlabel.core.annotation import annotate_from_taxonomy
        return annotate_from_taxonomy(self, taxonomy, min_confidence, clear_existing)

    def annotate_events_auto(self, clear_existing: bool = False) -> int:
        """从数据模式自动检测触觉事件

        检测: contact_onset/loss, slip区间, force_spike, stable_grip

        Returns:
            新增事件数量
        """
        from tlabel.core.annotation import annotate_events_from_data
        return annotate_events_from_data(self, clear_existing)

    def clear_annotations(self, primitives: bool = True, events: bool = True) -> Dict:
        """清除标注

        Returns:
            dict: {cleared_primitives: int, cleared_events: int}
        """
        from tlabel.core.annotation import clear_annotations
        return clear_annotations(self, primitives, events)

    def get_annotation_summary(self) -> Dict:
        """获取标注摘要 — 统一查询接口

        Returns:
            dict: {primitives, events, timeline, validation}
        """
        from tlabel.core.annotation import get_annotation_summary
        return get_annotation_summary(self)

    def review(self, lang: str = "auto", **kwargs):
        """弹出Jupyter彩色标注面板"""
        from tlabel.viewer.panel import TLabelPanel
        panel = TLabelPanel(self, lang=lang, **kwargs)
        return panel

    def auto_label(self, min_confidence: float = 0.6,
                   target_fields: Optional[List[str]] = None,
                   fit_first: bool = True,
                   engine: str = "auto",
                   enabled_fields: Optional[List[str]] = None,
                   enable_postprocess: bool = True,
                   enable_hmm_phase: bool = True) -> Dict:
        """AI辅助预标注"""
        use_ml = False
        predict_results = None

        if engine in ("auto", "ml"):
            try:
                from tlabel.predict.ml_engine import MLEngine, MLEngineConfig
                config = MLEngineConfig(
                    enabled_fields=enabled_fields,
                    enable_postprocess=enable_postprocess,
                    enable_hmm_phase=enable_hmm_phase,
                )
                ml_engine = MLEngine(config)
                if fit_first:
                    ml_engine.fit(self)
                if ml_engine._is_fitted:
                    results = ml_engine.predict(self, target_fields=target_fields)
                    predict_results = results
                    applied = ml_engine.apply(self, results, min_confidence=min_confidence)
                    summary = ml_engine.summary(results)
                    summary["applied_count"] = applied
                    summary["engine"] = "ml"
                    use_ml = True
                elif engine == "ml":
                    return {"error": "ML engine failed to fit", "fit_report": ml_engine.fit_report(), "engine": "ml"}
            except ImportError:
                if engine == "ml":
                    return {"error": "ML engine requires: pip install tlabel[ml]", "engine": "ml"}

        if not use_ml:
            from tlabel.predict.engine import PredictEngine, PredictConfig
            config = PredictConfig(
                enable_postprocess=enable_postprocess,
                enable_hmm_phase=enable_hmm_phase,
            )
            rule_engine = PredictEngine(config)
            if fit_first:
                rule_engine.fit(self)
            results = rule_engine.predict(self, target_fields=target_fields)
            predict_results = results
            applied = rule_engine.apply(self, results, min_confidence=min_confidence)
            summary = rule_engine.summary(results)
            summary["applied_count"] = applied
            summary["engine"] = "rule"

        self._predict_results = predict_results
        summary["low_confidence_frames"] = [
            r.frame_idx for r in (predict_results or [])
            if any(c < min_confidence for c in r.confidence.values())
        ]

        return summary

    def export(self, output_path: str, format: str = "auto", **kwargs):
        """导出标注数据

        Args:
            output_path: 输出路径。
            format: ``"v3"`` / ``"json"`` / ``"auto"``，三者等价，都写 V3
                规范结构 JSON。V2 的 csv / hdf5 出口已移除。
            **kwargs: 透传给 ``v3.serialize.from_tlabel_data()``，另可传
                ``include_notes``。
        """
        from tlabel.export.writer import export_data
        return export_data(self, output_path, format=format, **kwargs)

    def export_ftp1(self, output_path: str, sensor_name: str = "GelSightMini",
                    functional_areas=None, side: str = "right",
                    group: str = "gripper", **kwargs) -> Dict:
        """导出为FTP-1/MTTS Zarr格式"""
        from tlabel.converters.ftp1 import tlabel_to_ftp1
        return tlabel_to_ftp1(
            self, output_path,
            sensor_name=sensor_name,
            functional_areas=functional_areas,
            side=side,
            group=group,
            **kwargs,
        )

    # ============================================================
    # Episode级标注
    # ============================================================

    def label_episode(self,
                      outcome: str = "inconclusive",
                      manipulation_type: str = "other",
                      difficulty: str = "medium",
                      notes: str = "",
                      annotator: str = "",
                      verified: bool = False) -> "EpisodeLabel":
        """Episode级标注"""
        valid_outcomes = {"success", "partial", "failure", "inconclusive"}
        valid_types = {"grasp", "pinch", "poke", "slide", "push", "pull", "tap", "lift", "place", "other"}
        valid_diffs = {"easy", "medium", "hard"}

        if outcome not in valid_outcomes:
            raise ValueError(f"Invalid outcome '{outcome}', must be one of {valid_outcomes}")
        if manipulation_type not in valid_types:
            raise ValueError(f"Invalid manipulation_type '{manipulation_type}', must be one of {valid_types}")
        if difficulty not in valid_diffs:
            raise ValueError(f"Invalid difficulty '{difficulty}', must be one of {valid_diffs}")

        label = EpisodeLabel(
            outcome=outcome,
            manipulation_type=manipulation_type,
            difficulty=difficulty,
            notes=notes,
            annotator=annotator,
            verified=verified,
        )
        self.episode_info["episode_label"] = label.to_dict()
        return label

    @property
    def episode_label(self) -> Optional["EpisodeLabel"]:
        """获取当前Episode级标注"""
        raw = self.episode_info.get("episode_label")
        if raw is None:
            return None
        if isinstance(raw, EpisodeLabel):
            return raw
        return EpisodeLabel.from_dict(raw)

    # ============================================================
    # 数据质量评分
    # ============================================================

    def quality_score(self, verbose: bool = False) -> Dict:
        """数据质量评分"""
        from tlabel.quality.scorer import QualityScorer
        scorer = QualityScorer(verbose=verbose)
        return scorer.score(self)

    # ============================================================
    # describe统计摘要
    # ============================================================

    def describe(self, fields: Optional[List[str]] = None) -> Dict:
        """
        统计摘要 — 类pandas describe（Schema V2 数值字段）
        """
        if not self.frames:
            return {}

        # Schema V2 的标量数值字段
        SCALAR_FIELDS = [
            "contact", "force_magnitude", "slip_event",
            "object_deformation", "temperature", "confidence",
        ]
        keys = fields if fields else SCALAR_FIELDS
        result = {}

        for key in keys:
            # P9：缺失值不参与统计，也不得填 0.0 冒充测量值
            raw = [_sv2_scalar(f, key, missing=None) for f in self.frames]
            values = [v for v in raw if v is not None]
            missing_count = len(raw) - len(values)
            if not values:
                # 整段无该字段的数据 → 不产出统计条目（保持原有契约：
                # describe() 只描述"有数据的字段"）。部分缺失通过 missing 键体现。
                continue

            n = len(values)
            mean = sum(values) / n
            var = sum((v - mean) ** 2 for v in values) / n
            std = math.sqrt(var)
            sorted_vals = sorted(values)
            q25 = sorted_vals[n // 4] if n >= 4 else sorted_vals[0]
            q50 = sorted_vals[n // 2]
            q75 = sorted_vals[3 * n // 4] if n >= 4 else sorted_vals[-1]

            result[key] = {
                "count": n,
                "missing": missing_count,
                "mean": round(mean, 4),
                "std": round(std, 4),
                "min": round(min(values), 4),
                "25%": round(q25, 4),
                "50%": round(q50, 4),
                "75%": round(q75, 4),
                "max": round(max(values), 4),
            }

        return result

    def to_dict(self) -> Dict:
        """转换为字典（Schema V2 格式）"""
        # v0.26（D8）：contact / slip_event 可为 None，`None > 0.5` 会抛 TypeError。
        # 只有明确的 True 才算接触帧；None 单独计数，不能混进「非接触」——
        # 那会把「不知道」统计成「没有」，下游据此算出的接触率是错的。
        contact_count = sum(1 for f in self.frames if f.contact is True)
        slip_count = sum(1 for f in self.frames if f.slip_event is True)
        contact_unknown = sum(1 for f in self.frames if f.contact is None)
        slip_unknown = sum(1 for f in self.frames if f.slip_event is None)

        # v0.7: 加载特征元数据
        try:
            from tlabel.features_meta import get_feature_metadata_summary
            feature_metadata = get_feature_metadata_summary()
        except ImportError:
            feature_metadata = None

        result = {
            "schema_version": self.schema_version,
            "format": "tlabel_schema_v2",
            "schema_version_v2": "2.1",
            "tlabel_dimensions_v2": 14,
            "feature_names_v2": list(SCHEMA_V2_FIELD_NAMES),
            "feature_metadata": feature_metadata,
            "sensor": self.sensor_info,
            "sensor_id": self.sensor_id,
            "sensor_profile": self.sensor_profile,
            "calibration": self.calibration_params if self.calibration_params else None,
            "episode": {
                **self.episode_info,
                "episode_label": self.episode_label.to_dict() if self.episode_label else None,
                "num_frames": self.num_frames,
                "duration_s": round(self.duration_s, 2),
                "stats": {
                    "contact_frames": contact_count,
                    "contact_ratio": round(contact_count / max(self.num_frames, 1), 4),
                    "contact_unknown_frames": contact_unknown,
                    "slip_frames": slip_count,
                    "slip_ratio": round(slip_count / max(self.num_frames, 1), 4),
                    "slip_unknown_frames": slip_unknown,
                    "modified_frames": self.modified_count,
                }
            },
            "capabilities": normalize_capabilities(
                self.capabilities, source="TLabelData.to_dict", warn=False
            ),
            "frames": [f.to_dict(is_first=(i == 0), is_last=(i == len(self.frames) - 1))
                      for i, f in enumerate(self.frames)],
            "primitive_annotations": [p.to_dict() for p in self.primitive_annotations]
                if self.primitive_annotations else [],
            "tactile_events": [e.to_dict() for e in self.tactile_events]
                if self.tactile_events else [],
        }
        return result

    def get_images(self, max_frames: Optional[int] = None) -> List[Any]:
        """提取所有帧的图像数据（用于可视化）"""
        images = []
        limit = max_frames if max_frames else len(self.frames)
        for i, frame in enumerate(self.frames):
            if i >= limit:
                break
            if hasattr(frame, 'image') and frame.image is not None:
                images.append(frame.image)
            elif hasattr(frame, 'image_path') and frame.image_path:
                try:
                    import cv2
                    img = cv2.imread(frame.image_path)
                    images.append(img)
                except Exception:
                    images.append(None)
            else:
                images.append(None)
        return images

    def _repr_html_(self):
        """Jupyter自动渲染面板"""
        panel = self.review()
        return panel._repr_html_()

    def __len__(self):
        return self.num_frames

    def __getitem__(self, index):
        """支持 data[0] 按索引访问帧"""
        return self.frames[index]

    def __repr__(self):
        return (f"TLabelData(sensor={self.sensor_type}, "
                f"frames={self.num_frames}, "
                f"duration={self.duration_s:.1f}s, "
                f"modified={self.modified_count})")


# ============================================================
# Episode级标注
# ============================================================

from dataclasses import dataclass, field as dc_field
from enum import Enum


class ManipulationType(str, Enum):
    """操作类型枚举"""
    GRASP = "grasp"
    PINCH = "pinch"
    POKE = "poke"
    SLIDE = "slide"
    PUSH = "push"
    PULL = "pull"
    TAP = "tap"
    LIFT = "lift"
    PLACE = "place"
    OTHER = "other"


class EpisodeOutcome(str, Enum):
    """Episode结果枚举"""
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    INCONCLUSIVE = "inconclusive"


class Difficulty(str, Enum):
    """难度等级"""
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class EpisodeLabel:
    """Episode级标注 — 从帧级提升到任务级"""
    outcome: str = "inconclusive"
    manipulation_type: str = "other"
    difficulty: str = "medium"
    notes: str = ""
    annotator: str = ""
    verified: bool = False

    def to_dict(self) -> Dict:
        return {
            "outcome": self.outcome,
            "manipulation_type": self.manipulation_type,
            "difficulty": self.difficulty,
            "notes": self.notes,
            "annotator": self.annotator,
            "verified": self.verified,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "EpisodeLabel":
        return cls(
            outcome=d.get("outcome", "inconclusive"),
            manipulation_type=d.get("manipulation_type", "other"),
            difficulty=d.get("difficulty", "medium"),
            notes=d.get("notes", ""),
            annotator=d.get("annotator", ""),
            verified=d.get("verified", False),
        )
