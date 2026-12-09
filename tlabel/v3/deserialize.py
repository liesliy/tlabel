"""V3 dataset dict → ``TLabelData``：反向桥接。

与 :func:`tlabel.v3.serialize.from_tlabel_data` 互逆，但**不保证无损**。

为什么不保证无损
────────────────
V2 的 14 维结构装不下 V3 的三样东西：

1. ``field_status`` —— 回答「这个物理量为什么没有值」。V2 只有一个 ``None``，
   分不清「没测」和「测到零」。**这是 V3 最核心的创新，丢了就白升级。**
2. ``frames_of_reference`` —— 坐标系声明。V2 只有 ``contact_centroid`` 这种
   裸数组，不知道属于哪个坐标系。
3. ``provenance`` 的分层 —— V3 把数据集级来源和字段级来源分开，V2 只有一个
   ``sensor_info`` 大字典。

本模块的做法是「**能装的装，装不下的原样保留在扩展字段上**」：

- ``field_status`` → ``frame.v3_field_status``（``TLabelFrame`` 上的扩展槽）
- ``frames_of_reference`` → ``data.frames_of_reference``（V2 已有此字段）
- ``field_provenance`` → ``data.field_provenance``（V2 已有此字段）
- ``provenance`` → ``sensor_info["v3_provenance"]`` 原样保留，同时把
  ``device.model`` 提到 ``sensor_info["model"]`` 供现有代码使用
- ``session_id`` / ``time_base`` → ``episode_info``

**绝不丢弃后假装成功。** 装不下的东西一定有去处，去处一定有文档。

职责边界
────────
本模块**不做校验**。它读什么写什么，语义对不对由 ``assess()`` 判断。
读一份不合规的 V3 文件，得到的就是一份装了不合规数据的 ``TLabelData``——
这跟 ``load()`` 读任何格式的行为一致。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from tlabel.core.schema import TLabelSchemaV2
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.v3 import schema as S
from tlabel.v3.serialize import V2_TO_V3_FIELD

__all__ = ["to_tlabel_data", "V3_TO_V2_FIELD"]


# ─────────────────────────────────────────────────────────────
# 字段名映射
# ─────────────────────────────────────────────────────────────

#: V3 字段名 → V2 字段名。``V2_TO_V3_FIELD`` 的逆。
#:
#: 唯一的不对称是 ``normal_force → force_magnitude``。这是一次**语义回退**：
#: V3 用 ``normal_force`` 是因为 ``magnitude`` 在力学惯例里指 ``‖F‖``，
#: 而 V2 那个字段实际存的是法向分量。逆映射回 ``force_magnitude`` 会让名字
#: 重新变得含糊，所以 :func:`to_tlabel_data` 会在返回值上记一条说明
#: （见 ``data.sensor_info["_v3_notes"]``），提醒调用方这个字段的历史包袱。
V3_TO_V2_FIELD: Dict[str, str] = {
    v3: v2 for v2, v3 in V2_TO_V3_FIELD.items()
}

#: V3 capabilities 里在 V2 中**没有对应能力键**的字段。
#: ``force_magnitude`` 在 V3 是弃用字段（正本 6.5），V2 的 ``force_magnitude``
#: 已经被 ``normal_force`` 占了，所以直接忽略。
_V3_CAP_NO_V2_EQUIVALENT = frozenset({"force_magnitude", "compliance_level"})


def _reverse_capabilities(v3_caps: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """V3 的字段能力声明 → V2 的 13 键能力声明。

    返回 ``(capabilities, notes)``。``notes`` 记录映射过程中丢了什么、
    改了什么，供调用方判断是否影响下游。
    """
    out: Dict[str, Any] = {}
    notes: List[str] = []

    for v3_key, val in v3_caps.items():
        if v3_key in _V3_CAP_NO_V2_EQUIVALENT:
            notes.append(
                f"V3 capabilities.{v3_key} 在 V2 无对应能力键，已忽略"
            )
            continue
        v2_key = V3_TO_V2_FIELD.get(v3_key, v3_key)
        if v2_key != v3_key:
            notes.append(
                f"V3 capabilities.{v3_key} → V2 capabilities.{v2_key}"
                "（名称回退，语义需人工核对）"
            )
        out[v2_key] = val

    if "normal_force" in v3_caps:
        notes.append(
            "normal_force → force_magnitude 是语义回退：V2 的字段名与力学惯例"
            "冲突（magnitude 指 ‖F‖）。这份数据写回 V2 JSON 后，下游按名字"
            "理解会错。建议留在 V3。"
        )

    return out, notes


# ─────────────────────────────────────────────────────────────
# 帧
# ─────────────────────────────────────────────────────────────

def _frame_from_v3(v3f: Dict[str, Any], index: int) -> TLabelFrame:
    """一帧 V3 dict → ``TLabelFrame``。

    直接按字段映射填 ``TLabelSchemaV2``，``field_status`` 单独挂到
    ``v3_field_status`` 上——它不是 V2 的字段，是「这个值为什么是 null」
    的解释，V2 没有承载它的位置。
    """
    sv2 = TLabelSchemaV2(
        contact=v3f.get("contact"),
        contact_centroid=v3f.get("contact_centroid"),
        contact_region=v3f.get("contact_region"),
        # 语义回退：V3 normal_force → V2 force_magnitude
        force_magnitude=v3f.get("normal_force"),
        force_vector=v3f.get("force_vector"),
        torque_vector=v3f.get("torque_vector"),
        slip_event=v3f.get("slip_event"),
        slip_velocity=v3f.get("slip_velocity"),
        manipulation_phase=v3f.get("manipulation_phase"),
        texture_class=v3f.get("texture_class"),
        object_deformation=v3f.get("object_deformation"),
        temperature=v3f.get("temperature"),
        # V3 里这两个是弃用字段，有值就带上，没有就用 V2 的默认值。
        # 注意不要传 None：``compliance_level`` 的类型是 str，None 会让
        # ``TLabelSchemaV2.validate()`` 报枚举错误，而这里的职责不是校验。
        confidence=v3f.get("confidence") if v3f.get("confidence") is not None else 1.0,
        compliance_level=(
            v3f.get("compliance_level")
            if v3f.get("compliance_level") is not None
            else "L1"
        ),
    )

    return TLabelFrame(
        frame_idx=index,
        timestamp_s=float(v3f.get("timestamp_s") or 0.0),
        schema_v2=sv2,
        manipulation_phase=v3f.get("manipulation_phase") or "idle",
        confidence=(
            float(v3f["confidence"])
            if v3f.get("confidence") is not None
            else 1.0
        ),
        # V3 的 sensor_specific 原样保留：它本来就是「标准之外的扩展位」
        sensor_specific=v3f.get("sensor_specific") or {},
        # V3 独有的东西，装进扩展槽，不丢
        v3_field_status=v3f.get("field_status") or {},
        # 多实例归属（TL-9.6-1）。不还原这个，六指数据读回来就分不清
        # 哪一帧属于哪个指位——帧会变成一串没有身份的时间序列。
        instance_id=v3f.get("instance_id"),
    )


# ─────────────────────────────────────────────────────────────
# 数据集
# ─────────────────────────────────────────────────────────────

def to_tlabel_data(
    dataset: Dict[str, Any],
    *,
    strict: bool = False,
) -> TLabelData:
    """把 V3 dataset dict 转成 ``TLabelData``。

    Args:
        dataset: 符合正本 10.1 的 dict，通常来自 ``json.load()`` 或
            ``tlabel.to_v3()``。
        strict: 为 ``True`` 时，缺 ``spec_version`` 直接抛 ``ValueError``；
            为 ``False``（默认）时只记一条 note 继续转——因为有些早期文件
            没有这个键，能读出来比读不出来有用。

    Returns:
        ``TLabelData``。V3 独有、V2 装不下的信息按模块文档说明的去处保留。

    Raises:
        ValueError: ``strict=True`` 且不是 V3 结构；或 ``frames`` 不是 list。
        TypeError: ``dataset`` 不是 dict。

    Note:
        本函数**不做校验**。数据语义对不对，由 ``assess(dataset)`` 判断。
        读一份不合规的文件，得到的就是装了不合规数据的对象——与 ``load()``
        读任何其他格式的行为一致。
    """
    if not isinstance(dataset, dict):
        raise TypeError(f"dataset 必须是 dict，得到 {type(dataset).__name__}")

    notes: List[str] = []

    if "spec_version" not in dataset:
        msg = "dataset 缺少 spec_version，不像是 V3 结构"
        if strict:
            raise ValueError(msg)
        notes.append(msg + "（strict=False，继续尝试转换）")

    frames_raw = dataset.get("frames")
    if not isinstance(frames_raw, list):
        raise ValueError(
            f"dataset['frames'] 必须是 list，得到 {type(frames_raw).__name__}"
        )

    # ── 帧 ────────────────────────────────────────────────────
    frames = [
        _frame_from_v3(f, i)
        for i, f in enumerate(frames_raw)
        if isinstance(f, dict)
    ]
    skipped = len(frames_raw) - len(frames)
    if skipped:
        notes.append(f"{skipped} 个帧不是 dict，已跳过")

    # ── capabilities ──────────────────────────────────────────
    v3_caps = dataset.get("capabilities") or {}
    if not isinstance(v3_caps, dict):
        notes.append(f"capabilities 是 {type(v3_caps).__name__}，已按空处理")
        v3_caps = {}
    capabilities, cap_notes = _reverse_capabilities(v3_caps)
    notes.extend(cap_notes)

    # ── provenance → sensor_info ──────────────────────────────
    prov = dataset.get("provenance") or {}
    sensor_info: Dict[str, Any] = {}
    if isinstance(prov, dict):
        # 原样保留整份 provenance：V2 的 sensor_info 是个开放字典，
        # 塞得下。丢掉它才是真的丢信息。
        sensor_info["v3_provenance"] = prov
        device = prov.get("device")
        if isinstance(device, dict):
            # 提几个 V2 生态常用的键，让现有代码（viewer / export）能直接用
            for k in ("model", "manufacturer", "firmware", "serial_number"):
                if device.get(k) is not None:
                    sensor_info[k] = device[k]
    elif prov:
        notes.append(f"provenance 是 {type(prov).__name__}，已按空处理")

    # ── episode_info ──────────────────────────────────────────
    episode_info: Dict[str, Any] = {}
    if dataset.get("session_id") is not None:
        episode_info["session_id"] = dataset["session_id"]
        episode_info["id"] = dataset["session_id"]
    if dataset.get("time_base") is not None:
        episode_info["time_base"] = dataset["time_base"]

    # ── 帧级 field_provenance → 数据集级 ──────────────────────
    # V2 的 field_provenance 挂在 data 上，V3 的挂在每一帧上。若所有帧一致，
    # 提到数据集级；不一致就不提，让调用方从 v3 原始结构里取。
    field_prov: Optional[Dict[str, Dict[str, Any]]] = None
    per_frame_provs = [
        f.get("field_provenance") or {}
        for f in frames_raw
        if isinstance(f, dict)
    ]
    if per_frame_provs:
        first = per_frame_provs[0]
        if first and all(p == first for p in per_frame_provs):
            field_prov = first
        elif any(per_frame_provs):
            notes.append(
                "各帧的 field_provenance 不一致，未提升到数据集级；"
                "逐帧信息保留在原始 V3 dict 中"
            )

    # ── 其余顶层键原样带上，不丢 ──────────────────────────────
    for key in ("frames_of_reference", "transforms"):
        if dataset.get(key):
            if key == "frames_of_reference":
                continue  # 走 TLabelData 的构造参数
            sensor_info[f"v3_{key}"] = dataset[key]

    if notes:
        sensor_info["_v3_notes"] = notes

    return TLabelData(
        frames=frames,
        sensor_info=sensor_info,
        episode_info=episode_info,
        capabilities=capabilities,
        schema_version=S.SPEC_VERSION,
        frames_of_reference=dataset.get("frames_of_reference") or None,
        field_provenance=field_prov,
        # v3.0：多实例声明（TL-9.6-1）直接进数据对象的专有字段，
        # 不再塞进 sensor_info 的 v3_ 前缀键里——那里是「没处放的残余」，
        # 放这里会让下游以为 instances 是个附带信息。
        instances=dataset.get("instances") or None,
    )
