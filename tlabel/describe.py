"""``tlabel.describe()`` —— 把「这个传感器能说什么」拼成一份。

为什么要这个东西
────────────────
TLabel 的软件做六件事：读 / 译 / **声明** / 验 / 写 / 换。

「声明」这一半一直没有出口。用户拿到一个 adapter，想知道它到底能产出什么，
现在只有两条路：读源码，或者跑一遍导出再看 JSON。两条路都不像话。

``describe()`` 是第三条路：给它一份数据，它告诉你——

- 这个传感器**声称**能测什么（``capabilities``）
- 实际**给出了**什么、没给出的**为什么**（``field_status``）
- 坐标系声明齐不齐（``frames_of_reference``）
- 按正本 10.3 算下来**实际达到**哪一级（``assess()`` 的结果）

一句话：**它不评价数据好坏，只把事实摆出来。**
数据够不够用是你的事，不是它的事。

用法
────
::

    import tlabel

    data = tlabel.load("tashan.h5")
    print(tlabel.describe(data))

    # 或者直接对一份 V3 dataset
    ds = tlabel.to_v3(data)
    print(tlabel.describe(ds))

    # 要机器可读的形式
    d = tlabel.describe(data)
    d.capabilities      # {"contact": True, "torque_vector": False, ...}
    d.unavailable       # {"torque_vector": "unsupported", ...}
    d.achieved_level    # "extended"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from tlabel.v3 import schema as S

__all__ = ["describe", "Description"]


#: 8 个核心字段的中文短名。只用于 ``__str__``，不参与任何判断。
_FIELD_LABEL: Dict[str, str] = {
    "contact": "接触",
    "contact_centroid": "接触位置",
    "normal_force": "法向力",
    "force_vector": "三维力",
    "torque_vector": "力矩",
    "slip_event": "滑移事件",
    "slip_velocity": "滑移速度",
    "temperature": "温度",
}

#: 非核心字段的中文短名
_EXTRA_LABEL: Dict[str, str] = {
    "manipulation_phase": "操作阶段",
    "contact_region": "接触区域",
    "texture_class": "纹理类别",
    "object_deformation": "物体形变",
    "force_magnitude": "力模长（弃用）",
    "confidence": "置信度（弃用）",
    "compliance_level": "符合性等级（弃用）",
}

#: ``field_status`` 的中文解释。用于把「为什么没有值」翻成人话。
_STATUS_LABEL: Dict[str, str] = {
    "not_acquired": "这次没采到（有能力）",
    "invalid": "采到了但无效",
    "unsupported": "这个传感器没有这个能力",
    "unknown_for_migration": "旧数据，无法判断",
    "not_annotated": "数据有，标注没做",
    "not_applicable": "这一帧不适用",
}


@dataclass
class Description:
    """``describe()`` 的返回值。

    全部字段都是**事实**，没有评分、没有建议。要判断数据够不够用，
    看 ``achieved_level`` 和 ``errors``，然后自己决定。
    """

    #: ``"dataset"``（V3 dict）或 ``"memory"``（TLabelData 转来的）
    kind: str = "dataset"

    #: 传感器标识：``name`` / ``model`` / ``manufacturer`` / ``sensor_id``
    sensor: Dict[str, Any] = field(default_factory=dict)

    #: 能力声明。只含正本定义的字段，键是 V3 字段名。
    capabilities: Dict[str, bool] = field(default_factory=dict)

    #: 有声明但这一批数据里没给出的字段 → 原因（``field_status`` 的值）
    unavailable: Dict[str, str] = field(default_factory=dict)

    #: 坐标系声明（原样，不解释）
    frames_of_reference: List[Dict[str, Any]] = field(default_factory=list)

    #: 帧数
    frames: int = 0

    #: 时间跨度（秒）。时间戳缺失时为 ``None``。
    duration_s: Optional[float] = None

    #: ``assess()`` 算出的实际等级：``structural`` / ``core`` / ``extended`` / ``None``
    achieved_level: Optional[str] = None

    #: 能否声明「符合 TLabel V3.0」
    conformant: bool = False

    #: 错误 / 警告条数
    errors: int = 0
    warnings: int = 0

    #: 前几条错误的摘要，形如 ``"TL-7.1-1 capabilities.contact: ..."``
    error_samples: List[str] = field(default_factory=list)

    #: 桥接过程中丢了什么（来自 ``dataset["notes"]`` 或 ``sensor_info["_v3_notes"]``）
    notes: List[str] = field(default_factory=list)

    #: 非核心字段里，声明能测的那些
    extra_fields: List[str] = field(default_factory=list)

    # ── 展示 ──────────────────────────────────────────────────

    def __str__(self) -> str:
        lines: List[str] = []
        w = lines.append

        # 传感器
        name = self.sensor.get("name") or self.sensor.get("model") or "（未声明）"
        w(f"传感器：{name}")
        for key, label in (
            ("model", "型号"), ("manufacturer", "厂商"),
            ("firmware", "固件"), ("sensor_id", "编号"),
        ):
            if self.sensor.get(key):
                w(f"  {label}：{self.sensor[key]}")

        # 规模
        if self.frames:
            span = (
                f"，{self.duration_s:.2f}s"
                if self.duration_s is not None
                else ""
            )
            w(f"数据：{self.frames} 帧{span}")

        # 核心能力
        w("")
        w("核心字段（8 个）：")
        if not self.capabilities:
            w("  （没有能力声明——这份数据无法判断能测什么）")
        else:
            for f_ in S.CORE_FIELDS:
                cap = self.capabilities.get(f_)
                label = _FIELD_LABEL.get(f_, f_)
                if cap is True:
                    w(f"  ✓ {f_:<18s} {label}")
                elif cap is False:
                    w(f"  ✗ {f_:<18s} {label} —— 传感器没有这个能力")
                else:
                    w(f"  ? {f_:<18s} {label} —— 未声明")

        # 有声明但没给出
        if self.unavailable:
            w("")
            w("这次没给出的：")
            for f_, status in self.unavailable.items():
                reason = _STATUS_LABEL.get(status, status)
                w(f"  · {f_:<18s} {reason}")

        # 非核心
        if self.extra_fields:
            w("")
            w("非核心字段（声明能测）：")
            for f_ in self.extra_fields:
                w(f"  · {f_:<18s} {_EXTRA_LABEL.get(f_, f_)}")

        # 坐标系
        if self.frames_of_reference:
            w("")
            w(f"坐标系（{len(self.frames_of_reference)} 个）：")
            for spec in self.frames_of_reference:
                if not isinstance(spec, dict):
                    continue
                fid = spec.get("frame_id") or "（无 id）"
                dim = spec.get("dimension")
                ftype = spec.get("frame_type") or "?"
                axes = spec.get("axes") or {}
                axis_desc = "、".join(
                    f"{k}={v}" for k, v in axes.items() if v
                ) or "（轴未说明）"
                w(f"  · {fid}（{dim} 维，{ftype}）")
                w(f"      {axis_desc}")

        # 校验结果
        w("")
        level = self.achieved_level or "未达到任何等级"
        mark = "✓" if self.conformant else "✗"
        w(f"校验：{mark} {level}")
        if self.errors or self.warnings:
            w(f"  {self.errors} 个 error，{self.warnings} 个 warning")
            for sample in self.error_samples:
                w(f"  · {sample}")
        elif self.conformant:
            w("  0 error，0 warning")

        # 桥接说明
        if self.notes:
            w("")
            w("转换说明：")
            for n in self.notes:
                w(f"  · {n}")

        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# 实现
# ─────────────────────────────────────────────────────────────

def _as_v3_dataset(target: Any) -> tuple[Dict[str, Any], str, List[str]]:
    """把输入统一成 V3 dataset dict。

    返回 ``(dataset, kind, extra_notes)``。
    """
    if isinstance(target, dict):
        return target, "dataset", []

    # TLabelData 或任何有 frames + capabilities 的对象
    if hasattr(target, "frames") and hasattr(target, "capabilities"):
        import tlabel

        notes: List[str] = []
        kwargs: Dict[str, Any] = {}

        prov = getattr(target, "sensor_info", {}).get("v3_provenance")
        if prov:
            kwargs["provenance"] = prov
        if getattr(target, "field_provenance", None):
            kwargs["field_provenance"] = target.field_provenance
        if getattr(target, "frames_of_reference", None):
            kwargs["frames_of_reference"] = target.frames_of_reference
        session = getattr(target, "episode_info", {}).get("session_id")
        if session:
            kwargs["session_id"] = session

        ds = tlabel.to_v3(target, **kwargs)
        notes.extend(ds.get("notes") or [])
        notes.extend(getattr(target, "sensor_info", {}).get("_v3_notes") or [])
        return ds, "memory", notes

    raise TypeError(
        "describe() 接受 TLabelData 或 V3 dataset dict，"
        f"得到 {type(target).__name__}"
    )


def describe(target: Any) -> Description:
    """把一份数据「能说什么」拼成结构化描述。

    Args:
        target: ``TLabelData``（``load()`` 的返回值）或 V3 dataset dict
            （``to_v3()`` 的返回值，或 ``json.load()`` 读进来的文件）。

    Returns:
        :class:`Description`。``print()`` 它得到人读的版本；
        取属性得到机器可读的版本。

    Raises:
        TypeError: ``target`` 既不是 ``TLabelData`` 也不是 dict。

    Note:
        **不做评价。** 它不会说「这份数据质量好/差」，也不会说「够用/不够用」。
        同一份数据做力控可能是垃圾，做滑移检测可能是宝——那取决于你的任务，
        不取决于数据本身。``describe()`` 只负责把事实摆齐，判断留给你。
    """
    import tlabel

    ds, kind, extra_notes = _as_v3_dataset(target)

    # ── 传感器标识 ────────────────────────────────────────────
    prov = ds.get("provenance") or {}
    device = prov.get("device") if isinstance(prov, dict) else None
    sensor: Dict[str, Any] = {}
    if isinstance(device, dict):
        for k in ("name", "model", "manufacturer", "firmware", "serial_number"):
            if device.get(k) is not None:
                sensor[k] = device[k]
    if not sensor and hasattr(target, "sensor_info"):
        info = target.sensor_info or {}
        for k in ("name", "model", "manufacturer", "firmware"):
            if info.get(k) is not None:
                sensor[k] = info[k]
    if hasattr(target, "sensor_id") and getattr(target, "sensor_id"):
        sensor["sensor_id"] = target.sensor_id

    # ── 能力声明 ──────────────────────────────────────────────
    raw_caps = ds.get("capabilities") or {}
    caps: Dict[str, bool] = {}
    extra: List[str] = []
    if isinstance(raw_caps, dict):
        for f_, val in raw_caps.items():
            if not isinstance(val, bool):
                continue
            if f_ in S.CORE_FIELDS:
                caps[f_] = val
            elif f_ in S.ALL_FIELDS and val:
                extra.append(f_)

    # ── 有声明但没给出 ────────────────────────────────────────
    status_count: Dict[str, Dict[str, int]] = {}
    frames_raw = ds.get("frames") or []
    for fr in frames_raw:
        if not isinstance(fr, dict):
            continue
        for f_, st in (fr.get("field_status") or {}).items():
            status_count.setdefault(f_, {}).setdefault(st, 0)
            status_count[f_][st] += 1

    unavailable: Dict[str, str] = {}
    for f_, counts in status_count.items():
        # 「传感器没这个能力」上面 ✗ 已经说过了，这里不重复。
        # 这一节只列「声明能测，但这一批数据没给出」——那才是需要解释的。
        if caps.get(f_) is False:
            continue
        # 取出现最多的那个原因。一帧一个原因时就是它本身。
        unavailable[f_] = max(counts.items(), key=lambda kv: kv[1])[0]

    # ── 规模 ──────────────────────────────────────────────────
    timestamps = [
        fr.get("timestamp_s") for fr in frames_raw
        if isinstance(fr, dict) and fr.get("timestamp_s") is not None
    ]
    duration = None
    if len(timestamps) >= 2:
        duration = float(max(timestamps) - min(timestamps))

    # ── 校验 ──────────────────────────────────────────────────
    report = tlabel.assess(ds)
    samples = [
        f"{f.clause} {f.path}: {f.message}"
        for f in (report.errors[:5])
    ]

    notes = list(ds.get("notes") or [])
    for n in extra_notes:
        if n not in notes:
            notes.append(n)

    return Description(
        kind=kind,
        sensor=sensor,
        capabilities=caps,
        unavailable=unavailable,
        frames_of_reference=list(ds.get("frames_of_reference") or []),
        frames=len(frames_raw),
        duration_s=duration,
        achieved_level=report.achieved_level,
        conformant=report.conformant,
        errors=len(report.errors),
        warnings=len(report.warnings),
        error_samples=samples,
        notes=notes,
        extra_fields=extra,
    )
