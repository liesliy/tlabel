"""
TLabel V3.0 参考实现 — 桥接层

`validator.validate()` 接受的是 dataset dict，而适配器产出的是 `TLabelData`
对象。本模块负责这两者之间的转换。

设计原则，按重要性排序：

1. **不伪造。** V2 里没有的信息，不猜、不填默认值。宁可让校验器报
   `VALUE_WITHOUT_PROVENANCE`，也不编一个 `direct_measurement` 糊过去——
   后者会把「不知道来源」永久洗成「直接测量」，下游再也查不出来。

2. **不静默丢弃。** 转换不了的东西记进返回值的 `notes`，由调用方决定。

3. **缺值三态保住。** `None` 进 `None` 出。`0.0` 是「测得零」，`None` 是
   「没测到」。这两者在 V2 里已经混过一轮（见 `TLabelFrame.force_magnitude`
   的 P9 注释），桥接层不能再混第二次。

条款依据：
    TL-4.4-1  核心字段键必须存在
    TL-6.5-1  弃用字段在原生 V3 数据中不得有非 null 值
    TL-7.3-1  能力为 false 的字段必须为 null
    TL-7.3-2  有能力、值为 null，必须给出状态
    TL-9.2-1  非 null 值必须有来源
    TL-9.2-3  无字段级来源时，须可从更粗层解析
    TL-9.7-2  时间基准必须声明

用法：
    from tlabel import load
    from tlabel.v3.serialize import from_tlabel_data
    from tlabel.v3 import validate

    ds = from_tlabel_data(load("episode.h5"))
    report = validate(ds, level="core")
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from . import schema as S

__all__ = [
    "from_tlabel_data",
    "V2_TO_V3_FIELD",
    "V2_TO_V3_CAPABILITY",
]


# ─────────────────────────────────────────────────────────────
# 映射表
# ─────────────────────────────────────────────────────────────

#: V2 字段名 → V3 字段名。
#:
#: 只有 `force_magnitude` 改了名。V2 的注释写「法向力(N)」，但力学惯例里
#: magnitude 是 `‖F‖`（三轴合力的模），名实不符，V3 改成 `normal_force`。
#: 这是一次**语义澄清**而不是改名——如果某个适配器的 `force_magnitude`
#: 填的其实是合力模长，转换后语义就错了，必须逐个核对（见 `notes`）。
V2_TO_V3_FIELD: Dict[str, str] = {
    "contact": "contact",
    "contact_centroid": "contact_centroid",
    "force_magnitude": "normal_force",
    "force_vector": "force_vector",
    "torque_vector": "torque_vector",
    "slip_event": "slip_event",
    "slip_velocity": "slip_velocity",
    "temperature": "temperature",
    "manipulation_phase": "manipulation_phase",
    "contact_region": "contact_region",
    "texture_class": "texture_class",
    "object_deformation": "object_deformation",
}

#: V2 能力键 → V3 能力键。`None` 表示该键在 V3 中已不存在。
#:
#: `confidence` 被丢弃：V3 认为「对什么置信」没有定义，人工标注的把握与
#: 模型概率不可比却共用一个 `[0,1]`，且默认值 1.0 把「无信息」伪装成
#: 「完全确信」。能力键跟着字段一起消失。
V2_TO_V3_CAPABILITY: Dict[str, Optional[str]] = {
    **V2_TO_V3_FIELD,
    "confidence": None,
}

#: V3 字段名 → V2 字段名（`V2_TO_V3_CAPABILITY` 的反向，丢弃无对应的键）。
_V3_TO_V2_CAPABILITY: Dict[str, str] = {
    v: k for k, v in V2_TO_V3_CAPABILITY.items() if v
}


def _fill_core_capabilities(
    caps: Dict[str, Any], frames: List[Any], notes: List[str]
) -> None:
    """补全 V3 要求的 8 个核心字段能力声明（TL-7.1-1），原地改 ``caps``。

    V2 的 capabilities 是 13 键的**稀疏**声明——适配器只声明它关心的键，
    没声明的在 V2 里只是「没提」，在 V3 里是硬错误（KEY_MISSING），
    整个数据集连 Structural 都过不了。

    补的值不是猜的，是从数据本身读出来的：

    - 该字段全程为 ``None`` → 这个适配器确实没产出，补 ``False``
    - 出现过非 ``None`` → 产出了，补 ``True``

    两种情况都是数据说的，不是桥接层替适配器做主。补了什么记进 ``notes``，
    这样「导出物为什么声明了这个能力」有据可查。
    """
    for v3_name in S.CORE_FIELDS:
        if v3_name in caps:
            continue

        v2_name = _V3_TO_V2_CAPABILITY.get(v3_name)
        if v2_name is None:
            caps[v3_name] = False
            notes.append(
                f"capabilities 未声明 {v3_name}，且 V2 没有对应键，补为 False"
            )
            continue

        has_value = any(
            getattr(getattr(f, "schema_v2", None), v2_name, None) is not None
            for f in frames
        )
        caps[v3_name] = has_value
        notes.append(
            f"capabilities 未声明 {v2_name}，按帧内容补为 {has_value}"
            f"（V3 字段 {v3_name}）：TL-7.1-1 要求 8 个核心字段全部声明"
        )


#: V2 的三态字段。V2 历史上出现过 `0` / `1` 被写进这两个字段的情况。
_TRISTATE_FIELDS: Tuple[str, ...] = ("contact", "slip_event")

#: V2 的向量字段及其 V3 长度（TL-5.2-1 / 5.4-1 / 5.5-1 / 5.7-1）。
_VECTOR_LENGTH: Dict[str, int] = {
    "contact_centroid": 2,
    "force_vector": 3,
    "torque_vector": 3,
    "slip_velocity": 2,
}


# ─────────────────────────────────────────────────────────────
# 值归一化
# ─────────────────────────────────────────────────────────────

def _to_py_number(x: Any) -> Any:
    """把 numpy 标量转成 Python 原生类型。

    不转的话 `json.dumps` 会失败，而报错信息指向的是「Object of type
    numpy.float32 is not JSON serializable」——离真正的原因（适配器没做
    类型转换）隔了一层。在这里转掉，让校验器看到的是纯 Python 值。
    """
    if x is None:
        return None
    # 不做 float(x) 的兜底：字符串 "1.2" 转成 1.2 会把类型错误洗掉。
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return x
    item = getattr(x, "item", None)  # numpy 标量有 .item()
    if callable(item):
        try:
            return item()
        except Exception:
            return x
    return x


def _normalize_value(name: str, raw: Any) -> Any:
    """把一个字段的原始值归一化成 V3 可接受的形式。

    只做「类型转换」和「容器拷贝」，**不做语义修正**。值不合法就让校验器
    去报——桥接层擅自修正会掩盖适配器的缺陷。
    """
    if raw is None:
        return None

    # 三态布尔：只接受 bool。历史数据里的 0 / 1 / 0.0 / 1.0 转成 bool 是
    # 安全的（0 和 1 在三态语境下没有第二种解释）；其他值原样透传，让
    # TL-5.1-5 的 TYPE_MISMATCH 去拦。
    if name in _TRISTATE_FIELDS:
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int) and raw in (0, 1):
            return bool(raw)
        if isinstance(raw, float) and raw in (0.0, 1.0):
            return bool(int(raw))
        return raw

    # 向量：转成 list 并逐元素转原生类型。长度不对不补齐、不截断——
    # 补一个 0.0 就是伪造测量值。
    if name in _VECTOR_LENGTH:
        if isinstance(raw, (list, tuple)):
            return [_to_py_number(v) for v in raw]
        # numpy 数组
        tolist = getattr(raw, "tolist", None)
        if callable(tolist):
            try:
                return [_to_py_number(v) for v in tolist()]
            except Exception:
                return raw
        return raw

    # 标量与字符串
    return _to_py_number(raw)


# ─────────────────────────────────────────────────────────────
# 能力声明
# ─────────────────────────────────────────────────────────────

def _map_capabilities(v2_caps: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """把 V2 的 13 键能力声明映射成 V3 的字段能力声明。

    返回 (capabilities, notes)。

    注意 `force_magnitude → normal_force` 不是纯改名：如果某个适配器声明的
    是「能测三轴合力的模长」，映射后语义就变了。这种情况记进 notes 提醒
    人工核对——桥接层不做判断，但必须留下痕迹。
    """
    out: Dict[str, Any] = {}
    notes: List[str] = []

    for v2_key, v3_key in V2_TO_V3_CAPABILITY.items():
        if v3_key is None:
            continue
        if v2_key in v2_caps:
            val = v2_caps[v2_key]
            # 能力值必须是 bool。V2 里出现过 0/1。
            if isinstance(val, bool):
                out[v3_key] = val
            elif isinstance(val, int) and val in (0, 1):
                out[v3_key] = bool(val)
            else:
                notes.append(
                    f"capabilities.{v2_key} 的值 {val!r} 不是布尔，已原样保留，"
                    f"校验器会按 TL-7.1 报 TYPE_MISMATCH"
                )
                out[v3_key] = val
        else:
            notes.append(f"capabilities 未声明 {v2_key}（V3 字段 {v3_key}）")

    if "force_magnitude" in v2_caps and v2_caps["force_magnitude"]:
        notes.append(
            "force_magnitude → normal_force 是语义澄清不是改名：请确认该适配器"
            "产出的是法向分量 |F·n|，不是三轴合力模长 ‖F‖"
        )

    return out, notes


# ─────────────────────────────────────────────────────────────
# 状态推断
# ─────────────────────────────────────────────────────────────

def _infer_status(v3_name: str, value: Any, cap: Any) -> Optional[str]:
    """为一个 null 值推断它为什么是 null。

    V2 没有状态概念——一个字段是 `None`，下游无从知道是「没采到」「采了但
    无效」还是「这个传感器不支持」。V3 的 `field_status` 就是补这个信息。

    推断规则尽量保守：
        cap is False  → "unsupported"      确定不支持
        cap is True   → "not_acquired"     有能力，这次没拿到
        cap 缺失      → None               不知道能力，也就不该编状态

    为什么 cap False 不用 `not_acquired`：TL-4.5-3 规定 `not_acquired` /
    `invalid` / `not_annotated` 都**声称能力存在**，与 `capability: false`
    直接矛盾。只有 `unsupported` 能在 cap False 时使用。
    """
    if value is not None:
        return None
    if cap is False:
        return "unsupported"
    if cap is True:
        return "not_acquired"
    return None


# ─────────────────────────────────────────────────────────────
# 帧转换
# ─────────────────────────────────────────────────────────────

def _resolve_field_frames(
    ref_frames: Optional[List[Dict[str, Any]]],
) -> Dict[str, str]:
    """给向量字段找坐标系（`contact_centroid_frame` 等）。

    V2 的 `TLabelSchemaV2` 没有坐标系字段，所以 V2 → V3 这一步拿不到「这个
    质心属于哪个坐标系」。能做的是按**维度唯一性**推导：声明里只有一个 2D
    坐标系，那 2D 字段就只能是它。

    为什么不在多个候选时挑一个：挑错了比不挑更坏。不填会报
    `FRAME_NOT_DECLARED`，报错指向「你没声明」，生产者一看就知道要补；
    填错会静默通过，把坐标解释错了却毫无痕迹。

    所以这里只在**无歧义**时给值，有歧义一律留空。
    """
    if not ref_frames:
        return {}
    by_dim: Dict[int, List[str]] = {}
    for spec in ref_frames:
        if not isinstance(spec, dict):
            continue
        dim = spec.get("dimension")
        fid = spec.get("frame_id")
        if dim in (2, 3) and fid:
            by_dim.setdefault(dim, []).append(fid)

    out: Dict[str, str] = {}
    only_2d = by_dim.get(2, [])
    only_3d = by_dim.get(3, [])
    if len(only_2d) == 1:
        out["contact_centroid_frame"] = only_2d[0]
        out["slip_velocity_frame"] = only_2d[0]
    if len(only_3d) == 1:
        out["force_vector_frame"] = only_3d[0]
        out["torque_vector_frame"] = only_3d[0]
    return out


def _structure_sensor_specific(
    raw: Dict[str, Any],
    meta: Optional[Dict[str, Dict[str, Any]]],
    default_namespace: str,
    notes: List[str],
) -> Dict[str, Any]:
    """把裸值 `sensor_specific` 包装成 TL-9.5-3 要求的 5 键结构。

    三种条目分开处理：

    1. **已经是结构化条目**（dict 且含 `value` 键）——原样保留，不再包装。
       重复包装会把 `{"value": {...}, "unit": "N"}` 变成
       `{"value": {"value": {...}}, ...}`，值被套一层。
    2. **meta 里有说明的裸值**——用 meta 的 `unit` / `definition` /
       `method_id` / `namespace` 包成完整条目。`value` 就是原来的裸值。
    3. **meta 里没有说明的裸值**——原样带过，让校验器报
       `SENSOR_SPECIFIC_UNSTRUCTURED`。

    第 3 种为什么不做兜底：`unit` 和 `definition` 是每个键特有的。给一个
    通用兜底（比如 unit="1"、definition="未说明"）会让条目看起来合规，
    但下游读到的是假信息——它以为知道单位，其实不知道。宁可让它报错。
    """
    if not raw:
        return {}

    out: Dict[str, Any] = {}
    unstructured: List[str] = []

    for key, val in raw.items():
        spec = (meta or {}).get(key)
        spec = spec if isinstance(spec, dict) else {}

        # 1. 已结构化：补齐缺失的元数据键，不覆盖适配器自己写的
        if isinstance(val, dict) and "value" in val:
            entry = dict(val)
            for k in ("unit", "definition", "method_id", "namespace"):
                if k not in entry:
                    if k == "unit":
                        entry[k] = spec.get("unit", "1")
                    elif k == "definition":
                        entry[k] = spec.get("definition")
                    elif k == "method_id":
                        entry[k] = spec.get("method_id") or f"{default_namespace}_{key}"
                    else:
                        entry[k] = spec.get("namespace") or default_namespace
            if not entry.get("definition"):
                unstructured.append(key)
            out[key] = entry
            continue

        # 2. meta 有说明
        if spec.get("definition"):
            entry = {
                "value": val,
                "unit": spec.get("unit", "1"),
                "definition": spec["definition"],
                "method_id": spec.get("method_id") or f"{default_namespace}_{key}",
                "namespace": spec.get("namespace") or default_namespace,
            }
            out[key] = entry
            continue

        # 3. 没说明
        out[key] = val
        unstructured.append(key)

    if unstructured:
        notes.append(
            f"sensor_specific 有 {len(unstructured)} 个键没写元数据"
            f"（{', '.join(sorted(unstructured)[:6])}"
            f"{'…' if len(unstructured) > 6 else ''}），"
            f"按原样输出，Extended 校验会报 TL-9.5-3。"
            f"补元数据请 override 适配器的 get_sensor_specific_meta()"
        )

    return out


def _frame_to_v3(
    frame: Any,
    caps: Dict[str, Any],
    default_prov: Optional[Dict[str, Any]],
    prov_override: Optional[Dict[str, Dict[str, Any]]],
    index: int,
    notes: List[str],
    field_frames: Optional[Dict[str, str]] = None,
    ss_meta: Optional[Dict[str, Dict[str, Any]]] = None,
    ss_namespace: str = "tlabel",
) -> Dict[str, Any]:
    """把一帧 `TLabelFrame` 转成 V3 帧 dict。"""
    sv2 = getattr(frame, "schema_v2", None)
    if sv2 is None:
        raise ValueError(
            f"第 {index} 帧没有 schema_v2。V2 从 v0.17 起 schema_v2 必填，"
            f"出现这种情况说明数据是用更早的版本写的。"
        )

    out: Dict[str, Any] = {}

    # ── 15 个字段，全部输出（含弃用字段的显式 null）──
    # 显式 null 而不是省略键：省略键让下游分不清「这个字段被考虑过、是空的」
    # 和「生产者根本不知道有这个字段」。TL-4.4-1 只强制核心字段存在，但
    # 弃用字段显式写 null 是更清楚的表达。
    for v3_name in S.ALL_FIELDS:
        out[v3_name] = None

    for v2_name, v3_name in V2_TO_V3_FIELD.items():
        raw = getattr(sv2, v2_name, None)
        out[v3_name] = _normalize_value(v3_name, raw)

    # ── manipulation_phase 的帧级回退 ──
    # V2 把阶段存在两个地方：`TLabelSchemaV2.manipulation_phase` 和
    # `TLabelFrame.manipulation_phase`。多数适配器只填帧级那个——因为 V2 的
    # schema 校验用的是**闭集**枚举，而它们从接触/滑移序列推断出来的标签
    # （stable_contact / slip / retract / idle …）不在闭集里，塞进 schema 会
    # 直接校验失败。
    #
    # V3 把这个字段改成**开放词表**（TL-6.1-1 只禁止跨任务解释，不限定取值），
    # 所以这些标签本来就合法。不回退的话，帧级 phase 会被静默丢弃 ——
    # 一个适配器声明了「我能产出阶段」，产出也确实存在，但转换后消失，
    # 而报告里没有任何痕迹。
    #
    # migrate.py 处理 dict 格式时早就做了同样的回退，两个入口行为必须一致，
    # 否则同一份数据走 JSON 路径和走对象路径会得到不同的 V3 结果。
    if out.get("manipulation_phase") is None:
        frame_phase = getattr(frame, "manipulation_phase", None)
        if frame_phase:
            out["manipulation_phase"] = frame_phase

    # ── 时间戳 ──
    ts = getattr(frame, "timestamp_s", None)
    out["timestamp_s"] = _to_py_number(ts)

    # ── 状态 ──
    #
    # 优先级：适配器声明 > 桥接推断。
    #
    # 为什么必须有「声明」这一层：`_infer_status` 只能按 capabilities 猜——
    # 看到「有能力 + 值为 None」就判 `not_acquired`。但适配器知道得更多：
    # 这一帧的图像文件缺失、这一帧采到了但饱和、这一帧没接触所以滑移速度
    # 无意义。三者都是「没有可用值」，但原因完全不同，下游的处理方式也
    # 完全不同（重新采集 / 丢弃 / 跳过）。
    #
    # **猜出来的状态和声明出来的状态，下游没法区分——这正是 V3 要解决的
    # 问题本身。** 桥接层只能兜底，不能代替适配器说话。
    #
    # 有值时一律不写状态：`field_status` 只回答「为什么没有值」（TL-4.5-1
    # 只对 null 提要求）。一个非 null 字段配一条状态是自相矛盾的。
    declared = getattr(frame, "v3_field_status", None) or {}
    status: Dict[str, str] = {}
    for v3_name in S.CORE_FIELDS:
        if out.get(v3_name) is not None:
            continue
        st = declared.get(v3_name)
        if st is None:
            st = _infer_status(v3_name, out.get(v3_name), caps.get(v3_name))
        if st is not None:
            status[v3_name] = st
    if status:
        out["field_status"] = status

    # ── 向量字段的坐标系（TL-8.4）──
    # 只在字段有值时填：一个 null 的质心配一个坐标系声明是噪音，
    # 而且会让「这个字段本可以填但没填」和「这个字段有坐标」混淆。
    if field_frames:
        for v3_name, key in S.FRAME_KEY.items():
            if out.get(v3_name) is not None and key in field_frames:
                out[key] = field_frames[key]

    # ── 来源 ──
    # 优先级：逐字段覆盖 > 数据集级默认。
    #
    # 数据集级默认是 TL-9.2-3 允许的「从更粗层解析」——但注意它的前提是
    # 更粗层真的说得清这个字段怎么来的。如果调用方传的 default_prov 里
    # 没有 `type`，就不填，让 TL-9.2-1 报错。填一个空 dict 比不填更坏：
    # 它看起来「有来源」，实际什么信息都没有。
    prov: Dict[str, Any] = {}
    for v3_name in S.CORE_FIELDS:
        if out.get(v3_name) is None:
            continue
        entry: Optional[Dict[str, Any]] = None
        if prov_override and isinstance(prov_override.get(v3_name), dict):
            entry = dict(prov_override[v3_name])
        elif isinstance(default_prov, dict) and default_prov.get("type"):
            entry = dict(default_prov)
        if entry is not None:
            prov[v3_name] = entry

    if prov:
        out["field_provenance"] = prov

    # ── sensor_specific：裸值按元数据包装成 TL-9.5-3 五键结构 ──
    # V3 对 `sensor_specific` 的约束不是「随便放什么」，Extended 要求每个
    # 条目回答「值是什么、什么单位、什么含义、怎么算的、哪个命名空间」。
    # 适配器产出的是裸值，元数据在 `data.sensor_specific_meta` 里。
    ss = getattr(frame, "sensor_specific", None)
    if ss:
        out["sensor_specific"] = _structure_sensor_specific(
            dict(ss), ss_meta, ss_namespace, notes)

    # ── 实例归属（TL-9.6-1）──
    # 只在帧上真的带了实例身份时才写这个键。单传感器数据不写——校验器
    # 把「有 instance_id 但数据集没声明 instances」判成 INSTANCE_NOT_DECLARED，
    # 凭空补一个 "default" 会让单传感器数据变成「一个未声明的实例」。
    iid = getattr(frame, "instance_id", None)
    if iid:
        out["instance_id"] = str(iid)

    # ── 只记一次的问题 ──
    if getattr(frame, "patches", None):
        notes.append(
            f"第 {index} 帧有 {len(frame.patches)} 条人工修正记录（patches），"
            f"V3 没有对应结构，已丢弃。若修正改变了字段语义，需在 provenance 里体现"
        )
    if getattr(frame, "primitive_label", None):
        notes.append(
            f"第 {index} 帧有 primitive_label={frame.primitive_label!r}，"
            f"V3 不定义 primitive 层，已丢弃"
        )

    return out


# ─────────────────────────────────────────────────────────────
# 数据集级
# ─────────────────────────────────────────────────────────────

def _build_provenance(data: Any, extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """从 `TLabelData` 拼数据集级 provenance。

    只搬运**确实存在**的信息，不补默认值。`sensor_info` 的键名各适配器
    不统一（有的用 `type`，有的用 `model`），所以整体塞进 `device` 子键，
    不试图规整——规整就要猜，猜错比不规整更难查。
    """
    prov: Dict[str, Any] = {}

    si = getattr(data, "sensor_info", None)
    if isinstance(si, dict) and si:
        prov["device"] = dict(si)

    sid = getattr(data, "sensor_id", None)
    if sid:
        prov["device_id"] = sid

    calib = getattr(data, "calibration_params", None)
    if isinstance(calib, dict) and calib:
        prov["calibration"] = dict(calib)

    # 数据对象自带的声明（adapter 构造时填的）。放在 extra 之前：
    # 调用方显式传参应该能覆盖 adapter 的默认声明。
    own = getattr(data, "provenance", None)
    if isinstance(own, dict) and own:
        prov.update(own)

    if extra:
        prov.update(extra)

    return prov


def from_tlabel_data(
    data: Any,
    *,
    provenance: Optional[Dict[str, Any]] = None,
    field_provenance: Optional[Dict[str, Dict[str, Any]]] = None,
    frames_of_reference: Optional[List[Dict[str, Any]]] = None,
    time_base: str = "dataset_start",
    capabilities: Optional[Dict[str, Any]] = None,
    session_id: Optional[str] = None,
    instances: Optional[List[Dict[str, Any]]] = None,
    spec_version: str = S.SPEC_VERSION,
) -> Dict[str, Any]:
    """把 `TLabelData` 转成 `validate()` 接受的 V3 dataset dict。

    参数：
        data: `TLabelData` 实例。
        provenance: 数据集级来源信息，会覆盖从 `sensor_info` 推导的部分。
            设备级（型号、固件、序列号、标定）放这里（TL-9.1-1）。
        field_provenance: 字段级来源，形如
            `{"normal_force": {"type": "direct_measurement",
                               "sensor_or_channel_id": "gen3/0"}}`。
            **不传就不填**——不编来源。
        frames_of_reference: 坐标系声明列表（TL-8.1-2 要求六项齐全）。
            不传时，若数据里有向量字段就会触发 `FRAME_NOT_DECLARED`。
        time_base: 时间基准（TL-9.7-2）。默认 `dataset_start`。
        capabilities: 显式能力声明，会覆盖 `data.capabilities` 的映射结果。
        session_id: 会话标识。不传则从 `episode_info` 里找。
        instances: 多实例声明（TL-9.6-1）。单传感器数据不传。
        spec_version: 规范版本，默认 `3.0.0`。

    返回：
        dict，含 `notes` 键记录转换过程中的丢弃与可疑点。`notes` 不是
        规范的一部分，校验前可以删掉。

    重要：
        本函数**不做任何语义修正**。适配器的字段语义错了（比如把合力模长
        填进 `force_magnitude`），转换后依然是错的，由校验器报出来。
        桥接层只负责搬运，不负责判断对错。
    """
    frames = list(getattr(data, "frames", None) or [])

    # 坐标系：显式参数优先，其次用数据对象自带的（adapter 在构造时填的）。
    # 两者都没有就是空——那时向量字段会被校验器报 FRAME_NOT_DECLARED，
    # 而不是被静默当成「某个默认坐标系」。
    ref_frames = list(
        frames_of_reference
        if frames_of_reference is not None
        else (getattr(data, "frames_of_reference", None) or [])
    )
    field_frames = _resolve_field_frames(ref_frames)

    # 字段级来源：显式参数优先，其次用数据对象自带的（adapter 在构造时填的）。
    # 这和坐标系走同一条规则——adapter 知道自己的值怎么来的，让它随数据走，
    # 比让每个调用方记得再传一遍更不容易漏。两者都没有就是不填，校验器报
    # VALUE_WITHOUT_PROVENANCE，而不是被静默当成 direct_measurement。
    if field_provenance is None:
        field_provenance = getattr(data, "field_provenance", None) or None

    # 多实例声明：显式参数优先，其次用数据对象自带的（adapter 在构造时填的）。
    # 和坐标系 / 字段级来源走同一条规则。不传且数据里也没有就不写这个键——
    # TL-9.6-2 允许单传感器数据集省略 instances。
    if instances is None:
        instances = getattr(data, "instances", None) or None

    notes: List[str] = []

    # ── 能力 ──
    if capabilities is not None:
        caps = dict(capabilities)
    else:
        raw_caps = getattr(data, "capabilities", None) or {}
        caps, cap_notes = _map_capabilities(raw_caps)
        notes.extend(cap_notes)

    # ── 数据集级来源 ──
    prov = _build_provenance(data, provenance)

    # ── 会话标识 ──
    if session_id is None:
        ep = getattr(data, "episode_info", None) or {}
        for key in ("session_id", "episode_id", "episode"):
            if isinstance(ep, dict) and ep.get(key):
                session_id = str(ep[key])
                break

    # 补齐 8 个核心字段的能力声明。必须在生成帧之前——``field_status``
    # 是按 caps 逐帧算的，caps 缺一个键，那一帧就少一条状态说明。
    if capabilities is None:
        _fill_core_capabilities(caps, frames, notes)

    # ── 实例声明与帧级 instance_id 的一致性 ──
    # 在生成帧之前先看一遍：帧里出现了没声明的 instance_id，就补一条 note。
    # 不在这里替调用方补声明——凭空造一个 instance 等于替传感器编号，
    # 而编号只有适配器知道。校验器随后会报 INSTANCE_NOT_DECLARED。
    declared_ids = {
        inst.get("instance_id")
        for inst in (instances or [])
        if isinstance(inst, dict) and inst.get("instance_id")
    }
    seen_ids = {
        str(getattr(f, "instance_id", None))
        for f in frames
        if getattr(f, "instance_id", None)
    }
    if seen_ids and not declared_ids:
        notes.append(
            f"帧里出现 instance_id={sorted(seen_ids)}，但数据集没有 instances 声明；"
            f"V3 要求多实例数据在数据集级声明每个实例（TL-9.6-1）"
        )
    elif seen_ids - declared_ids:
        notes.append(
            f"帧里出现未声明的 instance_id={sorted(seen_ids - declared_ids)}；"
            f"已声明的只有 {sorted(declared_ids)}（TL-9.6-1）"
        )
    elif declared_ids - seen_ids:
        notes.append(
            f"声明了实例 {sorted(declared_ids - seen_ids)}，但没有任何帧带这些 "
            f"instance_id；这些实例在本份数据里没有内容"
        )

    # ── 帧 ──
    # sensor_specific 元数据：优先用调用方传的，否则读数据对象上的。
    # namespace 默认取适配器名，从 sensor_info 里找，找不到就退回 "tlabel"。
    ss_meta = getattr(data, "sensor_specific_meta", None)
    si = getattr(data, "sensor_info", None) or {}
    ss_namespace = (
        si.get("adapter") or si.get("manufacturer")
        or si.get("type") or "tlabel"
    )
    out_frames = [
        _frame_to_v3(f, caps, None, field_provenance, i, notes, field_frames,
                     ss_meta, ss_namespace)
        for i, f in enumerate(frames)
    ]

    # 同一条提示只留一份，避免 10000 帧刷出 10000 行
    deduped: List[str] = []
    for n in notes:
        if n not in deduped:
            deduped.append(n)

    dataset: Dict[str, Any] = {
        "spec_version": spec_version,
        "time_base": time_base,
        "capabilities": caps,
        "frames": out_frames,
    }

    if session_id:
        dataset["session_id"] = session_id
    if prov:
        dataset["provenance"] = prov
    if ref_frames:
        dataset["frames_of_reference"] = list(ref_frames)
    if instances:
        # 实例级能力表也要走一遍 V3 规范化（TL-9.6-3 / TL-7.1-1）。
        # 适配器给的是 V2.1 的 13 键稀疏表，直接透传会让实例的能力声明缺
        # V3 核心字段，而数据集级已经规范化过——同一个数据集里两套口径，
        # 下游按实例读会读不到，按数据集读又拿不到实例差异。
        norm_instances: List[Dict[str, Any]] = []
        for inst in instances:
            if not isinstance(inst, dict):
                norm_instances.append(inst)
                continue
            item = dict(inst)
            own = item.get("capabilities")
            if isinstance(own, dict):
                mapped, inst_notes = _map_capabilities(own)
                iid = item.get("instance_id")
                # 按该实例自己的帧推断能力；实例没有帧时退回全量帧——
                # 空实例的能力只能按数据集整体情况说，总比缺键好。
                inst_frames = [
                    f for f in frames
                    if str(getattr(f, "instance_id", None)) == str(iid)
                ]
                _fill_core_capabilities(mapped, inst_frames or frames, inst_notes)
                item["capabilities"] = mapped
                notes.extend(f"instances[{iid}].{n}" for n in inst_notes)
            norm_instances.append(item)
        dataset["instances"] = norm_instances
    if deduped:
        dataset["notes"] = deduped

    return dataset
