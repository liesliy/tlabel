"""
`tlabel.v3.serialize` 的桥接行为测试。

这里测的不是「转换能跑通」，是**转换没有偷偷改变语义**：

- `None` 不能变成 `0.0`（「没测到」≠「测得零」）
- `0.0` 不能变成 `None`（反向同样错）
- 弃用字段不能带值进 V3
- 没有来源就是没有来源，不能编一个

最后一条最容易被「为了方便」破掉：给每个字段补一个
`{"type": "direct_measurement"}` 能让所有校验变绿，但那是把「不知道」
永久洗成「直接测量」。本文件的 `test_no_fake_provenance` 就是守这条。
"""

from __future__ import annotations

import pytest

from tlabel.core.types import TLabelData, TLabelFrame, TLabelSchemaV2
from tlabel.v3 import validate
from tlabel.v3.serialize import from_tlabel_data

# 注：断言一律用 level="core"。structural 只跑 L-A 语法层，L-B 的 provenance
# 与能力一致性检查根本不会执行——用 structural 写断言会得到假绿。

#: V2 的合法能力键全集（13 个）。构造 TLabelData 时用，避免合规告警。
_FULL_CAPS = {
    "confidence": True,
    "contact": True,
    "contact_centroid": True,
    "contact_region": False,
    "force_magnitude": True,
    "force_vector": True,
    "manipulation_phase": False,
    "object_deformation": False,
    "slip_event": True,
    "slip_velocity": False,
    "temperature": False,
    "texture_class": False,
    "torque_vector": True,
}


def _mk_data(schema_kwargs=None, caps=None, n_frames=1, sensor_info=None):
    """构造一个最小的 TLabelData。"""
    sv2 = TLabelSchemaV2(**(schema_kwargs or {}))
    frames = [
        TLabelFrame(frame_idx=i, timestamp_s=float(i), schema_v2=sv2)
        for i in range(n_frames)
    ]
    return TLabelData(
        frames=frames,
        sensor_info=sensor_info or {"type": "test_sensor"},
        episode_info={"episode_id": "ep0"},
        capabilities=dict(_FULL_CAPS if caps is None else caps),
    )


# ─────────────────────────────────────────────────────────────
# 缺值三态
# ─────────────────────────────────────────────────────────────

def test_none_stays_none():
    """`force_magnitude=None` 转出来必须是 None，不能落成 0.0。"""
    ds = from_tlabel_data(_mk_data({"force_magnitude": None}))
    assert ds["frames"][0]["normal_force"] is None


def test_zero_stays_zero():
    """`0.0` 是「测得零力」，是有效测量，不能被转成 None。"""
    ds = from_tlabel_data(_mk_data({"force_magnitude": 0.0}))
    assert ds["frames"][0]["normal_force"] == 0.0
    assert ds["frames"][0]["normal_force"] is not None


def test_negative_value_preserved():
    """负值原样传递——桥接层不修正语义，由 TL-5.3-1 报 RANGE_INVALID。

    如果这里把负值 abs() 掉，适配器「用带符号分量冒充法向力」的缺陷就
    永远查不出来了。
    """
    ds = from_tlabel_data(_mk_data({"force_magnitude": -0.5}))
    assert ds["frames"][0]["normal_force"] == -0.5


# ─────────────────────────────────────────────────────────────
# 字段映射
# ─────────────────────────────────────────────────────────────

def test_force_magnitude_renamed():
    ds = from_tlabel_data(_mk_data({"force_magnitude": 2.5}))
    f = ds["frames"][0]
    assert f["normal_force"] == 2.5
    assert "force_magnitude" in f  # 键仍存在（弃用字段显式 null）
    assert f["force_magnitude"] is None


def test_deprecated_fields_are_null():
    """TL-6.5-1：弃用字段在原生 V3 数据中不得有非 null 值。"""
    data = _mk_data({"confidence": 0.9, "compliance_level": "L3",
                     "force_magnitude": 1.0})
    f = from_tlabel_data(data)["frames"][0]
    assert f["confidence"] is None
    assert f["compliance_level"] is None


def test_all_fifteen_fields_present():
    """15 个字段全部输出（含弃用字段的显式 null）。"""
    from tlabel.v3.schema import ALL_FIELDS

    f = from_tlabel_data(_mk_data())["frames"][0]
    missing = [name for name in ALL_FIELDS if name not in f]
    assert not missing, f"帧里缺字段：{missing}"


def test_vector_list_converted():
    """向量转成 Python list，长度不补齐。"""
    ds = from_tlabel_data(_mk_data({"force_vector": [1.0, 2.0, 3.0]}))
    assert ds["frames"][0]["force_vector"] == [1.0, 2.0, 3.0]


def test_vector_wrong_length_not_padded():
    """长度不对不补齐——补 0.0 就是伪造测量值。"""
    ds = from_tlabel_data(_mk_data({"force_vector": [1.0, 2.0]}))
    assert ds["frames"][0]["force_vector"] == [1.0, 2.0]


def test_tristate_legacy_ints():
    """V2 历史数据里出现过 0/1 写进三态字段，转成 bool 是安全的。"""
    ds = from_tlabel_data(_mk_data({"contact": 1, "slip_event": 0}))
    f = ds["frames"][0]
    assert f["contact"] is True
    assert f["slip_event"] is False


# ─────────────────────────────────────────────────────────────
# 状态推断
# ─────────────────────────────────────────────────────────────

def test_status_unsupported_when_capability_false():
    """能力 false + 值为 null → unsupported（不是 not_acquired）。

    TL-4.5-3：`not_acquired` 声称能力存在，与 `capability: false` 矛盾。
    """
    caps = dict(_FULL_CAPS, force_magnitude=False)
    ds = from_tlabel_data(_mk_data({"force_magnitude": None}, caps=caps))
    f = ds["frames"][0]
    assert f["field_status"]["normal_force"] == "unsupported"


def test_status_not_acquired_when_capability_true():
    caps = dict(_FULL_CAPS, force_magnitude=True)
    ds = from_tlabel_data(_mk_data({"force_magnitude": None}, caps=caps))
    f = ds["frames"][0]
    assert f["field_status"]["normal_force"] == "not_acquired"


def test_no_status_when_value_present():
    ds = from_tlabel_data(_mk_data({"force_magnitude": 1.0}))
    f = ds["frames"][0]
    assert "normal_force" not in (f.get("field_status") or {})


def test_status_consistency_passes_validator():
    """推断出来的状态必须能通过校验器的一致性检查。"""
    caps = dict(_FULL_CAPS, force_magnitude=False)
    ds = from_tlabel_data(_mk_data({"force_magnitude": None}, caps=caps))
    r = validate(ds, level="core")
    conflict = [f for f in r.errors if f.code == "STATUS_CAPABILITY_CONFLICT"]
    assert not conflict, [f.message for f in conflict]


# ─────────────────────────────────────────────────────────────
# 来源：不伪造
# ─────────────────────────────────────────────────────────────

def test_no_fake_provenance():
    """不传 field_provenance 时，帧里就不该有 field_provenance。

    这是本模块最重要的行为。补一个假的 type 能让校验全绿，但那是把
    「不知道来源」洗成「直接测量」，下游再也查不出来。
    """
    ds = from_tlabel_data(_mk_data({"force_magnitude": 1.0}))
    assert "field_provenance" not in ds["frames"][0]


def test_missing_provenance_reported():
    """没有来源必须被校验器报出来，而不是被桥接层糊掉。"""
    ds = from_tlabel_data(_mk_data({"force_magnitude": 1.0}))
    r = validate(ds, level="core")
    codes = {f.code for f in r.errors}
    assert "VALUE_WITHOUT_PROVENANCE" in codes


def test_field_provenance_passed_through():
    """显式传入的字段级来源原样透传。"""
    ds = from_tlabel_data(
        _mk_data({"force_magnitude": 1.0}),
        field_provenance={
            "normal_force": {
                "type": "direct_measurement",
                "sensor_or_channel_id": "gen3/ch0",
            }
        },
    )
    entry = ds["frames"][0]["field_provenance"]["normal_force"]
    assert entry["type"] == "direct_measurement"
    assert entry["sensor_or_channel_id"] == "gen3/ch0"


def test_dataset_provenance_resolves_missing_field_entry():
    """TL-9.2-3：字段级缺失但能从数据集级解析时，不算错。"""
    ds = from_tlabel_data(
        _mk_data({"force_magnitude": 1.0}),
        provenance={
            "type": "direct_measurement",
            "sensor_or_channel_id": "test_sensor/0",
        },
    )
    r = validate(ds, level="core")
    codes = {f.code for f in r.errors if f.path.endswith(".normal_force")}
    assert "VALUE_WITHOUT_PROVENANCE" not in codes


def test_dataset_provenance_without_type_does_not_resolve():
    """只有 `{"device": {...}}` 的数据集级 provenance 解析不出来源。

    它说的是「数据来自哪台设备」，不是「这个值怎么产生的」。后者需要 type。
    """
    ds = from_tlabel_data(_mk_data({"force_magnitude": 1.0}))
    assert "provenance" in ds  # 从 sensor_info 推导出来了
    r = validate(ds, level="core")
    codes = {f.code for f in r.errors if f.path.endswith(".normal_force")}
    assert "VALUE_WITHOUT_PROVENANCE" in codes


def test_slip_event_never_direct_measurement():
    """TL-5.6-1：滑移不是可直接观测的，上层声明也不能豁免。"""
    ds = from_tlabel_data(
        _mk_data({"slip_event": True}),
        provenance={
            "type": "direct_measurement",
            "sensor_or_channel_id": "test_sensor/0",
        },
    )
    r = validate(ds, level="core")
    hits = [f for f in r.errors
            if f.path.endswith(".slip_event") and f.clause == "TL-5.6-1"]
    assert hits, "slip_event 声明 direct_measurement 必须被 TL-5.6-1 拦下"


# ─────────────────────────────────────────────────────────────
# 数据集级
# ─────────────────────────────────────────────────────────────

def test_dataset_has_required_keys():
    ds = from_tlabel_data(_mk_data())
    for key in ("spec_version", "time_base", "capabilities", "frames"):
        assert key in ds


def test_capabilities_mapped():
    ds = from_tlabel_data(_mk_data())
    caps = ds["capabilities"]
    assert "normal_force" in caps
    assert "force_magnitude" not in caps
    assert "confidence" not in caps


def test_notes_record_dropped_info():
    """丢弃的信息必须留痕，不能静默消失。"""
    ds = from_tlabel_data(_mk_data({"force_magnitude": 1.0}))
    notes = ds.get("notes") or []
    assert any("force_magnitude" in n for n in notes), notes


def test_frames_count_matches():
    ds = from_tlabel_data(_mk_data(n_frames=5))
    assert len(ds["frames"]) == 5


def test_frames_of_reference_passed_through():
    refs = [{
        "frame_id": "sensor_local",
        "dimension": 3,
        "frame_type": "sensor_local",
        "handedness": "right",
        "axes": {"x": "right", "y": "forward", "z": "out of surface"},
        "reference_object": "sensor body",
    }]
    ds = from_tlabel_data(_mk_data(), frames_of_reference=refs)
    assert ds["frames_of_reference"] == refs
