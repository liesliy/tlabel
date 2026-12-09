"""PaXini 两个适配器的 V3 语义整改回归测试。

背景（2026-12-03）：
    把 `TLabelData` 桥接到 V3 校验器后，真实数据暴露出两个 PaXini 适配器
    的「声明与产出不一致」。三处字段声明 True 但产出的值语义不对：

    - `contact_centroid`：一维位置硬拼成 `[x, 0.0]`，y 是编的；V3 单位是 mm，
      而只有 0-1 归一化坐标，物理间距只是「假设 1.75mm」。
    - `object_deformation`：直接复制 `force_magnitude`（同一个 `nf_mag`），
      压力均值不是物体形变。
    - `manipulation_phase`：`_infer_phase` 返回 stable_contact / slip / retract，
      V2 合法枚举是 pre_contact/approach/grasp/lift/hold/place，一个都对不上。

    这三项一旦被声明为 True，校验器会按 TL-7.3-2 要求 null 必须带状态，
    而下游按 caps 读列会拿到「看起来合规」的假数据。整改方式是降级为
    False + 值置 None，真实数值退到 `sensor_specific`。

这些测试盯的是「以后别改回去」——降级看起来像功能倒退，很容易被后来的人
当成 bug 顺手修回 True。
"""

from __future__ import annotations

import numpy as np
import pytest

from tlabel.adapters.paxini_gen3 import PaxiniGen3Adapter


def _gen3_raw(total_force_n: float = 3.0) -> dict:
    return {
        "pressure_map_norm": np.zeros((8, 8), dtype=np.float32),
        "contact_mask": np.ones((8, 8), dtype=bool),
        "total_force_n": total_force_n,
        "centroid": (4, 4),
        "in_contact": True,
        "contact_area_mm2": 50.0,
        "timestamp_s": 0.1,
        "dt": 0.01,
        "prev_state": None,
    }


# ─────────────────────────────────────────────────────────────
# paxini_gen3
# ─────────────────────────────────────────────────────────────

def test_gen3_contact_centroid_is_null():
    """contact_centroid 必须是 None，不能是 `[x, 0.0]`。

    y=0.0 会被下游读成「接触点在 y 轴原点」，而 y 根本没测。
    """
    schema = PaxiniGen3Adapter().extract_schema(_gen3_raw())
    assert schema.contact_centroid is None, (
        f"contact_centroid 应为 None，实际 {schema.contact_centroid!r}；"
        f"用 [x, 0.0] 会让下游以为 y 坐标是 0"
    )


def test_gen3_object_deformation_is_null():
    """object_deformation 必须是 None，不能是压力均值。"""
    schema = PaxiniGen3Adapter().extract_schema(_gen3_raw())
    assert schema.object_deformation is None, (
        f"object_deformation 应为 None，实际 {schema.object_deformation!r}；"
        f"压力均值不是物体形变"
    )


def test_gen3_manipulation_phase_is_null():
    """manipulation_phase 必须是 None，不能塞枚举外的自造标签。"""
    schema = PaxiniGen3Adapter().extract_schema(_gen3_raw())
    assert schema.manipulation_phase is None


def test_gen3_capabilities_do_not_claim_degraded_fields():
    """两项已降级的能力必须声明 False，与 schema 里的 null 一致。

    注意 `manipulation_phase` 不在此列 —— 它确实有产出，只是产出落在帧级
    属性上（见 `test_gen3_phase_reaches_v3_through_frame_fallback`）。
    """
    caps = PaxiniGen3Adapter().get_capabilities()
    for key in ("contact_centroid", "object_deformation"):
        assert caps.get(key) is False, (
            f"capabilities[{key!r}] 应为 False（字段已降级为 null），实际 {caps.get(key)!r}"
        )


def test_gen3_negative_total_force_is_clamped():
    """total_force_n 为负时必须截断到 0。

    法向力为负没有物理意义（压力阵列测压缩），V3 的 TL-5.3-1 会直接拒。
    SDK 在无接触帧会给出小负值（零点漂移）。
    """
    schema = PaxiniGen3Adapter().extract_schema(_gen3_raw(total_force_n=-0.0253))
    assert schema.force_magnitude == 0.0, (
        f"负的法向力应截断到 0，实际 {schema.force_magnitude!r}"
    )


def test_gen3_positive_force_unchanged():
    """截断只针对负值，正的真实力不能被改。"""
    schema = PaxiniGen3Adapter().extract_schema(_gen3_raw(total_force_n=3.1))
    assert schema.force_magnitude == pytest.approx(3.1)


def test_gen3_phase_reaches_v3_through_frame_fallback():
    """帧级 phase 必须能穿过桥接层进到 V3 帧。

    V2 闭集装不下 `stable_contact` / `slip` / `retract`，所以这些值只能落在
    `TLabelFrame.manipulation_phase`。桥接层如果不做回退，这些数据会被静默
    丢弃 —— 适配器声明「我能产出阶段」，产出也存在，转换后消失且报告无痕迹。
    V3 改成开放词表后这些标签本来就合法。
    """
    from tlabel.core.types import TLabelData, TLabelFrame
    from tlabel.v3.serialize import from_tlabel_data

    adapter = PaxiniGen3Adapter()
    schema = adapter.extract_schema(_gen3_raw())
    assert schema.manipulation_phase is None, "前提：V2 schema 层装不下这些值"

    frame = TLabelFrame(
        frame_idx=0, timestamp_s=0.1, schema_v2=schema,
        manipulation_phase="stable_contact",
    )
    data = TLabelData(
        frames=[frame],
        capabilities=adapter.get_capabilities(),
        sensor_info={"type": "PaXini", "model": "PXCap"},
        episode_info={"episode_id": "test"},
    )
    ds = from_tlabel_data(data)
    assert ds["frames"][0]["manipulation_phase"] == "stable_contact", (
        "帧级 phase 没有穿过桥接层，说明回退逻辑失效了"
    )


def test_gen3_force_magnitude_still_declared_true():
    """force_magnitude 保持 True——它确实产出合规的牛顿值。"""
    caps = PaxiniGen3Adapter().get_capabilities()
    assert caps.get("force_magnitude") is True


# ─────────────────────────────────────────────────────────────
# paxini_dataset（需要 h5py 才能 load，这里只查声明）
# ─────────────────────────────────────────────────────────────

def test_dataset_capabilities_do_not_claim_degraded_fields():
    """数据集适配器的两项能力同样必须为 False。"""
    pytest.importorskip("h5py")
    from tlabel.adapters.paxini_dataset import PaxiniAdapter

    caps = PaxiniAdapter().get_capabilities()
    for key in ("contact_centroid", "object_deformation"):
        assert caps.get(key) is False, (
            f"capabilities[{key!r}] 应为 False，实际 {caps.get(key)!r}"
        )


def test_dataset_force_magnitude_still_declared_true():
    pytest.importorskip("h5py")
    from tlabel.adapters.paxini_dataset import PaxiniAdapter

    assert PaxiniAdapter().get_capabilities().get("force_magnitude") is True
