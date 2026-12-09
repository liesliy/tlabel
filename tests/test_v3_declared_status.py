# -*- coding: utf-8 -*-
"""V3 ``field_status`` 的声明链路。

背景
────
V2 只有一个 ``None``，分不清「没测到」和「测到零」。V3 的 ``field_status``
就是补这个信息——**这是 V3 最核心的改动**。

但 V2 → V3 的桥接只能按 capabilities 猜（``serialize._infer_status``）：
「有能力 + 值为 None」→ ``not_acquired``。猜不到 ``invalid``（采到了但坏了），
也猜不到 ``not_applicable``（这帧无意义）。

所以链路必须是：**适配器声明 → 桥接兜底**。适配器是唯一知道真相的人。

本文件锁三件事：
1. 声明优先于推断（adapter 说话，桥接不抢话）
2. 有值时不写状态（``field_status`` 只回答「为什么没有值」）
3. touchd 的图像缺失帧不再把「看不到」伪造成「没滑移」
"""

import pytest

from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2
from tlabel.v3.serialize import from_tlabel_data

# 8 个核心字段必须全声明（TL-7.1-1 KEY_MISSING）
ALL_TRUE = {
    "contact": True,
    "contact_centroid": True,
    "force_magnitude": True,
    "force_vector": True,
    "torque_vector": True,
    "slip_event": True,
    "slip_velocity": True,
    "temperature": True,
}


def _sv2(**kw):
    """造一个最小可用的 V2 schema。默认全部为 None。"""
    base = dict(
        contact=None,
        contact_centroid=None,
        force_magnitude=None,
        force_vector=None,
        torque_vector=None,
        slip_event=None,
        slip_velocity=None,
        temperature=None,
    )
    base.update(kw)
    return TLabelSchemaV2(**base)


def _frame(idx=0, status=None, **sv2_kw):
    return TLabelFrame(
        frame_idx=idx,
        timestamp_s=float(idx),
        schema_v2=_sv2(**sv2_kw),
        v3_field_status=status,
    )


def _data(frames, caps=None):
    return TLabelData(
        frames=frames,
        sensor_info={"type": "vision-based_tactile", "model": "TEST"},
        episode_info={"episode_id": "test"},
        capabilities=dict(caps if caps is not None else ALL_TRUE),
    )


def _status_of(dataset, idx=0):
    return dataset["frames"][idx].get("field_status") or {}


# ============================================================
# 一、声明优先于推断
# ============================================================

class TestDeclaredWins:
    def test_declared_invalid_beats_inferred_not_acquired(self):
        """cap=True + 值 None：推断会给 not_acquired，但 adapter 说 invalid。

        这是最典型的场景——传感器采到了，但这一帧的读数坏了（饱和/断线）。
        推断分不清，只有 adapter 知道。
        """
        f = _frame(status={"force_vector": "invalid"})
        d = from_tlabel_data(_data([f]), capabilities=ALL_TRUE)
        assert _status_of(d)["force_vector"] == "invalid"

    def test_declared_not_applicable_survives(self):
        """not_applicable（这帧无意义）推断永远给不出来，只能靠声明。"""
        f = _frame(status={"slip_event": "not_applicable"})
        d = from_tlabel_data(_data([f]), capabilities=ALL_TRUE)
        assert _status_of(d)["slip_event"] == "not_applicable"

    def test_undeclared_falls_back_to_inference(self):
        """没声明的字段照旧推断——19 个老 adapter 不受影响。"""
        f = _frame()  # 什么状态都不声明
        d = from_tlabel_data(_data([f]), capabilities=ALL_TRUE)
        st = _status_of(d)
        # cap=True + 值 None → not_acquired
        assert st["force_vector"] == "not_acquired"

    def test_cap_false_still_unsupported(self):
        """cap=False 时推断给 unsupported，声明不该覆盖成 not_acquired
        （那会和能力声明矛盾，TL-4.5-3）。"""
        caps = dict(ALL_TRUE, temperature=False)
        f = _frame()
        d = from_tlabel_data(_data([f]), capabilities=caps)
        assert _status_of(d)["temperature"] == "unsupported"


# ============================================================
# 二、有值时不写状态
# ============================================================

class TestNoStatusWithValue:
    def test_value_present_no_status(self):
        """有值的字段不该有条目——field_status 只回答「为什么没有值」。"""
        f = _frame(force_vector=[1.0, 2.0, 3.0])
        d = from_tlabel_data(_data([f]), capabilities=ALL_TRUE)
        assert "force_vector" not in _status_of(d)

    def test_declared_status_ignored_when_value_present(self):
        """adapter 错声明了「有值 + 有状态」，桥接不写这条——写了就是自相矛盾。"""
        f = _frame(
            status={"force_vector": "invalid"},
            force_vector=[1.0, 2.0, 3.0],
        )
        d = from_tlabel_data(_data([f]), capabilities=ALL_TRUE)
        assert "force_vector" not in _status_of(d)


# ============================================================
# 三、touchd：图像缺失不再伪造「没滑移」
# ============================================================

class TestTouchdImageMissing:
    """TL-4.5-2：不得用 0/false 表示未测量。

    图像解码失败时 `_extract_tlabel_v2` 返回全 0 的 empty 字典，
    `slip_event` 因此是 0.0 → 转成 False → 下游读成「确定没滑移」。
    实际是「图像缺失，看不到」。
    """

    def test_slip_event_none_when_image_missing(self):
        from tlabel.adapters.touchd import ToucHDAdapter

        adapter = ToucHDAdapter()
        frame_in = {
            "contact": 1.0,
            "slip_event": 0.0,  # 图像缺失时 _extract_tlabel_v2 的产物
            "deformation_magnitude": 0.0,
            "sensor_specific": {
                "image_decoded": False,
                "force_xyz_raw_N": [0.5, 0.1, 2.0],
            },
        }
        schema = adapter.extract_schema(frame_in)
        assert schema.slip_event is None, (
            "图像缺失时 slip_event 必须是 None；0/False 会把「看不到」"
            "伪造成「确定没滑移」"
        )

    def test_slip_event_kept_when_image_ok(self):
        from tlabel.adapters.touchd import ToucHDAdapter

        adapter = ToucHDAdapter()
        frame_in = {
            "contact": 1.0,
            "slip_event": 0.0,
            "deformation_magnitude": 0.0,
            "sensor_specific": {
                "image_decoded": True,
                "force_xyz_raw_N": [0.5, 0.1, 2.0],
            },
        }
        schema = adapter.extract_schema(frame_in)
        assert schema.slip_event is not None, "图像正常时不该动 slip_event"

    def test_contact_unaffected_by_image(self):
        """contact 由 3D 力判定，不依赖图像——图像缺失不该影响它。"""
        from tlabel.adapters.touchd import ToucHDAdapter

        adapter = ToucHDAdapter()
        frame_in = {
            "contact": 1.0,
            "sensor_specific": {
                "image_decoded": False,
                "force_xyz_raw_N": [0.5, 0.1, 2.0],
            },
        }
        schema = adapter.extract_schema(frame_in)
        assert schema.contact is True


# ============================================================
# 四、端到端：声明 → V3 → 读回
# ============================================================

class TestEndToEnd:
    def test_declared_status_survives_roundtrip(self):
        """声明的状态经过 to_v3 → load 之后仍然是同一个值。"""
        import json
        import tempfile
        from pathlib import Path

        from tlabel.core.loader import load

        f = _frame(status={"force_vector": "invalid"})
        d = from_tlabel_data(
            _data([f]),
            capabilities=ALL_TRUE,
            frames_of_reference=[
                {"frame_id": "sensor_local", "dimension": 3,
                 "frame_type": "sensor_local", "handedness": "right"},
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.v3.json"
            p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            back = load(str(p))

        assert back.frames[0].v3_field_status.get("force_vector") == "invalid"

# ============================================================
# 五、其余视觉触觉适配器：同一类问题
# ============================================================

#: gelsight / ycb_slide 的 ``extract_schema`` 都接收一个带 ``diff_img`` 的
#: dict，也都曾用 ``var(arctan2(gy,gx)) / 100 > 0.5`` 当滑移代理。
#: 该代理量值域上界是 π²/100 ≈ 0.0987（arctan2 落在 [−π, π]，Popoviciu 界
#: (2π)²/4），阈值 0.5 数学上不可达 —— 声明能力却恒 False，是静默失效。
#:
#: 处置：
#:   - gelsight 有数据集标注 ``slip_label``，改为直接用它（externally_supplied）
#:   - ycb_slide 没有滑移标注，能力关闭，字段恒 null
_IMAGE_PROXY_ADAPTERS = ["gelsight", "ycb_slide"]


class TestImageProxyAdapters:
    """图像型触觉适配器的 slip_event：能力声明必须与产出自洽。"""

    @pytest.mark.parametrize("mod_name", _IMAGE_PROXY_ADAPTERS)
    def test_slip_event_none_when_no_input(self, mod_name):
        """没有滑移输入时必须 None —— 「看不到」不能写成「确定没滑」。"""
        import importlib

        mod = importlib.import_module(f"tlabel.adapters.{mod_name}")
        adapter = mod.__dict__[
            {"gelsight": "GelSightAdapter", "ycb_slide": "YCBSlideAdapter"}[mod_name]
        ]()
        schema = adapter.extract_schema({"diff_img": None, "is_contact": False})
        assert schema.slip_event is None, (
            f"{mod_name}：没有滑移输入时 slip_event 必须是 None"
        )

    def test_gelsight_uses_dataset_slip_label(self):
        """gelsight 有真实标注就用真实标注，不用不可达的代理量。"""
        import numpy as np

        from tlabel.adapters.gelsight import GelSightAdapter

        adapter = GelSightAdapter()
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        base = {"diff_img": img, "is_contact": True}

        assert adapter.extract_schema({**base, "slip_label": True}).slip_event is True
        assert adapter.extract_schema({**base, "slip_label": False}).slip_event is False
        assert adapter.extract_schema({**base, "slip_label": None}).slip_event is None

    def test_gelsight_slip_provenance_is_external(self):
        """slip_event 取数据集标注，来源必须是 externally_supplied。

        TL-5.6-1 还额外禁止 slip_event 声明 direct_measurement —— 它不是
        传感器直接测出来的量。
        """
        from tlabel.adapters.gelsight import GelSightAdapter

        prov = GelSightAdapter().get_field_provenance()["slip_event"]
        assert prov["type"] == "externally_supplied", (
            f"slip_event 取数据集标注，来源类型应是 externally_supplied，实际 {prov['type']}"
        )
        assert prov["source_id"] == "gelsight/slip_label"

    def test_ycb_slide_claims_no_slip_event(self):
        """ycb_slide 没有滑移标注，不得声明该能力。"""
        import numpy as np

        from tlabel.adapters.ycb_slide import YCBSlideAdapter

        adapter = YCBSlideAdapter()
        assert adapter.get_capabilities()["slip_event"] is False, (
            "代理量上界 0.0987 < 阈值 0.5，不可达；不应声明该能力"
        )

        # 极端构造逼近 arctan2 方差上界，仍然只能是 None
        img = np.zeros((64, 64, 3), dtype=np.float32)
        img[:, :32, 0] = 1.0
        schema = adapter.extract_schema({"diff_img": img, "is_contact": True})
        assert schema.slip_event is None, (
            f"关掉能力后必须恒 null，实际 {schema.slip_event!r} —— "
            f"产出 False 等于声称「确定没滑」"
        )


# ============================================================
# 六、contact 也不能用 False 冒充「看不到」
# ============================================================

class TestContactNotFaked:
    """`contact` 是核心字段，比 `slip_event` 更严重。

    vtouch 和 ycb_slide 的接触判定都来自图像：图像缺失时它们曾经
    直接给出 False（确定没接触）。实际是「看不到」。
    """

    def test_ycb_slide_detect_returns_none_for_missing_image(self):
        from tlabel.adapters.ycb_slide import _detect_contact_from_image

        assert _detect_contact_from_image(None) is None

    def test_ycb_slide_schema_contact_none(self):
        from tlabel.adapters.ycb_slide import YCBSlideAdapter

        schema = YCBSlideAdapter().extract_schema(
            {"diff_img": None, "is_contact": None}
        )
        assert schema.contact is None

    def test_vtouch_extract_contact_none(self):
        from tlabel.adapters.vtouch import _extract_tlabel_v2

        out = _extract_tlabel_v2(None, None)
        assert out["contact"] is None

    def test_vtouch_extract_contact_keeps_known_false(self):
        """已知的 False（有力数据说没接触）必须保留，不能被 None 吃掉。"""
        from tlabel.adapters.vtouch import _extract_tlabel_v2

        out = _extract_tlabel_v2(None, False)
        assert out["contact"] == 0.0
