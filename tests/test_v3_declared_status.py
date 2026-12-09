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
#: dict。图像为 None 时 ``_extract_tlabel_v2`` 返回全 0 的 empty 字典，
#: ``slip_event`` 因此是 0.0 → False。与 touchd 同一个病。
_IMAGE_PROXY_ADAPTERS = ["gelsight", "ycb_slide"]


class TestImageProxyAdapters:
    @pytest.mark.parametrize("mod_name", _IMAGE_PROXY_ADAPTERS)
    def test_slip_event_none_when_image_missing(self, mod_name):
        import importlib

        mod = importlib.import_module(f"tlabel.adapters.{mod_name}")
        adapter = mod.__dict__[
            {"gelsight": "GelSightAdapter", "ycb_slide": "YCBSlideAdapter"}[mod_name]
        ]()
        schema = adapter.extract_schema({"diff_img": None, "is_contact": False})
        assert schema.slip_event is None, (
            f"{mod_name}：图像缺失时 slip_event 必须是 None"
        )

    @pytest.mark.parametrize("mod_name", _IMAGE_PROXY_ADAPTERS)
    def test_slip_event_kept_when_image_ok(self, mod_name):
        import importlib

        import numpy as np

        mod = importlib.import_module(f"tlabel.adapters.{mod_name}")
        adapter = mod.__dict__[
            {"gelsight": "GelSightAdapter", "ycb_slide": "YCBSlideAdapter"}[mod_name]
        ]()
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        schema = adapter.extract_schema({"diff_img": img, "is_contact": True})
        assert schema.slip_event is not None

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
