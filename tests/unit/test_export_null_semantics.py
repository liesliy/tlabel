"""导出层的 null 语义（V3 JSON）。

背景：V2 的扁平导出（CSV / HDF5）曾把 13 个字段的 None 一律填成 0.0。
0.0 在力/形变/温度字段里是**合法测量值**，下游拿到 0.0 会读成「测到零」，
而真实情况是「没测」。这类错误不会报错，只会让统计均值悄悄偏移。

v3.0 起 CSV / HDF5 出口已移除，null 语义改由 V3 JSON 承担。必须同时成立
三件事，缺一个就是改坏了：

  1. None → JSON ``null``，不能是 0.0
  2. **真零 → 仍然是 0.0**，不能被一起抹成 ``null``
  3. 缺值必须在 ``field_status`` 里写明原因；**有值时不该有条目**

第 2 条尤其容易被"顺手统一"掉，所以这个文件用真零帧和未测帧并排验证。
"""

import json

from tlabel.core.schema import TLabelSchemaV2
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.v3.schema import ALL_STATES
from tlabel.export.writer import export_data


def _frame(idx, **kw):
    kw.setdefault("contact", True)
    return TLabelFrame(frame_idx=idx, timestamp_s=idx * 0.1,
                       schema_v2=TLabelSchemaV2(**kw))


def _dataset(frames, capabilities=None):
    return TLabelData(
        frames=frames,
        sensor_info={"type": "test"},
        episode_info={"episode_id": "e1"},
        capabilities=capabilities if capabilities is not None else {
            "contact": True,
            # capabilities 的输入键是 V2 名（force_magnitude），
            # 桥接后落到 V3 的 normal_force。
            "force_magnitude": True,
            "force_vector": True,
            "temperature": True,
        },
    )


def _three_frames():
    """真零 / 未测 / 非零，并排。"""
    return [
        _frame(0, force_magnitude=0.0, force_vector=[0.0, 0.0, 0.0],
               temperature=0.0),
        _frame(1),
        _frame(2, force_magnitude=4.2, force_vector=[1.0, 2.0, 3.0],
               temperature=25.0),
    ]


def _export(frames, tmp_path, capabilities=None):
    p = export_data(_dataset(frames, capabilities), str(tmp_path / "o.json"))
    with open(p, encoding="utf-8") as f:
        return json.load(f)


class TestJsonNullSemantics:
    def test_real_zero_stays_zero(self, tmp_path):
        """真零必须是 0.0 —— 它是一次测量，不是缺失。"""
        d = _export(_three_frames(), tmp_path)
        f0 = d["frames"][0]
        assert f0["normal_force"] == 0.0
        assert f0["force_vector"] == [0.0, 0.0, 0.0]
        assert f0["temperature"] == 0.0

    def test_null_is_json_null_not_zero(self, tmp_path):
        """未测必须是 null，不能是 0.0。"""
        d = _export(_three_frames(), tmp_path)
        f1 = d["frames"][1]
        assert f1["normal_force"] is None
        assert f1["force_vector"] is None
        assert f1["temperature"] is None
        assert f1["contact_centroid"] is None
        assert f1["torque_vector"] is None
        assert f1["slip_velocity"] is None

    def test_null_carries_status_reason(self, tmp_path):
        """缺值必须在 field_status 里说明原因，不能留空。"""
        d = _export(_three_frames(), tmp_path)
        status = d["frames"][1]["field_status"] or {}
        for name in ("normal_force", "force_vector", "temperature"):
            assert name in status, f"{name} 缺值但没有 field_status"
            assert status[name] in ALL_STATES, f"{name} 的状态 {status[name]!r} 不是合法枚举"

    def test_measured_value_has_no_status_entry(self, tmp_path):
        """有值时不该有该字段的 field_status 条目 —— 它只记录「为什么没有值」。

        v3.0 之后 ``field_status`` 这个键本身**可能**存在：TL-7.1-1 要求
        capabilities 声明全部 8 个核心字段，适配器没产出的字段被声明为
        ``false``，这类字段每帧都会带 ``unsupported``（「本设备没有这个
        能力」是事实，不是缺值）。所以这里只钉「有值的字段不能出现在
        field_status 里」，不钉「键不存在」。
        """
        d = _export(_three_frames(), tmp_path)
        f2 = d["frames"][2]
        status = f2.get("field_status") or {}
        for name in ("normal_force", "force_vector", "temperature"):
            assert name not in status, f"{name} 有值却写了 field_status={status[name]!r}"
        # 没产出的字段反过来必须有状态说明，不能什么都不写
        for name in ("contact_centroid", "torque_vector", "slip_velocity"):
            assert status.get(name) in ALL_STATES, (
                f"{name} 无值也没有合法 field_status：{status.get(name)!r}"
            )

    def test_measured_value_passes_through(self, tmp_path):
        d = _export(_three_frames(), tmp_path)
        f2 = d["frames"][2]
        assert f2["normal_force"] == 4.2
        assert f2["force_vector"] == [1.0, 2.0, 3.0]
        assert f2["temperature"] == 25.0


class TestUnsupportedCapability:
    def test_false_capability_marks_every_frame(self, tmp_path):
        """capabilities 声明 False 的字段，每一帧都要标 unsupported。

        不能只在缺值的那帧标 —— 「这个传感器测不了」是设备级事实，
        跟某一帧有没有读到值无关。
        """
        d = _export(_three_frames(), tmp_path,
                    capabilities={"contact": True, "torque_vector": False,
                                  "slip_velocity": False})
        for i, fr in enumerate(d["frames"]):
            status = fr["field_status"] or {}
            assert status.get("torque_vector") == "unsupported", i
            assert status.get("slip_velocity") == "unsupported", i
            assert fr["torque_vector"] is None
            assert fr["slip_velocity"] is None


class TestTristateContact:
    def test_three_states_survive_export(self, tmp_path):
        """contact 的 True / False / None 在 V3 里必须仍然可分。

        False 是「确定没有接触」，None 是「没测」—— 合成一个值就丢了语义。
        """
        frames = [
            _frame(i, contact=c, force_magnitude=0.0)
            for i, c in enumerate((True, False, None))
        ]
        d = _export(frames, tmp_path)
        assert d["frames"][0]["contact"] is True
        assert d["frames"][1]["contact"] is False
        assert d["frames"][2]["contact"] is None

        # None 那帧要说明原因；True / False 两帧不写
        assert (d["frames"][0]["field_status"] or {}).get("contact") is None
        assert (d["frames"][1]["field_status"] or {}).get("contact") is None
        assert (d["frames"][2]["field_status"] or {}).get("contact") == "not_acquired"
