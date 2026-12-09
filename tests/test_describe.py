"""``tlabel.describe()`` 测试。

``describe()`` 的契约是「只摆事实，不做评价」。这组测试守两件事：
一、事实摆得全（能力 / 缺失原因 / 坐标系 / 等级）；
二、不越界（不给评分、不说够不够用）。
"""

import copy
import json
from pathlib import Path

import pytest

import tlabel
from tlabel.describe import Description, describe


DEMO_PATH = Path(__file__).parent.parent / "tlabel" / "demo_data" / "demo_v3_minimal.json"


@pytest.fixture
def ds():
    return json.loads(DEMO_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def data():
    return tlabel.load(str(DEMO_PATH))


class TestInputTypes:
    def test_accepts_v3_dict(self, ds):
        d = describe(ds)
        assert isinstance(d, Description)
        assert d.kind == "dataset"

    def test_accepts_tlabel_data(self, data):
        d = describe(data)
        assert isinstance(d, Description)
        assert d.kind == "memory"

    def test_both_inputs_agree(self, ds, data):
        a = describe(ds)
        b = describe(data)
        assert a.frames == b.frames
        assert a.achieved_level == b.achieved_level
        assert a.capabilities == b.capabilities

    def test_rejects_other_types(self):
        with pytest.raises(TypeError):
            describe("not a dataset")
        with pytest.raises(TypeError):
            describe(42)


class TestCapabilities:
    def test_all_eight_core_reported(self, ds):
        d = describe(ds)
        # 8 个核心字段全部出现，有能力的和没能力的都在
        assert len(d.capabilities) == 8
        assert d.capabilities["contact"] is True
        assert d.capabilities["torque_vector"] is False

    def test_missing_capabilities_not_invented(self):
        """没有能力声明就不编——空就是空。"""
        d = describe({"spec_version": "3.0", "frames": []})
        assert d.capabilities == {}

    def test_unsupported_not_repeated_in_unavailable(self, ds):
        """「没这个能力」在核心表里已经说了，不该在「没给出的」里再说一遍。"""
        d = describe(ds)
        assert d.capabilities["torque_vector"] is False
        assert "torque_vector" not in d.unavailable

    def test_contradiction_shows_in_both_places(self, ds):
        """声明能测、状态却说没能力——两处都要显示，让人看见矛盾。"""
        bad = copy.deepcopy(ds)
        bad["capabilities"]["torque_vector"] = True
        d = describe(bad)
        assert d.capabilities["torque_vector"] is True
        assert d.unavailable["torque_vector"] == "unsupported"
        assert d.conformant is False
        assert any("TL-7.3-4" in s for s in d.error_samples)


class TestStructure:
    def test_frames_of_reference_passed_through(self, ds):
        d = describe(ds)
        assert len(d.frames_of_reference) == 2
        ids = {f["frame_id"] for f in d.frames_of_reference}
        assert ids == {"contact_plane", "sensor_3d"}

    def test_sensor_identity_extracted(self, ds):
        d = describe(ds)
        assert d.sensor["model"] == "DEMO-1"
        assert d.sensor["manufacturer"] == "TLabel"

    def test_frame_count(self, ds):
        assert describe(ds).frames == 1

    def test_achieved_level(self, ds):
        d = describe(ds)
        assert d.achieved_level == "extended"
        assert d.conformant is True
        assert d.errors == 0

    def test_empty_dataset_does_not_crash(self):
        d = describe({"spec_version": "3.0", "frames": []})
        assert d.frames == 0
        assert d.achieved_level is None


class TestRendering:
    def test_str_contains_key_facts(self, ds):
        s = str(describe(ds))
        assert "DEMO-1" in s
        assert "extended" in s
        assert "contact_centroid" in s
        assert "torque_vector" in s

    def test_str_marks_supported_and_unsupported(self, ds):
        s = str(describe(ds))
        assert "✓ contact" in s
        assert "✗ torque_vector" in s

    def test_str_shows_coordinate_systems(self, ds):
        s = str(describe(ds))
        assert "sensor_3d" in s
        assert "3 维" in s

    def test_str_shows_errors(self, ds):
        bad = copy.deepcopy(ds)
        bad["capabilities"]["torque_vector"] = True
        s = str(describe(bad))
        assert "TL-7.3-4" in s

    def test_empty_capabilities_says_so(self):
        s = str(describe({"spec_version": "3.0", "frames": []}))
        assert "没有能力声明" in s


class TestNoJudgement:
    """describe() 不评价数据好坏——这条边界要守住。"""

    def test_no_quality_score_field(self, ds):
        d = describe(ds)
        for forbidden in ("score", "quality", "rating", "grade"):
            assert not hasattr(d, forbidden), (
                f"describe() 出现了 {forbidden} —— 评价不属于 TLabel"
            )

    def test_description_fields_are_facts_only(self):
        """字段名必须都是事实型，不能出现建议型。"""
        import dataclasses

        names = {f.name for f in dataclasses.fields(Description)}
        for forbidden in ("suggestion", "recommendation", "should", "advice"):
            assert forbidden not in names


class TestPublicApi:
    def test_exported(self):
        assert hasattr(tlabel, "describe")
        assert hasattr(tlabel, "Description")
        assert "describe" in tlabel.__all__
        assert "Description" in tlabel.__all__
