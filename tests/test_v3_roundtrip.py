"""V3 读写闭环测试：``to_v3()`` → 文件 → ``load()`` → ``to_v3()``。

覆盖的核心命题只有一个：**翻译器必须能读回自己写出来的东西。**

在此之前 ``load()`` 读 V3 JSON 会 ``ValueError: Cannot detect format``——
写得出、读不回。这组测试守住这条线，顺带守住三样「V2 装不下但不能丢」的信息：
``field_status`` / ``frames_of_reference`` / ``provenance``。
"""

import json
from pathlib import Path

import pytest

import tlabel
from tlabel.core.schema import TLabelSchemaV2
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.v3 import deserialize


# ─────────────────────────────────────────────────────────────
# 夹具：一份能跑过 assess 的最小数据
# ─────────────────────────────────────────────────────────────

DEMO_PATH = Path(__file__).parent.parent / "tlabel" / "demo_data" / "demo_v3_minimal.json"


@pytest.fixture
def demo_dataset():
    """内置样例。它必须一直能过 assess——过不了说明规范或实现变了。"""
    return json.loads(DEMO_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def v3_dataset():
    """现场构造一份 V3 dataset（不依赖样例文件，样例被改坏了也能测）。"""
    caps = {
        "contact": True, "contact_centroid": True, "force_magnitude": True,
        "force_vector": True, "torque_vector": False, "slip_event": True,
        "slip_velocity": False, "temperature": False, "manipulation_phase": False,
        "contact_region": False, "texture_class": False, "object_deformation": False,
    }
    sv2 = TLabelSchemaV2(
        contact=True, contact_centroid=[10.0, 20.0], force_magnitude=1.5,
        force_vector=[0.1, 0.2, 1.47], slip_event=False,
    )
    data = TLabelData(
        sensor_info={"name": "t", "model": "M1"},
        episode_info={"id": "ep0"},
        capabilities=caps,
        frames=[TLabelFrame(frame_idx=0, timestamp_s=0.0, schema_v2=sv2)],
    )
    for_ref = [
        {"frame_id": "contact_plane", "dimension": 2, "frame_type": "sensor_local",
         "handedness": "right", "axes": {"x": "a", "y": "b"}, "reference_object": "s"},
        {"frame_id": "sensor_3d", "dimension": 3, "frame_type": "sensor_local",
         "handedness": "right", "axes": {"x": "a", "y": "b", "z": "c"},
         "reference_object": "s"},
    ]
    field_prov = {
        "normal_force": {
            "type": "direct_measurement", "sensor_or_channel_id": "ch0",
            "measurement_axis": "sensor_3d.z",
            "normal_reference": "sensor_surface_nominal",
        },
        "force_vector": {"type": "direct_measurement", "sensor_or_channel_id": "ch0"},
        "contact_centroid": {
            "type": "direct_measurement", "sensor_or_channel_id": "ch0",
            "centroid_method": "pressure_weighted", "weighting_quantity": "normal_force",
        },
        "contact": {
            "type": "derived_measurement", "method_id": "contact_threshold_v1",
            "input_refs": ["normal_force", "contact_centroid"],
        },
        "slip_event": {
            "type": "derived_measurement", "method_id": "slip_threshold_v1",
            "input_refs": ["force_vector"],
        },
    }
    return tlabel.to_v3(
        data,
        provenance={"device": {"model": "M1", "manufacturer": "Demo"}},
        field_provenance=field_prov,
        frames_of_reference=for_ref,
        session_id="ep0",
    )


# ─────────────────────────────────────────────────────────────
# 样例文件
# ─────────────────────────────────────────────────────────────

class TestDemoFile:
    def test_demo_exists(self):
        assert DEMO_PATH.exists(), "样例文件丢了——README_v3.md 引用了它"

    def test_demo_passes_assess(self, demo_dataset):
        """样例必须一直是合规的。它要是过不了，用户照它抄就过不了。"""
        report = tlabel.assess(demo_dataset)
        assert report.conformant, [f.as_dict() for f in report.errors]
        assert report.errors == []

    def test_demo_is_v3_not_v2(self, demo_dataset):
        assert "spec_version" in demo_dataset
        assert "schema_version" not in demo_dataset, "V3 不该有 V2 的 schema_version"

    def test_demo_has_no_layer3_payload(self, demo_dataset):
        """TL-1-5：生产者不得把 Layer 3 产物写进 TLabel 文档。"""
        assert "primitive_annotations" not in demo_dataset
        assert "tactile_events" not in demo_dataset

    def test_demo_loads_back(self):
        data = tlabel.load(str(DEMO_PATH))
        assert isinstance(data, TLabelData)
        assert len(data.frames) == 1
        assert data.frames[0].schema_v2.contact is True


# ─────────────────────────────────────────────────────────────
# 格式识别
# ─────────────────────────────────────────────────────────────

class TestFormatDetection:
    def test_detects_v3_by_spec_version(self, tmp_path, v3_dataset):
        p = tmp_path / "x.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")
        from tlabel.core.registry import auto_detect_format
        assert auto_detect_format(str(p)) == "v3"

    def test_v2_still_detected(self, tmp_path):
        """加了 V3 判断不能把 V2 抢走——V2 有 schema_version，没有 spec_version。"""
        p = tmp_path / "v2.json"
        p.write_text(json.dumps({"schema_version": "0.17.0", "frames": []}), encoding="utf-8")
        from tlabel.core.registry import auto_detect_format
        assert auto_detect_format(str(p)) == "tlabel"

    def test_load_v3_file(self, tmp_path, v3_dataset):
        p = tmp_path / "x.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")
        data = tlabel.load(str(p))
        assert isinstance(data, TLabelData)
        assert len(data.frames) == 1


# ─────────────────────────────────────────────────────────────
# 闭环
# ─────────────────────────────────────────────────────────────

class TestRoundTrip:
    def test_write_read_write_still_conformant(self, tmp_path, v3_dataset):
        """写 → 读 → 再写，第二遍仍要合规。"""
        p = tmp_path / "rt.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")

        data = tlabel.load(str(p))
        ds2 = tlabel.to_v3(
            data,
            provenance=data.sensor_info.get("v3_provenance"),
            field_provenance=data.field_provenance,
            frames_of_reference=data.frames_of_reference,
        )
        report = tlabel.assess(ds2)
        assert report.conformant, [f.as_dict() for f in report.errors]

    def test_field_status_survives(self, tmp_path, v3_dataset):
        """``field_status`` 是 V3 最核心的语义，转成 V2 绝不能丢。"""
        p = tmp_path / "rt.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")

        original_status = v3_dataset["frames"][0].get("field_status") or {}
        assert original_status, "夹具本身应该有 field_status，否则这个测试没意义"

        data = tlabel.load(str(p))
        assert data.frames[0].v3_field_status == original_status

    def test_frames_of_reference_survives(self, tmp_path, v3_dataset):
        p = tmp_path / "rt.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")

        data = tlabel.load(str(p))
        assert data.frames_of_reference == v3_dataset["frames_of_reference"]

    def test_provenance_survives(self, tmp_path, v3_dataset):
        p = tmp_path / "rt.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")

        data = tlabel.load(str(p))
        assert data.sensor_info["v3_provenance"] == v3_dataset["provenance"]
        # 常用键提到顶层，让现有 viewer / export 能直接用
        assert data.sensor_info["model"] == "M1"

    def test_session_id_survives(self, tmp_path, v3_dataset):
        p = tmp_path / "rt.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")

        data = tlabel.load(str(p))
        assert data.episode_info.get("session_id") == "ep0"

    def test_field_provenance_promoted_when_uniform(self, tmp_path, v3_dataset):
        p = tmp_path / "rt.json"
        p.write_text(json.dumps(v3_dataset), encoding="utf-8")

        data = tlabel.load(str(p))
        assert data.field_provenance is not None
        assert "normal_force" in data.field_provenance


# ─────────────────────────────────────────────────────────────
# capabilities 反向映射
# ─────────────────────────────────────────────────────────────

class TestCapabilityReverse:
    def test_normal_force_maps_back_to_force_magnitude(self, v3_dataset):
        caps, notes = deserialize._reverse_capabilities(v3_dataset["capabilities"])
        assert caps["force_magnitude"] is True
        assert "normal_force" not in caps
        # 语义回退必须留痕，不能静默改名
        assert any("force_magnitude" in n for n in notes)

    def test_v3_only_capabilities_dropped_with_note(self):
        caps, notes = deserialize._reverse_capabilities(
            {"compliance_level": True, "contact": True}
        )
        assert "compliance_level" not in caps
        assert any("compliance_level" in n for n in notes)

    def test_values_preserved(self, v3_dataset):
        caps, _ = deserialize._reverse_capabilities(v3_dataset["capabilities"])
        assert caps["contact"] is True
        assert caps["torque_vector"] is False


# ─────────────────────────────────────────────────────────────
# 边界
# ─────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_strict_raises_without_spec_version(self):
        with pytest.raises(ValueError, match="spec_version"):
            deserialize.to_tlabel_data({"frames": []}, strict=True)

    def test_non_strict_accepts_without_spec_version(self):
        data = deserialize.to_tlabel_data({"frames": []}, strict=False)
        assert data.frames == []
        assert any("spec_version" in n for n in data.sensor_info.get("_v3_notes", []))

    def test_rejects_non_dict(self):
        with pytest.raises(TypeError):
            deserialize.to_tlabel_data([])  # type: ignore[arg-type]

    def test_rejects_non_list_frames(self):
        with pytest.raises(ValueError, match="frames"):
            deserialize.to_tlabel_data({"spec_version": "3.0", "frames": {}})

    def test_skips_non_dict_frames(self):
        data = deserialize.to_tlabel_data(
            {"spec_version": "3.0", "frames": [{"contact": True}, "garbage"]},
            strict=False,
        )
        assert len(data.frames) == 1
        assert any("跳过" in n for n in data.sensor_info.get("_v3_notes", []))

    def test_notes_absent_when_nothing_lost(self, v3_dataset):
        """干净的转换不该留噪音——有 note 就说明丢了东西。"""
        data = deserialize.to_tlabel_data(v3_dataset)
        notes = data.sensor_info.get("_v3_notes") or []
        # 唯一的 note 应该只关于 normal_force 的语义回退
        assert all("normal_force" in n or "force_magnitude" in n for n in notes)


# ─────────────────────────────────────────────────────────────
# 公开 API
# ─────────────────────────────────────────────────────────────

class TestPublicApi:
    def test_v3_exported_from_top_level(self):
        assert hasattr(tlabel, "v3")
        assert "v3" in tlabel.__all__

    def test_to_v3_assess_validate_exported(self):
        for name in ("to_v3", "assess", "validate"):
            assert hasattr(tlabel, name), f"tlabel.{name} 缺失"
            assert name in tlabel.__all__

    def test_old_exports_still_present(self):
        """加新东西不能把旧的挤掉——会 Breaking。"""
        for name in (
            "load", "TLabelData", "TLabelFrame", "EpisodeLabel",
            "PrimitiveAnnotation", "TactileEvent", "PredictEngine",
            "QualityScorer", "AugmentEngine", "augment", "__version__",
        ):
            assert hasattr(tlabel, name), f"tlabel.{name} 被挤掉了"

    def test_to_tlabel_data_exported_from_v3(self):
        assert hasattr(tlabel.v3, "to_tlabel_data")
