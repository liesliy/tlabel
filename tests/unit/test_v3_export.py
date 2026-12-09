# -*- coding: utf-8 -*-
"""writer 的 V3 出口（B 方案第二半）。

覆盖三件事：

1. ``export_data(format="v3")`` 真的写出 V3 嵌套结构，而不是 V2 平面结构
2. adapter 挂在 ``TLabelData`` 上的 provenance / 坐标系**自动**跟着走，
   调用方不用再传一遍
3. V2 那三种格式（json / csv / hdf5）已移除，调它们必须明确报错

第 3 条是回归锁：最怕的是「csv 静默写成 JSON」——文件名叫 x.csv，
内容却是 JSON，下游 CSV 解析器读出一行 `{` 才炸，离出错点已经很远。
"""

import json

import pytest

from tlabel.adapters.touchd import ToucHDAdapter
from tlabel.core.schema import TLabelSchemaV2
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.export.registry import get_registry
from tlabel.export.writer import export_data
from tlabel.v3.validator import assess


def _make_data(with_provenance=True):
    """造一份最小 TLabelData。默认带上 adapter 声明的 provenance 和坐标系。"""
    ad = ToucHDAdapter()
    s = TLabelSchemaV2(
        contact=True,
        force_vector=[1.0, 2.0, 3.0],
        force_magnitude=3.0,
        slip_event=False,
        confidence=0.9,
        compliance_level="L3",
    )
    kwargs = dict(
        frames=[TLabelFrame(frame_idx=0, timestamp_s=0.0, schema_v2=s)],
        sensor_info={},
        episode_info={"session_id": "demo"},
        capabilities=ad.get_capabilities(),
        sensor_id="touchd_main",
    )
    if with_provenance:
        kwargs["field_provenance"] = ad.get_field_provenance()
        kwargs["frames_of_reference"] = ad.get_frames_of_reference()
    return TLabelData(**kwargs), ad


class TestV3ExportWritesV3Structure:
    """format="v3" 写出来的必须是 V3 嵌套结构，不是 V2 平面结构。"""

    def test_writes_v3_dataset_keys(self, tmp_path):
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "out.json"), format="v3")
        ds = json.loads(open(p, encoding="utf-8").read())

        # V3 的骨架
        assert ds["spec_version"] == "3.0.0"
        assert "time_base" in ds
        assert "capabilities" in ds
        assert isinstance(ds["frames"], list) and len(ds["frames"]) == 1

        # V2 的骨架不该出现
        assert "feature_names_v2" not in ds
        assert "schema_v2" not in ds["frames"][0]

    def test_frame_carries_field_status(self, tmp_path):
        """V3 帧要有 field_status（TL-7.2），这是 V2 完全没有的一层。"""
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "out.json"), format="v3")
        frame = json.loads(open(p, encoding="utf-8").read())["frames"][0]
        assert "field_status" in frame

    def test_output_is_assessable(self, tmp_path):
        """写出的文件要能直接喂给 assess()——这是 V3 出口存在的理由。"""
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "out.json"), format="v3")
        ds = json.loads(open(p, encoding="utf-8").read())
        report = assess(ds)
        assert report.achieved_level in ("core", "extended")

    def test_no_suffix_gets_json(self, tmp_path):
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "noext"), format="v3")
        assert p.endswith(".json")
        assert json.loads(open(p, encoding="utf-8").read())["spec_version"] == "3.0.0"

    def test_creates_parent_dirs(self, tmp_path):
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "a" / "b" / "c.json"), format="v3")
        assert json.loads(open(p, encoding="utf-8").read())["spec_version"] == "3.0.0"


class TestAutoFormatDetection:
    """``auto`` 一律判 V3。只剩一个出口，按后缀分流没有意义。"""

    def test_dot_v3_dot_json_is_v3(self, tmp_path):
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "x.v3.json"))
        assert json.loads(open(p, encoding="utf-8").read())["spec_version"] == "3.0.0"

    def test_plain_json_is_also_v3(self, tmp_path):
        """`.json` 也写 V3 —— 后缀不再决定结构。

        v3.0 之前这里按后缀分流：`.v3.json` 写 V3、`.json` 写 V2。两种结构
        共用一个后缀，下游拿到文件得先打开才知道是什么，正是要消掉的东西。
        """
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "x.json"))
        ds = json.loads(open(p, encoding="utf-8").read())
        assert ds["spec_version"] == "3.0.0"
        assert "feature_names_v2" not in ds

    def test_removed_formats_raise(self, tmp_path):
        """csv / hdf5 明确报错，绝不静默写成 JSON。"""
        data, _ = _make_data()
        for fmt in ("csv", "hdf5", "h5"):
            with pytest.raises(ValueError) as exc:
                export_data(data, str(tmp_path / f"x.{fmt}"), format=fmt)
            assert "已移除" in str(exc.value)


class TestProvenanceFlowsAutomatically:
    """adapter 填在数据对象上的 provenance / 坐标系，导出时自动带出去。"""

    def test_field_provenance_comes_from_data(self, tmp_path):
        data, ad = _make_data()
        p = export_data(data, str(tmp_path / "x.json"), format="v3")
        frame = json.loads(open(p, encoding="utf-8").read())["frames"][0]
        fp = frame.get("field_provenance")
        assert isinstance(fp, dict) and fp, "帧级 provenance 没带出来"
        assert set(fp) == set(ad.get_field_provenance())

    def test_frames_of_reference_come_from_data(self, tmp_path):
        data, ad = _make_data()
        p = export_data(data, str(tmp_path / "x.json"), format="v3")
        ds = json.loads(open(p, encoding="utf-8").read())
        assert [f["frame_id"] for f in ds["frames_of_reference"]] == [
            f["frame_id"] for f in ad.get_frames_of_reference()
        ]

    def test_explicit_param_overrides_data(self, tmp_path):
        """显式传参是整体替换，不是逐键合并。"""
        data, _ = _make_data()
        custom = {
            "contact": {
                "type": "externally_supplied",
                "source_id": "test:override",
            }
        }
        p = export_data(
            data, str(tmp_path / "x.json"), format="v3", field_provenance=custom
        )
        frame = json.loads(open(p, encoding="utf-8").read())["frames"][0]
        assert set(frame["field_provenance"]) == {"contact"}
        assert frame["field_provenance"]["contact"]["source_id"] == "test:override"

    def test_no_provenance_no_fabrication(self, tmp_path):
        """数据里没有就不填——不编来源。"""
        data, _ = _make_data(with_provenance=False)
        p = export_data(data, str(tmp_path / "x.json"), format="v3")
        frame = json.loads(open(p, encoding="utf-8").read())["frames"][0]
        assert not frame.get("field_provenance")


class TestIncludeNotes:
    """notes 记录桥接时丢了什么，默认保留。"""

    def test_notes_kept_by_default(self, tmp_path):
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "x.json"), format="v3")
        assert "notes" in json.loads(open(p, encoding="utf-8").read())

    def test_notes_can_be_dropped(self, tmp_path):
        data, _ = _make_data()
        p = export_data(data, str(tmp_path / "x.json"), format="v3", include_notes=False)
        assert "notes" not in json.loads(open(p, encoding="utf-8").read())


class TestRegistryExporter:
    """registry 里要能看到 v3，且和 writer 走同一条路径。"""

    def test_registered(self):
        assert get_registry().get("v3") is not None

    def test_spec_is_basic_category(self):
        spec = get_registry().get("v3").spec()
        assert spec.category == "basic"
        assert spec.file_ext == ".v3.json"

    def test_export_through_registry(self, tmp_path):
        data, _ = _make_data()
        r = get_registry().export("v3", data, str(tmp_path / "x.json"))
        assert r.success
        assert r.stats["num_frames"] == 1
        assert json.loads(open(r.output_path, encoding="utf-8").read())["spec_version"] == "3.0.0"

    def test_data_export_method(self, tmp_path):
        """TLabelData.export(format="v3") 也要通。"""
        data, _ = _make_data()
        p = data.export(str(tmp_path / "x.json"), format="v3")
        assert json.loads(open(p, encoding="utf-8").read())["spec_version"] == "3.0.0"


class TestBadFormat:
    def test_unknown_format_message_mentions_v3(self):
        data, _ = _make_data()
        with pytest.raises(ValueError) as exc:
            export_data(data, "/tmp/x.json", format="nope")
        assert "v3" in str(exc.value)
