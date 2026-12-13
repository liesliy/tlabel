"""LeRobot ``info.channels`` 三态声明测试

定宽 float32 的 feature 放不了 ``null``，「测得零」和「没测到」在数值上都是
``0.0``。V3 JSON 靠 ``field_status`` 六态保住的语义，在扁平导出里只能靠
``info.channels`` 每个通道一条 ``{name, unit, source}`` 来补偿。

本文件锁定：

  - ``source`` 只有 measured / derived / unavailable 三个值
  - 能力声明为 False 的通道必须是 unavailable
  - 有值但经过变换的通道必须是 derived（向量取范数、枚举转索引）
  - 两条导出路径（新建 / 写回）产出的 channels 语义一致
"""

import json

import pytest

from tlabel.converters._encoding import (
    CHANNEL_UNITS,
    DERIVED_CHANNELS,
    V3_EXPORT_FIELDS,
    build_channels,
)
from tlabel.converters.lerobot import tlabel_to_lerobot
from tlabel.converters.lerobot_export import tlabeldata_to_lerobot
from tlabel.core.schema import SCHEMA_V2_FIELD_NAMES, TLabelSchemaV2
from tlabel.core.types import TLabelData, TLabelFrame

VALID_SOURCES = {"measured", "derived", "unavailable"}

FULL_CAPS = {
    "contact": True,
    "contact_centroid": True,
    "contact_region": True,
    "force_magnitude": True,
    "normal_force": True,
    "force_vector": True,
    "torque_vector": True,
    "slip_event": True,
    "slip_velocity": True,
    "manipulation_phase": True,
    "texture_class": True,
    "object_deformation": True,
    "temperature": True,
    "confidence": True,
}


def _frames(n=3, rich=True):
    out = []
    for i in range(n):
        if rich:
            sv2 = TLabelSchemaV2(
                contact=True,
                contact_centroid=[1.0, 2.0],
                contact_region="fingertip",
                force_magnitude=1.5,
                force_vector=[0.0, 0.0, 1.5],
                torque_vector=[0.0, 0.0, 0.1],
                slip_event=False,
                slip_velocity=[0.1, 0.0],
                manipulation_phase="grasp",
                texture_class="smooth",
                object_deformation=0.3,
                temperature=25.0,
            )
        else:
            sv2 = TLabelSchemaV2(contact=False)
        out.append(
            TLabelFrame(frame_idx=i, timestamp_s=i * 0.1, schema_v2=sv2)
        )
    return out


def _data(frames, caps):
    return TLabelData(
        frames=frames,
        sensor_info={"type": "test_sensor"},
        episode_info={"task": "channel_test"},
        capabilities=caps,
    )


# ================================================================
# build_channels 单元行为
# ================================================================

class TestBuildChannels:
    def test_covers_all_14_fields_in_order(self):
        ch = build_channels(_frames(), FULL_CAPS)
        assert [c["name"] for c in ch] == list(SCHEMA_V2_FIELD_NAMES)
        assert len(ch) == 14

    def test_source_enum_is_closed(self):
        ch = build_channels(_frames(), FULL_CAPS)
        assert {c["source"] for c in ch} <= VALID_SOURCES

    def test_capability_false_forces_unavailable(self):
        caps = dict(FULL_CAPS, contact_centroid=False, force_vector=False)
        ch = {c["name"]: c for c in build_channels(_frames(), caps)}
        # 即便帧里塞了值，能力声明 False 也必须判 unavailable
        assert ch["contact_centroid"]["source"] == "unavailable"
        assert ch["force_vector"]["source"] == "unavailable"

    def test_all_null_field_is_unavailable(self):
        # 能力说 True，但全帧都没有该字段 → 实际不可用
        frames = _frames(rich=False)
        caps = dict(FULL_CAPS, temperature=True)
        ch = {c["name"]: c for c in build_channels(frames, caps)}
        assert ch["temperature"]["source"] == "unavailable"

    def test_scalar_measured(self):
        ch = {c["name"]: c for c in build_channels(_frames(), FULL_CAPS)}
        assert ch["force_magnitude"]["source"] == "measured"
        assert ch["temperature"]["source"] == "measured"
        assert ch["object_deformation"]["source"] == "measured"

    def test_transformed_is_derived(self):
        ch = {c["name"]: c for c in build_channels(_frames(), FULL_CAPS)}
        for name in ("contact_centroid", "force_vector", "torque_vector",
                     "slip_velocity", "contact_region", "manipulation_phase",
                     "texture_class"):
            assert ch[name]["source"] == "derived", name

    def test_bool_false_counts_as_value(self):
        # contact=False 是有效测量值，不是缺失
        frames = [TLabelFrame(frame_idx=0, timestamp_s=0.0,
                              schema_v2=TLabelSchemaV2(contact=False))]
        ch = {c["name"]: c for c in build_channels(frames, {"contact": True})}
        assert ch["contact"]["source"] == "measured"

    def test_units_follow_v3_schema(self):
        from tlabel.v3.schema import UNITS

        ch = {c["name"]: c for c in build_channels(_frames(), FULL_CAPS)}
        for name, unit in UNITS.items():
            if name in ch:
                assert ch[name]["unit"] == unit, name
        # 无量纲字段统一记 "1"
        for name in ("contact", "slip_event", "contact_region"):
            assert ch[name]["unit"] == "1"

    def test_empty_frames_all_unavailable(self):
        ch = build_channels([], FULL_CAPS)
        assert len(ch) == 14
        assert all(c["source"] == "unavailable" for c in ch)

    def test_accepts_dict_frames(self):
        frames = [{"schema_v2": {"contact": True, "force_magnitude": 2.0}}]
        ch = {c["name"]: c for c in build_channels(frames, {"contact": True})}
        assert ch["contact"]["source"] == "measured"
        assert ch["force_magnitude"]["source"] == "measured"

    def test_derived_channels_are_declared(self):
        assert "force_vector" in DERIVED_CHANNELS
        assert "force_magnitude" not in DERIVED_CHANNELS
        assert CHANNEL_UNITS["torque_vector"] == "N.m"


# ================================================================
# 导出路径端到端
# ================================================================

class TestExportPath:
    def test_info_json_has_channels(self, tmp_path):
        out = tmp_path / "ds"
        tlabeldata_to_lerobot(_data(_frames(), FULL_CAPS), out)
        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))

        assert "channels" in info
        assert len(info["channels"]) == len(V3_EXPORT_FIELDS) == 12
        assert [c["name"] for c in info["channels"]] == list(V3_EXPORT_FIELDS)
        assert all(c["source"] in VALID_SOURCES for c in info["channels"])

    def test_feature_points_to_channels(self, tmp_path):
        out = tmp_path / "ds"
        tlabeldata_to_lerobot(_data(_frames(), FULL_CAPS), out)
        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))

        feat = info["features"]["observation.tactile"]
        assert feat["channels_ref"] == "channels"
        assert feat["names"] == list(V3_EXPORT_FIELDS)

    def test_declared_false_shows_up_as_unavailable(self, tmp_path):
        caps = dict(FULL_CAPS, torque_vector=False, object_deformation=False)
        out = tmp_path / "ds"
        tlabeldata_to_lerobot(_data(_frames(), caps), out)
        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
        ch = {c["name"]: c for c in info["channels"]}
        assert ch["torque_vector"]["source"] == "unavailable"
        assert ch["object_deformation"]["source"] == "unavailable"


class TestWritebackPath:
    def test_writeback_also_emits_channels(self, tmp_path):
        data = _data(_frames(), FULL_CAPS)
        out = tmp_path / "ds"
        tlabeldata_to_lerobot(data, out)

        tlabel_to_lerobot(data, out, overwrite=True)

        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
        assert "channels" in info
        assert len(info["channels"]) == len(V3_EXPORT_FIELDS)

    def test_two_paths_agree(self, tmp_path):
        data = _data(_frames(), FULL_CAPS)

        a = tmp_path / "a"
        tlabeldata_to_lerobot(data, a)
        ch_a = json.loads((a / "meta" / "info.json").read_text(encoding="utf-8"))["channels"]

        b = tmp_path / "b"
        tlabeldata_to_lerobot(data, b)
        tlabel_to_lerobot(data, b, overwrite=True)
        ch_b = json.loads((b / "meta" / "info.json").read_text(encoding="utf-8"))["channels"]

        assert ch_a == ch_b


# ================================================================
# V3.0 字段集（12 列）
# ================================================================

class TestV3Layout:
    """导出层必须输出 V3.0 字段集，不能沿用 V2 的 14 维名单。

    V2 的 14 维里 ``force_magnitude`` 在 V3 改名为 ``normal_force``，
    ``confidence`` / ``compliance_level`` 被弃用。继续导出后两个等于给下游
    两列恒为 ``1.0`` 的假数据 —— ``confidence`` 会被读成「标注完全可信」，
    ``compliance_level`` 会被读成「L1 合规」。前者是虚高的质量信号，后者是
    生产者给自己发的合格证，正是 V3 要消灭的那类声明。
    """

    def test_no_deprecated_columns(self, tmp_path):
        out = tmp_path / "ds"
        tlabeldata_to_lerobot(_data(_frames(), FULL_CAPS), out)
        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
        names = info["features"]["observation.tactile"]["names"]
        for deprecated in ("confidence", "compliance_level", "force_magnitude"):
            assert deprecated not in names, deprecated

    def test_normal_force_column_carries_the_value(self, tmp_path):
        # force_magnitude 存在内部模型上，导出成 normal_force 列 —— 值必须跟
        # 过来。名字对不上就整列填 0.0 是这条路径最容易犯的错，而且不报错。
        import pyarrow.parquet as pq

        out = tmp_path / "ds"
        tlabeldata_to_lerobot(_data(_frames(), FULL_CAPS), out)
        table = pq.read_table(
            out / "data" / "chunk-000" / "episode_000000.parquet"
        )
        row = list(map(float, table.column("observation.tactile")[0].as_py()))
        assert dict(zip(V3_EXPORT_FIELDS, row))["normal_force"] == pytest.approx(1.5)

    def test_shape_matches_names(self, tmp_path):
        out = tmp_path / "ds"
        stats = tlabeldata_to_lerobot(_data(_frames(), FULL_CAPS), out)
        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
        feat = info["features"]["observation.tactile"]
        assert stats["tactile_dim"] == len(feat["names"]) == feat["shape"][0]
        assert stats["schema_version"] == "v3"

    def test_v2_layout_available_as_fallback(self, tmp_path):
        out = tmp_path / "ds"
        stats = tlabeldata_to_lerobot(
            _data(_frames(), FULL_CAPS), out, schema_version="v2"
        )
        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
        feat = info["features"]["observation.tactile"]
        assert feat["names"] == list(SCHEMA_V2_FIELD_NAMES)
        assert stats["tactile_dim"] == 14

    def test_unknown_schema_version_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Unknown schema_version"):
            tlabeldata_to_lerobot(
                _data(_frames(), FULL_CAPS), tmp_path / "ds", schema_version="v9"
            )

    def test_writeback_follows_target_layout(self, tmp_path):
        # 写回必须按目标数据集 info.json 的列序编码。目标若还是 14 列 V2 布局，
        # 按 V3 的 12 列写进去会整体错位，而 parquet 不会报错。
        data = _data(_frames(), FULL_CAPS)

        out = tmp_path / "ds"
        tlabeldata_to_lerobot(data, out, schema_version="v2")
        tlabel_to_lerobot(data, out, overwrite=True)

        info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
        feat = info["features"]["observation.tactile"]
        assert feat["names"] == list(SCHEMA_V2_FIELD_NAMES)
        assert feat["shape"] == [14]
        assert feat["tlabel_schema_version"] == "v2"
