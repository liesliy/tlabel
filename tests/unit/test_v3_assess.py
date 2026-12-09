"""
`assess()` 的符合性等级判定测试（TL-10.2-1 / TL-10.2-4）。

这个文件守的是**判级准不准**，不是「函数能跑通」。

判级有四档，每一档都要有一条测试把它钉住：

    structural 不过          → achieved_level = None
    structural 过、core 不过 → achieved_level = "structural"
    core 过、extended 不过   → achieved_level = "core"
    全过                     → achieved_level = "extended"

四档里最容易漏的是第二档——「结构验证通过」听起来像好消息，但 TL-10.2-2
明确它不能声明符合。如果哪天有人把 `conformant` 写成 `achieved_level is not None`，
`test_conformant_flag_matches_level` 会立刻红。

基底借 `tests/conformance/conftest.py` 的 `base_dataset` / `base_frame`：
那边已经证明过「基底是干净的」（`test_base_is_clean`），这里不重复造一套。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

# conftest 的 base_dataset / base_frame 是本目录外的模块，直接 import 拿不到。
_CONF_DIR = Path(__file__).resolve().parents[1] / "conformance"
sys.path.insert(0, str(_CONF_DIR))

from conftest import base_dataset, base_frame  # noqa: E402

from tlabel.v3 import Report, assess, validate  # noqa: E402


# ─────────────────────────────────────────────────────────────
# 辅助
# ─────────────────────────────────────────────────────────────

def _ds(frame=None, dataset=None):
    """拼一个单帧数据集，默认用基底。"""
    ds = copy.deepcopy(dataset if dataset is not None else base_dataset())
    ds["frames"] = [copy.deepcopy(frame if frame is not None else base_frame())]
    return ds


# ─────────────────────────────────────────────────────────────
# 四档判定
# ─────────────────────────────────────────────────────────────

class TestFourLevels:
    def test_achieved_extended(self):
        """基底 + 结构化 sensor_specific → Extended。"""
        ds = _ds()
        ds["frames"][0]["sensor_specific"] = {
            "pressure_matrix": {
                "value": [[0.1, 0.2], [0.3, 0.4]],
                "unit": "1",
                "definition": "per-taxel pressure",
                "method_id": "conf:pressure_v1",
                "namespace": "conftest",
            }
        }
        report = assess(ds)
        assert report.ok, [f.code for f in report.errors]
        assert report.achieved_level == "extended"
        assert report.conformant is True
        assert report.not_performed == []

    def test_achieved_core_when_extended_fails(self):
        """裸值 sensor_specific → Extended 不过，但 Core 过了。"""
        ds = _ds()
        ds["frames"][0]["sensor_specific"] = {"raw": 1.0}
        report = assess(ds)
        assert report.achieved_level == "core"
        # conformant 为 True 但 ok 为 False：达到 Core，只是 Extended 那层有问题。
        # 这两个字段语义不同，不能互相替代。
        assert report.conformant is True
        assert report.ok is False
        assert any(f.clause == "TL-9.5-3" for f in report.errors)
        assert any("extended" in s.lower() for s in report.not_performed)

    def test_achieved_structural_when_core_fails(self):
        """能力声明 false 但字段有值 → Core 不过，结构过了。"""
        ds = _ds()
        ds["capabilities"]["normal_force"] = False
        report = assess(ds)
        assert report.achieved_level == "structural"
        assert report.conformant is False
        assert report.ok is False
        assert any(f.clause == "TL-7.3-1" for f in report.errors)

    def test_achieved_none_when_structure_fails(self):
        """timestamp_s 是字符串 → 连结构都不过。"""
        ds = _ds()
        ds["frames"][0]["timestamp_s"] = "abc"
        report = assess(ds)
        assert report.achieved_level is None
        assert report.conformant is False
        assert report.ok is False
        assert any(f.clause == "TL-9.7-1" for f in report.errors)


# ─────────────────────────────────────────────────────────────
# conformant 语义（TL-10.2-2）
# ─────────────────────────────────────────────────────────────

class TestConformant:
    @pytest.mark.parametrize(
        "achieved,expected",
        [
            (None, False),
            ("structural", False),
            ("core", True),
            ("extended", True),
        ],
    )
    def test_conformant_flag_matches_level(self, achieved, expected):
        """只有 Core / Extended 能声明符合。Structural 是验证范围，不是等级。"""
        report = Report(achieved_level=achieved)
        assert report.conformant is expected

    def test_fresh_report_is_not_conformant(self):
        """默认 Report 没判过级，不能默认算符合。"""
        assert Report().achieved_level is None
        assert Report().conformant is False


# ─────────────────────────────────────────────────────────────
# 报告结构
# ─────────────────────────────────────────────────────────────

class TestReportShape:
    def test_as_dict_includes_assessed_keys(self):
        report = assess(_ds())
        d = report.as_dict()
        assert "achieved_level" in d
        assert "conformant" in d
        assert d["achieved_level"] == "extended"
        assert d["conformant"] is True

    def test_validate_does_not_assess(self):
        """`validate()` 只按层级查，不判级——achieved_level 必须留 None。

        这一条守的是「两个字段各司其职」。如果哪天有人图省事在 validate()
        里把 achieved_level 填成入参 level，就退回 V2 那个「一个字段两个
        真相源」的坑里了。
        """
        ds = _ds()
        for level in ("structural", "core", "extended"):
            report = validate(ds, level=level)
            assert report.level == level
            assert report.achieved_level is None, f"validate(level={level}) 不该判级"

    def test_not_performed_explains_skipped_checks(self):
        """TL-10.2-3：没做的检查必须写明，不能和「做了且通过」长得一样。"""
        ds = _ds()
        ds["frames"][0]["timestamp_s"] = "abc"
        report = assess(ds)
        assert report.achieved_level is None
        assert report.not_performed, "Structural 报告必须列出未执行的语义检查"


# ─────────────────────────────────────────────────────────────
# 桥接层产物：真实 V2 数据算不出 Core
# ─────────────────────────────────────────────────────────────

class TestBridgeOutput:
    def test_v2_bridged_data_is_not_conformant(self):
        """V2 数据经桥接层转出来，判不到 Core——因为 V2 没有字段级来源。

        这条测试是**故意锁死一个「不好看」的结论**：桥接层不伪造 provenance
        （阶段 1 的决定），所以真实 V2 数据进 V3 校验器会刷 VALUE_WITHOUT_PROVENANCE。
        后人如果为了让测试变绿去给桥接层补一个假的 direct_measurement，
        这条会红——那时应该反思的是桥接层，不是这条测试。
        """
        from tlabel.core.types import TLabelData, TLabelFrame, TLabelSchemaV2
        from tlabel.v3.serialize import from_tlabel_data

        caps = {
            "confidence": True, "contact": True, "contact_centroid": True,
            "contact_region": False, "force_magnitude": True, "force_vector": True,
            "manipulation_phase": False, "object_deformation": False,
            "slip_event": True, "slip_velocity": False, "temperature": False,
            "texture_class": False, "torque_vector": False,
        }
        sv2 = TLabelSchemaV2(
            contact=True,
            contact_centroid=[10.0, 20.0],
            force_magnitude=3.1,
            force_vector=[0.42, -0.18, 3.1],
            slip_event=False,
        )
        data = TLabelData(
            frames=[TLabelFrame(frame_idx=0, timestamp_s=0.0, schema_v2=sv2)],
            sensor_info={"sensor_name": "conftest", "sensor_type": "vision_based"},
            episode_info={"episode_id": "assess-bridge"},
            capabilities=caps,
        )
        dataset = from_tlabel_data(data)
        report = assess(dataset)

        assert report.conformant is False, (
            "桥接层不伪造 provenance，V2 数据不该判到 Core。"
            f"实际 achieved={report.achieved_level}，errors={[f.code for f in report.errors]}"
        )
        assert any(
            f.code == "VALUE_WITHOUT_PROVENANCE" for f in report.errors
        ), "预期会刷 VALUE_WITHOUT_PROVENANCE——那是正确行为，不是 bug"
