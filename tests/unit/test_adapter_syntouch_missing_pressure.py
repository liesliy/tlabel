"""BioTac 缺压力通道时的缺失表达。

TL-5.1-3：*A producer MUST NOT emit `false` to mean "not measured".*

2026-12-02 发现：`pdc` / `baseline_pdc` 在 `extract_schema` 里默认 `0.0`，
调用方没传压力数据时，`_pressure_to_force(0.0, 0.0)` 算出 0，
再经 `force_mag if force_mag > 0 else 0.0` 落地成 `0.0` ——
把「没读到压力」报成「确定没有力」，与 P9 同型。

同一段逻辑还会把 `NaN` 输入吞成 `0.0`（`nan > 0` 为 False）。

这里锁住四件事：
1. 缺 pdc → None
2. 缺 baseline_pdc → None
3. NaN → None
4. 真实测得的零压力差 → 必须是 0.0，不能降级成 None
"""

from __future__ import annotations

from tlabel.adapters.syntouch import SynTouchBioTacAdapter


def _frame(**kw):
    base = {
        "electrodes": None,
        "baseline_electrodes": None,
        "is_contact": True,
        "is_slip": False,
        "confidence": 0.8,
    }
    base.update(kw)
    return base


class TestMissingPressure:
    def test_missing_pdc_is_none(self):
        s = SynTouchBioTacAdapter().extract_schema(_frame())
        assert s.force_magnitude is None, "没传 pdc 不能报成零力"

    def test_missing_baseline_is_none(self):
        s = SynTouchBioTacAdapter().extract_schema(_frame(pdc=12.0))
        assert s.force_magnitude is None, "没传 baseline_pdc 算不出偏移"

    def test_nan_pdc_is_none(self):
        s = SynTouchBioTacAdapter().extract_schema(
            _frame(pdc=float("nan"), baseline_pdc=10.0)
        )
        assert s.force_magnitude is None, "NaN 不是零力"

    def test_nan_baseline_is_none(self):
        s = SynTouchBioTacAdapter().extract_schema(
            _frame(pdc=10.0, baseline_pdc=float("nan"))
        )
        assert s.force_magnitude is None, "NaN 基线算不出偏移"


class TestRealZeroStaysZero:
    """「测到零」和「测不到」是两回事，不能一刀切成 None。"""

    def test_equal_pressure_is_zero(self):
        s = SynTouchBioTacAdapter().extract_schema(
            _frame(pdc=10.0, baseline_pdc=10.0)
        )
        assert s.force_magnitude == 0.0, "真实零压力差必须是 0.0"

    def test_pressure_offset_produces_positive(self):
        s = SynTouchBioTacAdapter().extract_schema(
            _frame(pdc=20.0, baseline_pdc=10.0)
        )
        assert s.force_magnitude is not None
        assert s.force_magnitude > 0

    def test_no_contact_stays_none(self):
        """无接触时其余字段保持 None，不能被压力逻辑改坏。"""
        s = SynTouchBioTacAdapter().extract_schema(
            _frame(is_contact=False, pdc=20.0, baseline_pdc=10.0)
        )
        assert s.contact is False
        assert s.force_magnitude is None
