"""PaxiniGen3 force_magnitude 单位回归测试。

背景（2026-12-02）：
    复核阶段 6 证据矩阵时发现，paxini_gen3 的 force_magnitude 输出的是
    归一化值（`min(total_force_n / 50.0, 1.0)`），而 schema 契约写的是
    「法向力(N)」。5N 的输入会变成 0.1，和其他 adapter 差 50 倍：
    gelsight 用 ‖F‖、touchd 用 √(fx²+fy²+fz²)、xela 用 norm(total)、
    sharpadex 直接给牛顿值。

    该格在证据矩阵里唯一断言是 `assert schema.force_magnitude is not None`
    （tests/integration/test_v17_e2e.py 的 3.1），所以值错了 50 倍测试也全绿。

    修复：SDK 给的 total_force_n 本来就是标定牛顿值，直接输出，不再除以 50。
"""
import numpy as np
import pytest

from tlabel.adapters.paxini_gen3 import PaxiniGen3Adapter


@pytest.fixture
def adapter():
    return PaxiniGen3Adapter()


def make_raw(total_force_n: float) -> dict:
    """构造 paxini_gen3 extract_schema 所需的完整入参。"""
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


class TestForceMagnitudeUnit:
    @pytest.mark.parametrize("newtons", [0.0, 5.0, 23.5, 50.0, 80.0])
    def test_output_equals_input_newtons(self, adapter, newtons):
        """force_magnitude 应等于输入的牛顿值，不做归一化、不做满量程截断。"""
        schema = adapter.extract_schema(make_raw(newtons))
        assert schema.force_magnitude == pytest.approx(newtons), (
            f"输入 {newtons}N，输出应为 {newtons}，"
            f"实际 {schema.force_magnitude}——若等于 {newtons / 50.0} 说明又归一化了"
        )

    def test_5n_is_not_0_1(self, adapter):
        """回归锁：5N 不能变成 0.1。"""
        schema = adapter.extract_schema(make_raw(5.0))
        assert schema.force_magnitude != pytest.approx(0.1), (
            "5N 输出 0.1 说明还在除以 50；schema 契约是牛顿值"
        )

    def test_large_force_not_clipped(self, adapter):
        """超过 50N 不应被截断到 1.0（旧实现有 min(..., 1.0)）。"""
        schema = adapter.extract_schema(make_raw(80.0))
        assert schema.force_magnitude == pytest.approx(80.0)
        assert schema.force_magnitude > 1.0

    def test_force_vector_still_none(self, adapter):
        """L2 适配器仍不产出力矢量，单位修复不应改变这一点。"""
        schema = adapter.extract_schema(make_raw(5.0))
        assert schema.force_vector is None
        assert schema.compliance_level == "L2"
