# -*- coding: utf-8 -*-
"""touchd 真实数据回归测试（ToucHD-Force / obj006）。

数据来源：E:\\ToucHD-Force（本地盘，非 gated 下载）
  - all_data_direction.json 89 MB
  - obj006_speed1/{digit,biotip,gelsight,duragel}/image_*.png

所有断言来自 2026-12-03 实测，不是推断。

**耗时控制**：`load()` 要逐帧解码 PNG 并算光流，biotip 2773 帧约 184 秒、
duragel 约 110 秒。默认只全量 load `digit`（约 28 秒），其余三个传感器
设 `TLABEL_TOUCHD_FULL=1` 才跑。数据不在盘上时整文件 skip。
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tlabel.adapters.touchd import (
    MAX_FORCE_ABS_XYZ,
    TRAIN_OBJ_IDS,
    ToucHDAdapter,
)

DATA_ROOT = Path(r"E:\ToucHD-Force")
RUN_ALL_SENSORS = os.environ.get("TLABEL_TOUCHD_FULL") == "1"

pytestmark = pytest.mark.skipif(
    not (DATA_ROOT / "all_data_direction.json").exists(),
    reason="需要本地 ToucHD-Force 数据（E:\\ToucHD-Force）",
)

SENSORS = ["digit", "biotip", "gelsight", "duragel"]
SLOW_SENSORS = ["biotip", "gelsight", "duragel"]


@pytest.fixture(scope="module")
def meta():
    with open(DATA_ROOT / "all_data_direction.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def ep(meta):
    return meta["obj006_speed1"]


@pytest.fixture(scope="module")
def digit():
    """digit 全量 load（约 28 秒），缓存给所有集成断言复用。"""
    return ToucHDAdapter(), ToucHDAdapter().load(
        str(DATA_ROOT), sensor="digit", obj_id=6
    )


# ============================================================
# 一、数据侧事实（只读 JSON，秒级）
# ============================================================

class TestDatasetFacts:
    def test_meta_entry_count(self, meta):
        assert len(meta) == 142

    def test_ep_sensors(self, ep):
        assert set(ep.keys()) == set(SENSORS)

    def test_row_shape_is_five(self, ep):
        for sn, rows in ep.items():
            assert len(rows[0]) == 5, sn

    def test_actions_are_seven(self, ep):
        acts = set()
        for rows in ep.values():
            acts.update(r[4] for r in rows)
        assert acts == {"press", "none", "leave", "left", "right", "down", "up"}

    def test_obj006_in_train_split(self):
        assert 6 in TRAIN_OBJ_IDS


# ============================================================
# 二、力值单位：JSON 里存的就是牛顿（只读 JSON，秒级）
# ============================================================

class TestForceUnit:
    """证明 all_data_direction.json 的 Fx/Fy/Fz 是牛顿真值，不是归一化值。

    判据：每个传感器的 |Fz|max 都应显著大于 1，且与 MAX_FORCE_ABS_XYZ
    的比值落在 (0, 1] —— scale 是归一化除数，真值必然不超过它。
    """

    def test_fz_max_above_one_newton(self, ep):
        for sn, rows in ep.items():
            fz = np.array([r[3] for r in rows], dtype=float)
            v = np.abs(fz).max()
            assert v > 1.0, (
                f"{sn} 的 |Fz|max={v:.4f} ≤ 1，"
                f"说明 JSON 里可能是归一化值而不是牛顿"
            )

    def test_fz_within_scale(self, ep):
        for sn, rows in ep.items():
            fz = np.array([r[3] for r in rows], dtype=float)
            scale = MAX_FORCE_ABS_XYZ[sn][2]
            ratio = np.abs(fz).max() / scale
            assert 0 < ratio <= 1.0, (
                f"{sn}: |Fz|max/scale = {ratio:.3f}，超出 (0,1]"
            )

    def test_fz_is_negative(self, ep):
        """Fz 恒为负（下压）。这决定了 abs(Fz) 与官方 -Fz 等价。"""
        for sn, rows in ep.items():
            fz = np.array([r[3] for r in rows], dtype=float)
            neg_ratio = (fz < 0).mean()
            assert neg_ratio > 0.99, (
                f"{sn}: 负值占比 {neg_ratio:.4f}，不是「恒为负」"
            )

    def test_fz_positive_frames_negligible(self, ep):
        """digit 实测只有 2 帧微正（≤0.03 N）。"""
        fz = np.array([r[3] for r in ep["digit"]], dtype=float)
        pos = fz[fz > 0]
        assert len(pos) <= 5, f"digit 正值帧 {len(pos)} 个，超出噪声范围"
        if len(pos):
            assert pos.max() < 0.1, f"最大正值 {pos.max():.4f} N，不是噪声"

    def test_fz_sign_flip_negligible(self, ep):
        fz = np.array([r[3] for r in ep["digit"]], dtype=float)
        flips = int((np.diff(np.sign(fz)) != 0).sum())
        assert flips <= 10, f"digit 变号 {flips} 次，超出噪声范围"


# ============================================================
# 三、图片命名：按传感器分，不是统一的（只 stat 文件，秒级）
# ============================================================

class TestImageNaming:
    def test_single_path_sensors(self):
        for sn in ("digit", "gelsight", "duragel"):
            d = DATA_ROOT / "obj006_speed1" / sn
            assert (d / "image_0.png").exists(), f"{sn} 应有 image_0.png"
            assert not (d / "image_0_l.png").exists(), f"{sn} 不应有 _l 后缀"

    def test_biotip_has_left_right(self):
        d = DATA_ROOT / "obj006_speed1" / "biotip"
        assert (d / "image_0_l.png").exists(), "biotip 应有 image_0_l.png"
        assert (d / "image_0_r.png").exists(), "biotip 应有 image_0_r.png"
        assert not (d / "image_0.png").exists(), "biotip 不应有单路 image_0.png"


# ============================================================
# 四、load() 真实跑通
# ============================================================

class TestLoadDigit:
    """digit 全量 load，默认就跑。"""

    def test_frame_count(self, digit):
        _, d = digit
        assert len(d.frames) == 1511, f"digit 应 1511 帧，实际 {len(d.frames)}"

    def test_force_vector_is_newton(self, digit):
        """force_vector 必须来自 force_xyz_raw_N，不是归一化值。"""
        _, d = digit
        checked = 0
        for f in d.frames:
            if f.schema_v2.force_vector is None:
                continue
            raw = f.sensor_specific["force_xyz_raw_N"]
            assert f.schema_v2.force_vector == raw, (
                f"force_vector={f.schema_v2.force_vector} != raw_N={raw}"
            )
            checked += 1
        assert checked > 0, "没有任何帧产出 force_vector"

    def test_force_magnitude_above_one(self, digit):
        """若原 bug 还在，所有帧的 force_magnitude 都会 ≤ 1。"""
        _, d = digit
        vals = [
            f.schema_v2.force_magnitude
            for f in d.frames
            if f.schema_v2.force_magnitude is not None
        ]
        assert vals, "没有 force_magnitude"
        assert max(vals) > 1.0, (
            f"force_magnitude 最大值 {max(vals):.4f} ≤ 1，可能又退回归一化值"
        )

    def test_force_magnitude_matches_fz_max(self, digit, ep):
        """force_magnitude 的 max 必须等于实测 |Fz|max。"""
        _, d = digit
        vals = [f.schema_v2.force_magnitude for f in d.frames
                if f.schema_v2.force_magnitude is not None]
        fz = np.array([r[3] for r in ep["digit"]], dtype=float)
        assert abs(max(vals) - np.abs(fz).max()) < 0.05, (
            f"force_magnitude max={max(vals):.4f} "
            f"与 |Fz|max={np.abs(fz).max():.4f} 不符"
        )

    def test_compliance_level_is_fixed(self, digit):
        _, d = digit
        levels = {f.schema_v2.compliance_level for f in d.frames}
        assert levels == {"L3"}, f"等级应恒为 L3，实际 {levels}"

    def test_slip_velocity_always_none(self, digit):
        _, d = digit
        n = sum(1 for f in d.frames if f.schema_v2.slip_velocity is not None)
        assert n == 0, f"slip_velocity 应恒 None，实际 {n} 帧有值"

    def test_object_deformation_always_none(self, digit):
        _, d = digit
        n = sum(1 for f in d.frames if f.schema_v2.object_deformation is not None)
        assert n == 0, f"object_deformation 应恒 None，实际 {n} 帧有值"

    def test_all_frames_validate(self, digit):
        a, d = digit
        caps = a.get_capabilities()
        bad = []
        for f in d.frames:
            ok, errs = f.schema_v2.validate(capabilities=caps)
            if not ok:
                bad.append(errs)
        assert not bad, f"{len(bad)} 帧失败，首个: {bad[0]}"

    def test_raw_signed_fz_is_abs_of_unsigned(self, digit):
        """核心字段取 abs(Fz)，原始带符号值另存，两者绝对值必须一致。"""
        _, d = digit
        for f in d.frames[:50]:
            signed = f.sensor_specific["force_xyz_raw_N_signed"][2]
            unsigned = f.sensor_specific["force_xyz_raw_N"][2]
            assert abs(signed) == pytest.approx(unsigned, abs=1e-6), (
                f"signed={signed} unsigned={unsigned}"
            )


@pytest.mark.skipif(
    not RUN_ALL_SENSORS,
    reason="biotip/gelsight/duragel 全量 load 约 5 分钟，设 TLABEL_TOUCHD_FULL=1 才跑",
)
class TestLoadAllSensors:
    @pytest.mark.parametrize("sn", SLOW_SENSORS)
    def test_load_and_validate(self, sn):
        a = ToucHDAdapter()
        d = a.load(str(DATA_ROOT), sensor=sn, obj_id=6)
        assert len(d.frames) > 100, f"{sn} 只有 {len(d.frames)} 帧"
        caps = a.get_capabilities()
        bad = [e for f in d.frames
               for ok, errs in [f.schema_v2.validate(capabilities=caps)]
               if not ok for e in errs]
        assert not bad, f"{sn} 有 {len(bad)} 条校验错误，首个: {bad[0]}"
        vals = [f.schema_v2.force_magnitude for f in d.frames
                if f.schema_v2.force_magnitude is not None]
        assert max(vals) > 1.0, f"{sn} force_magnitude 全 ≤ 1"


# ============================================================
# 五、能力声明与实际产出一致
# ============================================================

class TestCapabilities:
    def test_centroid_declared_false(self):
        assert ToucHDAdapter().get_capabilities()["contact_centroid"] is False

    def test_slip_velocity_declared_false(self):
        assert ToucHDAdapter().get_capabilities()["slip_velocity"] is False

    def test_object_deformation_declared_false(self):
        assert ToucHDAdapter().get_capabilities()["object_deformation"] is False

    def test_force_declared_true(self):
        caps = ToucHDAdapter().get_capabilities()
        assert caps["force_vector"] is True
        assert caps["force_magnitude"] is True
