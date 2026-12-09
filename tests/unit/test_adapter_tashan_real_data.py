"""Tashan TS-F-A（RoboMIND 2.0）真实数据回归测试

样本怎么来的（2026-12-03，只下 0.24MB，没下整仓）：

    RoboMIND2.0 每个 trajectory.hdf5 是 100MB~2.3GB，全下不现实。
    ModelScope CDN 支持 Accept-Ranges，用 `.samples/tashan/range_h5.py`
    里的 HttpRangeFile（io.RawIOBase + 1MB 块缓存）让 h5py 直接解析远程文件，
    只把 tactile_observations 三个数据集抠出来存成本地小样：

        X-Humanoid/RoboMIND2.0-AgileX-Mobile
        data/agilex_mobile/align_and_place_blue_bins_from_left_to_right
        /success_episodes/1013_193742/data/trajectory.hdf5

        原始 637MB → 只取 tactile 三数据集 → .samples/tashan/ep1013_tactile.hdf5
        2066 帧 × 2 传感器 × 2 手 = 8264 样本，99KB 浮点

    读整个 group 树用了 4 次 Range 请求 / 1.6MB。

数据集的硬事实（本文件断言的依据，全部实测）：

    RoboMIND 2.0：310K+ 轨迹 / 1000+ 小时 / 739 任务 / 129 技能 /
    6 种本体（Franka / UR5e / AgileX / ARX / Tien Kung / Tian Yi）
    12,000 tactile-enhanced sequences（论文 arXiv 2512.24653）

    12K 触觉只落在 AgileX-Mobile 这一个子集。逐个子仓库扫过：
      AgileX-Mobile       77 个任务，全部有 tactile_observations ✓
      AgileX（非 Mobile）  65 个任务，扫 5 个 → 全无
      UR5-Dex              6 个任务，扫 6 个 → 全无
      ARK / TienKung / TianYi / Franka-Part-1 / UR5  各扫 1 个 → 全无
      主仓库示例 tienyi / tienkung / ur_dex / ark / tienyi_mobile → 全无

    README 声称 tactile_observations 下有 tactile_{left,right}_raw 与
    tactile_model 两个 group，实测 77 个任务里只有 _align，raw 与 model
    均不存在 —— 没有标定文件，ch4 / ch5 的 ADC → 物理量换算无法还原。

6 通道实测语义（这是本文件最核心的断言）：

    ch   左 min~max      右 min~max     结论
    --   -----------      -----------   --------------------------------
    0    0 ~ 23.29 N     0 ~ 7.30 N     法向力（论文 normal force）
    1    0 ~ 2.66 N      0 ~ 0.10 N     切向力（论文 tangential force）
    2    0 ~ 17.21       0 ~ 13.18      未知
    3    0 ~ 1.88        0 ~ 0.06       未知，仅 32 个唯一值
    4    0~357 / 65535   0~65535        未知，uint16 整数
    5    8~350 / 65535   2~65535        未知，uint16 整数

    V2 adapter 声明 ch2=tangential_direction(rad) / ch3=fx(N) /
    ch4=fy(N) / ch5=contact_indicator，实测四项全部不成立：
      - ch2 范围 0~17.21，>90 占比 0%。按弧度读是 986°，物理上不可能
      - ch4 是整数（唯一值 67 个）且含 65535，不可能是 N 为单位的力分量
      - ch5 是整数，且 65535 当且仅当 ch1 == 0，不是 0/1 接触指示
      - V2 的 INVALID_MARKER 检查只查 ch0/ch1，而 65535 只在 ch4/ch5，
        该分支永不触发

    论文本身只列 3 个量（normal force / tangential force / tangential
    force direction），完全没有 fx / fy / contact_indicator 的定义。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from tlabel.adapters.tashan_ts_f_a import (  # noqa: E402
    CHANNEL_SPEC,
    INVALID_MARKER,
    RAW_INVALID,
    TashanTsFAAdapter,
)

SAMPLE = Path(__file__).resolve().parents[2] / ".samples" / "tashan" / "ep1013_tactile.hdf5"

pytestmark = pytest.mark.skipif(
    not SAMPLE.exists(),
    reason="需要本地 Tashan 真实数据小样（见本文件 docstring 的抠取步骤）",
)


def _raw_channels(side: str = "left"):
    with h5py.File(str(SAMPLE), "r") as f:
        return f[f"tactile_observations/tactile_{side}_align/data"][:]


@pytest.fixture(scope="module")
def adapter():
    return TashanTsFAAdapter()


@pytest.fixture(scope="module")
def loaded(adapter):
    return adapter.load(str(SAMPLE))


# ────────────────────────────────────────────────────────────────
# 数据侧硬事实
# ────────────────────────────────────────────────────────────────


class TestDatasetFacts:
    def test_sample_is_tactile_only(self):
        """小样只含 tactile_observations，不含相机/本体，便于快速回归"""
        with h5py.File(str(SAMPLE), "r") as f:
            assert list(f.keys()) == ["tactile_observations"]
            for side in ("left", "right"):
                assert set(f[f"tactile_observations/tactile_{side}_align"].keys()) == {
                    "data", "is_intervene", "timestamp",
                }

    def test_shape_is_T_2_6(self):
        """adapter 的 docstring 声明 (T, 2, 6) float32 —— 实测一致"""
        for side in ("left", "right"):
            arr = _raw_channels(side)
            assert arr.ndim == 3
            assert arr.shape[1:] == (2, 6), arr.shape
            assert arr.dtype == np.float32
            assert arr.shape[0] == 2066

    def test_timestamp_is_unix_seconds(self):
        """timestamp 是 Unix 秒（1760355561 ≈ 2026-10-13），不是帧号"""
        with h5py.File(str(SAMPLE), "r") as f:
            ts = f["tactile_observations/tactile_left_align/timestamp"][:]
        assert ts.dtype == np.int64
        assert 1_700_000_000 < ts[0] < 1_900_000_000, ts[0]
        assert np.all(np.diff(ts) >= 0)

    def test_no_raw_no_model_group(self):
        """README 声称的 _raw 与 tactile_model 在实际数据里不存在

        这不是适配器的缺陷，是数据发布与文档不一致。没有标定文件，
        ch4 / ch5 的 ADC → 物理量换算就无从还原，也是这四个通道只能
        标 undefined 的原因之一。
        """
        with h5py.File(str(SAMPLE), "r") as f:
            sub = list(f["tactile_observations"].keys())
        assert not any("raw" in s for s in sub), sub
        assert "tactile_model" not in sub


# ────────────────────────────────────────────────────────────────
# 通道语义：能确证的与不能确证的
# ────────────────────────────────────────────────────────────────


class TestChannelSemantics:
    def test_ch0_ch1_are_newton_scale(self):
        """ch0 / ch1 量级符合牛顿，且与论文的 normal/tangential force 对应"""
        left = _raw_channels("left").reshape(-1, 6)
        assert 15 < left[:, 0].max() < 40, "法向力峰值应在 10~40 N 量级"
        assert 1 < left[:, 1].max() < 5, "切向力峰值应在 1~5 N 量级"
        # 切向力不该超过法向力（摩擦系数物理上限）
        m = left[:, 0] > 0.1
        assert np.all(left[m, 1] <= left[m, 0] * 3), "切向力远超法向力，通道定义可疑"

    def test_ch4_ch5_are_integer_uint16(self):
        """ch4 / ch5 是整数通道 —— 不可能是以 N 为单位的连续力分量

        这是否定 V2 声明「ch4=fy(N)」的最直接证据：真实力传感器不会输出
        只有 67 个离散取值的浮点数。
        """
        arr = _raw_channels("left").reshape(-1, 6)
        for ch in (4, 5):
            c = arr[:, ch]
            c = c[c != RAW_INVALID]
            assert np.allclose(c, np.round(c)), f"ch{ch} 不是整数"
            assert len(np.unique(c)) < 100, f"ch{ch} 唯一值太多，不像离散通道"

    def test_65535_only_in_ch4_ch5(self):
        """65535 只出现在 ch4 / ch5，ch0 / ch1 一次都没有

        V2 的 `if nf == INVALID_MARKER or tf == INVALID_MARKER` 查的是
        ch0 / ch1，所以那条分支在真实数据上永不触发 —— 是死代码。
        """
        for side in ("left", "right"):
            arr = _raw_channels(side).reshape(-1, 6)
            for ch in range(6):
                n = int((arr[:, ch] == RAW_INVALID).sum())
                if ch in (4, 5):
                    assert n > 0, f"{side} ch{ch} 应含 65535"
                else:
                    assert n == 0, f"{side} ch{ch} 不该出现 65535，实际 {n} 次"

    def test_ch2_not_radians(self):
        """ch2 范围 0~17.21，按弧度读是 986° —— 物理上不可能

        V2 声明 ch2 是 tangential_direction(rad)。若真是弧度，17.21 rad
        等于 986 度，方向角不可能超过 360 度。
        """
        arr = _raw_channels("left").reshape(-1, 6)
        c = arr[:, 2]
        assert c.max() < 20, c.max()
        assert np.degrees(c.max()) > 360, "若按弧度解释会超过 360 度"
        # 若按度解释则落在合理范围
        assert c.max() < 90, "按度解释应在 90 度内"

    def test_ch5_invalid_iff_ch1_zero(self):
        """ch5 == 65535 当且仅当 ch1 == 0 —— 说明 ch5 与切向通道同源

        V2 声明 ch5 是 contact_indicator。若真是接触指示，65535 应出现在
        无接触时，而实际是出现在「无切向力」时，且与 ch1 一一对应。
        """
        for side in ("left", "right"):
            arr = _raw_channels(side).reshape(-1, 6)
            ch1_zero = arr[:, 1] == 0.0
            ch5_invalid = arr[:, 5] == RAW_INVALID
            # 允许极少量边界误差（浮点 0 与阈值）
            agree = float((ch1_zero == ch5_invalid).mean())
            assert agree > 0.99, f"{side} 一致率仅 {agree:.3f}"

    def test_channel_spec_covers_six(self):
        """CHANNEL_SPEC 必须覆盖全部 6 个通道，且前两个是力"""
        assert len(CHANNEL_SPEC) == 6
        assert CHANNEL_SPEC[0][0] == "ch0_normal_force"
        assert CHANNEL_SPEC[0][1] == "N"
        assert CHANNEL_SPEC[1][0] == "ch1_tangential_force"
        assert CHANNEL_SPEC[1][1] == "N"
        for i in range(2, 6):
            assert CHANNEL_SPEC[i][1] == "1", "未定义通道的单位必须是 1（TL-9.5-6）"


# ────────────────────────────────────────────────────────────────
# 加载与 Schema 输出
# ────────────────────────────────────────────────────────────────


class TestRealEpisode:
    def test_load_runs(self, loaded):
        """V2 的 load() 从未跑通过（4 处 TypeError），这里锁住它真的能跑"""
        assert len(loaded.frames) == 2066 * 2 * 2

    def test_force_vector_always_null(self, loaded):
        """三维力向量必须全 null：ch3/ch4 语义不明，拼出来会输出 65535 N"""
        n = sum(1 for f in loaded.frames if f.schema_v2.force_vector is not None)
        assert n == 0

    def test_force_magnitude_never_null(self, loaded):
        """法向力无条件填：nf=0 是「测得零」，不是「测不到」

        V2 写成 `nf if contact else None`，把测得零当成了缺失，制造假缺失。
        """
        n = sum(1 for f in loaded.frames if f.schema_v2.force_magnitude is None)
        assert n == 0

    def test_zero_normal_force_is_measured_zero(self, loaded):
        """nf==0 的帧必须 contact=False 且 force_magnitude==0.0"""
        zero = [f for f in loaded.frames if f.schema_v2.force_magnitude == 0.0]
        assert len(zero) > 500, "该 episode 有大量无接触帧"
        for f in zero:
            assert f.schema_v2.force_magnitude == 0.0
            # 少数帧 nf=0 但 tf>0.01，此时 contact=True 是对的
            if f.schema_v2.contact is True:
                ss_tf = f.schema_v2.raw_sensor_values["raw_ch1_tangential_force"]
                assert ss_tf > 0.01

    def test_compliance_level_is_fixed(self, loaded):
        """等级不能逐帧变 —— 正本 §10.2 点名过 V2 的 `L3 if contact else L1`"""
        levels = {f.schema_v2.compliance_level for f in loaded.frames}
        assert levels == {"L2"}, levels
        assert loaded.frames[0].schema_v2.compliance_level == "L2"

    def test_all_frames_validate(self, loaded, adapter):
        caps = adapter.get_capabilities()
        for f in loaded.frames:
            ok, errs = f.schema_v2.validate(capabilities=caps)
            assert ok, errs

    def test_capabilities_consistent_with_frames(self, loaded, adapter):
        """声明 False 的维度，帧里必须全是 None（TL-7.1-3）"""
        caps = adapter.get_capabilities()
        for key, declared in caps.items():
            if declared is not False:
                continue
            if key == "confidence":
                continue
            n = sum(1 for f in loaded.frames
                    if getattr(f.schema_v2, key, None) is not None)
            assert n == 0, f"{key} 声明 False 但有 {n} 帧非 null"

    def test_force_vector_declared_false(self, adapter):
        """V2 声明 force_vector=True 并给了 [fx, fy, nf] —— 拼出来的向量"""
        assert adapter.get_capabilities()["force_vector"] is False

    def test_timestamp_starts_at_zero(self, loaded):
        """timestamp_s 转成相对秒，第一帧是 0"""
        assert loaded.frames[0].timestamp_s == 0.0
        assert all(f.timestamp_s >= 0 for f in loaded.frames)

    def test_episode_info_declares_undefined_channels(self, loaded):
        ep = loaded.episode_info
        assert ep["channels_confirmed"] == [
            "ch0_normal_force", "ch1_tangential_force",
        ]
        assert ep["channels_undefined"] == ["ch2", "ch3", "ch4", "ch5"]
        assert "raw" in ep["data_caveat"]


# ────────────────────────────────────────────────────────────────
# 未定义通道的落点
# ────────────────────────────────────────────────────────────────


class TestUndefinedChannels:
    def test_undefined_channels_go_to_sensor_specific(self, loaded):
        """TL-9.5-1 / TL-9.5-6：语义不明的量记进 sensor_specific，unit='1'"""
        f = loaded.frames[0]
        for ch in ("ch2_undefined", "ch3_undefined",
                   "ch4_raw_uint16", "ch5_raw_uint16"):
            assert ch in f.sensor_specific, ch
            e = f.sensor_specific[ch]
            assert e["unit"] == "1"
            assert e["valid"] in (True, False)
            assert "未定义" in e["definition"] or "uint16" in e["definition"]

    def test_structured_five_keys(self, loaded):
        """TL-9.5-2：结构化条目必须含 value/unit/definition/method_id/namespace"""
        f = loaded.frames[0]
        for ch in ("ch2_undefined", "ch3_undefined",
                   "ch4_raw_uint16", "ch5_raw_uint16"):
            e = f.sensor_specific[ch]
            for k in ("value", "unit", "definition", "method_id", "namespace"):
                assert k in e, f"{ch} 缺 {k}"

    def test_invalid_raw_becomes_null_value(self, loaded):
        """ch4/ch5 的 65535 不能当数值透传 —— value 置 None，原值另存"""
        bad = [f for f in loaded.frames
               if f.sensor_specific["ch5_raw_uint16"]["valid"] is False]
        assert len(bad) > 1000, "该 episode 大量帧无切向力"
        for f in bad[:50]:
            e = f.sensor_specific["ch5_raw_uint16"]
            assert e["value"] is None
            assert e["raw_value"] == RAW_INVALID

    def test_no_65535_leaks_into_core_fields(self, loaded):
        """65535 绝不能出现在任何核心字段里"""
        for f in loaded.frames:
            s = f.schema_v2
            for key in ("force_magnitude", "force_vector", "torque_vector",
                        "contact_centroid", "slip_velocity",
                        "object_deformation", "temperature"):
                v = getattr(s, key, None)
                if v is None:
                    continue
                vals = v if isinstance(v, (list, tuple)) else [v]
                assert RAW_INVALID not in vals, f"{key} 出现 65535: {v}"


# ────────────────────────────────────────────────────────────────
# 防御分支（实测不触发，但必须保留）
# ────────────────────────────────────────────────────────────────


class TestDefensiveBranch:
    def test_marker_alias_kept(self):
        """INVALID_MARKER 是 v0.23 起的公开常量名，不能删"""
        assert INVALID_MARKER == RAW_INVALID == 65535.0

    def test_invalid_marker_in_ch0_returns_none(self, adapter):
        """万一上游把 raw 通道错填进 ch0，不能把 65535 当牛顿输出"""
        s = adapter.extract_schema({
            "normal_force": INVALID_MARKER,
            "tangential_force": 1.0,
        })
        assert s.contact is None
        assert s.force_magnitude is None
        assert s.raw_sensor_values["invalid"] is True

    def test_normal_frame_unaffected(self, adapter):
        s = adapter.extract_schema({"normal_force": 3.5, "tangential_force": 1.0})
        assert s.contact is True
        assert s.force_magnitude == 3.5
        assert s.compliance_level == "L2"
