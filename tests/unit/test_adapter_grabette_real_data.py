"""Grabette 真实数据回归（需要本地下载的公开数据集小样）。

为什么单独一个文件
------------------
`tests/test_adapter_grabette.py` 用合成数据测代码路径，跑得快、CI 上一定能跑。
但它测不出「真实文件的字段名和维度到底对不对」—— 合成数据是我按文档造的，
文档没写的东西我造的也不会有。

这个文件用 HuggingFace 上真实下载的
`CarolinePascal/grabette-tactile-full-synced` 验证。文件不在时整体 skip，
CI 不受影响；本地验证时先跑：

    HF_ENDPOINT=https://hf-mirror.com python -c "
    from huggingface_hub import hf_hub_download
    hf_hub_download('CarolinePascal/grabette-tactile-full-synced',
                    'data/chunk-000/file-000.parquet',
                    repo_type='dataset', local_dir='.samples/grabette')"

这组断言锁的是 2026-12-03 用真实数据发现的东西，合成数据永远发现不了：

  1. 真实 parquet 是 19,353 行 / 48 episodes，`load()` 默认只读第一个
     episode（330 帧）—— 这是设计行为，不是丢数据，但必须被记录。
  2. `contact_centroid` 在真实数据里**有值**（归一化坐标），但 V3 要 mm。
     taxel 物理间距未公开 → 必须置 None（TL-5.2-7）。
  3. 归一化坐标不能丢，留在 raw_sensor_values / sensor_specific。
  4. 61.8% 的帧全零，这些是真零（连续采集，这一帧没压力），不能抹成 None。
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("GRABETTE_SAMPLE")
    and not Path(".samples/grabette/data/chunk-000/file-000.parquet").exists(),
    reason="需要本地 grabette 真实数据小样（见本文件 docstring 的下载命令）",
)

PARQUET = Path(
    os.environ.get(
        "GRABETTE_SAMPLE", ".samples/grabette/data/chunk-000/file-000.parquet"
    )
)


@pytest.fixture(scope="module")
def adapter():
    from tlabel.adapters.grabette import GrabetteAdapter

    return GrabetteAdapter()


@pytest.fixture(scope="module")
def first_episode(adapter):
    return adapter.load(str(PARQUET), episode_index=0)


class TestRealFileShape:
    def test_default_load_reads_one_episode(self, first_episode):
        """默认只读第一个 episode —— 330 帧，不是 19,353。

        这个行为容易让人以为「丢数据了」。真实文件第一次跑时我就这么怀疑过。
        """
        assert len(first_episode.frames) == 330

    def test_all_episodes_sum_to_declared_total(self, adapter):
        """48 个 episode 累加必须等于 info.json 的 total_frames。

        一帧不差才说明按 episode 分段读没有错位 —— 这是唯一能验证
        episode_index 过滤逻辑对不对的办法。
        """
        total = sum(
            len(adapter.load(str(PARQUET), episode_index=ep).frames)
            for ep in range(48)
        )
        assert total == 19353

    def test_taxel_grid_shapes_match_declaration(self, first_episode):
        """6×6 和 4×8 的 int16 网格，形状必须和 info.json 一致。"""
        ss = first_episode.frames[100].sensor_specific
        assert len(ss["raw_grid_1"]) == 6
        assert len(ss["raw_grid_1"][0]) == 6
        assert len(ss["raw_grid_2"]) == 4
        assert len(ss["raw_grid_2"][0]) == 8


class TestRealCentroidIsNull:
    """TL-5.2-2 / TL-5.2-3 / TL-5.2-7 在真实数据上的落地。"""

    def test_no_frame_emits_centroid(self, adapter):
        """有接触也不填 —— 归一化坐标进不了单位是 mm 的字段。"""
        d = adapter.load(str(PARQUET), episode_index=0)
        assert all(f.schema_v2.contact_centroid is None for f in d.frames)

    def test_no_frame_emits_slip_velocity(self, adapter):
        """TL-5.7-1 要求 mm/s，换算不了就 null。"""
        d = adapter.load(str(PARQUET), episode_index=0)
        assert all(f.schema_v2.slip_velocity is None for f in d.frames)

    def test_normalized_coords_survive(self, first_episode):
        """归一化坐标必须还在 —— 丢了才是真的功能倒退。

        真实数据里 episode 0 的第 84 帧起进入接触，质心是归一化值。
        """
        f = first_episode.frames[100]
        assert f.schema_v2.contact is True
        norm = f.schema_v2.raw_sensor_values["contact_centroid_normalized"]
        assert len(norm) == 2
        assert all(0.0 <= v <= 1.0 for v in norm)
        # sensor_specific 里也要有一份（TL-5.2-7 明文允许保留在这里）
        assert f.sensor_specific["contact_centroid_normalized"] == norm

    def test_unit_note_is_explicit(self, first_episode):
        """单位说明必须写明 —— 否则下游把 0.2682 读成 0.27 毫米。"""
        rv = first_episode.frames[100].schema_v2.raw_sensor_values
        assert "NOT millimetres" in rv["contact_centroid_normalized_note"]


class TestRealZeroStaysZero:
    def test_untouched_frame_is_false_not_none(self, first_episode):
        """第一帧没接触：contact=False（测到没有），不是 None（测不到）。"""
        s = first_episode.frames[0].schema_v2
        assert s.contact is False
        assert s.raw_sensor_values["pressure_integral"] == 0.0

    def test_majority_of_frames_are_true_zero(self, adapter):
        """61.8% 的帧全零，这些是真零。

        抹成 None 就等于把六成数据的「这一帧没接触」说成「不知道」。
        """
        d = adapter.load(str(PARQUET), episode_index=0)
        zero = sum(
            1 for f in d.frames if f.schema_v2.raw_sensor_values["pressure_integral"] == 0.0
        )
        assert zero / len(d.frames) > 0.5, "episode 0 应有超过一半的全零帧"


class TestRealPhaseVocabulary:
    def test_phases_outside_v2_closed_set_exist(self, adapter):
        """真实数据里有 V2 闭集装不下的相位标签。

        这是阶段 3 把 `manipulation_phase` 从 False 回滚为 True 的实证依据：
        这些标签在 V3 开放词表里合法，降成 False 会丢掉四成数据的相位。
        """
        seen = set()
        for ep in range(5):
            d = adapter.load(str(PARQUET), episode_index=ep)
            seen.update(f.manipulation_phase for f in d.frames)
        v2_closed = {"pre_contact", "approach", "grasp", "lift", "hold", "place"}
        outside = seen - v2_closed - {"idle"}
        assert outside, "真实数据里应当存在 V2 闭集外的相位标签"
