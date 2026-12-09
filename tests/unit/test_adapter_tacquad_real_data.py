"""TacQuad 真实数据回归测试

为什么单独一个文件：合成数据测不出「目录结构 / CSV 列数 / 子集归属」这类
只有真文件才能照出来的问题。本文件用本地真实小样跑，样本不存在时整体
skip，CI 不受影响。

样本怎么来的（2026-12-03，只下需要的字节，没下 63GB 整包）：

    export HF_ENDPOINT=https://hf-mirror.com      # hf.co 直连不通
    # 1. 拉 central directory（40MB，在 tacquad.zip.007 里）
    # 2. 用 Range 抽 3 个顶层 CSV：contact_fine / contact_indoor / contact_outdoor
    # 3. 用 Range 抽 6 张 png 验证分辨率
    # 4. 组两个最小可跑目录：tacquad_sample（indoor）、tacquad_fine_sample（fine）
    # 详见 .samples/tacquad/zip_range.py

真实数据的硬事实（本文件断言的依据）：

    contact_fine.csv      30 items   17,524 帧  ← README 的 fine-grained
    contact_indoor.csv   101 items   36,492 帧  ┐
    contact_outdoor.csv   50 items   18,590 帧  ┘ 合计 55,082 帧 ← README 的 coarse
    总计 72,606 帧，与 README 和 adapter docstring 一致

    GelSight Mini 宽240x高320 RGB / DIGIT 宽640x高480 RGB / DuraGel 宽640x高480
    CSV 是 8 列，第 8 列是自然语言触觉描述
    data_indoor/plastic_bottle 没有 duragel 目录，CSV 里写 0,-1
"""

import csv
import os
from pathlib import Path

import pytest

SAMPLE = Path(__file__).resolve().parents[2] / ".samples" / "tacquad"
INDOOR_ROOT = SAMPLE / "tacquad_sample"
FINE_ROOT = SAMPLE / "tacquad_fine_sample"

pytestmark = pytest.mark.skipif(
    not (SAMPLE / "contact_indoor.csv").exists()
    or not (INDOOR_ROOT / "contact_indoor.csv").exists(),
    reason="需要本地 TacQuad 真实数据小样（见本文件 docstring 的下载步骤）",
)


def _count_frames(csv_path):
    """按 CSV 的 start/end 数总帧数（闭区间）"""
    total = 0
    items = 0
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.reader(f):
            items += 1
            for s, e in [(1, 2), (3, 4), (5, 6)]:
                total += int(row[e]) - int(row[s]) + 1
    return items, total


class TestRealSubsetCounts:
    """三个子集的 item 数和帧数 —— 必须对上 README 的 17,524 / 55,082。"""

    def test_fine_matches_readme(self):
        items, frames = _count_frames(SAMPLE / "contact_fine.csv")
        assert items == 30
        # README: "17,524 contact frames from 25 objects"
        assert frames == 17524, f"fine 帧数应为 17,524，实测 {frames}"

    def test_coarse_subsets_sum_to_readme(self):
        i_items, i_frames = _count_frames(SAMPLE / "contact_indoor.csv")
        o_items, o_frames = _count_frames(SAMPLE / "contact_outdoor.csv")
        assert (i_items, o_items) == (101, 50)
        assert (i_frames, o_frames) == (36492, 18590)
        # README: "55,082 contact frames from 99 objects"
        assert i_frames + o_frames == 55082, (
            f"coarse 合计应为 55,082，实测 {i_frames + o_frames}"
        )

    def test_total_matches_docstring(self):
        _, f = _count_frames(SAMPLE / "contact_fine.csv")
        _, i = _count_frames(SAMPLE / "contact_indoor.csv")
        _, o = _count_frames(SAMPLE / "contact_outdoor.csv")
        assert f + i + o == 72606, "总数应为 docstring 写的 72,606"

    def test_csv_has_eight_columns(self):
        """CSV 是 8 列（第 8 列文本描述），不是旧 docstring 写的 7 列。"""
        for name in ("contact_fine.csv", "contact_indoor.csv",
                     "contact_outdoor.csv"):
            with open(SAMPLE / name, encoding="utf-8") as fh:
                widths = {len(r) for r in csv.reader(fh)}
            assert widths == {8}, f"{name} 列数应为 8，实测 {widths}"


class TestFineSubsetLoads:
    """fine 子集 —— 旧实现完全没读，漏掉 24% 的数据。"""

    def test_fine_subset_produces_frames(self):
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(FINE_ROOT), sensor="gelsight", subset="fine"
        )
        assert len(d.frames) > 0
        assert all(f.sensor_specific["subset"] == "fine" for f in d.frames)

    def test_text_description_survives(self):
        """CSV 第 8 列必须保留 —— TacQuad 的核心卖点之一是自带文本描述。"""
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(FINE_ROOT), sensor="gelsight", subset="fine"
        )
        td = d.frames[0].sensor_specific.get("text_description")
        assert td, "text_description 不能为空"
        # 真实样本是 banana 的描述
        assert "banana" in td.lower() or "synthetic" in td.lower()

    def test_both_still_means_coarse_only(self):
        """both 保持旧语义（indoor+outdoor），不能被 fine 悄悄改变。"""
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(INDOOR_ROOT), sensor="gelsight", subset="both"
        )
        subsets = {f.sensor_specific["subset"] for f in d.frames}
        assert "fine" not in subsets, "both 不应包含 fine"


class TestRealCentroidIsNull:
    """坐标系：归一化坐标不能进单位是 mm 的字段（TL-5.2-7）。"""

    def test_centroid_is_none(self):
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(INDOOR_ROOT), sensor="gelsight", subset="indoor"
        )
        assert all(f.schema_v2.contact_centroid is None for f in d.frames)

    def test_normalized_coords_in_raw(self):
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(INDOOR_ROOT), sensor="gelsight", subset="indoor"
        )
        for f in d.frames:
            norm = f.schema_v2.raw_sensor_values.get(
                "contact_centroid_normalized")
            assert norm is not None and len(norm) == 2
            assert all(0.0 <= v <= 1.0 for v in norm)

    def test_unit_note_is_explicit(self):
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(INDOOR_ROOT), sensor="gelsight", subset="indoor"
        )
        note = d.frames[0].schema_v2.raw_sensor_values.get(
            "contact_centroid_normalized_note", "")
        assert "not mm" in note.lower(), (
            "单位说明必须写明不是毫米，否则下游会把 0.51 读成毫米"
        )


class TestRealImageShapes:
    """真实分辨率 —— GelSight Mini 240x320，DIGIT/DuraGel 640x480。"""

    def test_gelsight_mini_is_240x320(self):
        from PIL import Image

        p = INDOOR_ROOT / "data_indoor/plastic_bottle/gelsight/17.png"
        if not p.exists():
            pytest.skip("缺 17.png")
        # PIL size 是 (width, height)，实测宽 240、高 320（竖图）
        assert Image.open(p).size == (240, 320)

    def test_digit_is_640x480(self):
        from PIL import Image

        p = FINE_ROOT / "data_fine/banana/digit/38.png"
        if not p.exists():
            pytest.skip("缺 digit 样本")
        assert Image.open(p).size == (640, 480)

    def test_duragel_is_640x480(self):
        from PIL import Image

        p = FINE_ROOT / "data_fine/banana/duragel/36.png"
        if not p.exists():
            pytest.skip("缺 duragel 样本")
        assert Image.open(p).size == (640, 480)


class TestRealDatasetInfo:
    """episode_info 里的数字必须是实测值，不能是抄错的 README 摘要。"""

    def test_counts_are_measured(self):
        from tlabel.adapters.tacquad import TacQuadAdapter

        d = TacQuadAdapter().load(
            str(INDOOR_ROOT), sensor="gelsight", subset="indoor"
        )
        info = d.episode_info["dataset_info"]
        assert info["fine_frames"] == 17524
        assert info["coarse_total_frames"] == 55082
        assert info["coarse_indoor_frames"] + info["coarse_outdoor_frames"] == 55082
        assert info["total_frames"] == 72606
