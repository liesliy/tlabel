# -*- coding: utf-8 -*-
"""LeRobot v3.0 读取层单元测试

fixture 来自真实数据集裁剪，不是手工编的：

- ``so101_mini``：``lerobot/so101_sim_blue_cube``（公开，无 gated）前 3 个 episode。
  用来覆盖**原生 LeRobot** 的字段命名（``names`` 里是电机名）。
- ``daimon_dex_mini``：``daimonrobotics/Daimon-Infinity``（gated，有授权）1 个 episode
  的前 20 帧 + 5 帧合成 FFV1 视频。用来覆盖**触觉数据集**的字段命名
  （``cam_left_hand_indexFinger_tactile``）与 16bit 无损编码。

所有断言来自 2026-12-08 实测。
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from tlabel.converters.lerobot_v3 import (
    FFV1_PIX_FMTS,
    VIDEO_EXTENSIONS,
    detect_codebase_version,
    is_v3,
    iter_ffv1_frames,
    probe_video,
    read_v3_frames,
    read_v3_meta,
    resolve_data_path,
    resolve_video_path,
    video_pix_fmt,
    video_shape,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "lerobot_v3"
SO101 = FIXTURES / "so101_mini"
DAIMON = FIXTURES / "daimon_dex_mini"

DAIMON_TACTILE_KEY = "observation.deformation.cam_left_hand_indexFinger_tactile"


pytestmark = pytest.mark.skipif(
    not (SO101 / "meta" / "info.json").exists(),
    reason="缺少 lerobot v3 fixture",
)


# ============================================================
# 版本探测
# ============================================================

def test_detect_version_so101():
    assert detect_codebase_version(SO101) == "v3.0"
    assert is_v3(SO101) is True


def test_detect_version_missing_meta(tmp_path):
    assert detect_codebase_version(tmp_path) is None
    assert is_v3(tmp_path) is False


def test_detect_version_v2_is_not_v3(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(
        json.dumps({"codebase_version": "v2.1"}), encoding="utf-8"
    )
    assert detect_codebase_version(tmp_path) == "v2.1"
    assert is_v3(tmp_path) is False


# ============================================================
# 元信息
# ============================================================

def test_meta_so101():
    meta = read_v3_meta(SO101)
    assert meta.codebase_version == "v3.0"
    assert meta.fps == 30.0
    assert meta.robot_type == "so_follower"
    assert len(meta.episodes) == 3
    assert meta.total_episodes == 3
    # 3 个 episode 的 length 之和等于总帧数
    assert sum(e.length for e in meta.episodes) == meta.total_frames


def test_meta_daimon():
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    assert meta.codebase_version == "v3.0"
    assert meta.robot_type == "tacexo_eye_hand"
    assert meta.fps == 20.0
    assert len(meta.episodes) == 1
    assert meta.episodes[0].length == 20


def test_episodes_are_sorted_by_index():
    meta = read_v3_meta(SO101)
    idx = [e.episode_index for e in meta.episodes]
    assert idx == sorted(idx)


def test_dataset_from_to_index_are_contiguous():
    """meta 的 dataset_from/to_index 必须首尾相接，不能有空洞或重叠。"""
    meta = read_v3_meta(SO101)
    expected = 0
    for ep in meta.episodes:
        assert ep.dataset_from_index == expected, f"ep{ep.episode_index} 起点有空洞"
        assert ep.dataset_to_index - ep.dataset_from_index == ep.length
        expected = ep.dataset_to_index


# ============================================================
# tasks.parquet 的两种布局
# ============================================================

def test_tasks_read_from_column_layout():
    """原生 LeRobot 的 tasks.parquet：``task`` 是普通列。"""
    meta = read_v3_meta(SO101)
    assert meta.tasks == {0: "Put the blue cube in the green box."}


def test_tasks_read_from_index_layout():
    """戴盟的 tasks.parquet：任务字符串在索引里，列只有 ``task_index``。

    只按列名找 ``task`` 会静默返回空字典，让所有帧的 task 变成 "unknown task"。
    """
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    assert meta.tasks == {0: "Fold_the_towels"}


def test_tasks_missing_returns_empty(tmp_path):
    meta_src = SO101
    dst = tmp_path / "no_tasks"
    shutil.copytree(meta_src, dst)
    (dst / "meta" / "tasks.parquet").unlink()
    meta = read_v3_meta(dst)
    assert meta.tasks == {}


# ============================================================
# feature_names：不能把 names 当物理量名
# ============================================================

def test_feature_names_returns_motor_names_not_physics():
    """原生 LeRobot 的 ``names`` 是电机名，不是 TLabel 的物理量名。

    这是 v2 converter 的核心 bug 来源：它读 ``feature_names``（TLabel 导出时
    才写的键），对原生数据集永远拿不到，于是所有字段静默为 None。
    """
    meta = read_v3_meta(SO101)
    names = meta.feature_names("observation.state")
    assert names == [
        "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
        "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
    ]
    # 关键断言：没有任何一个名字是 TLabel 的物理量名
    assert "contact" not in names
    assert "force_magnitude" not in names


def test_feature_names_missing_returns_empty():
    meta = read_v3_meta(SO101)
    assert meta.feature_names("不存在的字段") == []


def test_feature_names_falls_back_to_feature_names_key():
    """TLabel 自己导出的数据集用 ``feature_names``，应优先于 ``names``。"""
    meta = read_v3_meta(SO101)
    meta.features["synthetic"] = {
        "feature_names": ["contact", "force_magnitude"],
        "names": ["a", "b"],
    }
    assert meta.feature_names("synthetic") == ["contact", "force_magnitude"]


# ============================================================
# 视频字段识别
# ============================================================

def test_video_keys_so101():
    meta = read_v3_meta(SO101)
    keys = meta.video_keys()
    assert "observation.images.front" in keys
    # so101 是纯视觉数据集，没有触觉
    assert meta.tactile_video_keys() == []


def test_video_keys_daimon_18_channels():
    """戴盟 DataDex 有 6 指位 × 3 模态 = 18 路触觉视频。"""
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    tactile = meta.tactile_video_keys()
    assert len(tactile) == 18, f"期望 18 路，实得 {len(tactile)}：{tactile}"

    for finger in ("indexFinger", "middleFinger", "thumb"):
        for hand in ("left", "right"):
            for modality in ("deformation", "shear", "depth"):
                key = f"observation.{modality}.cam_{hand}_hand_{finger}_tactile"
                assert key in tactile, f"缺少 {key}"


def test_daimon_depth_dtype_is_not_depth_map():
    """戴盟的 ``dtype: depth`` 不是相机深度图（``is_depth_map: false``）。

    它只是单通道触觉场（``gray16le``）。按名字当深度图用会得到错误的空间尺度。
    """
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    key = "observation.depth.cam_left_hand_indexFinger_tactile"
    info = meta.features[key]["info"]
    assert info["video.is_depth_map"] is False
    assert info["video.pix_fmt"] == "gray16le"


# ============================================================
# 数据读取与双路边界校验
# ============================================================

def test_read_frames_each_episode_matches_length():
    meta = read_v3_meta(SO101)
    total = 0
    for ep in meta.episodes:
        df = read_v3_frames(SO101, ep.episode_index)
        assert len(df) == ep.length, f"ep{ep.episode_index} 长度不符"
        assert (df["episode_index"] == ep.episode_index).all()
        total += len(df)
    assert total == meta.total_frames


def test_read_frames_default_is_first_episode():
    meta = read_v3_meta(SO101)
    df = read_v3_frames(SO101)
    assert len(df) == meta.episodes[0].length


def test_read_frames_columns_projection():
    df = read_v3_frames(SO101, 0, columns=["timestamp", "frame_index"])
    assert list(df.columns) == ["timestamp", "frame_index"]


def test_read_frames_missing_column_raises():
    with pytest.raises(KeyError, match="缺少列"):
        read_v3_frames(SO101, 0, columns=["不存在的列"])


def test_read_frames_max_frames():
    df = read_v3_frames(SO101, 0, max_frames=5)
    assert len(df) == 5


def test_read_frames_unknown_episode_raises():
    with pytest.raises(KeyError, match="不存在"):
        read_v3_frames(SO101, 9999)


def test_boundary_mismatch_raises(tmp_path):
    """两路切分结果不一致时必须报错，不能静默取其一。

    构造方式：篡改 meta 里某个 episode 的 dataset_to_index，让它多覆盖一帧。
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    dst = tmp_path / "bad"
    shutil.copytree(SO101, dst)
    ep_file = dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    df = pq.read_table(str(ep_file)).to_pandas()
    df.loc[df.index[0], "dataset_to_index"] = int(df.loc[df.index[0], "dataset_to_index"]) + 1
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), str(ep_file))

    with pytest.raises(ValueError, match="边界校验失败"):
        read_v3_frames(dst, int(df.loc[df.index[0], "episode_index"]), verify_boundaries=True)


def test_boundary_check_can_be_disabled(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dst = tmp_path / "bad2"
    shutil.copytree(SO101, dst)
    ep_file = dst / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    df = pq.read_table(str(ep_file)).to_pandas()
    df.loc[df.index[0], "dataset_to_index"] = int(df.loc[df.index[0], "dataset_to_index"]) + 1
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), str(ep_file))

    # 关掉校验后不报错，按 episode_index 列切
    out = read_v3_frames(dst, int(df.loc[df.index[0], "episode_index"]), verify_boundaries=False)
    assert len(out) > 0


def test_missing_episodes_dir_raises(tmp_path):
    dst = tmp_path / "no_eps"
    shutil.copytree(SO101, dst)
    shutil.rmtree(dst / "meta" / "episodes")
    with pytest.raises(ValueError, match="meta/episodes"):
        read_v3_meta(dst)


def test_resolve_data_path():
    meta = read_v3_meta(SO101)
    p = resolve_data_path(meta, meta.episodes[0])
    assert p.exists()
    assert p.name == "file-000.parquet"


# ============================================================
# 视频路径：不信 info.json 的扩展名
# ============================================================

def test_video_extensions_order():
    """探测顺序里 .mp4 在前，但找不到会退到 .mov。"""
    assert VIDEO_EXTENSIONS[0] == ".mp4"
    assert ".mov" in VIDEO_EXTENSIONS


def test_resolve_video_path_uses_real_extension():
    """戴盟 info.json 的 ``video_path`` 模板写 ``.mp4``，磁盘上是 ``.mov``。

    按模板拼路径会得到不存在的文件；必须按实际扩展名探测。
    """
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    assert ".mp4" in (meta.video_path_template or ""), "fixture 应保留 .mp4 模板这个坑"

    p = resolve_video_path(meta, DAIMON_TACTILE_KEY, meta.episodes[0])
    assert p is not None
    assert p.exists()
    assert p.suffix == ".mov", f"应探测到 .mov，实得 {p.suffix}"


def test_resolve_video_path_missing_returns_none():
    meta = read_v3_meta(SO101)
    assert resolve_video_path(meta, "observation.images.front", meta.episodes[0]) is None


def test_video_pix_fmt_and_shape():
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    assert video_pix_fmt(meta, DAIMON_TACTILE_KEY) == "gbrp16le"
    assert video_shape(meta, DAIMON_TACTILE_KEY) == (240, 320)


# ============================================================
# FFV1 解码：位深必须保真
# ============================================================

@pytest.mark.skipif(not DAIMON.exists(), reason="缺少 daimon fixture")
def test_probe_ffv1():
    meta = read_v3_meta(DAIMON)
    p = resolve_video_path(meta, DAIMON_TACTILE_KEY, meta.episodes[0])
    info = probe_video(p)
    assert info["codec"] == "ffv1"
    assert info["pix_fmt"] == "gbrp16le"
    assert (info["width"], info["height"]) == (320, 240)
    assert info["nb_frames"] == 5


@pytest.mark.skipif(not DAIMON.exists(), reason="缺少 daimon fixture")
def test_ffv1_decode_preserves_uint16():
    """FFV1 解码必须拿到原始 uint16，不能被降到 uint8。

    实测背景基准 30000；cv2 解码会给出 117（30000/256），触觉形变信号
    （幅度 ±40，占满量程 0.06%）会完全埋在量化噪声里。
    """
    meta = read_v3_meta(DAIMON)
    p = resolve_video_path(meta, DAIMON_TACTILE_KEY, meta.episodes[0])
    frames = list(iter_ffv1_frames(p, "gbrp16le", 320, 240))
    assert len(frames) == 5
    f0 = frames[0]
    assert f0.dtype == np.uint16, f"位深被降：{f0.dtype}"
    assert f0.shape == (240, 320, 3)
    assert int(f0.min()) == 30000, "背景基准应保持 30000"
    # 8bit 解码会是 117 左右
    assert int(f0.min()) > 255, "值域被压到 8bit"


@pytest.mark.skipif(not DAIMON.exists(), reason="缺少 daimon fixture")
def test_ffv1_decode_max_frames():
    meta = read_v3_meta(DAIMON)
    p = resolve_video_path(meta, DAIMON_TACTILE_KEY, meta.episodes[0])
    assert len(list(iter_ffv1_frames(p, "gbrp16le", 320, 240, max_frames=2))) == 2


@pytest.mark.skipif(not DAIMON.exists(), reason="缺少 daimon fixture")
@pytest.mark.skipif(
    os.environ.get("TLABEL_TEST_FFMPEG_BACKEND") != "1",
    reason="ffmpeg 子进程后端在部分环境（磁盘 I/O 紧张、容器 /dev/shm 异常）会长时间阻塞，"
           "默认不跑；设 TLABEL_TEST_FFMPEG_BACKEND=1 启用",
)
def test_ffv1_decode_backends_agree():
    """PyAV 与 ffmpeg 两个后端解出的像素必须逐值相等。

    注意：ffmpeg 子进程后端在本次开发环境（cloud-one pc）实测**不可用**——
    同一个 148 MB / 3265 帧的 FFV1 文件，PyAV 进程内解码 10.3 秒读完，
    ffmpeg 子进程超过 180 秒仍未结束。因此默认走 PyAV，本测试默认跳过。
    """
    meta = read_v3_meta(DAIMON)
    p = resolve_video_path(meta, DAIMON_TACTILE_KEY, meta.episodes[0])
    try:
        a = list(iter_ffv1_frames(p, "gbrp16le", 320, 240, backend="pyav"))
        b = list(iter_ffv1_frames(p, "gbrp16le", 320, 240, backend="ffmpeg"))
    except (ImportError, FileNotFoundError) as exc:
        pytest.skip(f"后端不可用：{exc}")
    if not b:
        pytest.skip("ffmpeg 后端未产出帧")
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        assert np.array_equal(x, y), f"第 {i} 帧两后端不一致"


def test_ffv1_unknown_pix_fmt_raises():
    if not DAIMON.exists():
        pytest.skip("缺少 daimon fixture")
    meta = read_v3_meta(DAIMON)
    p = resolve_video_path(meta, DAIMON_TACTILE_KEY, meta.episodes[0])
    with pytest.raises(ValueError, match="不支持的 pix_fmt"):
        list(iter_ffv1_frames(p, "yuv420p", 320, 240))


def test_ffv1_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(iter_ffv1_frames(tmp_path / "nope.mov", "gbrp16le", 320, 240))


def test_supported_pix_fmts():
    assert "gbrp16le" in FFV1_PIX_FMTS
    assert "gray16le" in FFV1_PIX_FMTS
    assert FFV1_PIX_FMTS["gbrp16le"] == 6   # 3 平面 × 2 字节
    assert FFV1_PIX_FMTS["gray16le"] == 2   # 1 平面 × 2 字节
