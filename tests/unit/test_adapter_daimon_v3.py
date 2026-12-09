# -*- coding: utf-8 -*-
"""戴盟适配器（v3 结构）单元测试

背景：``tlabel/adapters/daimon_dataset.py`` 是全仓库最大的适配器（1600+ 行），
在本次改动前**零单元测试**。这里立第一层回归网，锁住三件事：

1. 视频键名解析能把 DM-DataClaw 与 DM-DataDex 两种命名都拆出实例。
2. 触觉信号保留 16bit 编码量纲，不做逐帧自适应归一化。
3. ``object_deformation`` / ``raw_sensor_values`` 不会被静默填上假值。

fixture 来自 ``daimonrobotics/Daimon-Infinity``（gated，有授权）的 1 个
episode 前 20 帧，配 5 帧合成 FFV1 视频。合成视频的像素是**构造**的，
只用于验证解码与信号链路，不代表真实触觉分布。
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "lerobot_v3" / "daimon_dex_mini"
# 六指位：同一份 meta 声明，补了 6 路 deformation 视频。用来验证 TL-9.6 多实例。
FIXTURE6 = Path(__file__).resolve().parent.parent / "fixtures" / "lerobot_v3" / "daimon_dex6_mini"
TACTILE_KEY = "observation.deformation.cam_left_hand_indexFinger_tactile"

pytestmark = pytest.mark.skipif(
    not (FIXTURE / "meta" / "info.json").exists(),
    reason="缺少 daimon_dex_mini fixture",
)


# ============================================================
# 视频键名解析
# ============================================================

@pytest.mark.parametrize("key,expected", [
    # DM-DataDex（外骨骼六指）
    ("observation.deformation.cam_left_hand_indexFinger_tactile",
     ("deformation", "cam_left_hand_indexFinger")),
    ("observation.shear.cam_right_hand_thumb_tactile",
     ("shear", "cam_right_hand_thumb")),
    ("observation.depth.cam_left_hand_middleFinger_tactile",
     ("depth", "cam_left_hand_middleFinger")),
    # depth 不带 _tactile 后缀 = 第三人称深度相机，不是触觉指位。
    # 真实数据（DataDex tacexo_Fold_the_towels_pc_0206_110646）的 22 路视频里
    # 同时有 observation.depth.cam_third_view 和六路 *_tactile，只看模态名
    # 会凭空多出一个没有触觉数据的实例。
    ("observation.depth.cam_third_view", ("cam", "cam_third_view")),
    # DM-DataClaw（夹爪）
    ("observation.deformation.gripperrighttactile",
     ("deformation", "gripperright")),
    ("observation.deformation.gripper", ("deformation", "gripper")),
    # 普通相机
    ("observation.images.cam_right", ("cam", "cam_right")),
    ("observation.images.cam_headset.left_frame", ("cam", "cam_headset.left_frame")),
    # RGB 触觉
    ("observation.images.gripper_tactile", ("rgb_tactile", "gripper")),
])
def test_parse_video_key(key, expected):
    from tlabel.adapters.daimon_dataset import _parse_video_key
    assert _parse_video_key(key) == expected


@pytest.mark.parametrize("key", [
    "observation.state",
    "observation.something.else",
    "no_dot_at_all",
    "",
])
def test_parse_video_key_rejects_non_video(key):
    from tlabel.adapters.daimon_dataset import _parse_video_key
    assert _parse_video_key(key) == (None, None)


def test_six_fingers_are_distinct_instances():
    """六个指位必须拆成六个实例，不能被压成同一个 key。"""
    from tlabel.adapters.daimon_dataset import _parse_video_key

    sensors = set()
    for side in ("left", "right"):
        for finger in ("indexFinger", "middleFinger", "thumb"):
            for modality in ("deformation", "shear", "depth"):
                key = f"observation.{modality}.cam_{side}_hand_{finger}_tactile"
                vtype, instance = _parse_video_key(key)
                assert vtype == modality
                sensors.add(instance)
    assert len(sensors) == 6


# ============================================================
# 视频发现
# ============================================================

def test_discover_tactile_videos_groups_by_instance():
    from tlabel.adapters.daimon_dataset import _discover_tactile_videos

    grouped = _discover_tactile_videos(FIXTURE, episode_index=0)
    assert grouped, "fixture 里应当至少有一路触觉视频"
    for instance_id, by_type in grouped.items():
        assert isinstance(instance_id, str)
        assert "deformation" in by_type
        assert by_type["deformation"].exists()


def test_discover_tactile_videos_unknown_episode_returns_empty():
    from tlabel.adapters.daimon_dataset import _discover_tactile_videos
    assert _discover_tactile_videos(FIXTURE, episode_index=9999) == {}


def test_discover_tactile_videos_no_meta_returns_empty(tmp_path):
    from tlabel.adapters.daimon_dataset import _discover_tactile_videos
    assert _discover_tactile_videos(tmp_path, episode_index=0) == {}


def test_flat_find_prefers_instance_with_deformation():
    from tlabel.adapters.daimon_dataset import _find_tactile_videos

    parquet = FIXTURE / "data" / "chunk-000" / "file-000.parquet"
    flat = _find_tactile_videos(parquet, 0)
    assert "deformation" in flat
    assert flat["deformation"].exists()


# ============================================================
# 信号转换：保留编码级，不做逐帧自适应归一化
# ============================================================

def test_to_signal_removes_baseline_but_keeps_scale():
    from tlabel.adapters.daimon_dataset import _to_signal

    frame = np.full((4, 4, 3), 30000, dtype=np.uint16)
    frame[0, 0, 0] = 30122  # 比基线高 122
    frame[1, 1, 1] = 29949  # 比基线低 51

    out = _to_signal(frame, "gbrp16le")
    assert out.dtype == np.float32
    assert out.shape == (4, 4, 3)
    # 1.0 == 1 个编码级，不是 0-1 归一化
    assert out[0, 0, 0] == pytest.approx(122.0, abs=1.0)
    assert out[1, 1, 1] == pytest.approx(51.0, abs=1.0)
    # 背景被压到 0
    assert out[3, 3, 2] == pytest.approx(0.0, abs=1.0)


def test_to_signal_does_not_rescale_per_frame():
    """两帧幅度差 10 倍时，输出也必须差 10 倍——逐帧归一化会让它们相等。"""
    from tlabel.adapters.daimon_dataset import _to_signal

    small = np.full((8, 8, 3), 30000, dtype=np.uint16)
    small[0, 0, 0] = 30010

    big = np.full((8, 8, 3), 30000, dtype=np.uint16)
    big[0, 0, 0] = 30100

    s = _to_signal(small, "gbrp16le")
    b = _to_signal(big, "gbrp16le")
    assert b.max() / s.max() == pytest.approx(10.0, rel=1e-3)


def test_to_signal_gray_expands_to_three_channels():
    from tlabel.adapters.daimon_dataset import _to_signal

    frame = np.full((4, 4), 100, dtype=np.uint16)
    frame[0, 0] = 124
    out = _to_signal(frame, "gray16le")
    assert out.shape == (4, 4, 3)
    # 三通道值相同，不引入额外信息
    assert np.allclose(out[:, :, 0], out[:, :, 1])
    assert np.allclose(out[:, :, 1], out[:, :, 2])


# ============================================================
# 特征计算
# ============================================================

def test_contact_uses_fixed_noise_gate():
    """无信号帧判无接触，超 5σ 判有接触，门限不随帧变。"""
    from tlabel.adapters.daimon_dataset import (
        TACTILE_NOISE_GATE,
        _compute_tactile_features_from_video,
    )

    quiet = np.zeros((10, 10, 3), dtype=np.float32)
    quiet[:, :, :] = 1.0  # 1 级 < 15.2 门限
    r = _compute_tactile_features_from_video(quiet, None)
    assert r["contact"] == 0.0

    loud = np.zeros((10, 10, 3), dtype=np.float32)
    loud[0, 0, :] = TACTILE_NOISE_GATE + 5.0
    r = _compute_tactile_features_from_video(loud, None)
    assert r["contact"] == 1.0
    assert r["contact_area"] == pytest.approx(1.0 / 100.0)


def test_features_are_encoded_levels_not_normalized():
    """RMS 是编码级，不是 0-1。"""
    from tlabel.adapters.daimon_dataset import _compute_tactile_features_from_video

    frame = np.full((10, 10, 3), 40.0, dtype=np.float32)
    r = _compute_tactile_features_from_video(frame, None)
    assert r["deformation_magnitude"] == pytest.approx(40.0, rel=1e-6)
    assert r["normal_field_magnitude"] == pytest.approx(40.0 * np.sqrt(3), rel=1e-6)


def test_features_handle_none():
    from tlabel.adapters.daimon_dataset import _compute_tactile_features_from_video
    r = _compute_tactile_features_from_video(None, None)
    assert r["contact"] == 0.0
    assert r["deformation_magnitude"] == 0.0


def test_optical_flow_is_not_always_zero():
    """固定增益要能让真实量级的信号进入 8bit，光流不能恒为 0。"""
    pytest.importorskip("cv2")
    from tlabel.adapters.daimon_dataset import _compute_optical_flow_from_tactile

    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w]
    prev = np.zeros((h, w, 3), dtype=np.float32)
    prev[((yy - 20) ** 2 + (xx - 20) ** 2) < 100] = 60.0

    curr = np.zeros((h, w, 3), dtype=np.float32)
    curr[((yy - 26) ** 2 + (xx - 26) ** 2) < 100] = 60.0

    mag, _ = _compute_optical_flow_from_tactile(prev, curr)
    assert mag > 0.0


# ============================================================
# 端到端：load() 在 fixture 上的产出
# ============================================================

@pytest.fixture(scope="module")
def loaded():
    from tlabel.adapters.daimon_dataset import DaimonAdapter
    adapter = DaimonAdapter()
    return adapter.load(str(FIXTURE))


def test_load_produces_frames(loaded):
    assert len(loaded.frames) > 0


def test_load_reads_task_from_index_layout(loaded):
    """戴盟 tasks.parquet 的任务字符串在索引里，不能读成 unknown task。"""
    assert loaded.episode_info["task"] != "unknown task"
    assert loaded.episode_info["task"]


def test_load_does_not_fake_object_deformation(loaded):
    """图像 RMS 不是毫米。object_deformation 必须恒 None。"""
    for f in loaded.frames:
        assert f.schema_v2.object_deformation is None


def test_load_does_not_fake_raw_sensor_values(loaded):
    """原始读数是一段视频，不是标量字典，不能塞派生值进去。"""
    for f in loaded.frames:
        assert f.schema_v2.raw_sensor_values is None


def test_load_does_not_fake_force(loaded):
    for f in loaded.frames:
        assert f.schema_v2.force_magnitude is None
        assert f.schema_v2.force_vector is None


def test_deformation_rms_is_structured_five_keys(loaded):
    """TL-9.5-2：结构化条目必须有 value/unit/definition/method_id/namespace。"""
    seen = 0
    for f in loaded.frames:
        ss = f.sensor_specific or {}
        entry = ss.get("deformation_image_rms")
        if entry is None:
            continue
        seen += 1
        assert set(entry) == {"value", "unit", "definition", "method_id", "namespace"}
        assert entry["unit"] == "1"
        assert "编码级" in entry["definition"]
        assert entry["value"] >= 0.0
    assert seen > 0, "fixture 有 deformation 视频，应当至少一帧带 RMS"


def test_slip_velocity_entry_is_structured(loaded):
    for f in loaded.frames:
        entry = (f.sensor_specific or {}).get("slip_velocity_pixel_per_frame")
        if entry is None:
            continue
        assert isinstance(entry, dict)
        assert set(entry) == {"value", "unit", "definition", "method_id", "namespace"}
        assert entry["unit"] == "1"
        assert "pixel/frame" in entry["definition"]


def test_sensor_specific_has_no_bare_unit_suffix_keys(loaded):
    """旧实现用 `xxx` + `xxx_unit` 两个裸键，不符合 TL-9.5-2 结构化要求。"""
    for f in loaded.frames:
        for key in (f.sensor_specific or {}):
            assert not key.endswith("_unit"), f"发现裸单位键：{key}"


def test_capabilities_match_frame_content(loaded):
    """capabilities 说 False 的字段，帧里不能有值。"""
    caps = loaded.capabilities
    assert caps["object_deformation"] is False
    assert caps["force_magnitude"] is False
    assert caps["force_vector"] is False
    assert caps["slip_velocity"] is False
    for f in loaded.frames:
        if not caps["object_deformation"]:
            assert f.schema_v2.object_deformation is None
        if not caps["slip_velocity"]:
            assert f.schema_v2.slip_velocity is None


def test_video_was_actually_decoded(loaded):
    """fixture 带 5 帧 FFV1 视频，解码链路要真跑通。"""
    layout = loaded.sensor_info["layout"]
    assert layout["video_available"] is True
    assert layout["video_type"] == "deformation_ffv1"


# ============================================================
# 多实例（TL-9.6）：DataDex 六指位
# ============================================================
# 为什么单独造一份 fixture 而不是复用 daimon_dex_mini：单实例和多实例走的是
# 两条完全独立的帧循环（_iter_load / _iter_load_multi）。单实例那份只有一路
# 视频，改它会让「单实例路径不破」这条回归失去基准。


@pytest.fixture(scope="module")
def loaded_multi():
    from tlabel.adapters.daimon_dataset import DaimonAdapter

    return DaimonAdapter().load(str(FIXTURE6))


def test_six_instances_are_discovered():
    """6 个指位必须被识别成 6 个不同实例，不能压成 1 路。"""
    from tlabel.adapters.daimon_dataset import _discover_tactile_videos

    grouped = _discover_tactile_videos(FIXTURE6, 0)
    assert len(grouped) == 6
    assert all("deformation" in v for v in grouped.values())


def test_multi_produces_frames_per_instance(loaded_multi):
    """每帧配 6 路视频 → 产出 6 条帧序列，条数 = 原始帧数 × 6。"""
    iids = {f.instance_id for f in loaded_multi.frames}
    assert len(iids) == 6
    # fixture 是 20 帧 × 6 实例
    assert len(loaded_multi.frames) == 120
    for iid in iids:
        n = sum(1 for f in loaded_multi.frames if f.instance_id == iid)
        assert n == 20, f"{iid} 只有 {n} 帧"


def test_multi_declares_instances(loaded_multi):
    """TL-9.6-1：多实例数据集必须声明 instances，每条带 instance_id + sensor_id。"""
    assert len(loaded_multi.instances) == 6
    for inst in loaded_multi.instances:
        assert inst["instance_id"]
        assert inst["sensor_id"]
        assert isinstance(inst.get("capabilities"), dict)


def test_multi_instances_are_independent(loaded_multi):
    """不同指位的触觉信号必须互不相同——共用一路数据就是覆盖 bug。

    fixture 里每个指位的接触斑块半径和幅度按序号递增，所以 RMS 必须随
    指位单调上升。这条断言挡的是「六路全读了同一段视频」。
    """
    per = {}
    for f in loaded_multi.frames:
        rms = (f.sensor_specific.get("deformation_image_rms") or {}).get("value")
        if rms is not None:
            per.setdefault(f.instance_id, []).append(rms)
    assert len(per) == 6
    peaks = [max(v) for _, v in sorted(per.items())]
    assert peaks == sorted(peaks), f"六路信号幅度没有随指位递增：{peaks}"
    assert len(set(round(p, 3) for p in peaks)) == 6, "六路信号出现了相同的峰值"


def test_multi_shares_phase_across_instances(loaded_multi):
    """阶段状态机是全局的：同一时刻六个指位必须是同一个 phase。

    observation.state 在数据集里是一条 114 维向量，不按指位拆分，所以
    接触/滑移的阶段判断只能整体推进。按指位各跑一个 tracker 会让同一时刻
    出现六个互相矛盾的阶段标签。
    """
    by_ts = {}
    for f in loaded_multi.frames:
        by_ts.setdefault(f.timestamp_s, set()).add(f.manipulation_phase)
    for ts, phases in by_ts.items():
        assert len(phases) == 1, f"t={ts} 出现多个 phase：{phases}"


def test_single_instance_has_no_instance_id(loaded):
    """TL-9.6-2：单传感器数据集不写 instance_id，也不写 instances。

    凭空补一个 "default" 会让单传感器数据变成「一个未声明的实例」，
    校验器会报 INSTANCE_NOT_DECLARED。
    """
    assert all(f.instance_id is None for f in loaded.frames)
    assert not loaded.instances


def test_multi_serializes_instances(loaded_multi):
    """序列化后数据集级有 instances，每帧有 instance_id。"""
    from tlabel.v3.serialize import from_tlabel_data

    r = from_tlabel_data(loaded_multi)
    ds, _ = r if isinstance(r, tuple) else (r, [])
    assert len(ds["instances"]) == 6
    assert all("instance_id" in f for f in ds["frames"])


def test_multi_roundtrip_keeps_instance_identity(loaded_multi):
    """反序列化必须还原实例归属，否则六指数据读回来是一串无身份的时间序列。"""
    from tlabel.v3.deserialize import to_tlabel_data
    from tlabel.v3.serialize import from_tlabel_data

    r = from_tlabel_data(loaded_multi)
    ds, _ = r if isinstance(r, tuple) else (r, [])
    back = to_tlabel_data(ds)
    assert len(back.instances) == 6
    assert sorted({f.instance_id for f in back.frames}) == sorted(
        {f.instance_id for f in loaded_multi.frames}
    )


def test_multi_passes_extended_validation(loaded_multi):
    """六实例数据要能干净地过 Extended 校验。

    这条锁三件事：
    1. instances 声明与帧级 instance_id 一致（TL-9.6-1）
    2. sensor_specific 全部结构化（TL-9.5-3）——不能把 instance_id 这种
       已经升格成帧级字段的东西再塞一份裸值进去
    3. contact=true + contact_centroid=null + status=unsupported 是
       TL-5.2-7 明确允许的路径，不该被 TL-5.2-4 报成偏离
    """
    from tlabel.v3.serialize import from_tlabel_data
    from tlabel.v3.validator import assess

    r = from_tlabel_data(loaded_multi)
    ds, _ = r if isinstance(r, tuple) else (r, [])
    rep = assess(ds)
    assert rep.ok, f"errors: {[getattr(e, 'code', e) for e in (rep.errors or [])][:5]}"
    assert rep.achieved_level == "extended"
    codes = {getattr(w, "code", None) for w in (rep.warnings or [])}
    assert "INSTANCE_NOT_DECLARED" not in codes
    assert "SENSOR_SPECIFIC_UNSTRUCTURED" not in codes
    assert "CENTROID_CONTACT_INCONSISTENT" not in codes


def test_zero_rms_is_reported_as_zero_not_missing(loaded_multi):
    """RMS = 0.0 必须写进 sensor_specific，不能被当成「没测到」丢掉。

    真实数据（DataDex tacexo_Fold_the_towels）第 0/1 帧实测就是全基线像素，
    RMS 精确为 0.0。按缺值三层，0.0 = 测得零、None = 测不到，两者是不同事实。
    早先写成 `if _rms:` 会把这两帧静默降级成「没数据」，下游无法区分
    「这帧确认没接触」和「这帧没采集到」。
    """
    first = [f for f in loaded_multi.frames
             if f.instance_id == "cam_left_hand_indexFinger"][0]
    rms = first.sensor_specific.get("deformation_image_rms")
    assert rms is not None, "第 0 帧的 RMS 被丢掉了"
    assert rms["value"] == 0.0, f"第 0 帧 RMS 应为 0.0，实际 {rms['value']}"


def test_contact_area_is_emitted(loaded_multi):
    """接触面积比必须落盘。

    这个量一直在 `_compute_tactile_features_from_video` 里算，但只喂给
    contact_transition 就没往下传，下游永远拿不到「压了多大一片」。
    真实数据实测它的区分度远高于 contact：同一段折毛巾视频里
    indexFinger 中位约 1%、thumb 中位约 5.7%~9.2%，差 5~9 倍；
    而 contact（超门限即真）在六路上都是 582/584 帧 True。
    """
    vals = {}
    for f in loaded_multi.frames:
        e = f.sensor_specific.get("contact_area")
        assert e is not None, f"{f.instance_id} 第 {f.frame_idx} 帧没有 contact_area"
        assert set(e) == {"value", "unit", "definition", "method_id", "namespace"}, \
            f"contact_area 必须是五键结构化（TL-9.5-2），实际 {sorted(e)}"
        assert e["unit"] == "1"
        assert 0.0 <= e["value"] <= 1.0
        vals.setdefault(f.instance_id, []).append(e["value"])
    assert len(vals) == 6
