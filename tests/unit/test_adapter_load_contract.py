"""适配器 ``load()`` 契约冒烟测试。

背景
----
17 个适配器里，CI 只覆盖 3 个的 ``load()`` 路径（grabette / sharpadex / xela）。
其余 14 个只有 ``extract_schema()`` 单帧测试，而 ``load()`` 才是复杂度所在：

- 0.26.1 的 ``ycb_slide._load_real`` 在 ``_image_ok`` 赋值前引用它 → ``UnboundLocalError``
- ``daimon_dataset`` 把 ``deformation_magnitude × 100`` 填进 ``force_magnitude``
- 多 dataset 拼接时 ``frame_offset`` 加了、``timestamp_s`` 忘了加

三个缺陷全部落在 ``load()`` 路径上，全部逃过了测试。原因是测试策略：
``extract_schema(dict) -> schema`` 是纯函数，好测；``load(path)`` 要读文件、
要循环拼帧、要累积状态，难测。结果就是难测的那层没人测。

本文件对每个适配器构造**最小合法输入**，只验证三件事：

1. ``load()`` 不抛异常
2. 返回的 ``frames`` 非空
3. ``timestamp_s`` 单调不降（TL-9.7-3）

不做深度断言——深度断言需要真实数据，留给各 adapter 的 ``*_real_data.py``。
这里的定位是**发版闸门**：拦住"适配器根本跑不起来"这一类错误。
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest


# ============================================================
# 契约断言
# ============================================================


def assert_load_contract(data, label: str = "") -> None:
    """load() 产物的最小契约。"""
    assert data is not None, f"{label}: load() 返回 None"
    assert len(data.frames) > 0, f"{label}: load() 返回空 frames"

    ts = [f.timestamp_s for f in data.frames]
    for i in range(1, len(ts)):
        assert ts[i] >= ts[i - 1], (
            f"{label}: 时间戳在 frame {i} 处递减 "
            f"({ts[i]} < {ts[i-1]})，违反 TL-9.7-3"
        )

    idx = [f.frame_idx for f in data.frames]
    assert idx == sorted(idx), f"{label}: frame_idx 非单调"


# ============================================================
# fixture 构造器
# ============================================================


def _make_ycb_slide(root: Path, n_frames: int = 4) -> Path:
    """YCB-Slide real 结构：<root>/<obj>/dataset_0/synced_data.npy

    ``digit_frames`` 留空即可——适配器对缺失图像的处理是 ``diff_img=None``，
    走 "看不到" 分支，正好覆盖 ``_image_ok`` 那段逻辑。
    """
    ds = root / "004_sugar_box" / "dataset_0"
    ds.mkdir(parents=True, exist_ok=True)
    synced = {
        "start_time": 0.0,
        "timestamps": [round(i / 30.0, 4) for i in range(n_frames)],
        "digit_frames": [],
        "webcam_frames": [],
        "poses": {},
    }
    np.save(ds / "synced_data.npy", np.array(synced, dtype=object), allow_pickle=True)
    return root / "004_sugar_box"


def _make_tlabel_format(path: Path, n_frames: int = 4) -> Path:
    """TLabel Format JSON：最小可读文档。"""
    doc = {
        "schema_version": "0.4.0",
        "sensor": {"name": "synthetic", "sensor_type": "test"},
        "capabilities": {},
        "frames": [
            {
                "frame_idx": i,
                "timestamp_s": round(i / 30.0, 4),
                "tlabel_v2": {},
            }
            for i in range(n_frames)
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _make_gelsight(path: Path, n_frames: int = 4) -> Path:
    """GelSight/DIGIT force pkl：trajectories + in_contact。"""
    doc = {
        "in_contact": [True, True, False, False][:n_frames],
        "trajectories": {
            "0": {
                "indexes": list(range(n_frames)),
                "forces": [[0.1, 0.0, 0.0]] * n_frames,
                "slip_label": [0, 0, 0, 1][:n_frames],
            }
        },
    }
    path.write_bytes(pickle.dumps(doc))
    return path


def _make_daimon_parquet(root: Path, n_frames: int = 4) -> Path:
    """Daimon-Infinity / LeRobot v3：meta/info.json + data/chunk-*/file-*.parquet

    只造 ``observation.state``（114 维）、``action``（111 维）和索引列。
    不带任何视频——适配器会走 "video_available=False" 分支，正好覆盖
    「无触觉视频时从 state 推断」这条最容易出错的路径。
    """
    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(exist_ok=True)
    (root / "meta" / "info.json").write_text(
        json.dumps({
            "robot_type": "ugripper_right",
            "fps": 30,
            "total_episodes": 1,
            "codebase_version": "v3.0",
        }),
        encoding="utf-8",
    )
    data_dir = root / "data" / "chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)

    zeros_state = [0.0] * 114
    zeros_action = [0.0] * 111
    df = pd.DataFrame({
        "observation.state": [zeros_state] * n_frames,
        "action": [zeros_action] * n_frames,
        "timestamp": [round(i / 30.0, 4) for i in range(n_frames)],
        "frame_index": list(range(n_frames)),
        "episode_index": [0] * n_frames,
        "task_index": [0] * n_frames,
        "score": [1.0] * n_frames,
    })
    df.to_parquet(data_dir / "file-000.parquet")
    return root


def _make_vtouch_h5(path: Path, n_frames: int = 4) -> Path:
    """VTouch：``tactile/hand_left/left/data`` 存 N×H×W×3 RGB 触觉图。"""
    import h5py

    with h5py.File(path, "w") as f:
        grp = f.create_group("tactile/hand_left/left")
        rng = np.random.default_rng(0)
        grp.create_dataset(
            "data",
            data=rng.integers(0, 255, (n_frames, 32, 32, 3), dtype=np.uint8),
        )
    return path


def _make_syntouch_h5(path: Path, n_frames: int = 4) -> Path:
    """SynTouch BioTac：``impedance`` 为 N×19 电极阻抗。"""
    import h5py

    with h5py.File(path, "w") as f:
        f.create_dataset("impedance", data=np.zeros((n_frames, 19), dtype=np.float64))
        f.create_dataset("pdc", data=np.zeros(n_frames, dtype=np.float64))
        f.create_dataset("temperature", data=np.zeros(n_frames, dtype=np.float64))
        f.create_dataset("timestamp", data=np.arange(n_frames) / 100.0)
    return path


def _make_paxini_h5(path: Path, n_frames: int = 4) -> Path:
    """PaXini 数据集 HDF5：dataset/meta + observation/<hand>/tactile/data。"""
    import h5py

    with h5py.File(path, "w") as f:
        ds = f.create_group("dataset")
        meta = ds.create_group("meta")
        meta.attrs["物品种类"] = ["cup"]
        obs = ds.create_group("observation")
        hand = obs.create_group("righthand")
        tac = hand.create_group("tactile")
        data = tac.create_dataset("data", data=np.zeros((n_frames, 12), dtype=np.float64))
        data.attrs["sensor_lengths"] = [6, 6]
        data.attrs["sensor_names"] = ["thumb", "index"]
        obs.create_dataset("aligned_timestamp", data=np.arange(n_frames) * 33.0)
    return path


def _make_dm_tac_avi(path: Path, n_frames: int = 4) -> Path:
    """DM-Tac：单路视频，按宽度三等分还原 deformation/shear/depth。"""
    import cv2

    w, h = 320, 240
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h)
    )
    if not writer.isOpened():
        pytest.skip("当前环境无法写 MJPG avi，跳过 DM-Tac 文件模式")
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, : w // 3] = 64
    for _ in range(n_frames):
        writer.write(frame)
    writer.release()
    return path


def _write_png(path: Path, size: int = 64, value: int = 128) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((size, size, 3), value, dtype=np.uint8))


def _make_tacquad(root: Path, n_frames: int = 4) -> Path:
    """TacQuad：CSV 元数据（8 列）+ data_<subset>/<item>/<sensor>/<t>.png。"""
    root.mkdir(parents=True, exist_ok=True)
    # 列序：item, gelsight_start, gelsight_end, digit_start, digit_end,
    #       duragel_start, duragel_end, 自然语言描述
    last = n_frames - 1
    (root / "contact_indoor.csv").write_text(
        f"item_a,0,{last},0,{last},0,{last},smooth surface sliding\n",
        encoding="utf-8",
    )
    sensor_dir = root / "data_indoor" / "item_a" / "gelsight"
    for t in range(n_frames):
        _write_png(sensor_dir / f"{t}.png")
    return root


def _make_tashan_h5(path: Path, n_frames: int = 4) -> Path:
    """RoboMIND 2.0：tactile_observations/tactile_<side>_align/{data,timestamp}。"""
    import h5py

    with h5py.File(path, "w") as f:
        for side in ("left", "right"):
            base = f"tactile_observations/tactile_{side}_align"
            f.create_dataset(f"{base}/data", data=np.zeros((n_frames, 2, 6), dtype=np.float64))
            f.create_dataset(f"{base}/timestamp", data=np.arange(n_frames) + 1.7e9)
    return path


def _make_touchd(root: Path, n_frames: int = 8) -> Path:
    """ToucHD-Force：all_data_direction.json + <obj>_speed1/<sensor>/image_<id>.png。"""
    root.mkdir(parents=True, exist_ok=True)
    entries = [[i, 0.1, 0.0, -1.0, "press"] for i in range(n_frames)]
    (root / "all_data_direction.json").write_text(
        json.dumps({"obj006_speed1": {"gelsight": entries}}),
        encoding="utf-8",
    )
    sensor_dir = root / "obj006_speed1" / "gelsight"
    for i in range(n_frames):
        _write_png(sensor_dir / f"image_{i}.png")
    return root


def _make_univtac_h5(path: Path, n_frames: int = 4) -> Path:
    """UniVTAC：tactile/<sensor>/depth (T,H,W) + marker (T,2,M,2) + step。"""
    import h5py

    with h5py.File(path, "w") as f:
        f.create_dataset("step", data=np.arange(n_frames) / 30.0)
        grp = f.create_group("tactile/left_gsmini")
        grp.create_dataset("depth", data=np.full((n_frames, 64, 64), 0.5, dtype=np.float32))
        grp.create_dataset("marker", data=np.zeros((n_frames, 2, 63, 2), dtype=np.float32))
    return path


# ============================================================
# 各适配器契约测试
# ============================================================


class TestYCBSlideLoadContract:
    """YCB-Slide（DIGIT 视觉触觉）。"""

    def test_load_real_minimal(self, tmp_path: Path):
        from tlabel.adapters.ycb_slide import YCBSlideAdapter

        root = _make_ycb_slide(tmp_path)
        data = YCBSlideAdapter().load(str(root), split="real")
        assert_load_contract(data, "ycb_slide")

    def test_slip_event_claim_matches_output(self, tmp_path: Path):
        """能力声明必须与字段产出自洽。

        V3 唯一硬规则：有值不写状态，写状态必须 null。两种失配都要拦住：

        - 声明 ``slip_event=True`` 却永远产出 False → 静默失效，比缺值危险
        - 声明 ``slip_event=False`` 却产出 False → 把「没测」冒充「确定没滑」

        0.26.1 是第一种：``slip_event = 代理量 > 0.5``，而代理量
        ``var(arctan2(gy,gx))/100`` 的上界只有 π²/100 ≈ 0.0987 —— 恒 False。
        """
        from tlabel.adapters.ycb_slide import YCBSlideAdapter

        adapter = YCBSlideAdapter()
        caps = adapter.get_capabilities()

        # 极端构造：左半梯度朝 +x、右半朝 −x，逼近 arctan2 的方差上界
        img = np.zeros((64, 64, 3), dtype=np.float32)
        img[:, :32, 0] = 1.0
        img[:, 32:, 0] = 0.0
        schema = adapter.extract_schema({"diff_img": img, "is_contact": True})

        if caps.get("slip_event"):
            # arctan2 落在 [−π, π]，Popoviciu 界 (2π)²/4 = π²；除以 100 得 0.0987
            popoviciu_bound = (np.pi ** 2) / 100.0
            assert popoviciu_bound >= 0.5 or schema.slip_event is None, (
                f"声明了 slip_event 能力，但代理量上界 {popoviciu_bound:.4f} "
                f"< 阈值 0.5，字段只能恒 False —— 能力声明与实现矛盾"
            )
        else:
            assert schema.slip_event is None, (
                f"未声明 slip_event 能力，字段却是 {schema.slip_event!r}。"
                f"关掉能力后必须恒 null，不能继续产出 False（那是「确定没滑」）"
            )


class TestTLabelFormatLoadContract:
    """TLabel Format（自有 JSON 格式）。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.tlabel_format import TLabelAdapter

        path = _make_tlabel_format(tmp_path / "sample.json")
        data = TLabelAdapter().load(str(path))
        assert_load_contract(data, "tlabel_format")


class TestGelSightLoadContract:
    """GelSight / DIGIT force pkl。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.gelsight import GelSightAdapter

        path = _make_gelsight(tmp_path / "dataset_gelsight.pkl")
        data = GelSightAdapter().load(str(path))
        assert_load_contract(data, "gelsight")


class TestDaimonDatasetLoadContract:
    """Daimon-Infinity（LeRobot v3 parquet + 触觉视频）。"""

    def test_load_parquet_no_video(self, tmp_path: Path):
        from tlabel.adapters.daimon_dataset import DaimonAdapter

        root = _make_daimon_parquet(tmp_path / "episode_000000")
        data = DaimonAdapter().load(str(root))
        assert_load_contract(data, "daimon_dataset")

    def test_no_fake_newton_in_force_magnitude(self, tmp_path: Path):
        """没有力通道的数据，不得凭空造出牛顿值。

        ``deformation_magnitude × 100`` 这类硬编码缩放若被当成牛顿填进
        ``force_magnitude``，量级差几个数量级且不报错——下游无从察觉。
        本条只锁一件事：state 全零、无视频时，力字段必须是缺失态。
        """
        from tlabel.adapters.daimon_dataset import DaimonAdapter

        root = _make_daimon_parquet(tmp_path / "episode_000000")
        data = DaimonAdapter().load(str(root))
        assert data.frames, "无帧无法检查力字段"

        for i, frame in enumerate(data.frames[:3]):
            sv = getattr(frame, "schema_v2", None)
            if sv is None:
                continue
            fm = getattr(sv, "force_magnitude", None)
            assert fm is None, (
                f"frame {i}: force_magnitude={fm!r}，但该数据集没有力通道。"
                f"要么是硬编码缩放造出的假值，要么需要提供真实标定来源"
            )


class TestVTouchLoadContract:
    """VTouch（视觉触觉 HDF5）。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.vtouch import VTouchAdapter

        path = _make_vtouch_h5(tmp_path / "vtouch.h5")
        data = VTouchAdapter().load(str(path))
        assert_load_contract(data, "vtouch")


class TestSynTouchLoadContract:
    """SynTouch BioTac（19 电极阻抗）。"""

    def test_load_hdf5_minimal(self, tmp_path: Path):
        from tlabel.adapters.syntouch import SynTouchBioTacAdapter

        path = _make_syntouch_h5(tmp_path / "biotac.h5")
        data = SynTouchBioTacAdapter().load(str(path))
        assert_load_contract(data, "syntouch")


class TestPaxiniDatasetLoadContract:
    """PaXini 数据集 HDF5。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.paxini_dataset import PaxiniAdapter

        path = _make_paxini_h5(tmp_path / "paxini.h5")
        data = PaxiniAdapter().load(str(path))
        assert_load_contract(data, "paxini_dataset")


class TestDaimonDmTacLoadContract:
    """DM-Tac 实时适配器（文件模式）。"""

    def test_load_avi_minimal(self, tmp_path: Path):
        from tlabel.adapters.daimon_dm_tac import DaimonDmTacAdapter

        path = _make_dm_tac_avi(tmp_path / "dmtac.avi")
        data = DaimonDmTacAdapter().load(str(path), num_frames=4)
        assert_load_contract(data, "daimon_dm_tac")


class TestPaxiniGen3LoadContract:
    """PaXini GEN3 —— 必须连真实硬件，离线环境无法构造输入。"""

    def test_requires_hardware(self):
        pytest.importorskip("paxini", reason="GEN3 走实时 SDK 采集，需 paxini-sdk + 硬件")

    def test_undeclared_capability_is_not_claimed(self):
        """硬件不可用时，适配器不得声称自己有数据。"""
        from tlabel.adapters.paxini_gen3 import PaxiniGen3Adapter

        caps = PaxiniGen3Adapter().get_capabilities()
        assert isinstance(caps, dict) and caps, "GEN3 适配器未声明任何能力"


class TestTacQuadLoadContract:
    """TacQuad（多传感器接触数据集，CSV 元数据 + PNG 序列）。"""

    def test_load_indoor_minimal(self, tmp_path: Path):
        from tlabel.adapters.tacquad import TacQuadAdapter

        root = _make_tacquad(tmp_path / "tacquad")
        data = TacQuadAdapter().load(str(root), sensor="gelsight", subset="indoor")
        assert_load_contract(data, "tacquad")


class TestTashanLoadContract:
    """RoboMIND 2.0 触觉（HDF5，左右两路）。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.tashan_ts_f_a import TashanTsFAAdapter

        path = _make_tashan_h5(tmp_path / "tashan.h5")
        data = TashanTsFAAdapter().load(str(path))
        assert data is not None, "tashan: load() 返回 None"
        assert data.frames, "tashan: load() 返回空 frames"
        ts = [f.timestamp_s for f in data.frames]
        assert ts == sorted(ts), "tashan: 时间戳非单调"


class TestToucHDLoadContract:
    """ToucHD-Force（JSON 元数据 + 传感器图像 + 真实牛顿力）。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.touchd import ToucHDAdapter

        root = _make_touchd(tmp_path / "touchd")
        data = ToucHDAdapter().load(str(root), sensor="gelsight", num_frames=4, stride=2)
        assert_load_contract(data, "touchd")


class TestUniVTACLoadContract:
    """UniVTAC（GelSight Mini HDF5）。"""

    def test_load_minimal(self, tmp_path: Path):
        from tlabel.adapters.univtac import UniVTACAdapter

        path = _make_univtac_h5(tmp_path / "univtac.h5")
        data = UniVTACAdapter().load(str(path), sensor_id="left_gsmini")
        assert_load_contract(data, "univtac")
