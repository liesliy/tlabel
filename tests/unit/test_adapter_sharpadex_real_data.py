"""SharpaDex v1.0 真实数据回归测试

为什么单独一个文件：合成数据测不出「license 写错」「恒零维污染 stats」
「序位空间冒充 mm」「力变化率冒充形变」这类只有真文件才能照出来的问题。
本文件用本地真实小样跑，样本不存在时整体 skip，CI 不受影响。

样本怎么来的（2026-12-03，只下 47MB，没下整仓）：

    export HF_ENDPOINT=https://hf-mirror.com      # hf.co 直连不通
    # 仓库是 {task}/season_XXX/lerobot_v2.1|v3.0 平铺，没有单一大文件，
    # 不需要 Range 抽取。挑最小的 pry_nails_from_board（3 seasons /
    # 24 episodes / 21,174 帧），下 1 个 season 的 meta + 2 个 parquet
    # + 2 个视频。

真实数据的硬事实（本文件断言的依据，全部实测）：

    59 tasks / 495 seasons / 28,993 episodes / 32,396,172 frames
    300 小时 @ 30 FPS / 6 路视频 / 224,087 语言段
    license = CC-BY-NC-4.0（**禁商用**，HF 卡片与 README 都写 NC）

    v2.1 与 v3.0 是同一批演示的两份导出，规模必须报 28,993 / 32,396,172，
    **不能相加**（相加得 57,986 / 64,792,344，错一倍）。README 特意加粗过。

恒零维（pry_nails_from_board 12 episodes 逐集核对）：

    observation.state.tcp    [6..11, 18..23]  左右臂 TCP 力/力矩  12/12
    joint_torque             [58..64]         躯干 7 维            12/12
    joint_torque             [23]             left_hand_j16        4/12
    action                   [23]             left_hand_j16        12/12
    action                   [18]             left_hand_j11        8/12

    而 observation.state 全 65 维无常零 —— 左手这两个关节**状态在动、
    动作指令恒 0**。直接拿 action 训练会学到「这两个关节永远输出 0」。
    这是 LeRobot #4469 那条争论（unavailable 存 0.0 污染 stats 均值方差）
    的活案例。
"""

import json
from pathlib import Path

import pytest

SAMPLE = Path(__file__).resolve().parents[2] / ".samples" / "sharpadex"
SEASON = (SAMPLE / "pry_nails_from_board"
          / "season_POC22018_2026_04_28_14_53_05_train" / "lerobot_v2.1")
STATS = SEASON / "meta" / "episodes_stats.jsonl"
INFO = SEASON / "meta" / "info.json"
EP0 = SEASON / "data" / "chunk-000" / "episode_000000.parquet"

pytestmark = pytest.mark.skipif(
    not STATS.exists() or not INFO.exists(),
    reason="需要本地 SharpaDex 真实数据小样（见本文件 docstring 的下载步骤）",
)


def _load_stats():
    with open(STATS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _const_zero_dims(ep, feature):
    """某 episode 里某特征所有维的 std 为 0（或缺失）的下标"""
    s = ep["stats"].get(feature)
    if not s:
        return []
    std = s.get("std")
    if std is None:
        return []
    return [i for i, v in enumerate(std) if v == 0]


class TestDatasetFacts:
    """数据集级硬事实 —— 全部来自 README 逐行相加，不是估的。"""

    def test_license_is_non_commercial(self):
        """CC-BY-NC-4.0，不是 CC-BY-4.0

        旧 docstring 写 CC-BY-4.0，对商业产品是致命误读：NC 意味着这份
        数据不能直接用于任何收费产品或服务。
        """
        from tlabel.adapters.sharpadex import SharpaDexAdapter

        di = SharpaDexAdapter._dataset_info() if hasattr(
            SharpaDexAdapter, "_dataset_info") else None
        if di is None:
            from tlabel.adapters.sharpadex import _SHARPA_DATASET_INFO as di
        assert di["license"] == "CC-BY-NC-4.0"
        assert di["commercial_use"] is False

    def test_scale_not_summed(self):
        """v2.1 + v3.0 不能相加 —— 是同一批演示的两份导出"""
        from tlabel.adapters.sharpadex import _SHARPA_DATASET_INFO as di

        assert di["episodes"] == 28993
        assert di["frames"] == 32396172
        assert di["tasks"] == 59
        assert di["seasons"] == 495
        assert di["fps"] == 30
        assert "不能相加" in di["note"]

    def test_info_json_modalities(self):
        """真实 info.json 的模态维度 —— docstring 里的数字要对得上"""
        info = json.loads(INFO.read_text(encoding="utf-8"))
        feats = info["features"]
        assert feats["observation.tactile"]["shape"] == [60]
        assert feats["observation.state"]["shape"] == [65]
        assert feats["action"]["shape"] == [65]
        # tcp 24 维但 names 只有 4 个（LeRobot 的 names 允许分组）
        assert feats["observation.state.tcp"]["shape"] == [24]
        assert len(feats["observation.state.tcp"]["names"]) == 4


class TestConstantZeroChannels:
    """恒零维实证 —— 数据集「存了 0.0 但其实是没测」的活案例。"""

    def test_tcp_forces_zero_in_all_episodes(self):
        """左右臂 TCP 力/力矩 12 维，12/12 episode 恒零"""
        eps = _load_stats()
        assert len(eps) >= 12
        expect = [6, 7, 8, 9, 10, 11, 18, 19, 20, 21, 22, 23]
        for ep in eps:
            zero = set(_const_zero_dims(ep, "observation.state.tcp"))
            assert set(expect) <= zero, ep.get("episode_index")

    def test_torso_torque_zero_in_all_episodes(self):
        """躯干 7 维力矩，README 说了，12/12 证实"""
        for ep in _load_stats():
            zero = set(_const_zero_dims(ep, "observation.state.joint_torque"))
            assert set(range(58, 65)) <= zero, ep.get("episode_index")

    def test_action_left_hand_zero_while_state_moves(self):
        """action dim 23 恒 0，但 state 对应维在动 —— 训练会学到错的"""
        eps = _load_stats()
        n_action_zero = sum(
            1 for ep in eps if 23 in _const_zero_dims(ep, "action"))
        assert n_action_zero == len(eps), (
            f"action dim 23 只有 {n_action_zero}/{len(eps)} 恒零")
        # state 对应维没有任何一集恒零 —— 状态在动
        for ep in eps:
            assert 23 not in _const_zero_dims(ep, "observation.state"), \
                ep.get("episode_index")

    def test_tactile_has_no_zero_channel(self):
        """60 维触觉没有恒零维 —— 左手 ring/little 力小是任务特性不是坏通道"""
        for ep in _load_stats():
            assert _const_zero_dims(ep, "observation.tactile") == [], \
                ep.get("episode_index")


class TestRealEpisode:
    """跑真实 parquet —— 只下得到 2 个 episode 也要跑通。"""

    @pytest.fixture(scope="class")
    def loaded(self):
        if not EP0.exists():
            pytest.skip("需要 episode_000000.parquet")
        from tlabel.adapters.sharpadex import SharpaDexAdapter

        a = SharpaDexAdapter()
        return a, a.load(str(SEASON), episode_index=0, use_video=False)

    def test_three_fields_always_null(self, loaded):
        """v3.0：三个语义不符的字段在 Schema 里恒 null

        - contact_centroid：序位空间 0-1 不是 mm（TL-5.2-2 / 5.2-7）
        - slip_velocity：序位空间/秒不是 mm/s，也不是物体相对传感器表面
          的运动（TL-5.7-1 / 5.7-3）
        - object_deformation：弹性体形变不是物体形变（TL-6.4-1 / 6.4-2）
        """
        _, d = loaded
        for f in d.frames:
            assert f.schema_v2.contact_centroid is None
            assert f.schema_v2.slip_velocity is None
            assert f.schema_v2.object_deformation is None

    def test_slip_ratio_sane(self, loaded):
        """滑移比例必须是可信的个位数，不是 48%

        整改前 iter_frames 拿 schema.force_magnitude（各指 fz 绝对值之和）
        当 prev_total，与 extract_schema 内部的 total（各指力模长之和）量纲
        错配，比值 p50=1.36，导致 48.3% 的帧被误判成滑移。撬钉子这个任务
        不可能一半时间在滑。
        """
        _, d = loaded
        n = len(d.frames)
        slip = sum(1 for f in d.frames if f.schema_v2.slip_event)
        assert n > 1000
        assert slip / n < 0.10, f"slip_event {slip}/{n} = {slip/n:.1%}"

    def test_sensor_specific_keeps_ordinal_values(self, loaded):
        """Schema 里置 null 的值不能丢 —— 全部留在 sensor_specific"""
        _, d = loaded
        contact_frames = [f for f in d.frames if f.schema_v2.contact]
        assert contact_frames, "样本里没有接触帧，样本选错了"
        f0 = contact_frames[0]
        ss = f0.sensor_specific
        assert ss["contact_centroid_space"] == "finger_ordinal"
        assert ss["contact_centroid_finger_ordinal"] is not None
        assert "not mm" in ss["contact_centroid_unit"]
        assert "not mm/s" in ss["slip_velocity_unit"]
        # 三个 key 必须在（值可能是 None，取决于该帧是否触发）
        for k in ("slip_velocity_finger_ordinal", "force_change_ratio",
                  "elastomer_deformation_area_ratio",
                  "object_deformation_source"):
            assert k in ss

    def test_episode_info_declares_skipped_modalities(self, loaded):
        """只提取 60 维触觉，其余 5 个模态必须显式声明跳过

        不写清楚，下游会以为 TLabel 已覆盖 65D state / 65D action /
        65D torque / 24D tcp / 6 路视频。
        """
        _, d = loaded
        ei = d.episode_info
        assert ei["license"] == "CC-BY-NC-4.0"
        assert ei["extracted_modalities"] == ["observation.tactile"]
        skipped = " ".join(ei["skipped_modalities"])
        for token in ("action", "joint_torque", "tcp", "images"):
            assert token in skipped, token
        assert ei["dataset_info"]["episodes"] == 28993

    def test_capabilities_consistent_with_frames(self, loaded):
        """capabilities=True 的字段必须有值，False 的必须恒 null（TL-7.1-3）"""
        a, d = loaded
        caps = a.get_capabilities()
        true_keys = {k for k, v in caps.items() if v}
        assert true_keys == {"contact", "force_magnitude", "force_vector",
                             "torque_vector", "slip_event",
                             "manipulation_phase", "confidence"}
        false_keys = {k for k, v in caps.items() if not v}
        assert false_keys == {"contact_centroid", "contact_region",
                              "slip_velocity", "texture_class",
                              "object_deformation", "temperature"}
        for f in d.frames:
            s = f.schema_v2
            assert s.contact_centroid is None
            assert s.contact_region is None
            assert s.slip_velocity is None
            assert s.texture_class is None
            assert s.object_deformation is None
            assert s.temperature is None


class TestRepoRootError:
    """README 教用户 clone 整仓再 load —— 必须给出可操作的报错，不能瞎猜"""

    def test_repo_root_lists_candidates(self):
        from tlabel.adapters.sharpadex import SharpaDexAdapter

        with pytest.raises(FileNotFoundError) as ei:
            SharpaDexAdapter().load(str(SAMPLE), episode_index=0)
        msg = str(ei.value)
        assert "season" in msg
        # 必须真的列出候选 task，而不是让用户自己猜
        assert "pry_nails_from_board" in msg


class TestTactileDeformVideoEmpty:
    """tactile_deform 是空占位视频 —— 下游别指望它"""

    def test_deform_video_all_black(self):
        import numpy as np
        try:
            import cv2
        except ImportError:
            pytest.skip("需要 cv2")
        mp4 = (SEASON / "videos" / "chunk-000"
               / "observation.images.tactile_deform" / "episode_000000.mp4")
        if not mp4.exists():
            pytest.skip("需要 tactile_deform 视频样本")
        cap = cv2.VideoCapture(str(mp4))
        ok, frame = cap.read()
        cap.release()
        assert ok
        gray = frame.mean(axis=2)
        # 实测 mean=0.000 / std=0.004，全黑
        assert float(gray.mean()) < 1.0
        assert float(np.std(gray)) < 2.0
