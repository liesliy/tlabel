"""SharpaDex 指尖六轴力/力矩适配器测试

覆盖场景：
  - 60 维触觉维度名解析（2 手 × 5 指 × 6 轴）
  - LeRobot v2.1 路径模板替换（chunk / episode 取整）
  - LeRobot v3.0 的 file_index 模板：拿不到真实映射必须报错，不能取模猜
  - force_magnitude = 各指力矢量模长之和（N，可跨指相加的标量）
  - force_vector / torque_vector = 受力最大那指的局部系矢量
  - contact_centroid / slip_velocity / object_deformation 恒 null：
    序位空间不是 mm、序位空间/秒不是 mm/s、弹性体形变不是物体形变
    （TL-5.2-7 / TL-5.7-1 / TL-6.4-1）；真值留在 sensor_specific
  - contact_region 恒为 "digital"（指尖，不是手掌）
  - 无接触帧降 L1（L2+ 要求 force_magnitude 非 None）
  - 分段标注 → manipulation_phase，段外按接触状态补
  - 视频特征 → object_deformation（无量纲像素变化比例）
  - texture_class / temperature 恒为 None，等级不因此上抬到 L4
  - iter_frames 流式路径：episode 过滤、max_frames、与 load 一致
  - 注册表发现

所有数据为测试内构造的 synthetic fixture，不依赖真实数据文件。
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tlabel.adapters.base import DataAdapterBase
from tlabel.core.registry import get_adapter, list_builtin_adapters

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")

from tlabel.adapters.sharpadex import (  # noqa: E402
    SharpaDexAdapter,
    _FINGER_X,
    _HAND_Y,
    _format_template,
    _parse_tactile_names,
    _phase_for,
    _resolve_dataset_root,
)

HANDS = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "little")
AXES = ("fx", "fy", "fz", "tx", "ty", "tz")


# =============================================================================
# synthetic 数据集构造
# =============================================================================

def _tactile_names():
    return [f"{h}_{f}_{a}" for h in HANDS for f in FINGERS for a in AXES]


def _zero_frame():
    return np.zeros(60, dtype=np.float32)


def _frame(**kw):
    """构造一帧 60 维读数；kw 形如 right_thumb_fx=10.0"""
    v = np.zeros(60, dtype=np.float32)
    names = _tactile_names()
    for key, val in kw.items():
        v[names.index(key)] = val
    return v


def _make_dataset(root: Path, episodes, fps=30, segments=None,
                  codebase="v2.1", with_video=False, episodes_dir=False):
    """构造一个最小 LeRobot 数据集

    参数:
        episodes: list[list[np.ndarray(60,)]]
        segments: {episode_index: [(start, end, skill), ...]}
        codebase: "v2.1" 走取整模板；"v3.0" 走 file_index 模板
        episodes_dir: 仅 v3.0 有意义。True 时写 ``meta/episodes/`` 分片，
            并把所有 episode 合并进同一个 ``file-000.parquet``——这才是
            v3.0 的真实布局，也是 ``episode_index`` 必须按行过滤的场景。
            False 时不写分片，用于测试「v3.0 缺 meta/episodes 应报错」。
    """
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    if codebase == "v2.1":
        data_path = ("data/chunk-{episode_chunk:03d}/"
                     "episode_{episode_index:06d}.parquet")
    else:
        data_path = ("data/chunk-{chunk_index:03d}/"
                     "file-{file_index:03d}.parquet")

    info = {
        "codebase_version": codebase,
        "robot_type": "sharpa_wave",
        "total_episodes": len(episodes),
        "total_frames": sum(len(e) for e in episodes),
        "fps": fps,
        "chunks_size": 1000,
        "data_path": data_path,
        "video_path": (("videos/chunk-{episode_chunk:03d}/{video_key}/"
                        "episode_{episode_index:06d}.mp4")
                       if codebase == "v2.1" else
                       ("videos/chunk-{chunk_index:03d}/{video_key}/"
                        "file-{file_index:03d}.mp4")),
        "features": {
            "observation.tactile": {
                "dtype": "float32",
                "shape": [60],
                "names": _tactile_names(),
            },
        },
    }
    (root / "meta" / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # tasks
    (root / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": "Pick the ball"},
                   ensure_ascii=False) + "\n", encoding="utf-8")

    # annotations
    ann = []
    for ep_i, frames in enumerate(episodes):
        segs = []
        for (s, e, skill) in (segments or {}).get(ep_i, []):
            segs.append({
                "start_step": s, "end_step": e,
                "task_skill": skill, "text": f"{skill} | Skill: {skill}",
                "id": f"subtask-{len(segs)+1:03d}", "label": "subtasks",
            })
        ann.append({
            "episode_index": ep_i,
            "num_frames": len(frames),
            "global_task": "Pick the ball",
            "segments": segs,
            "language_segments": segs,
        })
    (root / "meta" / "annotations.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ann) + "\n",
        encoding="utf-8")

    # parquet
    tables = []
    for ep_i, frames in enumerate(episodes):
        n = len(frames)
        tables.append(pa.table({
            "observation.tactile": pa.array(
                [list(map(float, f)) for f in frames],
                type=pa.list_(pa.float32())),
            "timestamp": pa.array([i / fps for i in range(n)],
                                  type=pa.float32()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "episode_index": pa.array([ep_i] * n, type=pa.int64()),
            "task_index": pa.array([0] * n, type=pa.int64()),
            "subtask_index": pa.array([0] * n, type=pa.int64()),
        }))

    if codebase == "v2.1":
        for ep_i, tbl in enumerate(tables):
            out = (root / "data" / "chunk-000" /
                   f"episode_{ep_i:06d}.parquet")
            pq.write_table(tbl, str(out))
    else:
        # v3.0：一个 chunk 的多个 episode 打进同一个 file-XXX.parquet，
        # 靠 episode_index 列区分。适配器必须按这一列过滤行，否则会把
        # 整个 season 的帧当成一个 episode 输出。
        out = (root / "data" / "chunk-000" / "file-000.parquet")
        pq.write_table(pa.concat_tables(tables), str(out))

        if episodes_dir:
            ep_dir = root / "meta" / "episodes" / "chunk-000"
            ep_dir.mkdir(parents=True, exist_ok=True)
            n_eps = len(episodes)
            lengths = [len(e) for e in episodes]
            starts = [sum(lengths[:i]) for i in range(n_eps)]
            cols = {
                "episode_index": pa.array(range(n_eps), type=pa.int64()),
                "tasks": pa.array([["Pick the ball"]] * n_eps,
                                  type=pa.list_(pa.string())),
                "length": pa.array(lengths, type=pa.int64()),
                "data/chunk_index": pa.array([0] * n_eps, type=pa.int64()),
                "data/file_index": pa.array([0] * n_eps, type=pa.int64()),
                "dataset_from_index": pa.array(starts, type=pa.int64()),
                "dataset_to_index": pa.array(
                    [starts[i] + lengths[i] for i in range(n_eps)],
                    type=pa.int64()),
            }
            for vk in ("observation.images.tactile_deform",
                       "observation.images.tactile_raw"):
                cols[f"videos/{vk}/chunk_index"] = pa.array(
                    [0] * n_eps, type=pa.int64())
                cols[f"videos/{vk}/file_index"] = pa.array(
                    [0] * n_eps, type=pa.int64())
                cols[f"videos/{vk}/from_timestamp"] = pa.array(
                    [0.0] * n_eps, type=pa.float32())
                cols[f"videos/{vk}/to_timestamp"] = pa.array(
                    [lengths[i] / fps for i in range(n_eps)],
                    type=pa.float32())
            pq.write_table(pa.table(cols), str(ep_dir / "file-000.parquet"))

    if with_video:
        (root / "videos" / "chunk-000" /
         "observation.images.tactile_raw").mkdir(parents=True, exist_ok=True)

    return root


@pytest.fixture
def adapter():
    return SharpaDexAdapter()


@pytest.fixture
def dataset(tmp_path):
    """3 帧：无接触 / 拇指单指接触 / 拇指+食指接触"""
    eps = [[
        _zero_frame(),
        _frame(right_thumb_fx=10.0, right_thumb_fz=10.0),
        _frame(right_thumb_fx=10.0, right_thumb_fz=10.0,
               right_index_fx=3.0),
    ]]
    segs = {0: [(0, 0, "pick"), (1, 1, "move"), (2, 2, "place")]}
    return _make_dataset(tmp_path, eps, segments=segs)


@pytest.fixture
def dataset_multi(tmp_path):
    """2 个 episode，各 4 帧"""
    eps = [
        [_zero_frame(), _zero_frame(),
         _frame(right_thumb_fz=5.0), _zero_frame()],
        [_zero_frame(),
         _frame(right_index_fx=8.0), _frame(right_index_fx=8.0),
         _zero_frame()],
    ]
    segs = {
        0: [(0, 1, "pick"), (2, 2, "move")],
        1: [(0, 0, "pick"), (1, 2, "move"), (3, 3, "place")],
    }
    return _make_dataset(tmp_path, eps, segments=segs)


# =============================================================================
# 单元：_parse_tactile_names
# =============================================================================

class TestParseTactileNames:
    def test_groups_60_dims(self):
        g = _parse_tactile_names(_tactile_names())
        assert len(g) == 10
        assert all(len(v) == 6 for v in g.values())
        assert ("right", "thumb") in g
        assert ("left", "little") in g
        # 名字按 hand → finger → axis 排列，所以 left_thumb_fx 是 0
        assert g[("left", "thumb")]["fx"] == 0
        assert g[("right", "thumb")]["fx"] == 30
        assert g[("left", "little")]["tz"] == 29
        assert g[("right", "little")]["tz"] == 59

    def test_index_maps_to_correct_position(self):
        names = _tactile_names()
        g = _parse_tactile_names(names)
        for key, ax in g.items():
            for axis, idx in ax.items():
                assert names[idx] == f"{key[0]}_{key[1]}_{axis}"

    def test_rejects_malformed_name(self):
        names = _tactile_names()
        names[5] = "garbage"
        with pytest.raises(ValueError, match="无法解析"):
            _parse_tactile_names(names)

    def test_rejects_unknown_axis(self):
        names = _tactile_names()
        names[0] = "left_thumb_fw"
        with pytest.raises(ValueError, match="无法解析"):
            _parse_tactile_names(names)

    def test_rejects_missing_axis(self):
        names = _tactile_names()[:-1]      # 少一个 tz
        with pytest.raises(ValueError, match="缺少部分轴"):
            _parse_tactile_names(names)


# =============================================================================
# 单元：_format_template
# =============================================================================

class TestFormatTemplate:
    def test_v21_episode_chunk(self):
        tpl = ("data/chunk-{episode_chunk:03d}/"
               "episode_{episode_index:06d}.parquet")
        assert _format_template(tpl, 0, 1000) == \
            "data/chunk-000/episode_000000.parquet"
        assert _format_template(tpl, 1234, 1000) == \
            "data/chunk-001/episode_001234.parquet"

    def test_v30_file_index_requires_extra(self):
        tpl = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        with pytest.raises(ValueError, match="file_index"):
            _format_template(tpl, 5, 1000)

    def test_v30_with_extra(self):
        tpl = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        got = _format_template(tpl, 5, 1000,
                               {"chunk_index": 0, "file_index": 3})
        assert got == "data/chunk-000/file-003.parquet"

    def test_no_placeholder(self):
        assert _format_template("meta/info.json", 7, 1000) == "meta/info.json"


# =============================================================================
# 单元：_phase_for
# =============================================================================

class TestPhaseFor:
    SEGS = [
        {"start": 0, "end": 9, "skill": "pick", "text": None},
        {"start": 10, "end": 19, "skill": "move", "text": None},
        {"start": 20, "end": 29, "skill": "place", "text": None},
    ]

    def test_pick_without_force_is_pre_contact(self):
        assert _phase_for(3, False, self.SEGS) == ("pre_contact",
                                                   "annotation_segment")

    def test_pick_with_force_is_grasp(self):
        assert _phase_for(3, True, self.SEGS) == ("grasp",
                                                  "annotation_segment")

    def test_move_is_lift(self):
        assert _phase_for(15, True, self.SEGS) == ("lift",
                                                   "annotation_segment")

    def test_place_is_place(self):
        assert _phase_for(25, True, self.SEGS) == ("place",
                                                   "annotation_segment")

    def test_outside_segment_uses_heuristic(self):
        assert _phase_for(35, True, self.SEGS) == ("hold",
                                                   "contact_heuristic")
        assert _phase_for(35, False, self.SEGS) == ("pre_contact",
                                                    "contact_heuristic")

    def test_no_segments_uses_heuristic(self):
        assert _phase_for(0, True, []) == ("hold", "contact_heuristic")

    def test_unknown_skill_falls_back_to_hold(self):
        segs = [{"start": 0, "end": 5, "skill": "wipe", "text": None}]
        assert _phase_for(2, True, segs) == ("hold", "annotation_segment")

    def test_only_returns_schema_enum_values(self):
        from tlabel.core.schema import VALID_MANIPULATION_PHASES
        for i in range(0, 40):
            for c in (True, False):
                ph, _ = _phase_for(i, c, self.SEGS)
                assert ph in VALID_MANIPULATION_PHASES


# =============================================================================
# 单元：_resolve_dataset_root
# =============================================================================

class TestResolveDatasetRoot:
    def test_direct_lerobot_dir(self, tmp_path):
        _make_dataset(tmp_path, [[_zero_frame()]])
        assert _resolve_dataset_root(tmp_path) == tmp_path

    def test_season_dir_prefers_v21(self, tmp_path):
        season = tmp_path / "season_x"
        v21 = season / "lerobot_v2.1"
        v21.mkdir(parents=True)
        _make_dataset(v21, [[_zero_frame()]])
        assert _resolve_dataset_root(season) == v21

    def test_missing_meta_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="info.json"):
            _resolve_dataset_root(tmp_path)


# =============================================================================
# extract_schema
# =============================================================================

class TestExtractSchema:
    @pytest.fixture
    def groups(self):
        return _parse_tactile_names(_tactile_names())

    def test_no_contact_returns_l1(self, adapter, groups):
        s = adapter.extract_schema({"tactile": _zero_frame(),
                                    "groups": groups})
        assert s.contact is False
        assert s.compliance_level == "L1"
        assert s.force_magnitude is None
        assert s.force_vector is None
        assert s.torque_vector is None
        assert s.contact_centroid is None
        assert s.contact_region is None

    def test_contact_is_l3(self, adapter, groups):
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0), "groups": groups})
        assert s.contact is True
        assert s.compliance_level == "L3"

    def test_force_magnitude_is_strongest_finger_normal_component(self, adapter, groups):
        """force_magnitude 是**受力最大那指**的法向分量 |fz|，不是整手求和。

        两条约束同时成立：
        - TL-5.3-2：法向力是 |F·n|，不是 ‖F‖（模长把切向分量也算进去）
        - TL-5.3-3：normal_force 必须能被 force_vector 复算出来。force_vector
          是单指矢量，所以 normal_force 也必须是单指的——填整手之和的话，
          复算永远对不上（除非只有一指接触）。

        本用例：thumb 力矢量 (3,4,10) 模长 11.18；index (12,5,5) 模长 13.93。
        受力最大是 index，所以 force_magnitude = |5.0| = 5.0。
        整手汇总（各指 |fz| 之和 = 15.0、各指模长之和 = 25.11）在
        sensor_specific 里，键名写明是求和。
        """
        stats = []
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fx=3.0, right_thumb_fy=4.0,
                              right_thumb_fz=10.0,
                              right_index_fx=12.0, right_index_fy=5.0,
                              right_index_fz=5.0),
            "groups": groups,
        }, _stats_out=stats)
        assert s.force_magnitude == pytest.approx(5.0, abs=1e-3)
        assert s.force_vector == pytest.approx([12.0, 5.0, 5.0], abs=1e-4)
        # 自洽：|F·n| 能直接由 force_vector 复算
        assert s.force_magnitude == pytest.approx(abs(s.force_vector[2]), abs=1e-6)

        aux = stats[1]
        assert aux["total_normal_force_N"] == pytest.approx(15.0, abs=1e-3)
        assert aux["total_force_norm_N"] == pytest.approx(
            11.1803 + 13.9284, abs=1e-2)
        assert aux["force_reference_finger"] == ["right", "index"]

    def test_force_vector_is_strongest_finger(self, adapter, groups):
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fx=3.0, right_thumb_fy=4.0,
                              right_index_fx=12.0, right_index_fy=5.0,
                              right_index_tz=0.7),
            "groups": groups,
        })
        assert s.force_vector == pytest.approx([12.0, 5.0, 0.0], abs=1e-4)
        assert s.torque_vector == pytest.approx([0.0, 0.0, 0.7], abs=1e-4)

    def test_force_vector_reports_which_finger(self, adapter, groups, dataset):
        data = adapter.load(str(dataset))
        f = data.frames[2]
        assert f.sensor_specific["force_vector_finger"] == "right_thumb"
        assert f.sensor_specific["force_vector_frame"] == \
            "fingertip_elastomer_local"

    def test_contact_region_is_null(self, adapter, groups):
        """v3.0：恒 None。

        "指尖传感器"是传感器的结构事实，不是这一帧的测量结果。原来写死
        "digital" 是恒真的，没有信息量，而且违反 TL-6.2-2（不得把
        contact_region 当成完整分类）—— 会让下游以为"接触发生在指尖"
        是被测出来的。正本 E-07 点名批评过这一处。
        """
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0), "groups": groups})
        assert s.contact_region is None

    def test_centroid_in_finger_ordinal_space(self, adapter, groups):
        """v3.0：Schema 里恒 null，序位坐标只进派生特征

        finger_ordinal 是 0-1 无量纲，TL-5.2-2 要求 mm；从归一化坐标到
        感测面毫米之间隔着「成像圆直径 vs 画布宽度」的比例，没有标定
        换算不了（TL-5.2-7 允许置 null）。原来直接填进 contact_centroid
        并声明 capabilities=True，违反 TL-7.1-3。
        """
        buf = []
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0), "groups": groups},
            _stats_out=buf)
        assert s.contact_centroid is None
        # 只有右拇指受力 → 落在拇指列、右手行
        assert buf[1]["centroid_finger_ordinal"] == pytest.approx(
            [_FINGER_X["thumb"], _HAND_Y["right"]], abs=1e-4)

    def test_centroid_weights_by_force(self, adapter, groups):
        # thumb |F|=5，index |F|=13 → 加权偏向 index
        buf = []
        adapter.extract_schema({
            "tactile": _frame(right_thumb_fx=3.0, right_thumb_fy=4.0,
                              right_index_fx=12.0, right_index_fy=5.0),
            "groups": groups,
        }, _stats_out=buf)
        expect_x = (5 * _FINGER_X["thumb"] + 13 * _FINGER_X["index"]) / 18
        assert buf[1]["centroid_finger_ordinal"][0] == pytest.approx(
            expect_x, abs=1e-4)

    def test_two_hands_weighted(self, adapter, groups):
        buf = []
        adapter.extract_schema({
            "tactile": _frame(left_thumb_fz=10.0, right_thumb_fz=10.0),
            "groups": groups,
        }, _stats_out=buf)
        assert buf[1]["centroid_finger_ordinal"][1] == pytest.approx(
            0.5, abs=1e-4)

    def test_validate_passes(self, adapter, groups):
        for tac in (_zero_frame(),
                    _frame(right_thumb_fz=10.0),
                    _frame(right_thumb_fz=10.0, right_index_fz=3.0)):
            s = adapter.extract_schema({"tactile": tac, "groups": groups})
            # 必须传 capabilities：contact_centroid 声明 False 时，
            # validate 豁免「contact=true 必须有质心」（TL-5.2-4 是 SHOULD，
            # TL-5.2-7 要求换算不了就置 null）。不传会逼生产者把序位坐标
            # 塞进一个单位是 mm 的字段。
            ok, errors = s.validate(capabilities=adapter.get_capabilities())
            assert ok, errors

    def test_threshold_respected(self, adapter, groups):
        # 0.3 N 低于默认 0.5 N 阈值
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=0.3), "groups": groups})
        assert s.contact is False
        # 显式把阈值降到 0.2 就应该判接触
        s2 = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=0.3), "groups": groups,
            "contact_threshold": 0.2})
        assert s2.contact is True

    def test_wrong_vector_length_raises(self, adapter, groups):
        with pytest.raises(ValueError, match="长度"):
            adapter.extract_schema({"tactile": np.zeros(59),
                                    "groups": groups})

    def test_missing_groups_raises(self, adapter):
        with pytest.raises(ValueError, match="分组"):
            adapter.extract_schema({"tactile": _zero_frame()})


# =============================================================================
# slip / deformation
# =============================================================================

class TestSlipAndDeformation:
    @pytest.fixture
    def groups(self):
        return _parse_tactile_names(_tactile_names())

    def test_slip_on_centroid_shift(self, adapter, groups):
        buf = []
        s = adapter.extract_schema({
            "tactile": _frame(right_index_fz=10.0),
            "groups": groups,
            "prev_centroid": [_FINGER_X["thumb"], _HAND_Y["right"]],
            "prev_total": 10.0,
            "dt": 1 / 30,
        }, _stats_out=buf)
        assert s.slip_event is True
        # v3.0：序位空间/秒不是 mm/s（TL-5.7-1），质心序位位移也不是
        # 「物体相对传感器表面的运动」（TL-5.7-3）。Schema 里恒 null。
        assert s.slip_velocity is None
        assert buf[1]["slip_velocity_finger_ordinal"][0] > 0

    def test_no_slip_when_stable(self, adapter, groups):
        c = [_FINGER_X["thumb"], _HAND_Y["right"]]
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0),
            "groups": groups,
            "prev_centroid": c,
            "prev_total": 10.0,
            "dt": 1 / 30,
        })
        assert s.slip_event is False
        assert s.slip_velocity is None

    def test_deformation_needs_video(self, adapter, groups):
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0), "groups": groups})
        assert s.object_deformation is None

    def test_deformation_from_video_area(self, adapter, groups):
        """v3.0：弹性体形变不是物体形变（TL-6.4-1），Schema 里恒 null"""
        buf = []
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0),
            "groups": groups,
            "video_features": {
                ("right", "thumb"): {"area": 0.42, "rms": 30.0},
                ("right", "index"): {"area": 0.10, "rms": 5.0},
            },
        }, _stats_out=buf)
        assert s.object_deformation is None
        assert buf[1]["elastomer_deformation_area_ratio"] == pytest.approx(
            0.42, abs=1e-6)

    def test_video_does_not_lift_level_to_l4(self, adapter, groups):
        """有视频也只到 L3：texture_class 判不出来、temperature 没有传感器"""
        s = adapter.extract_schema({
            "tactile": _frame(right_thumb_fz=10.0),
            "groups": groups,
            "video_features": {
                ("right", "thumb"): {"area": 0.42, "rms": 30.0},
            },
        })
        assert s.compliance_level == "L3"
        assert s.texture_class is None
        assert s.temperature is None


# =============================================================================
# load / iter_frames
# =============================================================================

class TestLoad:
    def test_load_frames(self, adapter, dataset):
        data = adapter.load(str(dataset))
        assert len(data.frames) == 3
        assert data.sensor_id == "sharpadex"
        assert data.streamed is False

    def test_frame_metadata(self, adapter, dataset):
        data = adapter.load(str(dataset))
        f = data.frames[1]
        assert f.frame_idx == 1
        assert f.timestamp_s == pytest.approx(1 / 30, abs=1e-4)
        assert f.sensor_specific["task"] == "Pick the ball"
        assert f.sensor_specific["contact_centroid_space"] == "finger_ordinal"
        assert f.sensor_specific["force_unit"] == "N"
        assert f.sensor_specific["torque_unit"] == "N·m"

    def test_phase_follows_segments(self, adapter, dataset):
        data = adapter.load(str(dataset))
        assert [f.manipulation_phase for f in data.frames] == \
            ["pre_contact", "lift", "place"]
        assert data.frames[0].sensor_specific["phase_source"] == \
            "annotation_segment"

    def test_schema_manipulation_phase_filled(self, adapter, dataset):
        data = adapter.load(str(dataset))
        for f in data.frames:
            assert f.schema_v2.manipulation_phase == f.manipulation_phase

    def test_all_frames_validate(self, adapter, dataset_multi):
        data = adapter.load(str(dataset_multi), episode_index=0)
        caps = adapter.get_capabilities()
        for f in data.frames:
            ok, errors = f.schema_v2.validate(capabilities=caps)
            assert ok, errors

    def test_episode_index_selects(self, adapter, dataset_multi):
        d0 = adapter.load(str(dataset_multi), episode_index=0)
        d1 = adapter.load(str(dataset_multi), episode_index=1)
        assert d0.episode_info["episode_index"] == 0
        assert d1.episode_info["episode_index"] == 1
        assert d0.frames[2].schema_v2.contact is True      # right_thumb
        assert d1.frames[1].schema_v2.contact is True      # right_index

    def test_max_frames(self, adapter, dataset_multi):
        data = adapter.load(str(dataset_multi), episode_index=0, max_frames=2)
        assert len(data.frames) == 2

    def test_stream_mode_drops_frames(self, adapter, dataset_multi):
        data = adapter.load(str(dataset_multi), episode_index=0, stream=True)
        assert data.frames == []
        assert data.streamed is True
        assert data.aggregate_stats["num_frames"] == 4

    def test_sensor_info(self, adapter, dataset):
        data = adapter.load(str(dataset))
        si = data.sensor_info
        assert si["type"] == "fingertip_six_axis"
        assert si["layout"]["dims"] == 60
        assert si["layout"]["fps"] == 30

    def test_single_parquet_path(self, adapter, dataset):
        p = dataset / "data" / "chunk-000" / "episode_000000.parquet"
        data = adapter.load(str(p))
        assert len(data.frames) == 3

    def test_v30_template_without_episodes_dir_raises(self, adapter, tmp_path):
        root = _make_dataset(tmp_path, [[_zero_frame()]], codebase="v3.0")
        with pytest.raises(ValueError, match="file_index|v3.0"):
            adapter.load(str(root))

    def test_v30_merged_parquet_filters_rows(self, adapter, tmp_path):
        """v3.0 把一个 chunk 的多个 episode 打进同一个 parquet。

        2026-12-11 前的适配器只拿 episode_index 去定位视频和 meta，行循环
        却不过滤：pry_nails_from_board 那个 season 的 12 个 episode、
        12,262 帧全被当成 episode 0 输出，validate 报 TL-9.7-3 时间戳递减
        11 处。这个测试锁住行过滤。
        """
        eps = [
            [_zero_frame(), _frame(right_thumb_fz=5.0), _zero_frame()],
            [_zero_frame(), _frame(right_index_fx=8.0)],
        ]
        root = _make_dataset(tmp_path, eps, codebase="v3.0",
                             episodes_dir=True)

        d0 = adapter.load(str(root), episode_index=0)
        d1 = adapter.load(str(root), episode_index=1)

        assert len(d0.frames) == 3
        assert len(d1.frames) == 2

        # 时间戳各自从 0 起、单调递增（不过滤时会接着上一个 episode 往下数）
        for d in (d0, d1):
            ts = [f.timestamp_s for f in d.frames]
            assert ts == sorted(ts), f"时间戳非单调: {ts}"
            assert ts[0] == pytest.approx(0.0, abs=1e-6)

        # 帧内容确实来自各自的 episode
        assert d0.frames[1].schema_v2.contact is True    # right_thumb
        assert d1.frames[1].schema_v2.contact is True    # right_index

    def test_v30_video_map_uses_file_index(self, tmp_path):
        """v3.0 的多个 episode 可能全在 file-000.mp4。

        此前拿 episode_index 当 file_index，episode 1 会去找 file-001.mp4，
        找不到就静默退化成「没有视频」——episode 1~11 全部拿不到视频而不报错。
        """
        from tlabel.adapters.sharpadex import _load_episode_video_map

        eps = [[_zero_frame()], [_zero_frame()], [_zero_frame()]]
        root = _make_dataset(tmp_path, eps, codebase="v3.0",
                             episodes_dir=True)
        m = _load_episode_video_map(root / "meta",
                                    "observation.images.tactile_deform")
        assert m == {i: {"chunk_index": 0, "file_index": 0} for i in range(3)}


# =============================================================================
# 能力声明与注册
# =============================================================================

class TestCapabilities:
    def test_thirteen_keys(self, adapter):
        caps = adapter.get_capabilities()
        assert len(caps) == 13

    def test_unsupported_declared(self, adapter):
        caps = adapter.get_capabilities()
        assert caps["temperature"] is False
        assert caps["texture_class"] is False

    def test_supported_declared(self, adapter):
        caps = adapter.get_capabilities()
        for k in ("contact", "force_magnitude", "force_vector",
                  "torque_vector", "slip_event", "manipulation_phase",
                  "confidence"):
            assert caps[k] is True

    def test_semantics_mismatch_declared_unsupported(self, adapter):
        """v3.0：三个字段语义不符，必须声明 False（TL-7.1-3）

        能力声明断言的是「能产出符合字段语义定义的值」，不是「能算出一个
        数」。原来三个都是 True 但产出的是序位空间/力变化率/弹性体形变。
        """
        caps = adapter.get_capabilities()
        for k in ("contact_centroid", "slip_velocity",
                  "object_deformation"):
            assert caps[k] is False, k
        # v3.0：contact_region 降为 False —— 原来写死 "digital"，是结构
        # 事实不是测量（TL-6.2-2 / 正本 E-07）
        assert caps["contact_region"] is False

    def test_default_level_is_l3(self, adapter):
        assert adapter.default_compliance_level == "L3"

    def test_is_data_adapter(self, adapter):
        assert isinstance(adapter, DataAdapterBase)

    def test_registered(self):
        assert "sharpadex" in list_builtin_adapters()

    def test_adapter_metadata(self, adapter):
        assert adapter.name == "sharpadex"
        assert adapter.supported_extensions == [".parquet"]


# =============================================================================
# 端到端：13 维覆盖
# =============================================================================

class TestCoverage:
    def test_dimension_fill(self, adapter, dataset_multi):
        data = adapter.load(str(dataset_multi), episode_index=0)
        filled = {k: 0 for k in (
            "contact", "contact_centroid", "contact_region",
            "force_magnitude", "force_vector", "torque_vector",
            "slip_event", "slip_velocity", "manipulation_phase",
            "texture_class", "object_deformation", "temperature",
            "confidence")}
        for f in data.frames:
            for k in filled:
                if getattr(f.schema_v2, k) is not None:
                    filled[k] += 1
        n = len(data.frames)
        # 无条件字段
        for k in ("contact", "slip_event", "manipulation_phase",
                  "confidence"):
            assert filled[k] == n, k
        # 有接触的帧才有
        for k in ("force_magnitude", "force_vector", "torque_vector"):
            assert filled[k] == 1, k
        # 数据集没有的，必须老实空着
        assert filled["texture_class"] == 0
        assert filled["temperature"] == 0
        # v3.0：语义不符的三个一律不填
        # （TL-5.2-7 / TL-5.7-1 / TL-6.4-1）
        assert filled["contact_centroid"] == 0
        assert filled["slip_velocity"] == 0
        assert filled["object_deformation"] == 0
        # v3.0：contact_region 不再填 —— 写死 "digital" 是结构事实不是测量
        assert filled["contact_region"] == 0
