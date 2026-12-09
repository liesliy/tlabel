# -*- coding: utf-8 -*-
"""LeRobot v3.0 读取层

**职责边界（重要）**

本模块只回答「文件里有什么」，不回答「这意味着什么」：
- 不猜字段语义（``names`` 里是电机名还是物理量名，由调用方决定）
- 不做单位换算
- 不做归一化（去基线、缩放到 0-1 属于转换层的事）
- 不推断 episode 边界以外的信息

语义映射和数值处理属于转换层（``lerobot_mapping`` / 各适配器）。

**v2 与 v3 的结构差异**（实测 2026-12-08）

====================  ===================================  ==========================================
项                    v2                                   v3
====================  ===================================  ==========================================
meta/episodes         每 episode 一个 json                单个 parquet，每 episode 一行
data 布局             data/chunk-000/episode_000000.parquet data/chunk-000/file-000.parquet（多 episode 聚合）
episode 标识          靠文件名                             parquet 内 ``episode_index`` 列
帧边界                靠文件边界                           meta 的 ``dataset_from_index`` / ``dataset_to_index``
视频路径              info.json 的 ``video_path`` 模板      每 episode 在 meta 里记 chunk_index / file_index
====================  ===================================  ==========================================

**已知不一致（不修，只记录）**

- 戴盟 ``info.json`` 声明 ``video_path`` 模板为 ``.mp4``，实际文件是 ``.mov``。
  :func:`resolve_video_path` 按实际扩展名探测，不信模板。

**用法**::

    from tlabel.converters.lerobot_v3 import read_v3_meta, iter_v3_episodes

    meta = read_v3_meta("/path/to/dataset")
    ep0 = meta.episodes[0]
    df = read_v3_frames(meta.root, ep0.episode_index)
    vid = resolve_video_path(meta, "observation.deformation.cam_left_hand_indexFinger_tactile", ep0)
"""

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import pyarrow.parquet as pq
    import pyarrow as pa
    HAS_PYARROW = True
except ImportError:  # pragma: no cover - 环境缺 pyarrow
    HAS_PYARROW = False


# ============================================================
# 常量
# ============================================================

#: 视频容器扩展名的探测顺序。``info.json`` 的模板可能与实际不符（戴盟即如此），
#: 因此一律按磁盘上的真实文件判定。
VIDEO_EXTENSIONS: Tuple[str, ...] = (".mp4", ".mov", ".mkv", ".avi", ".webm")

#: 支持的 FFV1 像素格式 → 每像素字节数（按通道数×2 字节计）
FFV1_PIX_FMTS: Dict[str, int] = {
    "gbrp16le": 6,   # 3 平面 × uint16
    "gray16le": 2,   # 1 平面 × uint16
    "gbrp": 6,
    "gray": 2,
}


# ============================================================
# 数据结构
# ============================================================

@dataclass
class V3VideoRef:
    """单个 episode 中一路视频的定位信息。

    这些值直接来自 ``meta/episodes`` 的列，不是推断的。
    """

    video_key: str
    chunk_index: int
    file_index: int
    from_timestamp: Optional[float] = None
    to_timestamp: Optional[float] = None


@dataclass
class V3Episode:
    """``meta/episodes`` 里的一行。"""

    episode_index: int
    length: int
    dataset_from_index: int
    dataset_to_index: int
    data_chunk_index: int
    data_file_index: int
    tasks: List[str] = field(default_factory=list)
    videos: Dict[str, V3VideoRef] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class V3DatasetMeta:
    """``meta/info.json`` + ``meta/episodes`` 的合并视图。"""

    root: Path
    codebase_version: str
    fps: float
    robot_type: Optional[str]
    features: Dict[str, Dict[str, Any]]
    total_episodes: int
    total_frames: int
    data_path_template: Optional[str]
    video_path_template: Optional[str]
    episodes: List[V3Episode]
    tasks: Dict[int, str]
    info: Dict[str, Any] = field(default_factory=dict)

    # ---- 便捷查询 ----

    def video_keys(self) -> List[str]:
        """所有在 ``features`` 中声明的视频类字段名（按声明顺序）。"""
        return [k for k, v in self.features.items() if _is_video_feature(v)]

    def tactile_video_keys(self) -> List[str]:
        """``dtype`` 为 ``tactile`` 或 ``depth`` 的视频字段。

        注意：LeRobot v3 用 ``dtype`` 区分语义，但 ``dtype == "depth"`` 不保证
        是相机深度图——戴盟的 ``observation.depth.*_tactile`` 就是单通道触觉场，
        其 ``info["video.is_depth_map"]`` 为 ``false``。因此本方法只按 dtype 过滤，
        是否真是深度图由调用方看 ``is_depth_map`` 判断。
        """
        out = []
        for k, v in self.features.items():
            if not _is_video_feature(v):
                continue
            if v.get("dtype") in ("tactile", "depth"):
                out.append(k)
        return out

    def feature_names(self, key: str) -> List[str]:
        """返回某字段的维度名。

        v3 原生用 ``names``（通常是电机名或 ``height/width/channels``），
        TLabel 导出时用 ``feature_names``。两者都可能缺失，缺失返回空列表。

        **不要用这个方法的返回值推断物理含义**——``names`` 里是
        ``shoulder_pan.pos`` 这类电机名，不是 TLabel 的物理量名。
        """
        feat = self.features.get(key, {})
        names = feat.get("feature_names") or feat.get("names") or []
        return list(names) if isinstance(names, (list, tuple)) else []


# ============================================================
# 内部工具
# ============================================================

def _is_video_feature(feat: Dict[str, Any]) -> bool:
    """判断一个 feature 条目是否指向视频文件。"""
    if not isinstance(feat, dict):
        return False
    if feat.get("dtype") in ("video", "tactile", "depth"):
        info = feat.get("info") or {}
        return "video.codec" in info or "video.pix_fmt" in info
    return False


def _require_pyarrow() -> None:
    if not HAS_PYARROW:
        raise ImportError(
            "LeRobot v3 读取需要 pyarrow。安装：pip install pyarrow"
        )


def _read_parquet_any(path: Path):
    """读一个 parquet 文件，返回 pyarrow Table。"""
    _require_pyarrow()
    return pq.read_table(str(path))


def _concat_parquet_tables(paths: Sequence[Path]):
    """按 schema 合并多个 parquet。schema 不一致时直接报错，不静默丢列。"""
    _require_pyarrow()
    tables = []
    for p in paths:
        t = pq.read_table(str(p))
        if tables and t.schema != tables[0].schema:
            raise ValueError(
                f"parquet schema 不一致，无法合并：\n"
                f"  基准: {paths[0]}\n"
                f"  冲突: {p}"
            )
        tables.append(t)
    if not tables:
        raise FileNotFoundError("没有可读取的 parquet 文件")
    if len(tables) == 1:
        return tables[0]
    return pa.concat_tables(tables)


# ============================================================
# 元信息读取
# ============================================================

def detect_codebase_version(root: Path) -> Optional[str]:
    """读 ``meta/info.json`` 的 ``codebase_version``，没有则返回 None。"""
    info_path = Path(root) / "meta" / "info.json"
    if not info_path.exists():
        return None
    try:
        with open(info_path, encoding="utf-8") as f:
            return json.load(f).get("codebase_version")
    except (json.JSONDecodeError, OSError):
        return None


def is_v3(root: Path) -> bool:
    """按 ``codebase_version`` 判断是否 v3。"""
    v = detect_codebase_version(root)
    return bool(v) and str(v).startswith("v3")


def _load_info(root: Path) -> Dict[str, Any]:
    info_path = Path(root) / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"缺少 meta/info.json：{root}")
    with open(info_path, encoding="utf-8") as f:
        return json.load(f)


def _load_tasks(root: Path) -> Dict[int, str]:
    """读 ``meta/tasks.parquet``，返回 ``{task_index: task_string}``。

    v3 的 tasks.parquet 列名在不同版本间有差异（``task`` / ``task_index`` /
    ``__index_level_0__``），这里按列存在性适配，不做猜测。
    """
    tasks_path = Path(root) / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        return {}
    table = _read_parquet_any(tasks_path)
    df = table.to_pandas()

    # 任务描述可能在三处：普通列、``__index_level_0__`` 列、DataFrame 索引。
    # 实测戴盟 v3 的 tasks.parquet 是「索引 = 任务字符串，列只有 task_index」，
    # 只查列名会静默返回空字典，进而让所有帧的 task 变成 "unknown task"。
    desc_col = None
    for cand in ("task", "tasks", "task_name", "__index_level_0__"):
        if cand in df.columns:
            desc_col = cand
            break

    out: Dict[int, str] = {}
    if "task_index" in df.columns:
        for pos, (idx, row) in enumerate(df.iterrows()):
            desc = row[desc_col] if desc_col else idx
            try:
                out[int(row["task_index"])] = str(desc)
            except (TypeError, ValueError):
                out[pos] = str(desc)
        return out

    # 没有 task_index 列：按行号当索引
    for pos, (idx, row) in enumerate(df.iterrows()):
        desc = row[desc_col] if desc_col else idx
        out[pos] = str(desc)
    return out



def load_tasks(root: Union[str, Path]) -> Dict[int, str]:
    """读取 ``meta/tasks.parquet``，返回 ``{task_index: 任务描述}``。

    公开入口，供适配器直接调用，不需要为了拿任务表去解析整份 meta。
    兼容两种落盘布局，实测来源：

    - 原生 LeRobot（``lerobot/so101_sim_blue_cube``）：``task`` 是普通列。
    - 戴盟（``daimonrobotics/Daimon-Infinity``）：任务字符串在 **DataFrame
      索引**里，列只有 ``task_index``。
    """
    return _load_tasks(Path(root))


def _episodes_parquet_paths(root: Path) -> List[Path]:
    """定位所有 ``meta/episodes`` 下的 parquet（v3 可能有多个 chunk）。"""
    ep_dir = Path(root) / "meta" / "episodes"
    if not ep_dir.is_dir():
        return []
    return sorted(ep_dir.rglob("*.parquet"))


def _parse_episode_row(row: Dict[str, Any]) -> V3Episode:
    """把 ``meta/episodes`` 的一行转成 :class:`V3Episode`。"""
    def _int(key: str, default: int = 0) -> int:
        v = row.get(key, default)
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    tasks_raw = row.get("tasks")
    if tasks_raw is None:
        tasks: List[str] = []
    elif isinstance(tasks_raw, (list, tuple)):
        tasks = [str(t) for t in tasks_raw]
    elif isinstance(tasks_raw, np.ndarray):
        tasks = [str(t) for t in tasks_raw.tolist()]
    else:
        tasks = [str(tasks_raw)]

    videos: Dict[str, V3VideoRef] = {}
    for key, val in row.items():
        # 列名形如 videos/{video_key}/chunk_index
        if not key.startswith("videos/"):
            continue
        parts = key.split("/")
        if len(parts) != 3:
            continue
        video_key, attr = parts[1], parts[2]
        ref = videos.get(video_key)
        if ref is None:
            ref = V3VideoRef(video_key=video_key, chunk_index=0, file_index=0)
            videos[video_key] = ref
        try:
            if attr == "chunk_index":
                ref.chunk_index = int(val)
            elif attr == "file_index":
                ref.file_index = int(val)
            elif attr == "from_timestamp":
                ref.from_timestamp = float(val)
            elif attr == "to_timestamp":
                ref.to_timestamp = float(val)
        except (TypeError, ValueError):
            continue

    return V3Episode(
        episode_index=_int("episode_index"),
        length=_int("length"),
        dataset_from_index=_int("dataset_from_index"),
        dataset_to_index=_int("dataset_to_index"),
        data_chunk_index=_int("data/chunk_index"),
        data_file_index=_int("data/file_index"),
        tasks=tasks,
        videos=videos,
        raw=dict(row),
    )


def read_v3_meta(root: Path) -> V3DatasetMeta:
    """读取 v3 数据集的全部元信息。

    :param root: 数据集根目录（含 ``meta/`` ``data/`` ``videos/``）
    :raises FileNotFoundError: 缺 ``meta/info.json``
    :raises ValueError: 缺 ``meta/episodes``（v3 必需）
    """
    root = Path(root)
    info = _load_info(root)

    ep_paths = _episodes_parquet_paths(root)
    if not ep_paths:
        raise ValueError(
            f"这是 v3 数据集但缺少 meta/episodes/：{root}\n"
            "v3 的 episode 边界记录在 meta/episodes 的 parquet 里，没有它无法切分 episode。"
        )

    ep_table = _concat_parquet_tables(ep_paths)
    ep_df = ep_table.to_pandas()
    episodes = [_parse_episode_row(row) for row in ep_df.to_dict("records")]
    episodes.sort(key=lambda e: e.episode_index)

    return V3DatasetMeta(
        root=root,
        codebase_version=str(info.get("codebase_version", "")),
        fps=float(info.get("fps", 30) or 30),
        robot_type=info.get("robot_type"),
        features=info.get("features", {}) or {},
        total_episodes=int(info.get("total_episodes", len(episodes)) or len(episodes)),
        total_frames=int(info.get("total_frames", 0) or 0),
        data_path_template=info.get("data_path"),
        video_path_template=info.get("video_path"),
        episodes=episodes,
        tasks=_load_tasks(root),
        info=info,
    )


def iter_v3_episodes(root: Path) -> Iterator[V3Episode]:
    """按 ``episode_index`` 升序迭代所有 episode。"""
    for ep in read_v3_meta(root).episodes:
        yield ep


# ============================================================
# 数据读取
# ============================================================

def resolve_data_path(meta: V3DatasetMeta, episode: V3Episode) -> Path:
    """定位某 episode 所在的 ``data/*.parquet``。

    优先用模板拼接，模板缺失或文件不存在时回退到按 chunk/file index 直接拼。
    """
    chunk, fidx = episode.data_chunk_index, episode.data_file_index

    candidates: List[Path] = []
    tmpl = meta.data_path_template
    if tmpl:
        try:
            rel = tmpl.format(chunk_index=chunk, file_index=fidx,
                              episode_chunk=chunk, episode_index=episode.episode_index)
            candidates.append(meta.root / rel)
        except (KeyError, IndexError, ValueError):
            pass

    candidates.append(meta.root / "data" / f"chunk-{chunk:03d}" / f"file-{fidx:03d}.parquet")
    candidates.append(meta.root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode.episode_index:06d}.parquet")

    for c in candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        f"找不到 episode {episode.episode_index} 的数据文件。已尝试：\n"
        + "\n".join(f"  {c}" for c in candidates)
    )


def resolve_video_path(
    meta: V3DatasetMeta,
    video_key: str,
    episode: V3Episode,
) -> Optional[Path]:
    """定位某 episode 某一路视频的真实文件。

    **不信任** ``info.json`` 的扩展名（戴盟声明 ``.mp4``、实际 ``.mov``），
    按 :data:`VIDEO_EXTENSIONS` 顺序探测磁盘上的真实文件。

    :returns: 文件路径；不存在返回 ``None``（调用方决定是报错还是降级）
    """
    ref = episode.videos.get(video_key)
    if ref is not None:
        chunk, fidx = ref.chunk_index, ref.file_index
    else:
        # meta 里没记这一路：退回 file-000 探测，不猜 chunk
        chunk, fidx = 0, 0

    base = meta.root / "videos" / video_key / f"chunk-{chunk:03d}" / f"file-{fidx:03d}"
    for ext in VIDEO_EXTENSIONS:
        p = base.with_suffix(ext)
        if p.exists():
            return p

    # 兜底：目录存在但文件名不符合约定时，取目录内第一个视频
    d = base.parent
    if d.is_dir():
        for ext in VIDEO_EXTENSIONS:
            hits = sorted(d.glob(f"*{ext}"))
            if hits:
                return hits[0]
    return None


def read_v3_frames(
    root: Path,
    episode_index: Optional[int] = None,
    columns: Optional[Sequence[str]] = None,
    max_frames: Optional[int] = None,
    *,
    verify_boundaries: bool = True,
):
    """读取某 episode 的帧数据，返回 ``pandas.DataFrame``。

    episode 切分走**双路交叉校验**：

    1. ``meta/episodes`` 的 ``dataset_from_index`` / ``dataset_to_index``
    2. ``data/*.parquet`` 的 ``episode_index`` 列

    两路结果不一致时抛 :class:`ValueError`。静默取其一会在数据错位时
    给出看起来正常的错误结果——这正是要避免的。

    :param root: 数据集根目录
    :param episode_index: 要读的 episode；``None`` 表示读第一个
    :param columns: 只读这些列（None = 全部）
    :param max_frames: 最多返回多少帧
    :param verify_boundaries: 是否做双路校验（大文件上可关掉换速度）
    """
    meta = read_v3_meta(root)
    if not meta.episodes:
        raise ValueError(f"数据集没有任何 episode：{root}")

    if episode_index is None:
        ep = meta.episodes[0]
    else:
        ep = next((e for e in meta.episodes if e.episode_index == episode_index), None)
        if ep is None:
            raise KeyError(
                f"episode_index={episode_index} 不存在。"
                f"可用范围：{meta.episodes[0].episode_index}..{meta.episodes[-1].episode_index}"
            )

    data_path = resolve_data_path(meta, ep)
    df = _read_parquet_any(data_path).to_pandas()

    # ---- 路 1：episode_index 列 ----
    by_col = None
    if "episode_index" in df.columns:
        by_col = df[df["episode_index"] == ep.episode_index]

    # ---- 路 2：dataset_from/to_index 区间 ----
    by_range = None
    if "index" in df.columns and ep.dataset_to_index > ep.dataset_from_index:
        by_range = df[(df["index"] >= ep.dataset_from_index) & (df["index"] < ep.dataset_to_index)]

    if verify_boundaries and by_col is not None and by_range is not None:
        if len(by_col) != len(by_range):
            raise ValueError(
                f"episode {ep.episode_index} 边界校验失败：\n"
                f"  按 episode_index 列切出 {len(by_col)} 行\n"
                f"  按 dataset_from/to_index 切出 {len(by_range)} 行\n"
                f"  meta 记录 length={ep.length}\n"
                f"  数据文件：{data_path}"
            )

    if by_col is not None:
        result = by_col
    elif by_range is not None:
        result = by_range
    else:
        # 单 episode 文件（v2 风格或 v3 单 episode 数据集）：整表即该 episode
        result = df

    if columns is not None:
        missing = [c for c in columns if c not in result.columns]
        if missing:
            raise KeyError(f"数据文件缺少列 {missing}；实际列：{list(result.columns)}")
        result = result[list(columns)]

    if max_frames is not None:
        result = result.head(max_frames)

    return result.reset_index(drop=True)


# ============================================================
# 视频解码
# ============================================================

def probe_video(path: Path) -> Dict[str, Any]:
    """读取视频基本参数。

    优先用 PyAV（纯进程内解析，不 fork），失败再退回 ffprobe。

    **为什么优先 PyAV**：ffprobe 是子进程，在磁盘 I/O 紧张或容器
    ``/dev/shm`` 异常的环境里会长时间阻塞，而阻塞被 ``timeout`` 打断后
    函数只能返回 ``{}``——调用方看到的是「视频读不出来」，实际是探测超时。
    PyAV 实测同一文件 0.003 秒返回，且不依赖子进程调度。

    失败时返回 ``{}``，但会把原因写进 ``__last_probe_error`` 供排查
    （不抛异常，因为探测失败不等于数据不可用）。
    """
    global __last_probe_error
    __last_probe_error = None

    path = Path(path)
    if not path.exists():
        __last_probe_error = f"文件不存在：{path}"
        return {}

    # ---- 路线 1：PyAV（首选） ----
    try:
        import av  # type: ignore

        with av.open(str(path)) as container:
            streams = container.streams.video
            if not streams:
                __last_probe_error = "PyAV 未找到视频流"
                return {}
            s = streams[0]
            cc = s.codec_context
            nb = int(s.frames) if s.frames else None
            duration = None
            if s.duration and s.time_base:
                duration = float(s.duration * s.time_base)
            return {
                "codec": cc.name,
                "pix_fmt": cc.pix_fmt,
                "width": int(cc.width or 0),
                "height": int(cc.height or 0),
                "fps": float(s.average_rate) if s.average_rate else 0.0,
                "nb_frames": nb,
                "bits_per_raw_sample": None,
                "duration_s": duration,
                "probe_backend": "pyav",
            }
    except ImportError:
        __last_probe_error = "PyAV 未安装，改用 ffprobe"
    except Exception as exc:  # PyAV 对畸形文件抛的异常类型很杂
        __last_probe_error = f"PyAV 失败：{type(exc).__name__}: {exc}"

    # ---- 路线 2：ffprobe（兜底） ----
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_streams", "-select_streams", "v:0", str(path),
    ]

    def _safe_int(v: Any, default: int = 0) -> int:
        # ffprobe 对某些容器返回空字符串或 "N/A"，直接 int() 会抛 ValueError，
        # 进而让整个 probe 静默失败——曾经就是这样丢掉全部视频元信息的。
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    try:
        # stdin 必须显式断开：ffprobe 会读 stdin，父进程 stdin 是管道且无数据时
        # 会一直阻塞到 timeout 被触发，异常被吃掉后表现为「元信息读不出来」。
        out = subprocess.run(
            cmd, capture_output=True, timeout=30, stdin=subprocess.DEVNULL
        )
        if out.returncode != 0:
            __last_probe_error = f"ffprobe rc={out.returncode}: {out.stderr.decode(errors='replace')[:200]}"
            return {}
        data = json.loads(out.stdout.decode("utf-8", errors="replace"))
        streams = data.get("streams") or []
        if not streams:
            __last_probe_error = "ffprobe 未找到视频流"
            return {}
        s = streams[0]

        num, _, den = str(s.get("avg_frame_rate") or "0/1").partition("/")
        try:
            fps = float(num) / float(den) if float(den) else 0.0
        except (TypeError, ValueError, ZeroDivisionError):
            fps = 0.0

        nb = _safe_int(s.get("nb_frames"), 0)
        dur_raw = str(s.get("duration", ""))
        return {
            "codec": s.get("codec_name"),
            "pix_fmt": s.get("pix_fmt"),
            "width": _safe_int(s.get("width"), 0),
            "height": _safe_int(s.get("height"), 0),
            "fps": fps,
            "nb_frames": nb or None,
            "bits_per_raw_sample": _safe_int(s.get("bits_per_raw_sample"), 0) or None,
            "duration_s": float(dur_raw) if dur_raw.replace(".", "", 1).isdigit() else None,
            "probe_backend": "ffprobe",
        }
    except subprocess.TimeoutExpired:
        __last_probe_error = "ffprobe 超时（30s）"
        return {}
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        __last_probe_error = f"ffprobe 失败：{type(exc).__name__}: {exc}"
        return {}


#: 最近一次 :func:`probe_video` 失败的原因，排查用；成功时为 ``None``。
__last_probe_error: Optional[str] = None


def iter_ffv1_frames(
    path: Path,
    pix_fmt: str,
    width: int,
    height: int,
    max_frames: Optional[int] = None,
    backend: str = "auto",
) -> Iterator[np.ndarray]:
    """流式解码 FFV1 无损视频，产出**原始整数**帧。

    与旧实现的区别：**不做去基线、不做归一化、不转 float**。
    读取层只负责把文件里的数值原样交出来，怎么解释是调用方的事。

    - ``gbrp16le`` → ``(H, W, 3)`` ``uint16``
    - ``gray16le`` → ``(H, W)`` ``uint16``

    :param backend: ``"auto"``（PyAV 优先，ffmpeg 兜底）/ ``"pyav"`` / ``"ffmpeg"``

    .. warning::
       **不要用 cv2 解 FFV1。** cv2 会把 ``gbrp16le`` 强制降到 ``uint8``，
       实测背景值 30000 被压成 117（30000/256），触觉形变信号（幅度 ±40）
       会完全埋在量化噪声里。

    .. note::
       默认后端是 PyAV 而不是 ffmpeg 子进程。ffmpeg 子进程在磁盘 I/O 紧张的
       环境里会长时间阻塞（实测 148 MB / 3265 帧的 FFV1 文件超过 180 秒未读完），
       而 PyAV 在进程内解码同一文件的前 5 帧只要 0.03 秒。子进程后端保留为兜底。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"视频不存在：{path}")

    if pix_fmt not in FFV1_PIX_FMTS:
        raise ValueError(
            f"不支持的 pix_fmt={pix_fmt!r}，可用：{sorted(FFV1_PIX_FMTS)}"
        )

    if backend in ("auto", "pyav"):
        yielded = False
        try:
            for frame in _iter_pyav_frames(path, max_frames=max_frames):
                yielded = True
                yield frame
            return
        except ImportError:
            if backend == "pyav":
                raise
        except Exception:
            if backend == "pyav":
                raise
            if yielded:
                # 已经开始产帧后失败：不能再切后端重来，否则调用方会收到重复帧
                raise

    yield from _iter_ffmpeg_frames(path, pix_fmt, width, height, max_frames)


def _iter_pyav_frames(path: Path, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """PyAV 进程内解码，产出原始整数帧（uint8 或 uint16，取决于 pix_fmt）。"""
    try:
        import av  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("需要 PyAV：pip install av") from exc

    with av.open(str(path)) as container:
        streams = container.streams.video
        if not streams:
            raise ValueError(f"视频没有视频流：{path}")
        stream = streams[0]
        # 多线程解码；thread_type=FRAME 对无损编码有效且安全
        try:
            stream.thread_type = "FRAME"
        except (AttributeError, ValueError):
            pass

        count = 0
        for frame in container.decode(stream):
            if max_frames is not None and count >= max_frames:
                break
            arr = frame.to_ndarray()
            # 单通道时 PyAV 可能给 (H, W, 1)，统一压成 (H, W)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            yield arr
            count += 1


def _iter_ffmpeg_frames(
    path: Path,
    pix_fmt: str,
    width: int,
    height: int,
    max_frames: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """ffmpeg 子进程解码兜底。逐帧从 stdout 读，内存与单帧同阶。"""
    channels = 3 if pix_fmt.startswith("gbrp") else 1
    frame_bytes = width * height * 2 * channels

    cmd = [
        "ffmpeg", "-v", "quiet",
        "-i", str(path),
        "-f", "rawvideo", "-pix_fmt", pix_fmt,
        "-",
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,   # 理由同 probe_video：不让 ffmpeg 等 stdin
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=frame_bytes * 2,
    )
    try:
        count = 0
        while True:
            if max_frames is not None and count >= max_frames:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break

            if channels == 3:
                plane = width * height
                planes = [
                    np.frombuffer(raw[i * plane * 2:(i + 1) * plane * 2], dtype="<u2")
                    .reshape(height, width)
                    for i in range(3)
                ]
                # gbrp16le 的平面顺序是 G, B, R；这里原样返回，不重排、不解释
                yield np.stack(planes, axis=-1)
            else:
                yield np.frombuffer(raw, dtype="<u2").reshape(height, width)
            count += 1
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except OSError:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except (subprocess.TimeoutExpired, OSError):
            try:
                proc.kill()
            except OSError:
                pass


def iter_cv2_frames(path: Path, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """用 cv2 流式解码常规有损视频（h264 等），产出 BGR ``uint8``。

    cv2 是可选依赖，缺失时抛 ImportError。
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("解码常规视频需要 opencv-python：pip install opencv-python") from exc

    cap = cv2.VideoCapture(str(path))
    try:
        count = 0
        while True:
            if max_frames is not None and count >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
            count += 1
    finally:
        cap.release()


def video_pix_fmt(meta: V3DatasetMeta, video_key: str) -> Optional[str]:
    """从 ``info.json`` 取某路视频的 ``pix_fmt``。"""
    feat = meta.features.get(video_key) or {}
    info = feat.get("info") or {}
    return info.get("video.pix_fmt")


def video_shape(meta: V3DatasetMeta, video_key: str) -> Tuple[int, int]:
    """从 ``info.json`` 取某路视频的 ``(height, width)``。"""
    feat = meta.features.get(video_key) or {}
    shape = feat.get("shape") or []
    if len(shape) >= 2:
        try:
            return int(shape[0]), int(shape[1])
        except (TypeError, ValueError):
            pass
    info = feat.get("info") or {}
    return int(info.get("video.height", 0) or 0), int(info.get("video.width", 0) or 0)


__all__ = [
    "VIDEO_EXTENSIONS",
    "FFV1_PIX_FMTS",
    "V3VideoRef",
    "V3Episode",
    "V3DatasetMeta",
    "detect_codebase_version",
    "is_v3",
    "read_v3_meta",
    "load_tasks",
    "iter_v3_episodes",
    "resolve_data_path",
    "resolve_video_path",
    "read_v3_frames",
    "probe_video",
    "iter_ffv1_frames",
    "iter_cv2_frames",
    "video_pix_fmt",
    "video_shape",
]
