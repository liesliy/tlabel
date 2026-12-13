"""
LeRobot ↔ TLabel 双向转换器

v0.17 Breaking Change: 只使用 Schema V2 (14维) 格式。

用法:
    # LeRobot → TLabel
    from tlabel.converters import lerobot_to_tlabel
    data = lerobot_to_tlabel("path/to/lerobot_episode/")

    # TLabel → LeRobot
    from tlabel.converters import tlabel_to_lerobot
    tlabel_to_lerobot("tlabel_annotations.json", "path/to/lerobot_episode/")
"""

import json
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict

try:
    import pyarrow.parquet as pq
    import pyarrow as pa
except ImportError:
    raise ImportError(
        "LeRobot converter requires pyarrow. Install with: pip install pyarrow"
    )

from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import SCHEMA_V2_FIELD_NAMES, TLabelSchemaV2
from tlabel.converters._encoding import (
    V3_EXPORT_FIELDS,
    build_channels,
    encode_schema_v2,
)
from tlabel.core.capabilities import filter_capabilities


def _read_target_field_names(
    lerobot_path: Path,
    tactile_field: str,
) -> Optional[List[str]]:
    """读目标数据集 ``meta/info.json`` 里声明的触觉列序。

    返回 ``None`` 表示目标没声明（旧数据集或手写的最小 fixture），
    由调用方决定兜底顺序。
    """
    info_path = Path(lerobot_path) / "meta" / "info.json"
    if not info_path.exists():
        return None
    try:
        meta = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    feat = (meta.get("features") or {}).get(tactile_field) or {}
    names = feat.get("names") or feat.get("feature_names")
    return list(names) if names else None


def lerobot_to_tlabel(
    lerobot_path: Union[str, Path],
    tactile_field: str = "observation.tactile",
    output_format: str = "tlabel"
) -> TLabelData:
    """从 LeRobot Parquet 文件加载触觉数据，转换为 TLabelData（Schema V2）"""
    path = Path(lerobot_path)
    
    # 1. 读取 meta/info.json
    info_path = path / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"LeRobot meta file not found: {info_path}")
    
    with open(info_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    
    # 2. 读取 Parquet 文件
    # LeRobot v2.1 标准是 data/chunk-XXX/episode_XXXXXX.parquet（嵌套），
    # 早期版本和部分第三方数据集是 data/*.parquet（平铺）。rglob 两种都能覆盖，
    # 路径补零后按字符串排序即等价于按 (chunk_id, episode_index) 数值排序。
    data_dir = path / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    
    tables = [pq.read_table(pf) for pf in parquet_files]
    table = pa.concat_tables(tables)
    df = table.to_pandas()

    # 3. 提取触觉字段
    if tactile_field not in df.columns:
        available = [c for c in df.columns if "tactile" in c.lower() or "force" in c.lower()]
        raise ValueError(
            f"Tactile field '{tactile_field}' not found in parquet.\n"
            f"Available columns: {available[:10]}..."
        )
    
    tactile_data = df[tactile_field].values
    
    # 4. 构建 TLabelFrame 列表
    frames = []
    for i, tact in enumerate(tactile_data):
        if isinstance(tact, (list, np.ndarray)):
            tact_array = np.array(tact)
        else:
            tact_array = np.array([float(tact)])
        
        # 构建 Schema V2
        feature_names = meta.get("features", {}).get(tactile_field, {}).get("feature_names", [])
        schema_v2 = TLabelSchemaV2()  # 默认值
        
        if len(feature_names) == len(tact_array):
            for name, val in zip(feature_names, tact_array):
                fval = float(val)
                if name == "contact":
                    schema_v2.contact = fval > 0.5
                elif name == "force_magnitude":
                    schema_v2.force_magnitude = fval
                elif name == "slip_event":
                    schema_v2.slip_event = fval > 0.5
                elif name == "object_deformation":
                    schema_v2.object_deformation = fval
                elif name == "confidence":
                    schema_v2.confidence = fval
                elif name == "temperature":
                    schema_v2.temperature = fval
        
        timestamp = float(df["timestamp"].iloc[i]) if "timestamp" in df.columns else i * 0.033
        
        frame = TLabelFrame(
            frame_idx=i,
            timestamp_s=round(timestamp, 4),
            schema_v2=schema_v2,
            manipulation_phase="idle",
            confidence=1.0,
        )
        frames.append(frame)
    
    # 5. 构建 sensor_info
    sensor_info = {
        "type": "lerobot_tactile",
        "model": meta.get("robot_type", "unknown"),
        "source": "LeRobot Parquet",
    }
    
    episode_info = {
        "episode_id": meta.get("episode_id", path.stem),
        "task": meta.get("task", ""),
    }
    
    # LeRobot 的 feature 名可能来自任意 parquet 列，不保证落在 Schema V2 的
    # 13 个能力键内，因此只保留合法交集（v0.23.3 起）。
    capabilities = filter_capabilities(
        {name: True for name in feature_names} if feature_names else {}
    )
    
    return TLabelData(
        frames=frames,
        sensor_info=sensor_info,
        episode_info=episode_info,
        capabilities=capabilities,
        sensor_id=f"lerobot_{path.stem}",
    )


def tlabel_to_lerobot(
    tlabel_path: Union[str, Path, TLabelData],
    lerobot_path: Union[str, Path],
    tactile_field: str = "observation.tactile",
    action_field: str = "action",
    overwrite: bool = False,
    image_shape: Optional[tuple] = None,
    adapter: Optional[object] = None,
):
    """将 TLabel 标注写回 LeRobot Parquet 文件（Schema V2 格式）

    参数:
        tlabel_path: TLabel JSON 文件路径，**或直接传 ``TLabelData`` 实例**。
            传实例时直接读内存里的 ``frame.schema_v2``，省掉「落盘再读回」
            这一步；两条路走同一个 ``encode_schema_v2``，产物一致。
        lerobot_path: LeRobot 数据集目录路径
        tactile_field: 触觉字段名
        action_field: 动作字段名（保留）
        overwrite: 是否覆盖已有字段
        image_shape: 可选，手动指定触觉图像形状 (H, W, C)。
                     如果未提供且提供了 adapter，将调用 adapter.detect_image_shape()。
        adapter: 可选，传感器/数据集适配器实例，用于自动检测图像形状。
    """
    lerobot_path = Path(lerobot_path)

    # 1. 取每帧的 schema_v2
    if isinstance(tlabel_path, TLabelData):
        frames = list(tlabel_path.frames)
        if not frames:
            raise ValueError("TLabelData has no frames")
        sv2_per_frame = [f.schema_v2 for f in frames]
        caps_raw = tlabel_path.capabilities
        source_field_names: Optional[List[str]] = None
    else:
        tlabel_path = Path(tlabel_path)
        with open(tlabel_path, "r", encoding="utf-8") as f:
            tlabel_data = json.load(f)

        frames = tlabel_data.get("frames", [])
        if not frames:
            raise ValueError("TLabel JSON has no frames")
        sv2_per_frame = [fr.get("schema_v2", {}) or {} for fr in frames]
        source_field_names = list(tlabel_data.get("feature_names_v2") or []) or None
        caps_raw = tlabel_data.get("capabilities", {}) or {}

    # 2. 字段顺序：目标是已有 LeRobot 数据集，必须按它自己声明的列序编码。
    #
    # 按内部默认猜列宽是错位的源头：目标若是 12 列 V3 而这里按 14 列 V2 写，
    # 每一列都会偏一格，而 parquet 不会报错 —— 下游拿到的是语义错位的数值，
    # 看起来却完全正常。优先序：目标 info.json → 来源声明 → V3.0 字段集。
    feature_names = _read_target_field_names(lerobot_path, tactile_field)
    if not feature_names:
        feature_names = source_field_names
    if not feature_names:
        feature_names = list(V3_EXPORT_FIELDS)

    # 2. 读取现有 Parquet
    # 同 lerobot_to_tlabel：v2.1 是嵌套 chunk 目录，旧格式是平铺，用 rglob 兼容两者。
    data_dir = lerobot_path / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")

    tables = [pq.read_table(pf) for pf in parquet_files]
    table = pa.concat_tables(tables)
    df = table.to_pandas()

    # 记录每个 parquet 文件在全局 df 中的行区间，写回时按区间原地更新，
    # 保证 chunk/episode 目录结构和 meta/episodes.jsonl 的分片信息不被破坏。
    file_bounds = []
    cursor = 0
    for pf, tbl in zip(parquet_files, tables):
        n = tbl.num_rows
        file_bounds.append((pf, cursor, cursor + n))
        cursor += n

    # 3. 验证帧数匹配
    if len(df) != len(frames):
        raise ValueError(
            f"Frame count mismatch: LeRobot has {len(df)} frames, "
            f"TLabel has {len(frames)} frames"
        )

    # 4. 构建触觉特征矩阵
    # 编码规则统一由 converters/_encoding.py 提供：向量取 L2 范数、
    # 枚举映射类别索引、bool → 1.0/0.0，禁止对非标量字段静默置 0.0。
    tactile_matrix = [
        encode_schema_v2(sv2, feature_names) for sv2 in sv2_per_frame
    ]

    tactile_array = np.array(tactile_matrix, dtype=np.float32)

    # 5. 添加到 DataFrame
    if tactile_field in df.columns and not overwrite:
        raise ValueError(
            f"Field '{tactile_field}' already exists. Use overwrite=True to replace."
        )

    df[tactile_field] = list(tactile_array)

    # 6. 写回 Parquet（原地逐文件更新，不改变 chunk/episode 结构）
    for pf, start, end in file_bounds:
        chunk = df.iloc[start:end]
        new_table = pa.Table.from_pandas(chunk, preserve_index=False)
        pq.write_table(new_table, pf)
    output_parquet = parquet_files[0]

    # 7. 更新 meta/info.json
    info_path = lerobot_path / "meta" / "info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {"features": {}}

    # 7a. 触觉特征 shape
    #
    # 布局判定按字段语义，不按宽度：V3 的标志是「有 normal_force 且没有弃用
    # 字段」，14 这个数字本身不说明任何事（自定义列序也可以是 14 列）。
    _names_set = set(feature_names)
    _is_v3 = "normal_force" in _names_set and not (
        {"confidence", "compliance_level"} & _names_set
    )
    _layout = "v3" if _is_v3 else "v2"
    meta["features"][tactile_field] = {
        "dtype": "float32",
        "shape": [len(feature_names)],
        "type": "vector",
        "names": feature_names,
        "feature_names": feature_names,
        "channels_ref": "channels",
        "tlabel_schema_version": _layout,
        "description": (
            f"TLabel {_layout.upper()} annotated tactile features "
            f"({len(feature_names)} dimensions)"
        ),
    }

    # 7a-2. 通道三态声明（LeRobot #4469 方案）。与 export 路径同一实现，
    # 保证「从零创建」和「写回」产出的 channels 语义一致。
    meta["channels"] = build_channels(frames, caps_raw, feature_names)

    # 7b. 触觉图像 shape（如果提供了 image_shape 或 adapter）
    if image_shape is None and adapter is not None:
        if hasattr(adapter, 'detect_image_shape'):
            image_shape = adapter.detect_image_shape()

    if image_shape is not None:
        image_field = tactile_field.replace(".tactile", ".tactile_image")
        if image_field == tactile_field:
            image_field = "observation.tactile_image"
        meta["features"][image_field] = {
            "dtype": "uint8",
            "shape": list(image_shape),
        }

    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[OK] Tactile annotations written to {len(file_bounds)} parquet file(s) "
        f"under {data_dir} ({len(df)} frames total)"
    )
    if image_shape is not None:
        print(f"[OK] Tactile image shape detected: {image_shape}")
    print(f"[OK] Updated meta/info.json with '{tactile_field}' schema")


def detect_image_shape_for_lerobot(
    lerobot_path: Union[str, Path],
    adapter: Optional[object] = None,
    tactile_field: str = "observation.tactile",
) -> Optional[tuple]:
    """从 LeRobot 数据集或适配器检测触觉图像形状

    优先级:
    1. adapter.detect_image_shape() 如果提供了 adapter
    2. meta/info.json 中的 image shape 字段
    3. 从 parquet 数据中采样推断

    参数:
        lerobot_path: LeRobot 数据集目录路径
        adapter: 可选，传感器/数据集适配器实例
        tactile_field: 触觉字段名

    返回:
        (height, width, channels) 或 None
    """
    path = Path(lerobot_path)

    # 1. 从 adapter 获取
    if adapter is not None and hasattr(adapter, 'detect_image_shape'):
        shape = adapter.detect_image_shape()
        if shape is not None:
            return shape

    # 2. 从 meta/info.json 获取
    info_path = path / "meta" / "info.json"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        features = meta.get("features", {})
        # 查找可能的图像字段
        for key, feat in features.items():
            if "image" in key.lower() or "tactile_image" in key.lower():
                shape = feat.get("shape")
                if shape and len(shape) >= 2:
                    return tuple(shape)

    # 3. 从 parquet 数据采样推断
    data_dir = path / "data"
    parquet_files = sorted(data_dir.glob("*.parquet"))
    if parquet_files:
        try:
            table = pq.read_table(parquet_files[0])
            df = table.to_pandas()
            if tactile_field in df.columns:
                sample = df[tactile_field].iloc[0]
                if isinstance(sample, (list, np.ndarray)):
                    arr = np.array(sample)
                    if arr.ndim >= 1:
                        return arr.shape
        except Exception:
            pass

    return None


__all__ = ["lerobot_to_tlabel", "tlabel_to_lerobot", "detect_image_shape_for_lerobot"]
