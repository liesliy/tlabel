"""
戴盟(Daimon)数据集适配器 — 将Daimon-Infinity Parquet数据转换为TLabelData

这是Daimon的数据集（离线）适配器，用于加载DM-TacClaw采集的.parquet/LeRobot格式数据。
实时传感器适配器见 daimon_dm_tac.py。

Daimon-Infinity数据格式特点:
- 主数据: Parquet格式 (data/chunk-xxx/file-xxx.parquet)
- observation.state: 114维float32 (位姿+关节+触觉+IMU)
- action: 111维float32
- 触觉视频: FFV1编码.mov (deformation/shear/depth各一路, gbrp16le/gray16le)
- 数值触觉: finger0~finger35 (idx 67-102, 常为9930占位)
- 占位值: 9930.0 = 无效/未启用维度
- fps: 30

目录结构:
  DM-DataClaw/datasets/v1_3_usb_backups_XXXX/DEVICE_ID_lerobot_TIME/
  ├── meta/info.json          # 数据集配置(含videos字段)
  ├── meta/stats.json         # 统计信息
  ├── meta/tasks.parquet      # 任务描述
  ├── data/chunk-000/file-000.parquet  # 主数据
  ├── videos/
  │   ├── observation.deformation.gripperrighttactile/
  │   │   └── chunk-000/file-000.mov   # FFV1/gbrp16le
  │   ├── observation.shear.gripperrighttactile/
  │   │   └── chunk-000/file-000.mov   # FFV1/gbrp16le
  │   ├── observation.depth.gripperrighttactile/
  │   │   └── chunk-000/file-000.mov   # FFV1/gray16le
  │   └── observation.images.cam_right/
  │       └── chunk-000/file-000.mp4   # h264/yuv420p
  └── episodes_metadata.json

支持加载方式:
  1. 指定parquet文件路径 (自动查找同级meta/和videos/)
  2. 指定episode目录路径 (自动查找data/和meta/)
  3. 指定parquet文件 (直接加载)
"""

import math
import json
import struct
import tempfile
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple, Union, Iterator
from itertools import chain

from tlabel.adapters.base import BaseAdapter
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import subprocess
    HAS_SUBPROCESS = True
except ImportError:
    HAS_SUBPROCESS = False

# HACK: 占位值常量 — Daimon用9930.0表示无效维度
PLACEHOLDER = 9930.0

# ============================================================
# 触觉视频读取常量（2026-12-08 实测标定）
# ============================================================
# 戴盟 FFV1 触觉视频是 16bit 无损编码，无接触区的背景值实测恒为 30000
# （320×240 全帧中位数在整段 episode 内的漂移只有 23 级）。这是**读出来的
# 观测事实**，不是厂家文档给的值，所以只用作合理性检查，不用作基线——
# 基线逐帧取中位数，见 _to_signal()。
TACTILE_BASELINE_NOMINAL = 30000.0

# 背景噪声实测 std ≈ 3.04 编码级，取 5σ 作为「有信号」的门限。
# 这个门限的作用是压掉无接触帧的噪声，让 contact 判定不随帧漂移。
TACTILE_NOISE_STD = 3.04
TACTILE_NOISE_GATE = 5.0 * TACTILE_NOISE_STD  # ≈ 15.2 编码级

# 16bit 满量程。仅在需要 0-1 范围做纹理/边缘这类对线性缩放敏感的运算时
# 用作**固定**分母，保证跨帧可比。不用逐帧百分位/最大值。
TACTILE_FULL_SCALE = 65535.0

# 光流用的固定 8bit 映射增益：编码级 × 该系数后裁剪到 0-255。
# 实测接触区信号峰值约 122 级，×2 得到 244，留一点余量取 2.0。
# 固定增益保证静止段噪声不会被逐帧放大成「运动」。
TACTILE_FLOW_GAIN = 2.0

# 触觉视频模态名（用于从视频键名解析 instance 与模态）
_TACTILE_MODALITIES = ("deformation", "shear", "depth")

# observation.state 维度定义 (114维)
STATE_DIMS = {
    "left_x": 0, "left_y": 1, "left_z": 2,
    "left_qx": 3, "left_qy": 4, "left_qz": 5, "left_qw": 6,
    "right_x": 7, "right_y": 8, "right_z": 9,
    "right_qx": 10, "right_qy": 11, "right_qz": 12, "right_qw": 13,
    "head_x": 14, "head_y": 15, "head_z": 16,
    "head_qx": 17, "head_qy": 18, "head_qz": 19, "head_qw": 20,
    "left_eye_x": 21, "left_eye_y": 22, "left_eye_z": 23,
    "left_eye_qx": 24, "left_eye_qy": 25, "left_eye_qz": 26, "left_eye_qw": 27,
    "right_eye_x": 28, "right_eye_y": 29, "right_eye_z": 30,
    "right_eye_qx": 31, "right_qy": 32, "right_qz": 33, "right_qw": 34,
    "third_x": 35, "third_y": 36, "third_z": 37,
    "third_qx": 38, "third_qy": 39, "third_qz": 40, "third_qw": 41,
    "arm_left_1": 42, "arm_left_2": 43, "arm_left_3": 44, "arm_left_4": 45,
    "arm_left_5": 46, "arm_left_6": 47, "arm_left_7": 48,
    "arm_right_1": 49, "arm_right_2": 50, "arm_right_3": 51, "arm_right_4": 52,
    "arm_right_5": 53, "arm_right_6": 54, "arm_right_7": 55,
    "head_pitch": 56, "head_yaw": 57,
    "hip_pitch": 58, "hip_yaw": 59, "knee": 60, "left_wheel": 61, "right_wheel": 62,
    "gripper": 63, "gripper_left": 64, "gripper_right": 65,
    "finger_0": 66, "finger_1": 67, "finger_2": 68, "finger_3": 69,
    "finger_4": 70, "finger_5": 71, "finger_6": 72, "finger_7": 73,
    "finger_8": 74, "finger_9": 75, "finger_10": 76, "finger_11": 77,
    "finger_12": 78, "finger_13": 79, "finger_14": 80, "finger_15": 81,
    "finger_16": 82, "finger_17": 83, "finger_18": 84, "finger_19": 85,
    "finger_20": 86, "finger_21": 87, "finger_22": 88, "finger_23": 89,
    "finger_24": 90, "finger_25": 91, "finger_26": 92, "finger_27": 93,
    "finger_28": 94, "finger_29": 95, "finger_30": 96, "finger_31": 97,
    "finger_32": 98, "finger_33": 99, "finger_34": 100, "finger_35": 101,
    "left_acc_x": 102, "left_acc_y": 103, "left_acc_z": 104,
    "left_gyro_x": 105, "left_gyro_y": 106, "left_gyro_z": 107,
    "right_acc_x": 108, "right_acc_y": 109, "right_acc_z": 110,
    "right_gyro_x": 111, "right_gyro_y": 112, "right_gyro_z": 113,
}


# ============================================================
# 视频查找与解码（Bug1-6全部重写）
# ============================================================

# ============================================================
# 视频查找（v3 结构委托 tlabel.converters.lerobot_v3）
# ============================================================

def _parse_video_key(video_key: str) -> Tuple[Optional[str], Optional[str]]:
    """从 LeRobot 视频键名解析出 (模态, 实例 ID)。

    实测两种命名（2026-12-08）：

    - DM-DataClaw（夹爪二指）::

          observation.deformation.gripperrighttactile
          observation.images.cam_right

    - DM-DataDex（外骨骼六指）::

          observation.deformation.cam_left_hand_indexFinger_tactile
          observation.shear.cam_right_hand_thumb_tactile

    解析规则：剥掉 ``observation.`` 前缀，按第一个 ``.`` 切成模态与传感器体，
    再剥掉传感器体尾部的 ``_tactile`` / ``tactile`` 后缀。

    ``depth`` 要单独说：它既可能是触觉深度场（单通道 ``gray16le``，六指位各
    一路），也可能是**第三人称深度相机**。实测
    ``DataDex_Datasets/tacexo_Fold_the_towels_pc_0206_110646`` 的 22 路视频里
    同时存在::

        observation.depth.cam_left_hand_thumb_tactile   ← 触觉深度场
        observation.depth.cam_third_view                ← 第三人称深度相机

    只看模态名会把后者也当成一个「指位」，凭空多出一个没有触觉数据的实例。
    判据是 ``_tactile`` 后缀：触觉那六路一定带，深度相机不带。
    ``deformation`` / ``shear`` 不用这个判据——这两个词在机器人数据里只指触觉，
    不会指别的相机，所以不带后缀也当触觉（DataClaw 的
    ``observation.deformation.gripper`` 就是这种写法）。

    :returns: ``(vtype, instance_id)``；不是触觉/相机视频时返回 ``(None, None)``。
              ``vtype`` 取 ``deformation`` / ``shear`` / ``depth`` / ``cam`` /
              ``rgb_tactile`` 之一。
    """
    body = video_key[len("observation."):] if video_key.startswith("observation.") else video_key
    if "." not in body:
        return None, None
    head, rest = body.split(".", 1)

    def _strip_tactile(name: str) -> Tuple[str, bool]:
        """剥掉 ``_tactile`` / ``tactile`` 后缀，返回 (名字, 原本是否带后缀)。"""
        for suffix in ("_tactile", "tactile"):
            if name.endswith(suffix):
                return name[: -len(suffix)], True
        return name, False

    if head in ("deformation", "shear"):
        sensor, _ = _strip_tactile(rest)
        return head, (sensor or "default")

    if head == "depth":
        sensor, had_suffix = _strip_tactile(rest)
        if had_suffix:
            return "depth", (sensor or "default")
        # 不带 _tactile 的 depth 是第三人称深度相机，不是触觉
        return "cam", (rest or "default")

    if head == "images":
        sensor, _ = _strip_tactile(rest)
        if sensor.startswith("gripper"):
            # RGB 触觉（戴盟声明有但常 404，排在最后）
            return "rgb_tactile", (sensor or "default")
        return "cam", (sensor or "default")

    return None, None


def _discover_tactile_videos(dataset_root: Path,
                             episode_index: int = 0) -> Dict[str, Dict[str, Path]]:
    """定位一个 episode 的全部触觉视频，按实例分组。

    v3 的 video 路径逐 episode 记在 ``meta/episodes`` 里（chunk_index /
    file_index），不再有全局 ``info.json.videos`` 列表。旧实现在这里查
    ``info["videos"]``，在 v3 上永远拿不到，只能退化到目录遍历——那会
    把 6 个指位当成同一个 key 的重复项，只留一路。

    :returns: ``{instance_id: {vtype: Path}}``，例如
              ``{"cam_left_hand_indexFinger": {"deformation": P, "shear": P, "depth": P}, ...}``
    """
    from tlabel.converters.lerobot_v3 import read_v3_meta, resolve_video_path

    out: Dict[str, Dict[str, Path]] = {}
    root = Path(dataset_root)
    if not (root / "meta" / "info.json").exists():
        return out

    try:
        meta = read_v3_meta(root)
    except Exception:
        return out

    episode = None
    for ep in meta.episodes:
        if ep.episode_index == episode_index:
            episode = ep
            break
    if episode is None:
        return out

    for video_key in meta.video_keys():
        vtype, instance_id = _parse_video_key(video_key)
        if vtype is None:
            continue
        path = resolve_video_path(meta, video_key, episode)
        if path is None:
            continue
        out.setdefault(instance_id, {})[vtype] = path

    return out


def _find_tactile_videos(parquet_path: Path,
                         episode_index: int = 0) -> Dict[str, Path]:
    """兼容旧调用方的扁平接口：返回单个实例的 ``{vtype: Path}``。

    只用于 DM-DataClaw 这种单实例（一个夹爪）的数据集。DataDex 的六个指位
    必须走 :func:`_discover_tactile_videos`，否则 6 路同类模态会被压成 1 路。

    选择规则：优先取含 ``deformation`` 的实例；没有就取排序后的第一个。
    """
    root_dir = _find_dataset_root(parquet_path)
    if root_dir is None:
        return {}

    grouped = _discover_tactile_videos(root_dir, episode_index)
    if not grouped:
        return {}

    for instance_id in sorted(grouped):
        if "deformation" in grouped[instance_id]:
            return dict(grouped[instance_id])
    return dict(grouped[sorted(grouped)[0]])


def _find_dataset_root(parquet_path: Path) -> Optional[Path]:
    """向上查找包含meta/目录的数据集根目录"""
    current = parquet_path.parent
    for _ in range(6):
        if (current / "meta").exists() or (current / "videos").exists():
            return current
        current = current.parent
    return None


def _probe_video(video_path: Path) -> Dict[str, Any]:
    """检测视频编码信息，返回 {codec, pix_fmt, width, height, nb_frames, duration}。

    委托 ``lerobot_v3.probe_video``，它优先走 PyAV（进程内解码）而不是
    ffprobe 子进程。原因：在本项目的开发环境里，ffprobe 子进程对云盘上的
    大文件会卡在 ``D (disk sleep)`` 状态直到 30 秒超时，而 PyAV 同一文件
    0.003 秒返回。
    """
    from tlabel.converters.lerobot_v3 import probe_video

    info = probe_video(Path(video_path))
    if not info:
        return {}
    return {
        "codec": info.get("codec", "unknown"),
        "pix_fmt": info.get("pix_fmt", "unknown"),
        "width": int(info.get("width") or 0),
        "height": int(info.get("height") or 0),
        "nb_frames": int(info.get("nb_frames") or 0),
        "duration": float(info.get("duration_s") or 0.0),
    }


def _iter_video_frames(video_path: Path,
                       max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """用cv2逐帧解码常规mp4视频（生成器，v0.25.0）

    逐帧 yield BGR uint8 数组，不在内存中累积。仅适用于 h264/mpeg4/vp9
    等 cv2 可解码的格式。
    """
    if not HAS_CV2 or not video_path.exists():
        return

    cap = cv2.VideoCapture(str(video_path))
    try:
        frame_idx = 0
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
            frame_idx += 1
    finally:
        # 生成器被提前关闭时也要释放解码器，否则句柄泄漏
        cap.release()


def _extract_video_frames(video_path: Path, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """用cv2逐帧解码常规mp4视频

    返回: List[np.ndarray] (BGR uint8格式)
    仅适用于h264/mpeg4等cv2可解码的格式

    保留此函数以兼容既有调用方与小文件路径；大数据集请用 _iter_video_frames()。
    """
    return list(_iter_video_frames(video_path, max_frames=max_frames))


def _to_signal(frame_u16: np.ndarray, pix_fmt: str) -> np.ndarray:
    """把 FFV1 原始 uint16 帧转成「去基线信号图」，**保留 16bit 编码量纲**。

    基线逐帧取各平面中位数。实测（2026-12-08，320×240×3 的戴盟 deformation
    视频）：全帧中位数在整段 episode 内只在 29998~30021 之间漂，也就是基线
    估计本身是稳的；不稳定的地方在**归一化分母**。

    原实现用「99 百分位 / 帧内最大值」当分母，导致同一段视频里每一帧被
    各自拉伸到 0-1——无接触帧的噪声被放大到和有接触帧同一量级，帧间
    完全不可比，``contact`` 判定也就随帧漂移。这里改成分母交给下游按
    **固定** 16bit 满量程处理（``TACTILE_FULL_SCALE``），本函数不做任何
    缩放，输出的 1.0 就等于 1 个编码级。

    :param frame_u16: ``(H, W, 3)`` 或 ``(H, W)`` 的 uint16 原始帧。
    :returns: ``(H, W, 3)`` float32，值域 ``[0, 65535]``，单位为编码级。
    """
    arr = np.asarray(frame_u16).astype(np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]

    out = np.empty_like(arr)
    for c in range(arr.shape[2]):
        plane = arr[:, :, c]
        base = float(np.median(plane))
        out[:, :, c] = np.abs(plane - base)

    if out.shape[2] == 1:
        # depth 是单通道触觉场，扩成 3 通道只为让下游代码形状统一；
        # 三通道值相同，不引入任何额外信息。
        out = np.repeat(out, 3, axis=2)
    return out


def _iter_ffv1_frames(video_path: Path, pix_fmt: str,
                      width: int, height: int,
                      max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
    """流式解码 FFV1 触觉视频，逐帧产出信号图。

    解码委托 ``lerobot_v3.iter_ffv1_frames``（PyAV 主后端，进程内解码）。
    旧实现走 ffmpeg 子进程，在本项目开发环境里对 148 MB 的 FFV1 文件会
    卡住超过 180 秒；PyAV 全量 3265 帧 10.3 秒（316 fps）。

    :returns: 逐帧 ``(H, W, 3)`` float32，值为**编码级**（0~65535），
              未归一化、未跨帧校准，见 :func:`_to_signal`。
    """
    from tlabel.converters.lerobot_v3 import iter_ffv1_frames

    for raw in iter_ffv1_frames(
        Path(video_path), pix_fmt, width, height, max_frames=max_frames
    ):
        yield _to_signal(raw, pix_fmt)


def _extract_ffv1_frames(video_path: Path, pix_fmt: str,
                         width: int, height: int,
                         max_frames: Optional[int] = None) -> List[np.ndarray]:
    """一次性提取 FFV1 视频帧（返回完整列表）。

    保留以兼容既有调用方；大文件请用 :func:`_iter_ffv1_frames`，
    这个包装会把整段视频堆进内存（3265 帧 × 240×320×3 float32 ≈ 2.9 GB）。
    """
    return list(_iter_ffv1_frames(video_path, pix_fmt, width, height,
                                  max_frames=max_frames))


def _extract_ffv1_frames_streaming(video_path: Path, pix_fmt: str,
                                   width: int, height: int,
                                   max_frames: Optional[int] = None) -> List[np.ndarray]:
    """流式提取FFV1视频帧（返回完整列表）

    保留此函数以兼容既有调用方；真正节省内存请改用 _iter_ffv1_frames()。
    """
    return list(_iter_ffv1_frames(video_path, pix_fmt, width, height,
                                  max_frames=max_frames))


def _compute_tactile_features_from_video(deform_frame: Optional[np.ndarray],
                                          shear_frame: Optional[np.ndarray],
                                          prev_deform_frame: Optional[np.ndarray] = None) -> Dict[str, float]:
    """从 deformation / shear 信号图计算触觉特征。

    输入帧来自 :func:`_iter_ffv1_frames`，是**编码级**信号（1.0 = 1 个
    16bit 编码级），不是归一化到 0-1 的图。因此这里的门限都用编码级表达：

    - ``TACTILE_NOISE_GATE``（≈15.2 级 = 5σ，σ 实测 3.04）：判「有信号」。
      用固定门限而不是逐帧百分位，是为了让 ``contact`` 在整段视频里用同一把尺子。
    - 需要 0-1 范围的纹理/边缘指标除以固定满量程 ``TACTILE_FULL_SCALE``，
      同样不随帧变。

    所有输出都**不是**物理量：

    - ``deformation_magnitude``：信号 RMS，单位是编码级。
    - ``contact_area``：超门限像素占全帧比例，无量纲。
    - ``texture_energy`` / ``edge_density``：在固定缩放下的相对指标，无量纲。
    - ``normal_field_*``：同 ``deformation_magnitude``，编码级。
    - ``shear_field_magnitude``：shear 通道梯度均值，编码级/像素。
    """
    result = {
        "deformation_magnitude": 0.0,
        "contact_area": 0.0,
        "texture_energy": 0.0,
        "edge_density": 0.0,
        "shear_field_magnitude": 0.0,
        "shear_field_direction": 0.0,
        "normal_field_magnitude": 0.0,
        "normal_field_variance": 0.0,
        "contact": 0.0,
    }

    # --- 从deformation帧计算 ---
    if deform_frame is not None and deform_frame.size > 0:
        # deform_frame: (H, W, 3) float32，值为编码级
        gray = np.mean(deform_frame, axis=2)

        # deformation_magnitude: 3通道RMS（编码级）
        result["deformation_magnitude"] = float(np.sqrt(np.mean(deform_frame ** 2)))

        # contact: 超噪声门限即认为有接触
        contact_mask = gray > TACTILE_NOISE_GATE
        result["contact"] = 1.0 if np.any(contact_mask) else 0.0

        # contact_area: 接触面积比
        result["contact_area"] = float(np.mean(contact_mask))

        # 纹理/边缘指标先缩到 0-1（固定分母），只为让数值落在常规量级，
        # 不改变相对关系。
        gray_n = gray / TACTILE_FULL_SCALE

        # texture_energy: Laplacian方差
        if gray_n.shape[0] > 2 and gray_n.shape[1] > 2:
            try:
                from scipy.ndimage import laplace
                lap = laplace(gray_n)
                result["texture_energy"] = float(np.var(lap))
            except ImportError:
                pad = np.pad(gray_n, 1, mode='edge')
                lap = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] - 4 * pad[1:-1, 1:-1])
                result["texture_energy"] = float(np.var(lap))

        # edge_density: 梯度幅度超过90百分位的比例
        if gray_n.shape[0] > 1 and gray_n.shape[1] > 1:
            gy, gx = np.gradient(gray_n)
            grad_mag = np.sqrt(gx ** 2 + gy ** 2)
            if grad_mag.max() > 0:
                p90 = np.percentile(grad_mag, 90)
                result["edge_density"] = float(np.mean(grad_mag > p90))

        # normal_field: 三通道合成幅度（编码级）
        r_ch = deform_frame[:, :, 0]
        g_ch = deform_frame[:, :, 1]
        b_ch = deform_frame[:, :, 2]
        combo = np.sqrt(r_ch ** 2 + g_ch ** 2 + b_ch ** 2)
        result["normal_field_magnitude"] = float(np.sqrt(np.mean(combo ** 2)))
        result["normal_field_variance"] = float(np.var(combo))

    # --- 从shear帧计算 ---
    if shear_frame is not None and shear_frame.size > 0:
        r_ch = shear_frame[:, :, 0]
        g_ch = shear_frame[:, :, 1]

        if r_ch.shape[0] > 1 and r_ch.shape[1] > 1:
            r_gy, r_gx = np.gradient(r_ch)
            g_gy, g_gx = np.gradient(g_ch)
            shear_x = float(np.mean(np.abs(r_gx)))
            shear_y = float(np.mean(np.abs(g_gy)))
            result["shear_field_magnitude"] = float(np.sqrt(shear_x ** 2 + shear_y ** 2))
            result["shear_field_direction"] = float(np.degrees(np.arctan2(shear_y, shear_x)))

    return result


def _compute_optical_flow_from_tactile(prev_frame: np.ndarray,
                                      curr_frame: np.ndarray) -> Tuple[float, float]:
    """从 deformation 信号图计算帧间光流。

    Farneback 要 8bit 灰度图，而输入是**编码级**信号（1.0 = 1 个 16bit
    编码级，实测最大约 122 级）。这里用**固定**增益把它映射到 8bit，
    不用逐帧最大值归一化——逐帧归一化会让无接触帧的纯噪声被放大到满量程，
    光流在静止段反而最大。

    固定增益只影响 8bit 量化粒度，不改变运动方向；``magnitude`` 仍是
    **像素/帧**，未经相机标定，不能当 mm/s 用（TL-5.7-1）。

    :returns: ``(mean_magnitude_px_per_frame, mean_direction_deg)``
    """
    if not HAS_CV2:
        return 0.0, 0.0

    try:
        def _to_u8(fr: np.ndarray) -> np.ndarray:
            scaled = np.clip(fr * TACTILE_FLOW_GAIN, 0.0, 255.0).astype(np.uint8)
            return cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY)

        prev_gray = _to_u8(prev_frame)
        curr_gray = _to_u8(curr_frame)

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return float(np.mean(mag)), float(np.degrees(np.mean(ang))) % 360.0
    except Exception:
        return 0.0, 0.0


# ============================================================
# 数值处理辅助函数
# ============================================================

def _is_valid(val):
    """检查值是否有效（非占位）"""
    if isinstance(val, (list, np.ndarray)):
        return not np.all(np.array(val) == PLACEHOLDER)
    return val != PLACEHOLDER


def _mask_placeholder(arr):
    """将9930占位替换为NaN"""
    result = np.array(arr, dtype=np.float64)
    result[result == PLACEHOLDER] = np.nan
    return result


def _load_info_json(parquet_path: Path) -> Dict:
    """查找并加载meta/info.json"""
    current = parquet_path.parent
    for _ in range(5):
        meta_dir = current / "meta"
        if meta_dir.exists():
            info_file = meta_dir / "info.json"
            if info_file.exists():
                with open(info_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        current = current.parent
    return {}


def _load_tasks(parquet_path: Path) -> Dict[int, str]:
    """加载任务描述映射 ``{task_index: 描述}``。

    委托 ``lerobot_v3.load_tasks``。旧实现写死读 ``df["vlm_hybrid_task"]``，
    那是 DM-DataClaw v1.x 的列名；v3 的 tasks.parquet 里没有这一列，
    于是每一帧的 task 都变成 ``"unknown task"``。v3 还有第三种落盘方式
    （任务字符串在 DataFrame 索引里），也必须一起兼容。
    """
    root = _find_dataset_root(parquet_path)
    if root is None:
        return {}
    try:
        from tlabel.converters.lerobot_v3 import load_tasks
        return load_tasks(root)
    except Exception:
        return {}


def _detect_robot_type(info: Dict) -> str:
    """从info.json检测机器人配置类型"""
    return info.get("robot_type", "unknown")


def _compute_contact_from_gripper(gripper_val: float,
                                   finger_data: np.ndarray,
                                   valid_dims: List[int]) -> bool:
    """从夹爪状态和触觉数据推断接触"""
    if np.isnan(gripper_val):
        return False
    gripper_closed = gripper_val < 0.0
    finger_valid = finger_data[~np.isnan(finger_data)]
    if len(finger_valid) > 0:
        finger_active = np.any(np.abs(finger_valid) > 0.5)
    else:
        finger_active = False
    return gripper_closed or finger_active


def _extract_tlabel_v2_from_state(state: np.ndarray, action: np.ndarray,
                                   prev_state: Optional[np.ndarray],
                                   robot_type: str,
                                   force_metrics: Optional[Dict] = None,
                                   # 视频补充的特征（覆盖state估算的值）
                                   video_features: Optional[Dict] = None,
                                   # --- 时序4维 ---
                                   optical_flow_magnitude: float = 0.0,
                                   optical_flow_direction: float = 0.0,
                                   temporal_deformation_rate: float = 0.0,
                                   contact_transition: float = 0.0) -> Dict[str, float]:
    """从observation.state + 视频特征提取22维TLabel v2

    优先使用视频特征（更准确），无视频时fallback到state估算
    """
    state_m = _mask_placeholder(state)

    # 视频特征优先
    vf = video_features or {}

    # 接触检测: 视频优先 > gripper+finger估算
    if "contact" in vf:
        is_contact = vf["contact"] > 0.5
    else:
        gripper_left = state_m[65] if not np.isnan(state_m[65]) else np.nan
        gripper_right = state_m[66] if len(state_m) > 66 and not np.isnan(state_m[66]) else np.nan
        gripper_main = gripper_left if not np.isnan(gripper_left) else gripper_right
        finger_data = state_m[67:103]
        finger_valid = finger_data[~np.isnan(finger_data)]
        is_contact = False
        if not np.isnan(gripper_main) and gripper_main < 0:
            is_contact = True
        if len(finger_valid) > 0 and np.any(np.abs(finger_valid) > 0.3):
            is_contact = True

    # Force: 本 adapter 不产出力值（P9/T0-9）
    #
    # 此前这里有三条"造力"路径：
    #   1. force_metrics（形参，全文件无调用方传入，恒为 None —— 死路径）
    #   2. deformation_magnitude * 100（图像形变 RMS 乘魔数 100，无标定依据）
    #   3. |gripper| * 10（夹爪开度乘魔数 10，与力无关）
    # 三者都不是牛顿值。数据集不提供力标定，force_magnitude 一律为 None，
    # 形变量挂 raw_sensor_values。
    #
    # force_peak 键仍保留（下游 22 维特征消费方按定长读取），但值来自形变，
    # 命名与语义不符，属阶段 2 待清理的技术债。
    if "deformation_magnitude" in vf:
        force_peak = vf["deformation_magnitude"] * 1.5
    else:
        force_peak = 0.0

    # Deformation: 视频优先
    if "deformation_magnitude" in vf:
        deformation_mag = vf["deformation_magnitude"]
    else:
        finger_data = state_m[67:103]
        finger_valid = finger_data[~np.isnan(finger_data)]
        deformation_mag = float(np.std(finger_valid)) if len(finger_valid) > 1 else 0.0

    # Contact area: 视频优先
    if "contact_area" in vf:
        contact_area = vf["contact_area"]
    else:
        finger_data = state_m[67:103]
        finger_valid = finger_data[~np.isnan(finger_data)]
        contact_area = float(np.sum(np.abs(finger_valid) > 0.3)) / max(len(finger_valid), 1) if len(finger_valid) > 0 else 0.0

    # IMU-based slip detection
    right_acc = state_m[108:111]
    right_gyro = state_m[111:114]
    slip_event = 0.0
    slip_entropy = 0.0
    if not np.any(np.isnan(right_acc)):
        acc_mag = float(np.sqrt(np.sum(right_acc ** 2)))
        if acc_mag > 5.0:
            slip_event = min(acc_mag / 20.0, 1.0)
        if not np.any(np.isnan(right_gyro)):
            gyro_mag = float(np.sqrt(np.sum(right_gyro ** 2)))
            if gyro_mag > 1.0:
                slip_event = max(slip_event, min(gyro_mag / 5.0, 1.0))

    # Delta force
    delta_fn = 0.0
    delta_fs = 0.0
    if prev_state is not None:
        prev_m = _mask_placeholder(prev_state)
        if not np.isnan(prev_m[65]) and not np.isnan(state_m[65]):
            delta_fn = abs(state_m[65] - prev_m[65])
        prev_acc = prev_m[108:111]
        if not np.any(np.isnan(prev_acc)) and not np.any(np.isnan(right_acc)):
            delta_fs = float(np.sqrt(np.sum((right_acc - prev_acc) ** 2)))

    # Normal/shear field: 视频优先
    # P9/T0-9：force_mag 已删除，改用 deformation_magnitude 作 fallback。
    # normal_field_magnitude 是法向场强度（图像量），不是力，命名属阶段 2 待清理。
    nf_mag = vf.get("normal_field_magnitude", vf.get("deformation_magnitude", 0.0))
    nf_var = vf.get("normal_field_variance", 0.0)
    sf_mag = vf.get("shear_field_magnitude", 0.0)
    sf_dir = vf.get("shear_field_direction", 0.0)

    # 无视频时从finger数据估算法向场
    if "normal_field_magnitude" not in vf:
        finger_data = state_m[67:103]
        finger_valid = finger_data[~np.isnan(finger_data)]
        if len(finger_valid) > 1:
            nf_var = float(np.var(finger_valid))

    # Friction cone ratio
    friction_ratio = delta_fs / nf_mag if nf_mag > 1e-6 else 0.0

    # Force direction
    if not np.any(np.isnan(right_acc)) and np.sqrt(np.sum(right_acc ** 2)) > 0.01:
        force_dir = float(np.degrees(np.arctan2(right_acc[1], right_acc[0])))
    else:
        force_dir = 0.0

    # Centroid
    finger_data = state_m[67:103]
    finger_valid = finger_data[~np.isnan(finger_data)]
    if len(finger_valid) > 0 and np.sum(np.abs(finger_valid)) > 1e-10:
        weighted_pos = np.sum(np.arange(len(finger_valid)) * np.abs(finger_valid))
        centroid_x = weighted_pos / (np.sum(np.abs(finger_valid)) * max(len(finger_valid) - 1, 1))
    else:
        centroid_x = 0.5

    # Texture/edge: 视频优先
    texture_energy = vf.get("texture_energy", 0.0)
    edge_density = vf.get("edge_density", 0.0)

    return {
        "contact": 1.0 if is_contact else 0.0,
        "deformation_magnitude": round(deformation_mag, 4),
        "force_peak": round(force_peak, 4),
        "force_direction": round(force_dir, 2),
        "slip_entropy": round(slip_entropy, 4),
        "slip_event": round(slip_event, 4),
        "texture_energy": round(texture_energy, 4),
        "edge_density": round(edge_density, 4),
        "contact_area": round(min(contact_area, 1.0), 4),
        "centroid_x": round(centroid_x, 4),
        "normal_field_magnitude": round(nf_mag, 4),
        "normal_field_variance": round(nf_var, 4),
        "shear_field_magnitude": round(sf_mag, 4),
        "shear_field_direction": round(sf_dir, 2),
        "delta_force_normal": round(delta_fn, 4),
        "delta_force_shear": round(delta_fs, 4),
        "friction_cone_ratio": round(min(friction_ratio, 10.0), 4),
        # --- 时序4维 ---
        "optical_flow_magnitude": round(optical_flow_magnitude, 4),
        "optical_flow_direction": round(optical_flow_direction, 2),
        "temporal_deformation_rate": round(temporal_deformation_rate, 4),
        "contact_transition": round(contact_transition, 4),
    }


class _PhaseTracker:
    """操作阶段在线状态机（v0.25.0）

    _infer_phases() 原本就是纯前向状态机：只依赖本帧 contact/slip 与上一状态，
    不依赖未来帧。因此可以抽成有状态对象，让流式路径边算边产出 phase，
    不必等整个 episode 处理完再回填——这也是流式输出能与批量输出逐帧一致的前提。

    状态转移表与 v0.24.x 的 _infer_phases 完全一致，未做任何语义调整。
    """

    __slots__ = ("current",)

    def __init__(self) -> None:
        self.current = "idle"

    def step(self, is_contact: bool, is_slip: bool) -> str:
        """推进一步，返回本帧的 manipulation_phase（状态转移之后的值）"""
        c = self.current
        if c == "idle":
            if is_contact:
                c = "initial_contact"
        elif c == "initial_contact":
            if is_slip:
                c = "slip"
            elif is_contact:
                c = "stable_contact"
        elif c == "stable_contact":
            if is_slip:
                c = "slip"
            elif not is_contact:
                c = "release"
        elif c == "slip":
            if not is_slip and is_contact:
                c = "stable_contact"
            elif not is_contact:
                c = "release"
        elif c == "release":
            if is_contact:
                c = "re_contact"
            else:
                c = "idle"
        elif c == "re_contact":
            if is_slip:
                c = "slip"
            elif is_contact:
                c = "stable_contact"
        self.current = c
        return c


def _infer_phases(frames_contact, frames_slip):
    """从接触和滑移状态推断操作阶段

    v0.25.0：内部改为逐帧驱动 _PhaseTracker，与流式路径共用同一状态机，
    保证批量与流式输出完全一致。
    """
    tracker = _PhaseTracker()
    return [tracker.step(ic, is_slip) for ic, is_slip in zip(frames_contact, frames_slip)]


class DaimonAdapter(BaseAdapter):
    """戴盟 Daimon-Infinity Parquet → TLabelData"""

    # P9/T0-9：原为 L2 —— 靠 deformation 视频估算 force_magnitude 勉强满足 L2
    # 的字段必填，但那是形变 RMS 乘魔数。数据集无力标定，实际能力是 L1。
    # 有shear视频时可合成force_vector(L3)，默认L2
    default_compliance_level: str = "L1"

    @property
    def name(self) -> str:
        return "daimon"

    @property
    def supported_extensions(self):
        return [".parquet"]

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: 戴盟数据集有视频、本体状态（夹爪开度 + 手指关节角）和 IMU 三路，
    #: 但没有力标定，也没有真实触觉速度通道。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        # contact 是两路 or：视频特征里有人工/算法标注的 contact 就用它，
        # 没有就退到「夹爪闭合 或 手指关节角超阈值」。
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["video_features", "robot_state"],
            "method_id": "daimon_dataset_video_or_proprioception_contact",
            "method_params": {
                "primary": "video_features.contact > 0.5",
                "fallback": "gripper_opening < 0 or any(|finger_joint| > 0.3)",
            },
        },
        # slip_event 用的是**腕部 IMU**，不是触觉传感器。IMU 能测到腕端
        # 加速度/角速度突变，滑移时确实会有，但「腕在动」和「指尖在滑」
        # 不是一回事——手臂主动运动同样触发。这是可用的间接信号，不是
        # 滑移的直接测量，所以绝不能声明 direct_measurement（TL-5.6-1）。
        "slip_event": {
            "type": "derived_measurement",
            "input_refs": ["imu_acc", "imu_gyro"],
            "method_id": "daimon_dataset_imu_magnitude_threshold",
            "method_params": {
                "acc_threshold": 5.0,
                "acc_scale": 20.0,
                "gyro_threshold": 1.0,
                "gyro_scale": 5.0,
                "combine": "max",
                "clamp_max": 1.0,
                "sensor_location": "wrist_imu",
            },
        },
        # slip_velocity = optical flow 的二维像素位移率。**不进 Schema**：
        # TL-5.7-1 要求 mm/s，像素到毫米要相机标定，数据集没给。值留在
        # sensor_specific.slip_velocity_pixel_per_frame。
    }

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        return self.FIELD_PROVENANCE

    # `sensor_specific` 每个键的元数据（TL-9.5-3）。
    #
    # 关键取舍：`gripper_left/right`、`right_acc`、`right_gyro` 是从 114 维
    # state 里按索引取出来的原始值。数据集文档**没有**说明这些槽位的物理
    # 单位（是 rad 还是 0-1？是 m/s² 还是 g？），所以 unit 一律写 "1"，
    # definition 里明说「原始 state 槽位值，单位未文档化」。写 rad 或 m/s²
    # 是猜，猜错会让下游直接算错力矩和积分。
    SENSOR_SPECIFIC_META = {
        "centroid_normalized_1d": {"unit": "1",
                "definition": "触觉阵列上沿阵列方向的归一化位置 [0,1]，"
                              "表示占阵列长度的比例，不是毫米；只有一维，"
                              "没有第二个空间轴",
                "method_id": "daimon_centroid_1d_normalized",
                "namespace": "tactile_array_position"},
        "task": {"unit": "1",
                "definition": "数据集标注的任务名称字符串",
                "method_id": "daimon_task_label"},
        "score": {"unit": "1",
                "definition": "数据集给出的 episode 评分（缺列时填 1.0）",
                "method_id": "daimon_episode_score"},
        "gripper_left": {"unit": "1",
                "definition": "左夹爪开度的原始 state 槽位值（state[65]），"
                              "数据集未文档化物理单位",
                "method_id": "daimon_state_slot_65"},
        "gripper_right": {"unit": "1",
                "definition": "右夹爪开度的原始 state 槽位值（state[66]），"
                              "数据集未文档化物理单位",
                "method_id": "daimon_state_slot_66"},
        "right_acc": {"unit": "1",
                "definition": "右手 3 轴加速度的原始 state 槽位值（state[108:111]），"
                              "数据集未文档化物理单位",
                "method_id": "daimon_state_slots_108_111"},
        "right_gyro": {"unit": "1",
                "definition": "右手 3 轴角速度的原始 state 槽位值（state[111:114]），"
                              "数据集未文档化物理单位",
                "method_id": "daimon_state_slots_111_114"},
        "robot_type": {"unit": "1",
                "definition": "机器人本体型号字符串",
                "method_id": "daimon_robot_type"},
        "video_available": {"unit": "1",
                "definition": "该 episode 是否有可解码的触觉视频（布尔，1=有）",
                "method_id": "daimon_video_presence"},
        "video_type": {"unit": "1",
                "definition": "触觉视频的编码类型（deformation/shear/depth 三路）",
                "method_id": "daimon_video_type"},
        "slip_velocity_pixel_per_frame": {"unit": "1",
                "definition": "光流法估的滑移速度 [vx, vy]，单位 pixel/frame，"
                              "未做 mm 标定，不能当 mm/s 用",
                "method_id": "daimon_optical_flow_velocity_px_per_frame",
                "namespace": "optical_flow"},
        "deformation_image_rms": {"unit": "1",
                "definition": "deformation 触觉视频去基线信号的 RMS，单位是 "
                              "FFV1 16bit 编码级（1.0 = 1 个编码级）。基线逐帧取"
                              "各平面中位数，不做逐帧归一化，因此跨帧可比。"
                              "未标定到任何物理量（N、mm 均无换算依据）。",
                "method_id": "daimon:deformation_rms_v3",
                "namespace": "tactile_video_encoded"},
    }

    def get_sensor_specific_meta(self) -> Dict[str, Dict[str, Any]]:
        return self.SENSOR_SPECIFIC_META

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        戴盟视觉触觉数据集。force_vector / slip_velocity 均为条件能力：
        仅在数据带 shear 视频 / optical flow 时产出。
        """
        return {
            "contact": True,
            # v3.0：False。质心来自一维触觉阵列，没有第二个空间轴；
            # 且归一化坐标转不了 mm（TL-5.2-2 / TL-5.2-7）
            "contact_centroid": False,
            "contact_region": False,
            "force_magnitude": False,  # P9/T0-9：形变 RMS × 100 不是力，无标定数据
            # v3.0：False。原来声明为条件能力（有 shear 视频时 True），
            # 但 extract_schema 早已恒置 None —— 那条 shear 合成链建立在
            # deformation_magnitude × 100 这个无标定魔数上，整条撤掉了。
            # 声明 True 而值永远 None，违反 TL-7.3-1 的一致性要求。
            "force_vector": False,
            "torque_vector": False,
            "slip_event": True,
            # V3 的 slip_velocity 单位是 mm/s（TL-5.7-1）。optical flow 给的是
            # 像素/帧，像素到毫米要相机标定，数据集没给。像素位移率保留在
            # sensor_specific.slip_velocity_pixel_per_frame。
            "slip_velocity": False,
            "manipulation_phase": True,
            "texture_class": False,
            # v0.26（V3.0 对齐）：图像 RMS 不是毫米，不再声明形变能力。
            # 原值见 sensor_specific.deformation_image_rms（unit="1"）。
            "object_deformation": False,
            "temperature": False,
            "confidence": True,
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "type": "vision-based_tactile",
            "manufacturer": "daimon",
            "model": "DM-TacClaw",
        }

    def extract_schema(self, raw_frame_data: Union[TLabelFrame, Dict],
                       sensor_specific: Optional[Dict[str, Any]] = None
                       ) -> TLabelSchemaV2:
        """将原始数据帧转换为 TLabel Schema V2 (14维结构化)

        Daimon适配器策略:
          - contact: 从tlabel_v2.contact或视频特征推断
          - contact_centroid: 从centroid_x估算 [cx, cy]
          - force_magnitude: 恒 None（P9/T0-9：形变 RMS × 100 不是力）
          - force_vector: 恒 None（无力值可合成，已撤掉 shear 合成链）
          - object_deformation: 恒 None（图像 RMS 不是毫米，原值见 raw_sensor_values）
          - compliance_level: L1

        Args:
            raw_frame_data: TLabelFrame实例或tlabel_v2字典

        Returns:
            TLabelSchemaV2 — 14维结构化标注
        """
        # 统一获取 tlabel_v2 字典和 sensor_specific
        if isinstance(raw_frame_data, TLabelFrame):
            v2_dict = raw_frame_data.schema_v2.to_dict() if hasattr(raw_frame_data, 'schema_v2') and raw_frame_data.schema_v2 is not None else raw_frame_data
            sensor_specific = raw_frame_data.sensor_specific or {}
        elif isinstance(raw_frame_data, dict):
            v2_dict = raw_frame_data
            sensor_specific = raw_frame_data.get("sensor_specific", {})
        else:
            raise TypeError(f"raw_frame_data 类型不支持: {type(raw_frame_data)}")

        # 基础字段：复用 from_tlabel_v1 通用映射
        v1_dict = dict(v2_dict)
        v1_dict["confidence"] = v2_dict.get("confidence", 1.0)
        schema = TLabelSchemaV2.from_tlabel_v1(v1_dict)

        # --- Daimon特有增强 ---

        # 1. contact_centroid: v3.0 起置 None。
        #    原实现是 [centroid_x, 0.0] —— y 硬编码成 0，二维退化成一维。
        #    而且这个适配器的质心来自 `state_m[67:103]` 这条一维触觉阵列，
        #    沿手指方向的加权位置本身就没有第二个空间轴 —— y 不是「没算」，
        #    是这条数据里不存在。
        #    加上只有归一化坐标、没有物理尺寸，转不了 mm（TL-5.2-2），
        #    按 TL-5.2-7 必须置 null。归一化一维位置在 sensor_specific 里。
        schema.contact_centroid = None

        # 2. force_magnitude: 恒 None（P9/T0-9）
        #
        # 此前先用 deformation_magnitude × 100 冒充力，再用它加 shear 方向
        # 合成 3D 力向量、顺手把 compliance_level 提到 L3 —— 一整条链都建立在
        # 一个无标定的魔数乘算上。数据集没有力测量，这里如实置 None。
        # 显式赋值同时挡住 from_tlabel_v1 用 force_magnitude + force_direction
        # 隐式合成 force_vector 的路径。
        schema.force_magnitude = None
        schema.force_vector = None
        schema.compliance_level = self.default_compliance_level

        # 3. object_deformation: 恒为 None。
        #    图像强度 RMS 无量纲，object_deformation 的单位是 mm（TL-5.3-1），
        #    没有标定就不能换算。RMS 原值走 sensor_specific.deformation_image_rms，
        #    那里带 unit="1" 和 definition，按 TL-9.5-6 明确标注「未标定」。
        #
        #    必须**显式**赋值：TLabelSchemaV2.from_tlabel_v1 有一条通用兜底
        #    「deformation_magnitude → object_deformation」（schema.py:307），
        #    那是给真给毫米的数据集用的。戴盟这里塞的是图像 RMS，不挡就会
        #    被静默抬成 mm 值。
        schema.object_deformation = None
        #
        #    这里**不写 raw_sensor_values**：按 TL-9.5-4，raw_sensor_values 只放
        #    原始读数（图像、压力矩阵、电压）。戴盟触觉的原始读数是一段 FFV1
        #    视频，不是标量字典；把派生出来的 RMS 塞进去会让人误以为它是原始
        #    测量值。

        # 5. slip_velocity：核心字段留 null，像素位移率进 sensor_specific。
        #
        # optical_flow_magnitude 的单位是**像素/帧**。像素到毫米要相机标定
        # （分辨率 + 工作距离 + 镜头畸变），数据集没给。TL-5.7-1 要求 mm/s。
        #
        # 值不是垃圾：有方向的位移率，做相对比较仍然有用。按 TL-9.5-2 写成
        # 结构化条目（value/unit/definition/method_id/namespace 五键齐全），
        # 不再用「裸值 + 相邻 _unit 字符串」那种拆开写法。
        if schema.slip_event:
            of_mag = v2_dict.get("optical_flow_magnitude", 0.0)
            of_dir = v2_dict.get("optical_flow_direction", 0.0)
            if of_mag > 1e-6 and sensor_specific is not None:
                of_rad = math.radians(of_dir)
                sensor_specific["slip_velocity_pixel_per_frame"] = {
                    "value": [
                        round(of_mag * math.cos(of_rad), 4),
                        round(of_mag * math.sin(of_rad), 4),
                    ],
                    "unit": "1",
                    "definition": (
                        "光流法估的帧间位移率 [vx, vy]，单位为 pixel/frame。"
                        "未做相机标定（缺分辨率、工作距离、镜头畸变），"
                        "因此不是 mm/s，只能做相对比较。"
                    ),
                    "method_id": "daimon_optical_flow_velocity_px_per_frame",
                    "namespace": "optical_flow",
                }

        return schema

    def _iter_load(self, file_path: str,
                   episode_index: Optional[int] = None,
                   max_frames: Optional[int] = None,
                   _meta: Optional[Dict[str, Any]] = None,
                   **kwargs) -> Iterator[TLabelFrame]:
        """逐帧产出 TLabelFrame（生成器，v0.25.0 从 load() 拆出）

        与 load() 的唯一区别是不累积 frames 列表：deformation / shear 两路视频
        改为生成器配对推进，内存占用与单帧大小同阶，与 episode 长度无关。

        _meta 传入可变 dict 时，会在准备阶段与收尾阶段写入 sensor_info /
        episode_info / capabilities / num_frames，供 load() 组装 TLabelData。
        """
        if not HAS_PYARROW:
            raise ImportError("戴盟适配器需要pyarrow: pip install pyarrow")

        path = Path(file_path)

        # 查找parquet文件
        if path.is_dir():
            parquet_path = self._find_parquet(path)
        elif path.suffix == ".parquet":
            parquet_path = path
        else:
            raise ValueError(f"不支持的路径类型: {path}")

        # 加载meta信息
        info = _load_info_json(parquet_path)
        tasks = _load_tasks(parquet_path)
        robot_type = _detect_robot_type(info)
        fps = info.get("fps", 30)
        total_episodes = info.get("total_episodes", 1)

        # 读取parquet
        table = pq.read_table(str(parquet_path))
        df = table.to_pandas()

        # 筛选episode
        if episode_index is not None and "episode_index" in df.columns:
            df = df[df["episode_index"] == episode_index]
        elif "episode_index" in df.columns:
            first_ep = df["episode_index"].iloc[0]
            df = df[df["episode_index"] == first_ep]
            episode_index = int(first_ep)

        if max_frames is not None and len(df) > max_frames:
            df = df.head(max_frames)

        num_frames = len(df)

        # 任务描述
        task_idx = int(df["task_index"].iloc[0]) if "task_index" in df.columns else 0
        task_desc = tasks.get(task_idx, "unknown task")

        # === 多实例分流（TL-9.6） ===
        # 先看这个 episode 有几路触觉视频实例。六个指位的数据必须各产一条
        # 帧序列并带 instance_id；只有一个实例时继续走下面的老路径，
        # 那条路径已经跑了很久，不为多实例改造它。
        _root = _find_dataset_root(parquet_path)
        _grouped = _discover_tactile_videos(_root, episode_index) if _root else {}
        if len(_grouped) > 1:
            yield from self._iter_load_multi(
                df, parquet_path, _grouped, episode_index,
                fps, task_desc, robot_type, total_episodes, _meta,
            )
            return

        # === 加载触觉视频（全链路修复 + v0.25.0 流式配对） ===
        # 不再把整段视频读成 List，而是拿到生成器，逐帧与 parquet 对齐消费。
        video_paths = _find_tactile_videos(parquet_path, episode_index)
        deform_gen = None
        shear_gen = None
        cam_gen = None  # 普通相机fallback
        video_available = False
        video_type = "none"

        def _prefetch(gen):
            """预读首帧以判定视频是否可用，再把首帧塞回序列开头。

            原实现用 len(frames) > 0 判断可用性，流式下无法预知长度，只能靠首帧探测。
            """
            if gen is None:
                return None
            first = next(gen, None)
            if first is None:
                return None
            return chain([first], gen)

        # 优先加载deformation视频
        if "deformation" in video_paths:
            probe = _probe_video(video_paths["deformation"])
            if probe.get("pix_fmt") in ("gbrp16le", "gray16le"):
                # FFV1编码 → 用ffmpeg rawvideo提取
                deform_gen = _prefetch(_iter_ffv1_frames(
                    video_paths["deformation"],
                    probe["pix_fmt"],
                    probe["width"], probe["height"],
                    max_frames=num_frames,
                ))
                if deform_gen is not None:
                    video_available = True
                    video_type = "deformation_ffv1"
            elif probe.get("codec") in ("h264", "mpeg4", "vp9"):
                # 常规编码 → cv2解码
                if HAS_CV2:
                    deform_gen = _prefetch(_iter_video_frames(
                        video_paths["deformation"], max_frames=num_frames
                    ))
                    if deform_gen is not None:
                        video_available = True
                        video_type = "deformation_h264"

        # 加载shear视频
        if "shear" in video_paths:
            probe = _probe_video(video_paths["shear"])
            if probe.get("pix_fmt") in ("gbrp16le", "gray16le"):
                shear_gen = _prefetch(_iter_ffv1_frames(
                    video_paths["shear"],
                    probe["pix_fmt"],
                    probe["width"], probe["height"],
                    max_frames=num_frames,
                ))
            elif probe.get("codec") in ("h264", "mpeg4", "vp9") and HAS_CV2:
                shear_gen = _prefetch(_iter_video_frames(
                    video_paths["shear"], max_frames=num_frames
                ))

        # fallback: 普通相机做光流
        if not video_available and "cam" in video_paths and HAS_CV2:
            cam_gen = _prefetch(_iter_video_frames(video_paths["cam"], max_frames=num_frames))
            if cam_gen is not None:
                video_available = True
                video_type = "cam_h264"

        # 逐帧处理
        # v0.25.0：不再保留 frames_contact / frames_slip 两个全序列 list，
        # 3200 万帧规模下它们本身就要占 64 MB，且只有批量推断阶段才用得到。
        # 阶段改由 _PhaseTracker 在线推进，逐帧产出。
        tracker = _PhaseTracker()
        last_deform = None
        last_shear = None
        cam_hist = [None, None]  # 普通相机最近两帧，复现 min(i, len-1) 的取帧语义
        n_cam_read = 0

        states = df["observation.state"].values
        actions = df["action"].values if "action" in df.columns else None
        timestamps = df["timestamp"].values if "timestamp" in df.columns else None
        frame_indices = df["frame_index"].values if "frame_index" in df.columns else np.arange(num_frames)

        prev_tlabel_v2 = None
        prev_deform_frame = None
        dt = 1.0 / fps if fps > 0 else 1.0 / 30.0

        for i in range(num_frames):
            state = np.array(states[i])
            action = np.array(actions[i]) if actions is not None else np.zeros(111)
            prev_state = np.array(states[i - 1]) if i > 0 else None

            # --- 视频特征计算 ---
            video_features = {}
            optical_flow_mag = 0.0
            optical_flow_dir = 0.0
            temp_deform_rate = 0.0
            contact_trans = 0.0

            # 帧对齐: 视频帧和parquet帧可能不对齐，用最近邻
            # 流式语义严格等价于原 min(i, len-1)：
            #   - deform 耗尽后继续复用最后一帧
            #   - shear 只在 deform 仍在推进时同步推进，耗尽后保持最后一次成功取到的值；
            #     若 shear 先耗尽（比 deform 短），deform 耗尽后 shear 取 None
            if deform_gen is not None:
                try:
                    curr_deform = next(deform_gen)
                    last_deform = curr_deform
                    deform_live = True
                except StopIteration:
                    curr_deform = last_deform
                    deform_live = False

                if not deform_live:
                    curr_shear = last_shear
                elif shear_gen is not None:
                    try:
                        curr_shear = next(shear_gen)
                        last_shear = curr_shear
                    except StopIteration:
                        curr_shear = None
                        last_shear = None  # 标记 shear 已耗尽
                else:
                    curr_shear = None

                # 从视频帧计算触觉特征
                video_features = _compute_tactile_features_from_video(
                    curr_deform, curr_shear, prev_deform_frame
                )

                # 光流: 从deformation帧计算触觉光流
                if prev_deform_frame is not None:
                    optical_flow_mag, optical_flow_dir = _compute_optical_flow_from_tactile(
                        prev_deform_frame, curr_deform
                    )

                prev_deform_frame = curr_deform

            elif cam_gen is not None:
                # fallback: 用普通相机做光流
                try:
                    new_cam = next(cam_gen)
                    cam_hist = [cam_hist[1], new_cam]
                    n_cam_read += 1
                except StopIteration:
                    pass
                curr_cam = cam_hist[1]
                prev_cam = cam_hist[0]
                # n_cam_read > 1 对应原 fidx > 0，避免单帧视频被误算光流
                if i > 0 and n_cam_read > 1 and prev_cam is not None and curr_cam is not None:
                    if HAS_CV2:
                        try:
                            prev_gray = cv2.cvtColor(prev_cam, cv2.COLOR_BGR2GRAY)
                            curr_gray = cv2.cvtColor(curr_cam, cv2.COLOR_BGR2GRAY)
                            flow = cv2.calcOpticalFlowFarneback(
                                prev_gray, curr_gray, None,
                                0.5, 3, 15, 3, 5, 1.2, 0
                            )
                            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                            optical_flow_mag = float(np.mean(mag))
                            optical_flow_dir = float(np.degrees(np.mean(ang)))
                        except Exception:
                            pass

            # temporal_deformation_rate
            if prev_tlabel_v2 is not None and dt > 0:
                prev_deform = prev_tlabel_v2.get("deformation_magnitude", 0.0)
                curr_deform_val = video_features.get("deformation_magnitude", 0.0)
                if curr_deform_val == 0.0:
                    # fallback到state估算
                    state_m = _mask_placeholder(state)
                    finger_data = state_m[67:103]
                    finger_valid = finger_data[~np.isnan(finger_data)]
                    curr_deform_val = float(np.std(finger_valid)) if len(finger_valid) > 1 else 0.0
                temp_deform_rate = abs(curr_deform_val - prev_deform) / dt

            # 构建22维特征
            tlabel_v2 = _extract_tlabel_v2_from_state(
                state, action, prev_state, robot_type,
                video_features=video_features,
                optical_flow_magnitude=optical_flow_mag,
                optical_flow_direction=optical_flow_dir,
                temporal_deformation_rate=temp_deform_rate,
                contact_transition=0.0,  # 后面补算
            )

            # contact_transition
            if prev_tlabel_v2 is not None:
                curr_contact = tlabel_v2["contact"]
                prev_contact = prev_tlabel_v2.get("contact", 0.0)
                curr_area = tlabel_v2.get("contact_area", 0.0)
                prev_area = prev_tlabel_v2.get("contact_area", 0.0)
                tlabel_v2["contact_transition"] = round(
                    min(1.0, abs(curr_contact - prev_contact) +
                        abs(curr_area - prev_area) * 5.0), 4
                )

            is_contact_frame = tlabel_v2["contact"] > 0.5
            is_slip_frame = tlabel_v2["slip_event"] > 0.5

            # 传感器特有数据
            state_m = _mask_placeholder(state)
            sensor_specific = {
                # v3.0：contact_centroid 置 null 后，一维归一化位置留在这里。
                # 只有 1 个分量 —— 这条数据没有第二个空间轴。
                # 按 TL-9.5-2 写成结构化条目，不再用「裸值 + 相邻 _unit 字符串」
                # 那种拆开写法：拆开之后 _unit 会被当成一个独立字段去读。
                "centroid_normalized_1d": {
                    "value": round(float(tlabel_v2.get("centroid_x", 0.5)), 4),
                    "unit": "1",
                    "definition": "触觉阵列上沿阵列方向的归一化位置 [0,1]，"
                                  "表示占阵列长度的比例，不是毫米。",
                    "method_id": "daimon_centroid_1d_normalized",
                    "namespace": "tactile_array_position",
                },
                "task": task_desc,
                "score": float(df["score"].iloc[i]) if "score" in df.columns else 1.0,
                "gripper_left": float(state_m[65]) if not np.isnan(state_m[65]) else None,
                "gripper_right": float(state_m[66]) if len(state_m) > 66 and not np.isnan(state_m[66]) else None,
                "right_acc": [float(v) for v in state_m[108:111]] if not np.any(np.isnan(state_m[108:111])) else None,
                "right_gyro": [float(v) for v in state_m[111:114]] if not np.any(np.isnan(state_m[111:114])) else None,
                "robot_type": robot_type,
                "video_available": video_available,
                "video_type": video_type,
            }

            confidence = self._compute_confidence(tlabel_v2, video_available)

            schema_v2 = self.extract_schema(tlabel_v2, sensor_specific=sensor_specific)

            # 形变信号 RMS 进 sensor_specific，按 TL-9.5-2 补齐五键。
            # 它是派生特征而不是原始读数，所以不进 raw_sensor_values（TL-9.5-4）。
            _rms = video_features.get("deformation_magnitude")
            # 用 `is not None` 而不是真值判断：RMS = 0.0 是「测到了，信号为零」
            # （无接触帧实测就是全 0），None 才是「测不到」。按缺值三层，
            # 0.0 和 None 是两件事，写成 `if _rms:` 会把「确认无信号」静默
            # 降级成「没测」，下游没法区分「这帧确实没接触」和「这帧没数据」。
            if _rms is not None:
                sensor_specific["deformation_image_rms"] = {
                    "value": round(float(_rms), 4),
                    "unit": "1",
                    "definition": (
                        "deformation 触觉视频去基线信号的 RMS，单位是 FFV1 16bit "
                        "编码级（1.0 = 1 个编码级）。基线逐帧取各平面中位数，"
                        "分母固定为 16bit 满量程，不做逐帧自适应归一化。"
                        "未标定到任何物理量。"
                    ),
                    "method_id": "daimon:deformation_rms_v3",
                    "namespace": "tactile_video_encoded",
                }

            # 接触面积比。这个量之前算出来只喂给 contact_transition，不落盘，
            # 等于下游永远拿不到「压了多大一片」。
            # 真实数据实测它比 contact 有信息量得多：同一段视频里
            # indexFinger 中位 2.2%（约 5000 像素），thumb 中位 16.6%~21.7%
            # （3.8~5.0 万像素），差 6~10 倍；而 contact（超门限即真）在六路上
            # 都是 582/584 帧 True，区分度几乎为零。面积才是能看出力度的量。
            _area = tlabel_v2.get("contact_area")
            if _area is not None:
                sensor_specific["contact_area"] = {
                    "value": round(float(_area), 6),
                    "unit": "1",
                    "definition": (
                        "去基线信号超过噪声门限的像素占全帧比例 [0,1]，"
                        "即接触面积占整个触觉阵列的比例。不是平方毫米——"
                        "这条数据没有像素到毫米的标定。"
                    ),
                    "method_id": "daimon:contact_area_ratio_v3",
                    "namespace": "tactile_video_encoded",
                }

            frame = TLabelFrame(
                frame_idx=int(frame_indices[i]),
                timestamp_s=round(float(timestamps[i]) if timestamps is not None else i / fps, 4),
                # 走 extract_schema 而不是裸 from_tlabel_v1：后者会丢掉
                # shear 合成 force_vector、slip_velocity 和 compliance_level 增强。
                schema_v2=schema_v2,
                manipulation_phase="idle",
                confidence=confidence,
                sensor_specific=sensor_specific,
            )
            # 阶段在产出前就地确定，不再等整段处理完回填。
            # _PhaseTracker 与 _infer_phases 共用同一状态机，逐帧输出与批量回填一致。
            frame.manipulation_phase = tracker.step(is_contact_frame, is_slip_frame)
            prev_tlabel_v2 = tlabel_v2
            yield frame

        sensor_info = {
            "type": "vision-based_tactile",
            "model": "DM-TacClaw",
            "manufacturer": "daimon",
            "modality": "vtla_multimodal",
            "layout": {
                "type": robot_type,
                "observation_state_dim": 114,
                "action_dim": 111,
                "fps": fps,
                "total_episodes": total_episodes,
                "placeholder_value": PLACEHOLDER,
                "video_available": video_available,
                "video_type": video_type,
                "videos_found": list(video_paths.keys()),
                "note": "v0.2.0a3: 视频全链路修复（FFV1解码+chunk路径+16位保留）",
            }
        }

        episode_info = {
            "source": "Daimon-Infinity",
            "file": parquet_path.name,
            "robot_type": robot_type,
            "episode_index": episode_index,
            "task": task_desc,
            "fps": fps,
        }

        caps = self.get_capabilities()
        # v3.0：force_vector / object_deformation / slip_velocity 都已在
        # get_capabilities 里恒为 False（shear 合成链、图像 RMS、像素速度
        # 三处都撤了），不再按视频有无动态调整。

        # 生成器收尾：把元数据交给 load() 组装 TLabelData。
        # iter_frames() 调用方不传 _meta，元数据自然丢弃，不影响帧产出。
        if _meta is not None:
            _meta["sensor_info"] = sensor_info
            _meta["episode_info"] = episode_info
            _meta["capabilities"] = caps
            _meta["sensor_id"] = "daimon_taclaw"
            _meta["num_frames"] = num_frames
            _meta["video_available"] = video_available
            _meta["video_type"] = video_type

    def _iter_load_multi(self, df, parquet_path: Path,
                         grouped: Dict[str, Dict[str, Path]],
                         episode_index: int,
                         fps: float, task_desc: str,
                         robot_type: str, total_episodes: int,
                         _meta: Optional[Dict[str, Any]] = None
                         ) -> Iterator[TLabelFrame]:
        """多实例展开：每个触觉视频实例产出一条独立的帧序列。

        为什么需要单独一条路径而不是改造 ``_iter_load``：戴盟有两个产品线。

        - DM-DataClaw：一个夹爪、三路视频（deformation/shear/depth），
          就是现在 ``_iter_load`` 处理的形态，已经跑了很久。
        - DM-DataDex：外骨骼、**六根手指各三路 = 18 路视频**。旧实现用
          ``{模态: 路径}`` 当容器，六个指位的同类模态会互相覆盖，只剩一路。

        两条路的帧循环差别很大（单实例是「一帧配一路视频」，多实例是
        「一帧配六路视频、产出六帧」），硬塞进一个函数会让单实例路径也
        承担多实例的判断。这里用独立函数隔离，单实例路径一个字节不动。

        每个实例产出的帧共享同一份 ``observation.state`` 派生的量
        （``manipulation_phase``、``confidence`` 的 state 部分），因为
        state 在数据集里是**一条 114 维向量**，不按指位拆分。触觉相关的
        量（``contact``、``deformation_image_rms``、光流）则各实例独立。

        :param grouped: ``{instance_id: {vtype: Path}}``，来自
                        :func:`_discover_tactile_videos`。
        """
        num_frames = len(df)
        states = df["observation.state"].values
        actions = df["action"].values if "action" in df.columns else None
        timestamps = df["timestamp"].values if "timestamp" in df.columns else None
        frame_indices = (df["frame_index"].values if "frame_index" in df.columns
                         else np.arange(num_frames))
        dt = 1.0 / fps if fps > 0 else 1.0 / 30.0

        def _prefetch(gen):
            if gen is None:
                return None
            first = next(gen, None)
            if first is None:
                return None
            return chain([first], gen)

        # 每个实例准备自己的解码器。只展开真正带 deformation 的实例——
        # 光有 shear 没有 deformation 时，接触判定没有依据，产出的帧除了
        # 时间戳什么都没有，还不如不产。
        instance_ids = [iid for iid in sorted(grouped) if "deformation" in grouped[iid]]
        if not instance_ids:
            return

        gens: Dict[str, Dict[str, Any]] = {}
        for iid in instance_ids:
            paths = grouped[iid]
            entry: Dict[str, Any] = {
                "deform_gen": None, "shear_gen": None,
                "last_deform": None, "last_shear": None,
                "prev_deform": None, "video_type": "none",
            }
            probe = _probe_video(paths["deformation"])
            if probe.get("pix_fmt") in ("gbrp16le", "gray16le"):
                entry["deform_gen"] = _prefetch(_iter_ffv1_frames(
                    paths["deformation"], probe["pix_fmt"],
                    probe["width"], probe["height"], max_frames=num_frames,
                ))
                entry["video_type"] = "deformation_ffv1"
            elif probe.get("codec") in ("h264", "mpeg4", "vp9") and HAS_CV2:
                entry["deform_gen"] = _prefetch(_iter_video_frames(
                    paths["deformation"], max_frames=num_frames,
                ))
                entry["video_type"] = "deformation_h264"
            if entry["deform_gen"] is None:
                continue

            if "shear" in paths:
                sp = _probe_video(paths["shear"])
                if sp.get("pix_fmt") in ("gbrp16le", "gray16le"):
                    entry["shear_gen"] = _prefetch(_iter_ffv1_frames(
                        paths["shear"], sp["pix_fmt"],
                        sp["width"], sp["height"], max_frames=num_frames,
                    ))
                elif sp.get("codec") in ("h264", "mpeg4", "vp9") and HAS_CV2:
                    entry["shear_gen"] = _prefetch(_iter_video_frames(
                        paths["shear"], max_frames=num_frames,
                    ))
            gens[iid] = entry

        instance_ids = sorted(gens)
        if not instance_ids:
            return

        tracker = _PhaseTracker()
        current_phase = "idle"

        for i in range(num_frames):
            state = np.array(states[i])
            action = np.array(actions[i]) if actions is not None else np.zeros(111)
            prev_state = np.array(states[i - 1]) if i > 0 else None

            # 先推进所有实例的视频游标，保证六路在同一时间点上同步
            per_instance: Dict[str, Dict[str, Any]] = {}
            for iid in instance_ids:
                e = gens[iid]
                try:
                    curr_deform = next(e["deform_gen"])
                    e["last_deform"] = curr_deform
                    live = True
                except StopIteration:
                    curr_deform = e["last_deform"]
                    live = False

                curr_shear = None
                if live and e["shear_gen"] is not None:
                    try:
                        curr_shear = next(e["shear_gen"])
                        e["last_shear"] = curr_shear
                    except StopIteration:
                        curr_shear = None
                        e["last_shear"] = None
                elif not live:
                    curr_shear = e["last_shear"]

                of_mag = of_dir = 0.0
                if e["prev_deform"] is not None and curr_deform is not None:
                    of_mag, of_dir = _compute_optical_flow_from_tactile(
                        e["prev_deform"], curr_deform)
                e["prev_deform"] = curr_deform

                per_instance[iid] = {
                    "deform": curr_deform,
                    "shear": curr_shear,
                    "of_mag": of_mag,
                    "of_dir": of_dir,
                    "video_type": e["video_type"],
                }

            ts = round(float(timestamps[i]) if timestamps is not None else i / fps, 4)

            for iid in instance_ids:
                inst = per_instance[iid]
                vf = _compute_tactile_features_from_video(inst["deform"], inst["shear"])

                tlabel_v2 = _extract_tlabel_v2_from_state(
                    state, action, prev_state, robot_type,
                    video_features=vf,
                    optical_flow_magnitude=inst["of_mag"],
                    optical_flow_direction=inst["of_dir"],
                    temporal_deformation_rate=0.0,
                    contact_transition=0.0,
                )

                is_contact_frame = tlabel_v2.get("contact", 0.0) > 0.5
                is_slip_frame = tlabel_v2.get("slip_event", 0.0) > 0.5

                sensor_specific = {
                    "centroid_normalized_1d": {
                        "value": round(float(tlabel_v2.get("centroid_x", 0.5)), 4),
                        "unit": "1",
                        "definition": "触觉阵列上沿阵列方向的归一化位置 [0,1]，"
                                      "表示占阵列长度的比例，不是毫米。",
                        "method_id": "daimon_centroid_1d_normalized",
                        "namespace": "tactile_array_position",
                    },
                    "task": task_desc,
                    "robot_type": robot_type,
                    "video_available": True,
                    "video_type": inst["video_type"],
                    # 这里**不**再放一份 instance_id。它是帧级字段（TL-9.6-1），
                    # 已经写在 TLabelFrame.instance_id 上；在 sensor_specific
                    # 里再放一份裸字符串既是冗余，也会让 Extended 校验报
                    # SENSOR_SPECIFIC_UNSTRUCTURED（TL-9.5-3 要求结构化）。
                    # 同一个事实只留一个位置，读的人不用猜哪份为准。
                }

                confidence = self._compute_confidence(tlabel_v2, True)
                schema_v2 = self.extract_schema(tlabel_v2, sensor_specific=sensor_specific)

                _rms = vf.get("deformation_magnitude")
                # 同上：0.0 是测得零，不是测不到。
                if _rms is not None:
                    sensor_specific["deformation_image_rms"] = {
                        "value": round(float(_rms), 4),
                        "unit": "1",
                        "definition": (
                            "deformation 触觉视频去基线信号的 RMS，单位是 FFV1 16bit "
                            "编码级（1.0 = 1 个编码级）。基线逐帧取各平面中位数，"
                            "分母固定为 16bit 满量程，不做逐帧自适应归一化。"
                            "未标定到任何物理量。"
                        ),
                        "method_id": "daimon:deformation_rms_v3",
                        "namespace": "tactile_video_encoded",
                    }

                # 接触面积比。这个量之前算出来只喂给 contact_transition，不落盘，
                # 等于下游永远拿不到「压了多大一片」。
                # 真实数据实测它比 contact 有信息量得多：同一段视频里
                # indexFinger 中位 2.2%（约 5000 像素），thumb 中位 16.6%~21.7%
                # （3.8~5.0 万像素），差 6~10 倍；而 contact（超门限即真）在六路上
                # 都是 582/584 帧 True，区分度几乎为零。面积才是能看出力度的量。
                _area = tlabel_v2.get("contact_area")
                if _area is not None:
                    sensor_specific["contact_area"] = {
                        "value": round(float(_area), 6),
                        "unit": "1",
                        "definition": (
                            "去基线信号超过噪声门限的像素占全帧比例 [0,1]，"
                            "即接触面积占整个触觉阵列的比例。不是平方毫米——"
                            "这条数据没有像素到毫米的标定。"
                        ),
                        "method_id": "daimon:contact_area_ratio_v3",
                        "namespace": "tactile_video_encoded",
                    }

                frame = TLabelFrame(
                    frame_idx=int(frame_indices[i]),
                    timestamp_s=ts,
                    schema_v2=schema_v2,
                    manipulation_phase="idle",
                    confidence=confidence,
                    sensor_specific=sensor_specific,
                    instance_id=iid,
                )
                # 阶段状态机是**全局**的：它按时间推进，不按指位分开。
                # 六路共用同一个 tracker，产出的是同一时刻同一个阶段标签。
                #
                # 只在第一个实例上推一次，后面五个实例复用这一步的结果。
                # 按指位各跑一个 tracker 会让同一时刻出现六个互相矛盾的
                # 阶段标签，而 observation.state 是一条 114 维向量、根本
                # 不按指位拆分，没有依据分开判断。
                if iid == instance_ids[0]:
                    current_phase = tracker.step(is_contact_frame, is_slip_frame)
                frame.manipulation_phase = current_phase
                yield frame

        instances_decl = []
        for iid in instance_ids:
            instances_decl.append({
                "instance_id": iid,
                "sensor_id": f"daimon_taclaw_{iid}",
                "capabilities": self.get_capabilities(),
            })

        if _meta is not None:
            _meta["sensor_info"] = {
                "type": "vision-based_tactile",
                "model": "DM-DataDex" if len(instance_ids) > 1 else "DM-TacClaw",
                "manufacturer": "daimon",
                "modality": "vtla_multimodal",
                "layout": {
                    "type": robot_type,
                    "observation_state_dim": 114,
                    "fps": fps,
                    "total_episodes": total_episodes,
                    "placeholder_value": PLACEHOLDER,
                    "video_available": True,
                    "instance_count": len(instance_ids),
                    "instances": instance_ids,
                },
            }
            _meta["episode_info"] = {
                "source": "Daimon-Infinity",
                "file": parquet_path.name,
                "robot_type": robot_type,
                "episode_index": episode_index,
                "task": task_desc,
                "fps": fps,
                "instance_count": len(instance_ids),
            }
            _meta["capabilities"] = self.get_capabilities()
            _meta["sensor_id"] = "daimon_taclaw"
            _meta["num_frames"] = num_frames * len(instance_ids)
            _meta["video_available"] = True
            _meta["instances"] = instances_decl

    def load(self, file_path: str,
             episode_index: Optional[int] = None,
             max_frames: Optional[int] = None,
             stream: bool = False,
             **kwargs) -> TLabelData:
        """
        加载Daimon-Infinity parquet数据

        参数:
            file_path: parquet文件路径或episode目录路径
            episode_index: 指定episode (默认加载第一个)
            max_frames: 最大帧数
            stream: v0.25.0 新增。True 时不保留完整 frames 列表（frames 为空），
                    仅返回 aggregate_stats 中的统计量，用于超大 episode 的概览。
                    需要逐帧数据请用 iter_frames()。

        说明:
            v0.25.0 起 load() 是 _iter_load() 的薄包装，输出与 v0.24.x 逐字段一致；
            内部不再一次性把整段视频读进内存。
        """
        meta: Dict[str, Any] = {}
        frames: List[TLabelFrame] = []
        agg: Dict[str, Any] = {
            "num_frames": 0,
            "contact_ratio": 0.0,
            "slip_ratio": 0.0,
            "duration_s": 0.0,
            "phase_counts": {},
        }
        n_contact = 0
        n_contact_unknown = 0
        n_slip = 0
        n_slip_unknown = 0
        first_ts = None
        last_ts = None
        phase_counts: Dict[str, int] = {}

        for frame in self._iter_load(file_path, episode_index=episode_index,
                                     max_frames=max_frames, _meta=meta, **kwargs):
            agg["num_frames"] += 1
            sv = getattr(frame, "schema_v2", None)
            if sv is not None:
                # v0.26（D8）：三态字段。bool(None) 会得到 False，把「不知道」
                # 静默计入「非接触」，统计出的接触率因此偏低且无从察觉。
                c = getattr(sv, "contact", None)
                if c is True:
                    n_contact += 1
                elif c is None:
                    n_contact_unknown += 1
                s = getattr(sv, "slip_event", None)
                if s is True:
                    n_slip += 1
                elif s is None:
                    n_slip_unknown += 1
            phase_counts[frame.manipulation_phase] = phase_counts.get(frame.manipulation_phase, 0) + 1
            if first_ts is None:
                first_ts = frame.timestamp_s
            last_ts = frame.timestamp_s
            if not stream:
                frames.append(frame)

        total = agg["num_frames"]
        if total:
            agg["contact_ratio"] = round(n_contact / total, 6)
            agg["slip_ratio"] = round(n_slip / total, 6)
            # v0.26（D8）：未知帧单独报数。ratio 的分母仍是全部帧（数据不完整
            # 就该体现在比例里），但把未知量单列出来，让下游能区分
            # 「接触很少」和「大量帧根本不知道有没有接触」。
            agg["contact_unknown_frames"] = n_contact_unknown
            agg["slip_unknown_frames"] = n_slip_unknown
            if first_ts is not None and last_ts is not None:
                agg["duration_s"] = round(float(last_ts - first_ts), 6)
        agg["phase_counts"] = phase_counts

        return TLabelData(
            frames=frames,
            sensor_info=meta.get("sensor_info", {}),
            episode_info=meta.get("episode_info", {}),
            capabilities=meta.get("capabilities", self.get_capabilities()),
            field_provenance=self.get_field_provenance(),
            # v3.0：sensor_specific 元数据随数据走，桥接层按它把裸值
            # 包装成 TL-9.5-3 要求的五键结构。
            sensor_specific_meta=self.get_sensor_specific_meta(),
            sensor_id=meta.get("sensor_id", "daimon_taclaw"),
            streamed=stream,
            aggregate_stats=agg,
            # v3.0：多实例声明（TL-9.6-1）。单实例数据集这里是空列表，
            # 桥接层据此不写 instances 键（TL-9.6-2 允许省略）。
            instances=meta.get("instances"),
        )

    def iter_frames(self, file_path: str,
                    meta_out: Optional[Dict[str, Any]] = None,
                    **kwargs) -> Iterator[TLabelFrame]:
        """流式逐帧产出 TLabelFrame（v0.25.0）

        真正的逐帧路径：deformation / shear 视频以 ffmpeg/cv2 生成器配对消费，
        峰值内存与单帧大小同阶，不随 episode 长度增长。这是处理 SharpaDex
        这类工业级数据集的前提——单 season 302,020 帧 × 4 MB/帧 = 1.2 TB。

        meta_out 传入可变 dict 时，产出结束后会写入 sensor_info /
        episode_info / capabilities，供调用方拿到元数据。
        """
        yield from self._iter_load(file_path, _meta=meta_out, **kwargs)

    @staticmethod
    def _find_parquet(directory: Path) -> Path:
        """在目录中查找parquet数据文件"""
        for pattern in ["data/chunk-*/file-*.parquet", "**/*.parquet"]:
            matches = list(directory.glob(pattern))
            if matches:
                return sorted(matches)[0]
        raise FileNotFoundError(f"目录中没有找到parquet文件: {directory}")

    @staticmethod
    def _compute_confidence(tlabel_v2: Dict, video_available: bool = False) -> float:
        """计算标注置信度"""
        if not video_available:
            # 无视频时，数值触觉精度较低
            if tlabel_v2["contact"] < 0.5 and tlabel_v2["slip_event"] < 0.5:
                return 0.95
            if tlabel_v2["contact"] > 0.5:
                return 0.6  # gripper推断接触，不太确定
            return 0.5
        else:
            # 有视频时，特征更可靠
            if tlabel_v2["contact"] < 0.5 and tlabel_v2["slip_event"] < 0.5:
                return 0.98
            if tlabel_v2["contact"] > 0.5 and tlabel_v2["slip_event"] < 0.5:
                return 0.85
            if tlabel_v2["slip_event"] > 0.5:
                return 0.6
            return 0.75
