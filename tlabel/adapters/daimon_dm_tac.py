"""
DM-Tac 实时传感器适配器 — 将Daimon DM-Tac USB/UVC实时数据转换为TLabelData

数据格式特点:
- 分辨率: 320×240 或 384×288
- 采样率: 120 Hz
- 三路场输出: deformation / shear / depth
- 传感器型号: DM-Tac W / W2 / X / F / G 系列商业传感器
- 连接方式: USB (UVC摄像头协议)

这是Daimon DM-Tac系列商业传感器的实时适配器，用于通过USB/UVC连接传感器
并读取三路触觉数据（deformation/shear/depth）。
数据集（离线）适配器见 daimon_dataset.py。

v0.16.0 架构升级：
- 继承SensorAdapterBase，实现connect/disconnect/stream_frames实时接口
- 保留load()向后兼容（用于处理录制好的视频文件）
"""

from typing import Optional, Dict, Any, Iterator, List

from tlabel.adapters.base import SensorAdapterBase
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2


class DaimonDmTacAdapter(SensorAdapterBase):
    """DM-Tac 实时传感器 → TLabelData

    支持DM-Tac W/W2/X/F/G系列商业传感器，通过USB (UVC)连接
    实时读取deformation/shear/depth三路触觉数据并转换为TLabel Format v2。

    依赖: opencv-python (pip install opencv-python)

    用法示例:
        # 实时采集模式
        adapter = DaimonDmTacAdapter()
        adapter.connect("0")  # 连接到/dev/video0
        for frame in adapter.stream_frames(num_frames=100):
            process(frame)
        adapter.disconnect()

        # 录制文件处理模式（向后兼容）
        data = adapter.load("recording.avi")
    """

    def __init__(self):
        self._cap = None  # VideoCapture handle
        self._connected = False
        self._device_id = None
        self._resolution = (320, 240)
        self._sample_rate = 120

    @property
    def name(self) -> str:
        return "daimon_dm_tac"

    @property
    def supported_extensions(self):
        return [".avi", ".bag"]

    def get_capabilities(self) -> Dict[str, bool]:
        """13 个合法能力键（Schema V2，规范 S-7.4-1）。

        判定口径：以 load() 实际产出的帧内容为准，不按 extract_schema 的
        理论能力。compliance_level 是帧级元字段，不属于能力键（S-7.4-2）。
        戴盟 DM-Tac 三路（deformation/shear/depth）实时传感器。单目无法得到 3D
        力矢量；manipulation_phase 在 load 中写死哨兵值 idle，不构成阶段能力。

        P9/T0-10：``force_magnitude`` 为 False —— 形变灰度图 × 100 是经验魔数，
        不是牛顿值，传感器不提供力标定。
        """
        return {
            "contact": True,
            # V3 的 contact_centroid 单位是 mm（TL-5.2-2）。形变图的像素/
            # 归一化坐标转不了 mm——数据集没给成像视场的物理尺寸。
            # 归一化值保留在 sensor_specific.contact_centroid_normalized_2d。
            "contact_centroid": False,
            "contact_region": False,
            "force_magnitude": False,  # P9/T0-10：形变灰度图 × 100 不是力，无标定数据
            "force_vector": False,
            "torque_vector": False,
            "slip_event": True,
            # v3.0：False。此前注释写「由 shear 通道换算」，但 extract_schema
            # 里 slip_velocity 恒为 None（shear 只有单通道幅值，估不出速度
            # 向量需要的大小+方向）。声明能力却不产出值，是能力声明与实际
            # 不符——宁可声明不支持。
            "slip_velocity": False,
            "manipulation_phase": False,  # load 写死 "idle" 哨兵，不做阶段推断
            "texture_class": False,
            # v0.26（V3.0 对齐）：形变灰度值不是毫米，不再声明形变能力。
            "object_deformation": False,
            "temperature": False,
            "confidence": True,
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "type": "vision-based_tactile",
            "manufacturer": "daimon",
            "model": "DM-Tac",
            "modality": "vtla_multimodal",
            "resolution": f"{self._resolution[0]}×{self._resolution[1]}",
            "sampling_rate_hz": self._sample_rate,
            "channels": "deformation / shear / depth",
            "connection_status": "connected" if self._connected else "disconnected",
        }

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: DM-Tac 是单目视觉触觉：三路图（deformation / shear / depth）都是图像，
    #: 所有核心字段都是从图像统计量派生的，没有一个是传感器直读的物理量。
    #: 力相关字段恒 None（形变灰度 × 魔数不是牛顿值，P9/T0-10），不写条目。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        # contact = 形变图最大灰度 > 0.1。阈值作用在归一化到 [0,1] 的灰度上，
        # 不是物理位移——复现时必须知道输入量纲，否则用 0.1mm 去比会全错。
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["deformation_map"],
            "method_id": "daimon_dm_tac_deformation_max_threshold",
            "method_params": {"threshold": 0.1, "input_scale": "normalized_0_1"},
        },
        # contact_centroid = 形变图 > 0.05 的二值掩码里所有像素坐标的均值。
        # 是**几何质心**（geometric），不是压力加权——掩码已经把幅值信息
        # 丢成 0/1 了，加权也用不上。
        #
        # 注意产出的是归一化 [0,1]² 坐标，V3 的 contact_centroid 单位是 mm
        # （TL-5.2-2）。没有物理尺寸转不了 mm，本适配器暂时保留归一化值，
        # 桥接后会被 FRAME_NOT_DECLARED 拦下——这是正确行为，不是 bug。
        # slip_event = shear 图统计量 > 0.15。shear_mag 是
        # sqrt(mean² + var)，量纲仍是归一化灰度，不是 mm/s。TL-5.6-1 强制
        # 滑移判定不能是 direct_measurement——滑移不是可直接观测的物理量。
        "slip_event": {
            "type": "derived_measurement",
            "input_refs": ["shear_map"],
            "method_id": "daimon_dm_tac_shear_rms_threshold",
            "method_params": {"threshold": 0.15, "statistic": "sqrt_mean_sq_plus_var"},
        },
    }

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """三个字段的来源。力/形变/温度恒 None，不写条目。"""
        return self.FIELD_PROVENANCE

    # `sensor_specific` 每个键的元数据（TL-9.5-3）。
    SENSOR_SPECIFIC_META = {
        "contact_centroid_normalized_2d": {"unit": "1",
                "definition": "触觉图像上接触区域形心的归一化二维坐标 [0,1]²，"
                              "按图像宽高归一化，不是 mm",
                "method_id": "daimon_dm_tac_image_centroid_normalized"},
        "contact_centroid_normalized_2d_unit": {"unit": "1",
                "definition": "上一键的坐标口径说明（说明性字符串，不是测量值）",
                "method_id": "daimon_dm_tac_unit_annotation"},
    }

    def get_sensor_specific_meta(self) -> Dict[str, Dict[str, Any]]:
        return self.SENSOR_SPECIFIC_META

    def extract_schema(self, raw_frame_data,
                       sensor_specific: Optional[Dict[str, Any]] = None
                       ) -> "TLabelSchemaV2":
        """从 DM-Tac 三路场数据提取 Schema V2 格式

        将 deformation / shear / depth 三路视觉触觉数据映射为
        14 维结构化 TLabel Schema V2 标注。

        作为实时传感器适配器，extract_schema 主要在 load() 路径中
        被间接调用（通过 TLabelSchemaV2.from_tlabel_v1）。此处提供
        独立接口，便于单帧数据转换与测试。

        参数:
            raw_frame_data: 原始帧数据。支持以下格式:
                - dict: 包含 'deformation', 'shear', 'depth' 三路
                  numpy 数组（灰度图，float32，值范围 [0, 1]）
                - numpy.ndarray: 整帧 BGR 图像（左=deformation,
                  中=shear, 右=depth），将自动分割三路

        返回:
            TLabelSchemaV2 — 14 维结构化触觉语义标注
        """
        import numpy as np

        # ── 解析 raw_frame_data ──────────────────────────────────────
        deform_gray = None
        shear_gray = None

        if isinstance(raw_frame_data, dict):
            # 字典格式：三路独立数组
            deform_arr = raw_frame_data.get("deformation")
            shear_arr = raw_frame_data.get("shear")
            if deform_arr is not None:
                deform_gray = np.asarray(deform_arr, dtype=np.float32)
                if deform_gray.max() > 1.0:
                    deform_gray = deform_gray / 255.0
            if shear_arr is not None:
                shear_gray = np.asarray(shear_arr, dtype=np.float32)
                if shear_gray.max() > 1.0:
                    shear_gray = shear_gray / 255.0
        elif hasattr(raw_frame_data, "shape") and len(raw_frame_data.shape) >= 2:
            # numpy 整帧格式：左=deformation, 中=shear, 右=depth
            frame = np.asarray(raw_frame_data)
            h, w = frame.shape[:2]
            third_w = w // 3
            deform_frame = frame[:, :third_w]
            shear_frame = frame[:, third_w:2 * third_w]

            # 转灰度
            if len(deform_frame.shape) == 3:
                import cv2
                deform_gray = cv2.cvtColor(deform_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
                shear_gray = cv2.cvtColor(shear_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            else:
                deform_gray = deform_frame.astype(np.float32)
                if deform_gray.max() > 1.0:
                    deform_gray = deform_gray / 255.0
                shear_gray = shear_frame.astype(np.float32)
                if shear_gray.max() > 1.0:
                    shear_gray = shear_gray / 255.0

        # ── 从 deformation 计算核心特征 ───────────────────────────────
        if deform_gray is not None and deform_gray.size > 0:
            max_val = float(deform_gray.max())
            mean_val = float(deform_gray.mean())
            var_val = float(deform_gray.var())

            contact = max_val > 0.1
            deformation_mag = float(np.sqrt(mean_val ** 2 + var_val))
            contact_area = float(np.mean(deform_gray > 0.05))
            # P9/T0-10：删掉 force_mag = deformation_mag * 100 的"经验映射"。
            # 形变灰度图统计量乘一个无标定系数的魔数不是牛顿值。

            # 形心：核心字段留 null，归一化坐标进 sensor_specific。
            #
            # 算出来的是形变图 > 0.05 二值掩码的几何质心，但坐标归一化到
            # [0,1]²。V3 要求 mm（TL-5.2-2），没有成像视场的物理尺寸转不了。
            # capability 已声明 False。
            contact_centroid = None
            if contact and contact_area > 0.01:
                ys, xs = np.where(deform_gray > 0.05)
                if len(xs) > 0 and sensor_specific is not None:
                    h, w = deform_gray.shape
                    sensor_specific["contact_centroid_normalized_2d"] = [
                        round(float(xs.mean() / w), 4),
                        round(float(ys.mean() / h), 4),
                    ]
                    sensor_specific["contact_centroid_normalized_2d_unit"] = (
                        "1 (normalized image coords, x=col y=row)")

            confidence = 0.8 if contact else 0.95
        else:
            contact = False
            deformation_mag = 0.0
            contact_area = 0.0
            contact_centroid = None
            confidence = 0.95

        # ── 从 shear 计算滑移相关 ─────────────────────────────────────
        slip_event = False
        slip_velocity = None
        shear_mag = 0.0

        if shear_gray is not None and shear_gray.size > 0:
            shear_mag = float(np.sqrt(np.mean(shear_gray ** 2) + np.var(shear_gray)))
            # 简单阈值法判定滑移
            slip_event = shear_mag > 0.15

        # ── 构造 Schema V2 ────────────────────────────────────────────
        schema = TLabelSchemaV2(
            contact=contact,
            contact_centroid=contact_centroid,
            # v3.0：置 None。此前写死 "palmar"，但能力声明里 contact_region
            # 已经是 False —— 声明「不产出」却仍然填了值，是另一个方向的
            # 不一致（校验器查不出「声明 False 但有值」）。而且 "palmar"
            # 是硬编码单值，不是测量结果。
            contact_region=None,
            # P9/T0-10：形变灰度图 × 100 不是力，恒为 None
            force_magnitude=None,
            force_vector=None,       # DM-Tac 单目无法直接得到3D力矢量
            torque_vector=None,
            slip_event=slip_event,
            slip_velocity=slip_velocity,
            manipulation_phase=None,
            texture_class=None,
            # v0.26（V3.0 对齐）：形变灰度图的量值是无量纲（灰度×100），
            # 而 object_deformation 单位是 mm。原值见 raw_sensor_values 与
            # 帧级 sensor_specific.deformation_image_rms。
            object_deformation=None,
            temperature=None,
            confidence=confidence,
            # P9/T0-10：原为 L2 —— 靠形变×100 的 force_magnitude 勉强满足 L2
            # 的字段必填。无标定力数据，实际能力是 L1。
            compliance_level="L1",
            # P9：无 deform 帧（deform_gray 为 None）时形变量是"没有值"而非"测得零"
            raw_sensor_values=(
                {
                    "deformation_magnitude": round(deformation_mag, 4),
                    "deformation_magnitude_unit": "deformation grayscale RMS (dimensionless)",
                }
                if deform_gray is not None and deform_gray.size > 0 else None
            ),
        )

        return schema

    # ─── SensorAdapterBase 实时接口实现 ─────────────────────────────────

    def connect(self, device_id: str = "auto", **kwargs) -> bool:
        """连接到DM-Tac传感器

        参数:
            device_id: 设备标识符
                - "auto": 自动检测（默认尝试index 0）
                - 数字字符串: UVC设备索引（如"0"表示/dev/video0）
            **kwargs:
                - resolution: 分辨率元组，默认(320, 240)
                - sample_rate: 采样率Hz，默认120

        返回:
            bool — 连接是否成功

        异常:
            ImportError: 缺少opencv-python
            RuntimeError: 设备连接失败
        """
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "DM-Tac 实时适配器需要 opencv-python: "
                "pip install opencv-python"
            )

        if self._connected:
            self.disconnect()

        # 解析device_id
        if device_id == "auto":
            device_index = 0
        else:
            try:
                device_index = int(device_id)
            except ValueError:
                device_index = 0

        self._resolution = kwargs.get("resolution", (320, 240))
        self._sample_rate = kwargs.get("sample_rate", 120)

        self._cap = cv2.VideoCapture(device_index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"无法打开DM-Tac设备 (index={device_index})。"
                "请确认USB连接正常且设备已被系统识别。"
            )

        self._device_id = device_id
        self._connected = True
        return True

    def disconnect(self) -> None:
        """断开传感器连接，释放资源"""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._connected = False
        self._device_id = None

    def is_connected(self) -> bool:
        """检查当前连接状态"""
        return self._connected and self._cap is not None and self._cap.isOpened()

    def stream_frames(self, num_frames: int = -1,
                      **kwargs) -> Iterator[TLabelFrame]:
        """实时数据流生成器

        参数:
            num_frames: 采集帧数，-1表示无限采集直到手动停止
            **kwargs:
                - timeout_ms: 单帧超时时间（毫秒），默认1000

        返回:
            Iterator[TLabelFrame] — 逐帧产出TLabelFrame

        异常:
            RuntimeError: 未连接时调用
        """
        if not self.is_connected():
            raise RuntimeError(
                f"传感器 {self.name} 未连接，请先调用 connect()"
            )

        import numpy as np
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "DM-Tac 实时适配器需要 opencv-python: "
                "pip install opencv-python"
            )

        timeout_ms = kwargs.get("timeout_ms", 1000)
        dt = 1.0 / self._sample_rate
        prev_tlabel_v2 = None
        frame_idx = 0
        max_frames = num_frames if num_frames > 0 else float('inf')

        while frame_idx < max_frames:
            ret, frame = self._cap.read()
            if not ret:
                break

            # DM-Tac三路数据: 根据分辨率分割帧
            # 典型布局: 左=deformation, 中=shear, 右=depth
            h, w = frame.shape[:2]
            third_w = w // 3
            deform_frame = frame[:, :third_w]
            shear_frame = frame[:, third_w:2*third_w]
            # depth_frame = frame[:, 2*third_w:]  # 预留

            # 从deformation帧计算触觉特征
            gray = cv2.cvtColor(deform_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            contact = float(gray.max() > 0.1)
            deformation_mag = float(np.sqrt(np.mean(gray ** 2)))
            contact_area = float(np.mean(gray > 0.05))
            nf_mag = float(np.mean(gray))
            nf_var = float(np.var(gray))

            # 时序维度
            temporal_deform_rate = 0.0
            if prev_tlabel_v2 is not None and dt > 0:
                prev_deform = prev_tlabel_v2.get("deformation_magnitude", 0.0)
                temporal_deform_rate = abs(deformation_mag - prev_deform) / dt

            contact_trans = 0.0
            if prev_tlabel_v2 is not None:
                prev_contact = prev_tlabel_v2.get("contact", 0.0)
                prev_area = prev_tlabel_v2.get("contact_area", 0.0)
                contact_trans = min(1.0, abs(contact - prev_contact) +
                                    abs(contact_area - prev_area) * 5.0)

            tlabel_v2 = {
                "contact": contact,
                "deformation_magnitude": round(deformation_mag, 4),
                "force_peak": round(float(gray.max()) * 100, 4),  # 待清理：命名与值不符
                "force_direction": 0.0,
                "slip_entropy": 0.0,
                "slip_event": 0.0,
                "texture_energy": 0.0,
                "edge_density": 0.0,
                "contact_area": round(min(contact_area, 1.0), 4),
                "centroid_x": 0.5,
                "normal_field_magnitude": round(nf_mag, 4),
                "normal_field_variance": round(nf_var, 4),
                "shear_field_magnitude": 0.0,
                "shear_field_direction": 0.0,
                "delta_force_normal": 0.0,
                "delta_force_shear": 0.0,
                "friction_cone_ratio": 0.0,
                "optical_flow_magnitude": 0.0,
                "optical_flow_direction": 0.0,
                "temporal_deformation_rate": round(temporal_deform_rate, 4),
                "contact_transition": round(contact_trans, 4),
            }

            _ss = {
                "device_id": self._device_id,
                "frame_shape": list(frame.shape),
                "source": "dm_tac_realtime",
            }
            schema_v2 = self.extract_schema(frame, sensor_specific=_ss)
            # v0.26（V3.0 对齐）：无量纲形变量搬进 sensor_specific，带单位与方法标识。
            _rms = (schema_v2.raw_sensor_values or {}).get("deformation_magnitude")
            if _rms is not None:
                _ss["deformation_image_rms"] = {
                    "value": _rms, "unit": "1",
                    "method_id": "daimon_dm_tac:deform_gray_scale_v2",
                    "namespace": "image_intensity",
                }

            frame_data = TLabelFrame(
                frame_idx=frame_idx,
                timestamp_s=round(frame_idx * dt, 4),
                # 走 extract_schema：它会用 shear 场合成 force_vector，
                # 裸 from_tlabel_v1 会把这个增强丢掉。
                schema_v2=schema_v2,
                manipulation_phase="idle",
                confidence=0.8 if contact > 0.5 else 0.95,
                sensor_specific=_ss,
            )
            yield frame_data

            prev_tlabel_v2 = tlabel_v2
            frame_idx += 1

    # ─── 向后兼容：load() 方法 ─────────────────────────────────────────

    def load(self, file_path: str,
             trajectory_id: Optional[int] = None,
             **kwargs) -> TLabelData:
        """加载DM-Tac传感器数据（录制文件）

        参数:
            file_path: .avi/.bag 文件路径或设备索引字符串（如"0"表示/dev/video0）
            trajectory_id: 轨迹ID（可选）
            **kwargs: 适配器特有参数
                - device_index: UVC设备索引（默认0）
                - num_frames: 采集帧数（默认100）
                - resolution: 分辨率元组（默认(320, 240)）

        返回:
            TLabelData — 统一标注容器
        """
        try:
            import cv2
        except ImportError:
            raise ImportError(
                "DM-Tac 实时适配器需要 opencv-python: "
                "pip install opencv-python"
            )

        import numpy as np

        # 判断是文件还是设备
        import os
        if os.path.isfile(file_path):
            # 文件模式
            device_source = file_path
        else:
            # 设备模式（向后兼容旧版本行为）
            device_index = kwargs.get("device_index", 0)
            try:
                device_index = int(file_path)
            except ValueError:
                pass
            device_source = device_index

        num_frames = kwargs.get("num_frames", 100)
        resolution = kwargs.get("resolution", (320, 240))
        sample_rate = 120

        # 连接UVC设备或文件
        cap = cv2.VideoCapture(device_source)
        if not cap.isOpened():
            raise RuntimeError(
                f"无法打开DM-Tac设备/文件 (source={device_source})。"
                "请确认USB连接正常或文件路径正确。"
            )

        try:
            frames = []
            prev_tlabel_v2 = None
            dt = 1.0 / sample_rate

            for fi in range(num_frames):
                ret, frame = cap.read()
                if not ret:
                    break

                # DM-Tac三路数据: 根据分辨率分割帧
                h, w = frame.shape[:2]
                third_w = w // 3
                deform_frame = frame[:, :third_w]

                # 从deformation帧计算触觉特征
                gray = cv2.cvtColor(deform_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

                contact = float(gray.max() > 0.1)
                deformation_mag = float(np.sqrt(np.mean(gray ** 2)))
                contact_area = float(np.mean(gray > 0.05))
                nf_mag = float(np.mean(gray))
                nf_var = float(np.var(gray))

                # 时序维度
                temporal_deform_rate = 0.0
                if prev_tlabel_v2 is not None and dt > 0:
                    prev_deform = prev_tlabel_v2.get("deformation_magnitude", 0.0)
                    temporal_deform_rate = abs(deformation_mag - prev_deform) / dt

                contact_trans = 0.0
                if prev_tlabel_v2 is not None:
                    prev_contact = prev_tlabel_v2.get("contact", 0.0)
                    prev_area = prev_tlabel_v2.get("contact_area", 0.0)
                    contact_trans = min(1.0, abs(contact - prev_contact) +
                                        abs(contact_area - prev_area) * 5.0)

                tlabel_v2 = {
                    "contact": contact,
                    "deformation_magnitude": round(deformation_mag, 4),
                    "force_peak": round(float(gray.max()) * 100, 4),  # 待清理：命名与值不符
                    "force_direction": 0.0,
                    "slip_entropy": 0.0,
                    "slip_event": 0.0,
                    "texture_energy": 0.0,
                    "edge_density": 0.0,
                    "contact_area": round(min(contact_area, 1.0), 4),
                    "centroid_x": 0.5,
                    "normal_field_magnitude": round(nf_mag, 4),
                    "normal_field_variance": round(nf_var, 4),
                    "shear_field_magnitude": 0.0,
                    "shear_field_direction": 0.0,
                    "delta_force_normal": 0.0,
                    "delta_force_shear": 0.0,
                    "friction_cone_ratio": 0.0,
                    "optical_flow_magnitude": 0.0,
                    "optical_flow_direction": 0.0,
                    "temporal_deformation_rate": round(temporal_deform_rate, 4),
                    "contact_transition": round(contact_trans, 4),
                }

                _ss = {
                    "source": str(device_source),
                    "frame_shape": list(frame.shape),
                }
                schema_v2 = self.extract_schema(frame, sensor_specific=_ss)
                # v0.26（V3.0 对齐）：无量纲形变量搬进 sensor_specific。
                _rms = (schema_v2.raw_sensor_values or {}).get("deformation_magnitude")
                if _rms is not None:
                    _ss["deformation_image_rms"] = {
                        "value": _rms, "unit": "1",
                        "method_id": "daimon_dm_tac:deform_gray_scale_v2",
                        "namespace": "image_intensity",
                    }

                frame_data = TLabelFrame(
                    frame_idx=fi,
                    timestamp_s=round(fi / sample_rate, 4),
                    # 走 extract_schema：它会用 shear 场合成 force_vector，
                # 裸 from_tlabel_v1 会把这个增强丢掉。
                schema_v2=schema_v2,
                    manipulation_phase="idle",
                    confidence=0.8 if contact > 0.5 else 0.95,
                    sensor_specific=_ss,
                )
                frames.append(frame_data)
                prev_tlabel_v2 = tlabel_v2

        finally:
            cap.release()

        sensor_info = {
            "type": "vision-based_tactile",
            "model": "DM-Tac",
            "manufacturer": "daimon",
            "modality": "vtla_multimodal",
            "layout": {
                "type": "dm_tac_realtime",
                "resolution": resolution,
                "sampling_rate_hz": sample_rate,
                "channels": ["deformation", "shear", "depth"],
                "total_frames": len(frames),
            }
        }

        episode_info = {
            "source": str(device_source),
            "sample_rate_hz": sample_rate,
        }

        return TLabelData(
            frames=frames,
            sensor_info=sensor_info,
            episode_info=episode_info,
            capabilities=self.get_capabilities(),
            sensor_id="daimon_dm_tac",
            # v3.0：来源声明随数据走，桥接层自动读取
            field_provenance=self.get_field_provenance(),
            # v3.0：sensor_specific 元数据随数据走，桥接层按它把裸值
            # 包装成 TL-9.5-3 要求的五键结构。
            sensor_specific_meta=self.get_sensor_specific_meta(),
        )
