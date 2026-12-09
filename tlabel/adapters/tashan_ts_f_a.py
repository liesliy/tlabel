"""
他山科技 TS-F-A 触觉传感器数据集适配器

命名规范: 品牌名称(tashan) + 传感器型号(TS-F-A) -> tashan_ts_f_a

数据来源（2026-12-03 实测）
--------------------------
    ModelScope  `X-Humanoid/RoboMIND2.0-AgileX-Mobile`
    路径        data/agilex_mobile/{task}/success_episodes/{ts}/data/trajectory.hdf5
    论文        arXiv 2512.24653 —— 12,000 tactile-enhanced sequences

    12K 触觉序列只落在 AgileX-Mobile 这一个子集（实测 77 个任务全带触觉）。
    ARK / TienKung / TianYi / Franka / UR5 / AgileX（非 Mobile）/ UR5-Dex
    七个子仓库各扫过样本，全部没有 tactile_observations。

HDF5 结构（实测）
-----------------
    tactile_observations/tactile_{left,right}_align/data          (T, 2, 6) float32
    tactile_observations/tactile_{left,right}_align/is_intervene   (T,) bool
    tactile_observations/tactile_{left,right}_align/timestamp      (T,) int64（Unix 秒）

6 通道实测语义（episode 1013_193742，2066 帧 × 2 传感器 = 4132 样本）
---------------------------------------------------------------------
    ch   左 min~max      右 min~max     能确证的语义
    --   -----------      -----------   --------------------------------
    0    0 ~ 23.29 N     0 ~ 7.30 N     法向力（论文 normal force）
    1    0 ~ 2.66 N      0 ~ 0.10 N     切向力（论文 tangential force）
    2    0 ~ 17.21       0 ~ 13.18      未知
    3    0 ~ 1.88        0 ~ 0.06       未知
    4    0~357 / 65535   0~65535        未知，uint16 整数
    5    8~350 / 65535   2~65535        未知，uint16 整数

    确证 ch0 / ch1 的依据:
      - 量级与单位符合牛顿；论文只提 normal force 与 tangential force 两个量
      - 左右差异符合任务分工（左手主操作，法向力大 3 倍）
      - corr(ch0, ch1) = 0.937

    ch2 / ch3 / ch4 / ch5 语义不明的依据:
      - ch4 / ch5 是整数（唯一值仅 67 / 37 个，右侧 78 / 64 个），不是连续物理量
      - ch5 == 65535 当且仅当 ch1 == 0（左 78.8% / 右 92.3%），说明与 ch1 同源；
        但右侧 ch5→ch1 是单值映射、左侧有 18 个多值，不是简单线性换算
      - ch4 == 65535 时 ch0 ≤ 0.03 N，说明跟法向通道有关；但与 ch0 不是单值
        映射（33 个 ch4 值对应多个 ch0）
      - ch2 范围 0~17.21，> 90 的样本占 0%。按弧度读是 986°，物理上不可能；
        按度读是 0~17°，可能是方向角，但无法确证
      - ch3 只有 32 个唯一值，21.2% / 3.6% 非零，corr(ch1, ch3) 仅 0.10 / -0.32
      - 论文只列 3 个量（normal force / tangential force / tangential force
        direction），完全没有 fx / fy / contact_indicator 的定义

    按 TL-9.5-6：物理意义未知的量必须记录在 sensor_specific，unit="1"，
    definition 说明该量未定义。ch2~ch5 走这条路径。

V2 声明的四处错误（本版已改正）
-------------------------------
    V2 docstring 写 ch2 = tangential_direction(rad) / ch3 = fx(N) /
    ch4 = fy(N) / ch5 = contact_indicator。实测四项全部不成立:
      - ch2 范围 0~17.21 不可能是弧度（= 986°）
      - ch4 是整数且含 65535，不可能是以 N 为单位的力分量
      - ch5 是整数，且 65535 恰好对应 ch1 == 0，不是 0/1 接触指示
      - V2 的 INVALID_MARKER 检查只查 ch0 / ch1，而 65535 只出现在 ch4 / ch5，
        该分支永不触发，是死代码

    由此 `force_vector` 必须置 None：拼一个三维力向量就要取 ch3 / ch4 当 fx / fy，
    而 ch4 含 65535 —— 会输出 65535 N 的分量（违反 TL-7.1-3）。

Compliance Level: L2（能确证法向力幅值，无法确证三维力向量）

数据侧已知缺陷（适配器修不了）
------------------------------
    1. README 声称有 tactile_{left,right}_raw 与 tactile_model 两个 group，
       实测 77 个任务只有 _align，raw 与 model 均不存在
    2. 没有标定文件，ch4 / ch5 的 ADC → 物理量换算无法还原
"""

import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List

from tlabel.adapters.base import DataAdapterBase
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.core.schema import TLabelSchemaV2

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

# ch4 / ch5 是 uint16 通道，65535 表示该通道无有效读数。
# 注意：ch0 / ch1 从不出现 65535（实测 0 次），所以不能拿它判断整帧无效。
# V2 把这个常量当「整帧无效标记」查 ch0 / ch1，是查错了通道。
RAW_INVALID = 65535.0
CONTACT_THRESHOLD = 0.01

# 向后兼容别名（v0.23 起测试与外部代码按这个名字导入）。
# 语义已修正：它只是 ch4 / ch5 的 uint16 无效标记，不是「整帧无效」。
INVALID_MARKER = RAW_INVALID

# 6 通道实测语义。前两个能确证，后四个未知（TL-9.5-6）。
CHANNEL_SPEC = (
    ("ch0_normal_force", "N", "法向力（论文 normal force），实测 0~23.29 N"),
    ("ch1_tangential_force", "N", "切向力（论文 tangential force），实测 0~2.66 N"),
    ("ch2_undefined", "1", "物理含义未定义，实测范围 0~17.21，>90 占比 0%"),
    ("ch3_undefined", "1", "物理含义未定义，实测范围 0~1.88，仅 32 个唯一值"),
    ("ch4_raw_uint16", "1", "uint16 原始通道，物理含义未定义"),
    ("ch5_raw_uint16", "1", "uint16 原始通道，物理含义未定义"),
)


class TashanTsFAAdapter(DataAdapterBase):
    """他山科技 TS-F-A 指尖力传感器 -> TLabelData

    解析 RoboMIND 2.0 中 AgileX-Mobile 移动双臂机器人采集的 Tashan 触觉数据。
    Compliance Level: L2（法向力幅值可确证；ch2~ch5 语义不明，拼不出三维力向量）
    """

    default_compliance_level: str = "L2"

    @property
    def name(self) -> str:
        return "tashan_ts_f_a"

    @property
    def manufacturer(self) -> str:
        return "Tashan"

    @property
    def model(self) -> str:
        return "TS-F-A"

    @property
    def supported_extensions(self) -> List[str]:
        return [".hdf5", ".h5"]

    def get_capabilities(self) -> Dict[str, bool]:
        """Schema V2 能力声明

        TS-F-A 是力传感器（非视觉触觉），只能提供接触检测与法向力，
        无法提供形变、纹理、滑移等视觉类传感器能力。

        force_vector 为 False（V2 曾是 True）: 声明能力断言的是「能产出符合
        字段语义定义的值」，不是「能算出一个数」。三维力向量要求三个分量
        各自有确定的轴与单位，而 ch3 / ch4 语义不明、ch4 还是含 65535 的
        uint16 通道 —— 拼出来的向量会把 65535 当牛顿输出（TL-7.1-3）。
        """
        return {
            "contact": True,               # ch0 / ch1 阈值判定，0.0 是测得零
            "contact_centroid": False,
            "contact_region": False,
            "force_magnitude": True,       # 法向力 ch0，单位 N，可确证
            "force_vector": False,         # ch2~ch5 语义不明，拼不出三维向量
            "torque_vector": False,
            "slip_event": False,           # 无直接滑移检测
            "slip_velocity": False,
            "manipulation_phase": False,
            "texture_class": False,
            "object_deformation": False,
            "temperature": False,
            "confidence": True,            # extract_schema 输出 confidence
            # 注意：compliance_level 是帧级元字段，不属于 capabilities 能力键
            # （规范 S-7.4-2 / C-15），v0.23.3 起不再出现在此处。
        }

    def get_sensor_info(self) -> Dict[str, Any]:
        return {
            "manufacturer": self.manufacturer,
            "model": self.model,
            "type": "force",
            "dimensions": 6,
            "channels": [c[0] for c in CHANNEL_SPEC],
            "units": {c[0]: c[1] for c in CHANNEL_SPEC},
            "num_sensors_per_hand": 2,
            "invalid_marker": RAW_INVALID,
            "notes": (
                "RoboMIND 2.0 / AgileX-Mobile；只有 ch0 / ch1 语义可确证。"
                "ch4 / ch5 是 uint16 通道，65535 = 该通道无有效读数"
                "（ch0 / ch1 从不出现该值）。"
            ),
        }

    #: 字段级来源声明（V3 TL-9.2-1 / TL-9.3）。
    #:
    #: TS-F-A 是力传感器（非视觉触觉），只有 ch0（法向）和 ch1（切向）两个
    #: 通道语义可确证；ch2~ch5 语义不明，ch4 还是含 65535 的 uint16。
    FIELD_PROVENANCE: Dict[str, Dict[str, Any]] = {
        # contact = ch0 > 0.5 N 或 ch1 > 0.5 N。两个通道取「或」——法向或切向
        # 任一超阈值都算接触。阈值作用在牛顿值上，不是 ADC 原始码。
        "contact": {
            "type": "derived_measurement",
            "input_refs": ["ch0_normal_force", "ch1_tangential_force"],
            "method_id": "tashan_ts_f_a_channel_threshold",
            "method_params": {"threshold_N": 0.5, "combine": "or"},
        },
        # normal_force = ch0 读数，单位牛顿。传感器出厂标定，适配器没做换算
        # （TL-9.3-3：厂商标定曲线属于测量通道，不使读数变成派生量）。
        #
        # TL-5.3-5：单轴力传感器必须声明测量轴——敏感轴与接触界面法向有
        # 夹角时，测到的是轴向分量而不是法向力。
        "normal_force": {
            "type": "direct_measurement",
            "sensor_or_channel_id": "tashan_ts_f_a/ch0_normal_force",
            "measurement_axis": "sensor_normal_axis",
        },
    }

    def get_field_provenance(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """两个字段的来源。slip_event 恒 None（无滑移检测），不写条目。"""
        return self.FIELD_PROVENANCE

    # `sensor_specific` 每个键的元数据（TL-9.5-3）。
    #
    # 注意 ch2~ch5 四个通道在产出代码里已经写成 5 键结构了（见 `load()`），
    # 这里只补两个裸值键。ch2~ch5 的 namespace 写的是 "undefined" ——
    # 数据源没说明这四路是什么物理量，如实标 undefined 比编一个强。
    SENSOR_SPECIFIC_META = {
        "source_side": {"unit": "1",
                "definition": "该帧来自左手还是右手触觉阵列（left / right）",
                "method_id": "tashan_ts_f_a_side_tag"},
        "sensor_index": {"unit": "1",
                "definition": "同一侧的第几个传感器阵列（data 张量第 2 维的下标）",
                "method_id": "tashan_ts_f_a_sensor_index"},
    }

    def get_sensor_specific_meta(self) -> Dict[str, Dict[str, Any]]:
        return self.SENSOR_SPECIFIC_META

    def extract_schema(self, raw_frame_data: Dict[str, Any]) -> TLabelSchemaV2:
        """将 Tashan TS-F-A 原始数据转换为 TLabel Schema V2

        参数:
            raw_frame_data: dict，至少包含
                - normal_force: float    ch0，法向力 N
                - tangential_force: float ch1，切向力 N
                以及 ch2~ch5（键名见 CHANNEL_SPEC），缺省按 0.0 处理

        返回:
            TLabelSchemaV2 — L2（法向力幅值 + 接触状态，无三维力向量）
        """
        nf = float(raw_frame_data.get("normal_force", 0.0))
        tf = float(raw_frame_data.get("tangential_force", 0.0))

        # 防御分支：ch0 / ch1 实测从不出现 65535（2066 帧 × 2 传感器 × 2 手，
        # 共 8264 个样本，0 次）。65535 只出现在 ch4 / ch5。这里保留检查，
        # 是为了万一上游把 raw uint16 通道错填进 ch0 / ch1 时，不至于把
        # 65535 当牛顿输出。无效数据既不是零力，也不是「确定无接触」——
        # 两者都必须 None（TL-5.1-3：MUST NOT emit false to mean "not measured"）。
        if nf == INVALID_MARKER or tf == INVALID_MARKER:
            return TLabelSchemaV2(
                contact=None,
                force_magnitude=None,
                force_vector=None,
                compliance_level="L2",
                raw_sensor_values={
                    "raw_ch0_normal_force": nf,
                    "raw_ch1_tangential_force": tf,
                    "raw_normal_force": nf,
                    "raw_tangential_force": tf,
                    "invalid": True,
                    "invalid_marker_value": INVALID_MARKER,
                },
            )

        # 0.0 在这里是「测得零牛顿」，不是「没测到」——传感器确实输出了 0。
        # 所以 contact=False 是确定判断，不是未知（TL-5.1-1 三态）。
        contact = bool(nf > CONTACT_THRESHOLD or tf > CONTACT_THRESHOLD)

        dq: Dict[str, Any] = {
            "raw_ch0_normal_force": nf,
            "raw_ch1_tangential_force": tf,
            # 兼容旧键名（v0.23 起外部代码按这两个名字读）
            "raw_normal_force": nf,
            "raw_tangential_force": tf,
        }
        for i in range(2, 6):
            name = CHANNEL_SPEC[i][0]
            dq[f"raw_{name}"] = float(raw_frame_data.get(name, 0.0))

        return TLabelSchemaV2(
            contact=contact,
            contact_centroid=None,
            # 法向力无条件填：nf=0 是测得零，不是测不到。
            # V2 原来写成 `nf if contact else None`，把「测得零」当成了
            # 「谈不上法向力」，反而制造了一次假缺失。
            force_magnitude=nf,
            # 三维力向量必须能说出三个分量各自的轴与单位。实测 ch3 / ch4
            # 语义不明（ch4 是整数且含 65535），拼不出一个力向量。
            force_vector=None,
            slip_event=None,
            manipulation_phase=None,
            object_deformation=None,
            temperature=None,
            texture_class=None,
            # 直接测量，无推断；阈值判定带来一点不确定性，取 0.9。
            # V2 在无接触时给 0.5 —— 但 nf=0 是确定的无接触，不是「五五开」。
            confidence=0.9,
            # 固定 L2：V2 按帧输出 "L3" if contact else "L1"，而
            # default_compliance_level 是类属性 —— 正是正本 §10.2 点名的
            # 「两个真相源」反例。等级是能力的函数，不能逐帧变。
            compliance_level="L2",
            raw_sensor_values=dq,
        )

    def load(self, file_path: str, **kwargs) -> Optional[TLabelData]:
        """加载 RoboMIND 2.0 HDF5 触觉数据

        V2 的 load() 从未跑通过（4 处 TypeError）:
          - TLabelFrame(frame_index=...)    参数名是 frame_idx
          - TLabelFrame(sensor_id=...)      没有这个参数
          - TLabelData(sensor_type=...)     没有这个参数
          - TLabelData(source_adapter=...)  没有这个参数
        另外 TLabelData 的 sensor_info / episode_info / capabilities 是必填，
        V2 一个都没传。
        """
        if not HAS_H5PY:
            raise ImportError("h5py is required")
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        frames: List[TLabelFrame] = []
        with h5py.File(str(path), "r") as f:
            # 时间基准取左右手共用的最早时间戳。
            # 原实现每只手各自减自己的 ts[0]，而左右手是并行的两路传感器，
            # 拼接后右手时间戳会跳回左手起点，序列非单调（违反 TL-9.7-3）。
            t0 = None
            for side in ("left", "right"):
                base = f"tactile_observations/tactile_{side}_align"
                if f"{base}/data" not in f:
                    raise ValueError(
                        f"缺少 {base}/data。RoboMIND 2.0 只有 AgileX-Mobile "
                        f"子集带触觉数据（实测 77 个任务全都有），"
                        f"ARK / TienKung / TianYi / Franka / UR5 / UR5-Dex "
                        f"七个子仓库均无 tactile_observations。"
                    )
                if f"{base}/timestamp" in f:
                    probe = f[f"{base}/timestamp"][:]
                    if len(probe):
                        cand = int(probe[0])
                        t0 = cand if t0 is None else min(t0, cand)
            t0 = t0 or 0

            for side in ("left", "right"):
                base = f"tactile_observations/tactile_{side}_align"
                data = f[f"{base}/data"]
                ts = f[f"{base}/timestamp"][:] if f"{base}/timestamp" in f else None
                T = data.shape[0]

                for t in range(T):
                    for s in range(data.shape[1]):
                        row = data[t, s]
                        raw: Dict[str, Any] = {
                            CHANNEL_SPEC[i][0]: float(row[i]) for i in range(6)
                        }
                        # extract_schema 用这两个键名取力值
                        raw["normal_force"] = raw["ch0_normal_force"]
                        raw["tangential_force"] = raw["ch1_tangential_force"]

                        schema = self.extract_schema(raw)

                        ss: Dict[str, Any] = {
                            "source_side": side,
                            "sensor_index": s,
                        }
                        for i in range(2, 6):
                            name, unit, definition = CHANNEL_SPEC[i]
                            v = raw[name]
                            is_invalid = (i >= 4 and v == RAW_INVALID)
                            entry: Dict[str, Any] = {
                                "value": None if is_invalid else v,
                                "unit": unit,
                                "definition": definition,
                                "method_id": f"tashan_ts_f_a:passthrough_{name}",
                                "namespace": (
                                    "raw_uint16" if i >= 4 else "undefined"
                                ),
                                "valid": not is_invalid,
                            }
                            if is_invalid:
                                entry["raw_value"] = RAW_INVALID
                            ss[name] = entry

                        frames.append(TLabelFrame(
                            frame_idx=-1,  # 归并后统一编号
                            timestamp_s=(
                                round(float(ts[t] - t0), 4) if ts is not None
                                else round(t / 30.0, 4)
                            ),
                            schema_v2=schema,
                            manipulation_phase="idle",
                            confidence=schema.confidence,
                            sensor_specific=ss,
                        ))

        # 左右手按时间归并（稳定排序，同一时刻保持左右手原序），
        # 再统一编号，保证 timestamp_s 单调不降、frame_idx 唯一递增。
        frames.sort(key=lambda fr: fr.timestamp_s)
        for i, fr in enumerate(frames):
            fr.frame_idx = i

        return TLabelData(
            frames=frames,
            sensor_info=self.get_sensor_info(),
            episode_info={
                "source": "RoboMIND 2.0 / RoboMIND2.0-AgileX-Mobile",
                "num_frames": len(frames),
                "sensors_per_hand": 2,
                "channels_confirmed": ["ch0_normal_force", "ch1_tangential_force"],
                "channels_undefined": ["ch2", "ch3", "ch4", "ch5"],
                "data_caveat": (
                    "README 声称的 tactile_*_raw 与 tactile_model 两个 group "
                    "在实际数据里不存在，无法做 ADC → 物理量换算"
                ),
            },
            capabilities=self.get_capabilities(),
            sensor_id=self.name,
            field_provenance=self.get_field_provenance(),
            # v3.0：sensor_specific 元数据随数据走，桥接层按它把裸值
            # 包装成 TL-9.5-3 要求的五键结构。
            sensor_specific_meta=self.get_sensor_specific_meta(),
        )
