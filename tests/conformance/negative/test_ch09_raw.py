"""第 9.5 节 —— 三个容器的边界：`raw_sensor_values` 只放原始读数。

TL-9.5-4 约束的是容器用途，不是值的类型。原始读数（图像、压力矩阵、电压）
放 raw，标准化后的物理量（法向力、滑移判定）放字段。混放的后果不是
「看起来乱」：下游按标准字段读会读不到，按原始容器读又会拿到已加工的值。

校验器的判据取「键名与标准字段同名」。这条判据窄，但可辩护——不做子串
匹配，是因为 `slip_velocity_normalized` 这类归一化坐标是原始读数的合法
写法，含核心字段名不等于它就是那个字段。
"""

from __future__ import annotations

import pytest

from conftest import assert_accepted, assert_rejected, base_frame, run


# ─────────────────────────────────────────────────────────────
# 正向：原始读数该长什么样
# ─────────────────────────────────────────────────────────────


def test_pressure_matrix_is_valid_raw():
    """压力矩阵是典型的原始读数：未经任何标准化加工。"""
    assert_accepted(
        base_frame(raw_sensor_values={"pressure_matrix": [[0.1, 0.2], [0.3, 0.4]]}),
        level="extended",
    )


def test_voltage_and_image_are_valid_raw():
    """电压、原始图像同样是原始读数——规范原文列举的就是这三类。"""
    assert_accepted(
        base_frame(raw_sensor_values={
            "baseline_voltage": 0.72,
            "image": [[[10, 20], [30, 40]]],
        }),
        level="extended",
    )


def test_normalized_reading_is_not_mistaken_for_derived():
    """`slip_velocity_normalized` 是归一化坐标，不是 `slip_velocity`。

    adapter 层的 grabette 确实把归一化坐标写在 raw 里——它是传感器输出，
    只做了坐标缩放，没做语义推导。判据若用子串匹配，这个键会被误杀。
    """
    assert_accepted(
        base_frame(raw_sensor_values={
            "slip_velocity_normalized": [0.10, -0.04],
            "pressure_change_ratio": 0.13,
        }),
        level="extended",
    )


def test_absent_raw_is_accepted():
    """`raw_sensor_values` 可以整个缺席——Core 实现不要求保留原始读数。"""
    assert_accepted(base_frame(raw_sensor_values=None), level="extended")


# ─────────────────────────────────────────────────────────────
# 反向：标准字段不得住进原始容器
# ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "field", ["normal_force", "contact", "slip_event", "force_vector", "temperature"]
)
def test_standard_field_in_raw_is_rejected(field):
    """TL-9.5-4：核心字段有专门的容器，放进 raw 等于两份真相。

    参数化覆盖数值型（normal_force / temperature）、布尔型（contact /
    slip_event）、向量型（force_vector）三类——它们的「同名」表现不一样，
    只测一种会漏掉另一种的匹配逻辑。
    """
    assert_rejected(
        base_frame(raw_sensor_values={field: 1.0, "pressure_matrix": [[0.1]]}),
        "TL-9.5-4",
        level="extended",
    )


def test_deprecated_field_in_raw_is_rejected():
    """弃用字段也不该住进 raw。

    `force_magnitude` 是被「合力模长不是法向力」这条判据降级的；把它塞进
    原始容器，等于用「这是原始读数」的说法绕过降级。
    """
    assert_rejected(
        base_frame(raw_sensor_values={"force_magnitude": 3.1309}),
        "TL-9.5-4",
        level="extended",
    )
