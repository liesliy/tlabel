"""UniVTAC contact_centroid 的 y 分量回归测试。

背景（2026-12-02）：
    用真实 0.hdf5（57 帧，240x320）跑 UniVTACAdapter.load() 时发现，
    57 帧的 contact_centroid 全部是 [~160, 0.0]——y 恒为 0。

    根因有两处，都是「算不出就填 0.0」的 P9 同型：
    1. _convert_frame 把 flat 的 tlabel_v2 交给 extract_schema，
       而 centroid_y 只存在于 sensor_specific 里，extract_schema 的
       dict 分支读不到它，于是 centroid_y 恒为 None。
    2. extract_schema 在 centroid_y 为 None 时兜底 cy = 0.0，
       把「质心纵坐标未知」写成「质心在第 0 行」。
    另有一处：_compute_centroid 在没有任何像素超阈值时返回原点 (0.0, 0.0)。

    修复后：y 缺失时整个 contact_centroid 为 None（二维点缺一维不是点），
    mask 全空时 _compute_centroid 返回 {'x': None, 'y': None}。
"""
import numpy as np
import pytest

from tlabel.adapters.univtac import UniVTACAdapter


@pytest.fixture
def adapter():
    return UniVTACAdapter()


class TestContactCentroid:
    def test_both_components_present(self, adapter):
        """x 和 y 都有值时，两分量都应保留（但不在 V3 的 mm 字段里）。

        V3 的 contact_centroid 单位是 mm（TL-5.2-2）。``_compute_centroid``
        返回的是**像素坐标**，像素到毫米要深度相机内参和深度值，本适配器
        没取。所以核心字段留 None（capability 已声明 False），像素坐标由
        ``out_extras`` 带走，键名标明单位。
        """
        extras = {}
        schema = adapter.extract_schema({
            "contact": 1.0,
            "centroid_x": 159.83,
            "centroid_y": 120.25,
            "force_magnitude": 0.0,
        }, out_extras=extras)
        assert schema.contact is True
        assert schema.contact_centroid is None
        assert extras["contact_centroid_pixel_2d"] == [159.83, 120.25]

    def test_missing_y_gives_none_not_zero(self, adapter):
        """只有 centroid_x、没有 centroid_y 时，不应猜 y=0.0。"""
        schema = adapter.extract_schema({
            "contact": 1.0,
            "centroid_x": 159.83,
            "force_magnitude": 0.0,
        })
        assert schema.contact_centroid is None, (
            "y 分量未知时 contact_centroid 应为 None；"
            "填 0.0 等于声称质心在第 0 行"
        )

    def test_missing_x_gives_none(self, adapter):
        """只有 centroid_y、没有 centroid_x 时，同样不应给出点。"""
        schema = adapter.extract_schema({
            "contact": 1.0,
            "centroid_y": 120.25,
            "force_magnitude": 0.0,
        })
        assert schema.contact_centroid is None

    def test_no_contact_without_centroid(self, adapter):
        """未接触且源数据没给质心时，contact_centroid 为 None。

        注：如果源数据在 contact=false 的同时又给了 centroid，适配器不擅自丢弃
        源数据（那属于数据自身不一致，应由校验层的跨字段一致性检查报出来），
        所以这里只覆盖「未接触 + 无质心」这个正常路径。
        """
        schema = adapter.extract_schema({
            "contact": 0.0,
            "force_magnitude": 0.0,
        })
        assert schema.contact is False
        assert schema.contact_centroid is None

    def test_y_survives_sensor_specific_path(self, adapter):
        """走 sensor_specific 携带 centroid_y 的路径也应正确（像素坐标）。"""
        extras = {}
        schema = adapter.extract_schema({
            "contact": 1.0,
            "centroid_x": 100.0,
            "sensor_specific": {"centroid_y": 80.0},
            "force_magnitude": 0.0,
        }, out_extras=extras)
        assert schema.contact_centroid is None
        assert extras["contact_centroid_pixel_2d"] == [100.0, 80.0]


class TestComputeCentroid:
    def test_empty_mask_returns_none(self, adapter):
        """整幅深度图均匀（无任何像素超阈值）时，应返回 None 而不是原点。"""
        depth = np.full((240, 320), 30.0, dtype=np.float32)
        result = adapter._compute_centroid(depth)
        assert result == {"x": None, "y": None}, (
            "mask 全空表示形变未知，返回 (0,0) 会把「未知」说成「形变在左上角」"
        )

    def test_centroid_of_known_patch(self, adapter):
        """人为在 (行 100~139, 列 140~179) 造形变，质心应落在该区域中心附近。"""
        depth = np.full((240, 320), 30.0, dtype=np.float32)
        depth[100:140, 140:180] = 34.0
        result = adapter._compute_centroid(depth)
        assert result["x"] is not None and result["y"] is not None
        # 区域中心：x = 159.5, y = 119.5
        assert 155 <= result["x"] <= 165, f"x 应接近 159.5, got {result['x']}"
        assert 115 <= result["y"] <= 125, f"y 应接近 119.5, got {result['y']}"

    def test_y_is_not_always_zero(self, adapter):
        """回归锁：形变在下半区时 y 必须显著大于 0。"""
        depth = np.full((240, 320), 30.0, dtype=np.float32)
        depth[180:220, 100:140] = 34.0
        result = adapter._compute_centroid(depth)
        assert result["y"] > 100, (
            f"形变在下半区，y 应 > 100，实际 {result['y']}——"
            "若为 0.0 说明 y 分量又被兜底成原点了"
        )
