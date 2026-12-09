"""
V3 字段级来源（TL-9.2 / TL-9.3）的端到端验证。

这套测试锁的是一条链：

    adapter.get_field_provenance()
        → TLabelData.field_provenance
        → from_tlabel_data() 自动读取
        → 每帧的 field_provenance
        → validate() 的 TL-9.2-1 检查
        → assess() 判出 Core 及以上

链上任何一环断了，V2 数据都只能停在 structural——这正是 2026-12-04
实测 paxini / gelsight demo 的结果（346 / 454 条 VALUE_WITHOUT_PROVENANCE）。
ToucHD 是第一个把这条链打通的适配器，所以拿它当样板。

**这套测试不验证「ToucHD 的算法对不对」**，只验证「它声明的来源能不能
让校验器认可」。算法对不对是另一回事，看 `test_touchd_*.py`。
"""

from __future__ import annotations

import pytest

from tlabel.adapters.touchd import ToucHDAdapter
from tlabel.core.schema import TLabelSchemaV2
from tlabel.core.types import TLabelData, TLabelFrame
from tlabel.v3.serialize import from_tlabel_data
from tlabel.v3.validator import assess


def _touchd_data(n_frames: int = 5, **kwargs) -> TLabelData:
    """按 ToucHD 的真实产出形状构造一份 TLabelData。

    刻意让 force_vector 与 normal_force 自洽：normal_force 就是 fz，
    这样 TL-5.3-3（normal_force 必须等于 |F·n|）能通过。不自洽的数据
    在这套测试里没有意义——它验的是来源声明，不是语义。
    """
    ad = ToucHDAdapter()
    frames = []
    for i in range(n_frames):
        s = TLabelSchemaV2(contact=True, slip_event=False)
        s.force_vector = [0.1 * i, 0.2 * i, 1.5]
        s.force_magnitude = 1.5
        frames.append(
            TLabelFrame(frame_idx=i, timestamp_s=i * 0.1, schema_v2=s)
        )
    return TLabelData(
        frames=frames,
        sensor_info=ad.get_sensor_info(),
        episode_info={"episode_id": "provenance-test"},
        capabilities=ad.get_capabilities(),
        **kwargs,
    )


def _adapter() -> ToucHDAdapter:
    return ToucHDAdapter()


class TestAutoRead:
    """桥接层要能从数据对象上自动读到来源与坐标系。"""

    def test_reads_field_provenance_from_data(self):
        ad = _adapter()
        d = _touchd_data(field_provenance=ad.get_field_provenance())
        ds = from_tlabel_data(d)
        prov = ds["frames"][0].get("field_provenance") or {}
        assert set(prov) == {"contact", "normal_force", "force_vector", "slip_event"}

    def test_reads_frames_of_reference_from_data(self):
        ad = _adapter()
        d = _touchd_data(frames_of_reference=ad.get_frames_of_reference())
        ds = from_tlabel_data(d)
        assert "frames_of_reference" in ds
        # 维度唯一性推导：只有一个 3D 坐标系，force_vector 就该引用它
        assert ds["frames"][0]["force_vector_frame"] == "touchd_sensor_surface"

    def test_explicit_param_replaces_data_entirely(self):
        """显式传参是整体替换，不是逐键合并。

        为什么不合并：合并会让「我只想改 force_vector」变成「其余字段悄悄
        沿用了数据里的旧值」——调用方看不到自己没传的部分，出了事无从排查。
        整体替换的语义是「这次我说了算，以我为准」，预测成本最低。
        """
        ad = _adapter()
        override = {
            "force_vector": {
                "type": "externally_supplied",
                "source_id": "override-source",
            }
        }
        d = _touchd_data(
            field_provenance=ad.get_field_provenance(),
        )
        ds = from_tlabel_data(d, field_provenance=override)
        prov = ds["frames"][0]["field_provenance"]
        assert set(prov) == {"force_vector"}
        assert prov["force_vector"]["type"] == "externally_supplied"


class TestNoProvenanceStaysStructural:
    """没有来源就不该判到 Core。这是「不伪造」原则的回归锁。"""

    def test_without_provenance_stays_structural(self):
        d = _touchd_data()  # 不传 field_provenance
        ds = from_tlabel_data(d)
        report = assess(ds)
        assert report.achieved_level == "structural"
        assert report.conformant is False
        assert any(
            f.code == "VALUE_WITHOUT_PROVENANCE" for f in report.errors
        ), "没有来源时必须报 VALUE_WITHOUT_PROVENANCE（TL-9.2-1）"

    def test_empty_dict_is_not_a_declaration(self):
        """空 dict 不等于「声明过了」。它和 None 一样，不能凭空判级。"""
        d = _touchd_data(field_provenance={})
        ds = from_tlabel_data(d)
        report = assess(ds)
        assert report.achieved_level == "structural"


class TestTouchdReachesExtended:
    """ToucHD 是样板：四个字段来源齐全，应该一路走到 Extended。"""

    def test_touchd_assesses_extended(self):
        ad = _adapter()
        d = _touchd_data(
            field_provenance=ad.get_field_provenance(),
            frames_of_reference=ad.get_frames_of_reference(),
        )
        ds = from_tlabel_data(d)
        report = assess(ds)
        assert report.achieved_level == "extended", (
            f"预期 extended，实际 {report.achieved_level}，"
            f"errors={[(f.code, f.clause) for f in report.errors]}"
        )
        assert report.conformant is True
        assert report.ok is True

    def test_declaration_covers_every_nonnull_core_field(self):
        """声明必须覆盖每个「能力为 True」的核心字段。

        漏一个就会报 VALUE_WITHOUT_PROVENANCE——这条测试提前把缺口指出来，
        免得等到 assess 才发现。
        """
        ad = _adapter()
        prov = ad.get_field_provenance()
        caps = ad.get_capabilities()
        # V3 核心字段名，注意 force_magnitude 在 V3 里叫 normal_force
        v3_names = {
            "force_magnitude": "normal_force",
        }
        missing = []
        for cap_name, has in caps.items():
            if not has:
                continue
            v3_name = v3_names.get(cap_name, cap_name)
            if v3_name in ("contact_centroid", "contact_region", "texture_class",
                           "object_deformation", "temperature", "torque_vector",
                           "slip_velocity", "manipulation_phase", "confidence"):
                continue
            if v3_name not in prov:
                missing.append(v3_name)
        assert not missing, f"能力声明为 True 但没有来源声明：{missing}"


class TestNormalReferenceConsistency:
    """`normal_reference` 和坐标系 z 轴必须说的是同一件事。

    如果坐标系把 z 轴改叫别的，`sensor_surface_nominal` 就解析不出法向，
    TL-5.3-3 会报 normal_force 与 |F·n| 不一致——而真正的错因是两处声明
    打架，不是力值算错了。这条测试让冲突在改声明时就暴露。
    """

    def test_z_axis_is_nominal_normal(self):
        ad = _adapter()
        frames = ad.get_frames_of_reference()
        assert len(frames) == 1
        spec = frames[0]
        assert spec["dimension"] == 3
        assert spec["axes"]["z"] == "nominal_surface_normal"

    def test_normal_reference_declared(self):
        prov = _adapter().get_field_provenance()
        assert prov["normal_force"]["normal_reference"] == "sensor_surface_nominal"


class TestSlipEventCannotBeDirect:
    """TL-5.6-1：滑移不是可直接观测的物理量，声明 direct 会被拒。"""

    def test_direct_slip_event_is_rejected(self):
        d = _touchd_data(
            field_provenance={
                "slip_event": {
                    "type": "direct_measurement",
                    "sensor_or_channel_id": "fake",
                }
            },
            frames_of_reference=_adapter().get_frames_of_reference(),
        )
        ds = from_tlabel_data(d)
        report = assess(ds)
        hits = [f for f in report.errors if f.code == "PROVENANCE_TYPE_FORBIDDEN"]
        assert hits, "slip_event 声明 direct_measurement 必须被拒（TL-5.6-1）"
        assert any(f.clause == "TL-5.6-1" for f in hits)


class TestRequiredContextStillEnforced:
    """来源类型对了，但缺测量上下文，仍然不能判 Core（TL-9.4-1）。"""

    def test_missing_normal_reference_blocks_core(self):
        ad = _adapter()
        prov = {k: dict(v) for k, v in ad.get_field_provenance().items()}
        prov["normal_force"].pop("normal_reference")
        d = _touchd_data(
            field_provenance=prov,
            frames_of_reference=ad.get_frames_of_reference(),
        )
        ds = from_tlabel_data(d)
        report = assess(ds)
        assert report.achieved_level == "structural"
        assert any(f.clause == "TL-5.3-3" for f in report.errors), (
            "normal_force 非 null 但没声明 normal_reference，必须报 TL-5.3-3"
        )


class TestBaseDefault:
    """基类默认返回 None——不猜、不兜底。"""

    def test_default_is_none(self):
        from tlabel.adapters.base import DataAdapterBase, SensorAdapterBase

        class _MinimalData(DataAdapterBase):
            name = "minimal"
            supported_extensions = [".x"]

            def extract_schema(self, raw_frame_data):
                return None

            def load(self, file_path, **kwargs):
                return None

            def get_capabilities(self):
                return {}

            def get_sensor_info(self):
                return {}

        class _MinimalSensor(SensorAdapterBase):
            name = "minimal"

            def extract_schema(self, raw_frame_data):
                return None

            def load(self, file_path, **kwargs):
                return None

            def get_capabilities(self):
                return {}

            def get_sensor_info(self):
                return {}

            def connect(self, device_id="auto", **kwargs):
                return True

            def disconnect(self):
                return None

            def is_connected(self):
                return False

            def stream_frames(self, num_frames=-1, **kwargs):
                return iter(())

        assert _MinimalData().get_field_provenance() is None
        assert _MinimalSensor().get_field_provenance() is None


# ══════════════════════════════════════════════════════════════════════════
# 第二批适配器（2026-12-04）：paxini_gen3 / xela / gelsight / daimon_dm_tac
# / syntouch。前四个是本轮铺开时加上的，验证同一套接口在「无 force 通道」
# 「外部供给力」「归一化质心」这些不同形态下都能走通。
# ══════════════════════════════════════════════════════════════════════════

from tlabel.adapters.daimon_dataset import DaimonAdapter
from tlabel.adapters.daimon_dm_tac import DaimonDmTacAdapter
from tlabel.adapters.gelsight import GelSightAdapter
from tlabel.adapters.paxini_gen3 import PaxiniGen3Adapter
from tlabel.adapters.syntouch import SynTouchBioTacAdapter
from tlabel.adapters.univtac import UniVTACAdapter
from tlabel.adapters.vtouch import VTouchAdapter
from tlabel.adapters.xela import XelaUskinAdapter
from tlabel.v3.schema import PROVENANCE_REQUIRED_KEYS, PROVENANCE_TYPES


def _declared_adapters():
    return [
        ("touchd", ToucHDAdapter()),
        ("paxini_gen3", PaxiniGen3Adapter()),
        ("xela", XelaUskinAdapter()),
        ("gelsight", GelSightAdapter()),
        ("daimon_dm_tac", DaimonDmTacAdapter()),
        ("syntouch", SynTouchBioTacAdapter()),
        ("vtouch", VTouchAdapter()),
        ("univtac", UniVTACAdapter()),
        ("daimon_dataset", DaimonAdapter()),
    ]


class TestEveryAdapterDeclaresWellFormedProvenance:
    """六个适配器的声明都必须「格式合法」。

    格式错（type 不在五类里、缺该类必填项）不会在 adapter 构造时报错，
    要到 validate() 才炸，而且报的是 REQUIRED_CONTEXT_MISSING 这种
    看不出根因的码。这里提前在单测里卡住。
    """

    @pytest.mark.parametrize("name,ad", _declared_adapters(),
                             ids=[n for n, _ in _declared_adapters()])
    def test_returns_non_empty_dict(self, name, ad):
        prov = ad.get_field_provenance()
        assert prov is not None, f"{name} 没有声明任何来源"
        assert isinstance(prov, dict) and prov, f"{name} 声明为空"

    @pytest.mark.parametrize("name,ad", _declared_adapters(),
                             ids=[n for n, _ in _declared_adapters()])
    def test_every_entry_has_valid_type_and_required_keys(self, name, ad):
        prov = ad.get_field_provenance() or {}
        for field, entry in prov.items():
            ptype = entry.get("type")
            assert ptype in PROVENANCE_TYPES, (
                f"{name}.{field} 的 type={ptype!r} 不在 TL-9.3 五类内"
            )
            for key in PROVENANCE_REQUIRED_KEYS[ptype]:
                assert entry.get(key) is not None, (
                    f"{name}.{field} 是 {ptype}，缺必填项 {key}"
                )

    @pytest.mark.parametrize("name,ad", _declared_adapters(),
                             ids=[n for n, _ in _declared_adapters()])
    def test_slip_event_is_never_direct(self, name, ad):
        """TL-5.6-1：滑移不是可直接观测的物理量，任何判定都是推断。"""
        entry = (ad.get_field_provenance() or {}).get("slip_event")
        if entry:
            assert entry["type"] != "direct_measurement", (
                f"{name} 把 slip_event 声明成直接测量，违反 TL-5.6-1"
            )

    @pytest.mark.parametrize("name,ad", _declared_adapters(),
                             ids=[n for n, _ in _declared_adapters()])
    def test_declared_fields_are_core_fields(self, name, ad):
        """只能给 V3 核心字段声明来源；非核心字段走 sensor_specific。"""
        from tlabel.v3.schema import CORE_FIELDS

        prov = ad.get_field_provenance() or {}
        extra = set(prov) - set(CORE_FIELDS)
        assert not extra, f"{name} 给非核心字段声明了来源: {sorted(extra)}"


class TestBaseFramesOfReferenceDefault:
    """基类默认返回空列表，让没坐标系的适配器也能被统一调用。"""

    def test_data_adapter_default_is_empty_list(self):
        from tlabel.adapters.base import DataAdapterBase

        class _Min(DataAdapterBase):
            @property
            def name(self):
                return "min"

            @property
            def supported_extensions(self):
                return [".x"]

            def get_sensor_info(self):
                return {}

            def get_capabilities(self):
                return {}

            def extract_schema(self, raw):
                return TLabelSchemaV2()

            def load(self, file_path, **kw):
                raise NotImplementedError

        assert _Min().get_frames_of_reference() == []

    def test_sensor_adapter_default_is_empty_list(self):
        from tlabel.adapters.base import SensorAdapterBase

        class _Min(SensorAdapterBase):
            @property
            def name(self):
                return "min"

            @property
            def supported_extensions(self):
                return [".x"]

            def get_sensor_info(self):
                return {}

            def get_capabilities(self):
                return {}

            def extract_schema(self, raw):
                return TLabelSchemaV2()

            def load(self, file_path, **kw):
                raise NotImplementedError

            # SensorAdapterBase 的实时接口，与本次改动无关，仅为可实例化
            def connect(self, **kw):
                pass

            def disconnect(self):
                pass

            def is_connected(self):
                return False

            def stream_frames(self, **kw):
                return iter(())

        assert _Min().get_frames_of_reference() == []


class TestGelsightNormalForceIsNotNorm:
    """TL-5.3-2 回归：force_magnitude 必须取 z 分量，不能是模长。

    2026-12-04 修 bug 前，gelsight 用 ``math.sqrt(sum(v*v))``，切向分量
    越大偏差越大。这条测试用「切向远大于法向」的数据把偏差放大到一眼
    能看出来：F = [30, 40, 1]，模长 50.01，z 分量 1.0。
    """

    def test_takes_z_component_not_magnitude(self):
        ad = GelSightAdapter()
        s = ad.extract_schema({
            "diff_img": None,
            "is_contact": True,
            "force_vector_N": [30.0, 40.0, 1.0],
            "delta_mag_shear": None,
            "delta_mag_normal": None,
            "coef_friction": None,
        })
        assert s.force_vector == [30.0, 40.0, 1.0]
        assert s.force_magnitude == pytest.approx(1.0), (
            "force_magnitude 应当是 |Fz|=1.0；若为 50.01 说明又用回模长了"
        )

    def test_negative_fz_takes_absolute_value(self):
        """法向力方向由 normal_reference 定义，符号没有信息量。"""
        ad = GelSightAdapter()
        s = ad.extract_schema({
            "diff_img": None,
            "is_contact": True,
            "force_vector_N": [0.0, 0.0, -2.5],
            "delta_mag_shear": None,
            "delta_mag_normal": None,
            "coef_friction": None,
        })
        assert s.force_magnitude == pytest.approx(2.5)

    def test_no_calibration_gives_none(self):
        """没有 force_vector_N 时不能凭空造一个力。"""
        ad = GelSightAdapter()
        s = ad.extract_schema({
            "diff_img": None,
            "is_contact": True,
            "force_vector_N": None,
            "delta_mag_shear": None,
            "delta_mag_normal": None,
            "coef_friction": None,
        })
        assert s.force_vector is None
        assert s.force_magnitude is None


class TestSecondBatchReachExtended:
    """没有归一化质心的适配器必须能判到 extended。

    gelsight 的 contact_centroid 能力是 False（视觉触觉没有物理尺寸），
    所以它不受归一化坐标问题影响——这条链上它是干净的。
    """

    def test_gelsight_reaches_extended(self):
        ad = GelSightAdapter()
        frames = []
        for i in range(5):
            s = TLabelSchemaV2(contact=True)
            s.force_vector = [0.1 * i, 0.2 * i, 1.5]
            s.force_magnitude = 1.5
            frames.append(
                TLabelFrame(frame_idx=i, timestamp_s=i * 0.1, schema_v2=s)
            )
        data = TLabelData(
            frames=frames,
            sensor_info=ad.get_sensor_info(),
            episode_info={"episode_id": "gelsight-prov"},
            capabilities=ad.get_capabilities(),
            field_provenance=ad.get_field_provenance(),
            frames_of_reference=ad.get_frames_of_reference(),
        )
        report = assess(from_tlabel_data(data))
        assert report.achieved_level == "extended", (
            f"gelsight 只判到 {report.achieved_level}；"
            f"findings={[(f.code, f.path) for f in report.findings[:5]]}"
        )
        assert report.conformant is True

    def test_paxini_gen3_reaches_extended(self):
        """paxini_gen3 不产向量字段，坐标系为空也不影响判级。"""
        ad = PaxiniGen3Adapter()
        frames = []
        for i in range(5):
            s = TLabelSchemaV2(contact=True)
            frames.append(
                TLabelFrame(frame_idx=i, timestamp_s=i * 0.1, schema_v2=s)
            )
        data = TLabelData(
            frames=frames,
            sensor_info=ad.get_sensor_info(),
            episode_info={"episode_id": "paxini-prov"},
            capabilities=ad.get_capabilities(),
            field_provenance=ad.get_field_provenance(),
            frames_of_reference=ad.get_frames_of_reference(),
        )
        report = assess(from_tlabel_data(data))
        assert report.achieved_level == "extended", (
            f"paxini_gen3 只判到 {report.achieved_level}；"
            f"findings={[(f.code, f.path) for f in report.findings[:5]]}"
        )


class TestNormalizedCentroidBlocksCore:
    """归一化质心（[0,1]² 而非 mm）必须停在 structural。

    xela / daimon_dm_tac / syntouch 三个都产出归一化坐标，没有物理尺寸
    转不了 mm。它们**故意不声明 2D 坐标系**——声明了就等于承认这组坐标
    有物理含义，那是掩盖问题。这条测试锁住「必须报出来」。
    """

    def test_xela_centroid_without_2d_frame_is_rejected(self):
        ad = XelaUskinAdapter()
        frames = []
        for i in range(3):
            s = TLabelSchemaV2(contact=True)
            s.force_vector = [0.1 * i, 0.2 * i, 1.5]
            s.force_magnitude = 1.5
            s.contact_centroid = [0.5, 0.5]  # 归一化，不是 mm
            frames.append(
                TLabelFrame(frame_idx=i, timestamp_s=i * 0.1, schema_v2=s)
            )
        data = TLabelData(
            frames=frames,
            sensor_info=ad.get_sensor_info(),
            episode_info={"episode_id": "xela-norm"},
            capabilities=ad.get_capabilities(),
            field_provenance=ad.get_field_provenance(),
            frames_of_reference=ad.get_frames_of_reference(),
        )
        report = assess(from_tlabel_data(data))
        assert report.achieved_level == "structural"
        codes = {f.code for f in report.findings}
        assert "FRAME_NOT_DECLARED" in codes, (
            f"归一化质心没被拦下；findings={[(f.code, f.path) for f in report.findings[:5]]}"
        )

    def test_xela_declares_only_3d_frame(self):
        """故意不声明 2D 坐标系——声明了就是在掩盖单位问题。"""
        frames = XelaUskinAdapter().get_frames_of_reference()
        assert len(frames) == 1
        assert frames[0]["dimension"] == 3
