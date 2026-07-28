"""P0-3: AMR 固定因子注册表测试.

覆盖:
- Alpha13 标识成功解析 (canonical + aliases)
- canonical name 和 alias 映射一致
- required_fields 可被读取
- 未知因子被明确拒绝 (fail closed)
- 大小写/格式规范化
- formula/code 不进入执行路径
- 原有 AMR + Factor Lab 测试不回归
"""

import pytest

from backend.amr.factor_registry import (
    FactorRegistry,
    FactorRegistryEntry,
    _normalize_identifier,
    amr_factor_registry,
)


# ---------------------------------------------------------------------------
# 规范化
# ---------------------------------------------------------------------------


class TestNormalization:
    def test_strips_whitespace(self):
        assert _normalize_identifier("  alpha13  ") == "alpha13"

    def test_lowercases(self):
        assert _normalize_identifier("Alpha13") == "alpha13"
        assert _normalize_identifier("ALPHA13") == "alpha13"

    def test_collapses_underscores_and_spaces(self):
        assert _normalize_identifier("worldquant  alpha_013") == "worldquant_alpha_013"
        assert _normalize_identifier("WQ101:alpha13") == "wq101:alpha13"


# ---------------------------------------------------------------------------
# Alpha13 解析
# ---------------------------------------------------------------------------


class TestAlpha13Resolution:
    """当前 Supabase 唯一因子: factor_id='WQ101:alpha13', factor_name='WorldQuant_alpha013'."""

    def test_resolve_by_canonical_name(self):
        entry = amr_factor_registry.resolve("alpha13")
        assert entry.canonical_name == "alpha13"
        assert entry.factor_family == "alpha101"
        assert entry.library == "WQ101"
        assert entry.category == "price_volume"

    def test_resolve_by_wq101_alias(self):
        entry = amr_factor_registry.resolve("wq101:alpha13")
        assert entry.canonical_name == "alpha13"

    def test_resolve_by_worldquant_name(self):
        entry = amr_factor_registry.resolve("worldquant_alpha013")
        assert entry.canonical_name == "alpha13"

    def test_resolve_by_wq101_underscore_alias(self):
        entry = amr_factor_registry.resolve("wq101_alpha13")
        assert entry.canonical_name == "alpha13"

    def test_resolve_by_worldquant_padded_alias(self):
        entry = amr_factor_registry.resolve("worldquant_alpha_013")
        assert entry.canonical_name == "alpha13"

    def test_canonical_and_alias_map_to_same_entry(self):
        by_canonical = amr_factor_registry.resolve("alpha13")
        by_alias = amr_factor_registry.resolve("wq101:alpha13")
        assert by_canonical is by_alias
        assert by_canonical.canonical_name == by_alias.canonical_name

    def test_case_insensitive_alias(self):
        entry = amr_factor_registry.resolve("  WorldQuant_alpha013  ")
        assert entry.canonical_name == "alpha13"

    def test_callable_is_registered(self):
        entry = amr_factor_registry.resolve("alpha13")
        assert entry.callable is not None
        assert callable(entry.callable)


# ---------------------------------------------------------------------------
# required_fields
# ---------------------------------------------------------------------------


class TestRequiredFields:
    def test_alpha13_required_fields(self):
        entry = amr_factor_registry.resolve("alpha13")
        fields = entry.required_fields
        assert "close" in fields
        assert "volume" in fields
        # Alpha13 should NOT require all OHLCVA - its spec says close+volume only
        assert "open" not in fields

    def test_required_fields_are_tuples(self):
        for entry in amr_factor_registry:
            assert isinstance(entry.required_fields, tuple), (
                f"{entry.canonical_name}.required_fields must be tuple, "
                f"got {type(entry.required_fields)}"
            )

    def test_required_fields_not_empty_for_implemented(self):
        for entry in amr_factor_registry:
            if entry.implementation_status == "implemented":
                assert len(entry.required_fields) > 0, (
                    f"{entry.canonical_name} is implemented but has empty required_fields"
                )


# ---------------------------------------------------------------------------
# Fail closed
# ---------------------------------------------------------------------------


class TestFailClosed:
    def test_unknown_factor_raises_valueerror(self):
        with pytest.raises(ValueError, match="Unknown factor identifier"):
            amr_factor_registry.resolve("nonexistent_factor")

    def test_unknown_alias_raises_valueerror(self):
        with pytest.raises(ValueError, match="Unknown factor identifier"):
            amr_factor_registry.resolve("wq101:alpha999")

    def test_get_returns_none_for_unknown(self):
        assert amr_factor_registry.get("bogus") is None

    def test_contains_returns_false_for_unknown(self):
        assert "nonexistent" not in amr_factor_registry


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


class TestSafety:
    def test_no_eval_or_exec_in_registry_module(self):
        """Source-level check: factor_registry.py must not contain eval/exec/compile."""
        import inspect

        source = inspect.getsource(amr_factor_registry.__class__)
        assert "eval(" not in source
        assert "exec(" not in source
        assert "compile(" not in source

    def test_formula_not_in_execution_path(self):
        """Alpha13 entry has a callable from FACTOR_FUNCTIONS,
        never a formula string."""
        entry = amr_factor_registry.resolve("alpha13")
        assert callable(entry.callable)
        assert not isinstance(entry.callable, str)

    def test_all_registered_callables_are_in_fact_functions(self):
        from research_core.factor_lab.libraries.alpha101.factors import FACTOR_FUNCTIONS

        for entry in amr_factor_registry:
            if entry.callable is not None:
                assert entry.canonical_name in FACTOR_FUNCTIONS, (
                    f"{entry.canonical_name} has callable but is not in FACTOR_FUNCTIONS"
                )


# ---------------------------------------------------------------------------
# 注册表语义
# ---------------------------------------------------------------------------


class TestRegistrySemantics:
    def test_len_matches_101(self):
        assert len(amr_factor_registry) == 101

    def test_all_canonical_names_are_alpha_pattern(self):
        for name in amr_factor_registry.list_canonical_names():
            assert name.startswith("alpha"), f"Unexpected canonical name: {name}"

    def test_entries_are_immutable(self):
        entry = amr_factor_registry.resolve("alpha13")
        with pytest.raises(Exception):
            entry.canonical_name = "hacked"  # type: ignore[misc]

    def test_registry_singleton_is_module_level(self):
        from backend.amr import factor_registry as mod

        assert mod.amr_factor_registry is amr_factor_registry

    def test_iter_yields_all_entries(self):
        entries = list(amr_factor_registry)
        assert len(entries) == 101

    def test_duplicate_registration_raises(self):
        reg = FactorRegistry()
        entry = FactorRegistryEntry(
            canonical_name="test1",
            factor_family="test",
            library="TEST",
        )
        reg.register(entry)
        with pytest.raises(ValueError, match="Duplicate"):
            reg.register(entry)

    def test_alias_collision_raises(self):
        reg = FactorRegistry()
        a = FactorRegistryEntry(
            canonical_name="a",
            factor_family="x",
            library="X",
            aliases=("shared",),
        )
        b = FactorRegistryEntry(
            canonical_name="b",
            factor_family="x",
            library="X",
            aliases=("shared",),
        )
        reg.register(a)
        with pytest.raises(ValueError, match="Alias collision"):
            reg.register(b)
