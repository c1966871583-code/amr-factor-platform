# AMR 财务因子验证轨道 M 启动记录

> 实施日期：2026-07-29
> 依据：`FIN-EXP-00-v1.0`、`FIN-EXP-00-HYP-v1.0`
> 数据状态：仅合成工程测试，未连接真实 Provider
> 研究结论：不可用
> 生产状态：`not production ready`

## 1. 本轮范围

本轮实现轨道 M 的最小可验证闭环，回答的研究问题是：

> 已登记的财务 `FEATURE` 或数值型 `RISK_FEATURE`，是否解释未来股票收益的截面差异？

本轮不执行动态公式，不写数据库，不修改因子准入状态，不运行真实 A 股经验检验，
也不把合成测试结果解释为因子有效。

## 2. 冻结检验族

检验族固定为 `M_RETURN_20D_EXPLORATORY_V1`：

| 假设 | 因子 | 角色 | 主标签 | 主统计量 |
|---|---|---|---|---|
| M-E01 | `GPM_DELTA` | `FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |
| M-E02 | `OCF_MARGIN` | `FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |
| M-E03 | `AR_REV_RATIO` | `FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |
| M-E04 | `AR_REV_GAP` | `FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |
| M-E05 | `ACCRUAL_GAP_ASSET` | `RISK_FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |
| M-E06 | `PROFIT_OCF_DIVERGENCE` | `RISK_FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |
| M-E07 | `AR_ANOMALY` | `RISK_FEATURE` | `FORWARD_RETURN_20D` | `rank_ic_mean` |

原始因子方向不从 F 或 R 轨道继承。`-Factor`不作为第二个独立假设重复检验。
七项假设统一执行 Benjamini-Hochberg FDR；缺失或失败的假设仍保留在七项家族分母中，
防止失败实验被静默删除。

HAC t 值的双侧原始 p 值采用渐近标准正态近似：

```text
raw_p_value = 2 * NormalSF(abs(rank_ic_t_stat))
```

## 3. 独立样本形成

`FinancialFormationContext`显式冻结：

```text
evaluation_dates
universe_membership(date, code)
calendar_source / calendar_version
universe_source / universe_version
cutoff
```

执行顺序是：

```text
独立评价日期
→ 当期历史公司池
→ effective_date <= evaluation_date 的财务版本
→ 同报告期最新已生效修订
→ 最新可用报告期
→ 陈旧与缺失过滤
→ 截面 MAD 缩尾
→ 冻结 factor_sample_mask
→ 左连接 20D ForwardReturnBatch
→ 生成 valid_pair_mask
```

因此，某评价日或证券缺失未来收益时，只会降低标签覆盖和有效配对，不会改变评价日期、
公司池或财务因子样本。

通用财务入口为兼容旧调用仍允许不传 `FinancialFormationContext`，此时审计码包含
`EVALUATION_CALENDAR_DERIVED_FROM_LABELS`。冻结的轨道 M 家族入口强制要求显式上下文，
不会使用该兼容路径。

## 4. 逐行血缘 sidecar

`FinancialTimingAudit.get_lineage_frame()`返回独立副本，至少包含：

```text
observation_lineage_reference
factor_id / factor_version / factor_source
date / code
report_period / publish_date / effective_date
raw_factor_value / factor_value / forward_return
in_formation_universe
factor_sample_mask
valid_pair_mask
exclusion_reason_codes
source_snapshot_fingerprint
formation_context_fingerprint
```

公共序列化结果只保存 `lineage_row_count`、`lineage_fingerprint` 和来源指纹，
不把整张 sidecar 塞入公共指标结构。调用方可将 sidecar 作为独立、不可变审计附件持久化。

## 5. 登记门禁

每个进入轨道 M 的 `FactorRecord.metadata`必须显式包含：

```python
{
    "variable_role": "FEATURE",          # 或 RISK_FEATURE
    "validation_track": "M",             # 也可使用 validation_tracks
    "hypothesis_id": "M-E01",
    "amr_candidate": True,
}
```

`TARGET`、`BASELINE`、`CONTROL`、未登记因子、假设 ID 不一致或非财务因子均返回
`not_run`及稳定原因码，不进入 IC 和多重检验。

## 6. 调用入口

```python
from backend.amr.evaluation_financial import FinancialFormationContext
from backend.amr.evaluation_financial_track_m import run_track_m_family

formation = FinancialFormationContext(
    evaluation_dates=("2024-01-31", "2024-02-29"),
    universe_membership=universe_frame,
    calendar_source="authorized_calendar",
    calendar_version="snapshot_v1",
    universe_source="authorized_universe",
    universe_version="snapshot_v1",
    cutoff="2024-02-29",
)

family_run = run_track_m_family(
    bundles_by_factor_id,
    formation_context=formation,
)
```

所有因子必须使用同一 `ForwardReturnBatch` 契约身份：
`return_set_id + version + source + return_definition`。

## 7. 当前指标与限制

已复用公共结构中的：

- Pearson IC、Rank IC、ICIR、HAC t 值和正向比例；
- 分位数组收益、High-Low 和分组单调性；
- 月度滚动稳定性；
- 有效日期、排除日期、覆盖率和原因码。

尚未实现或尚无真实输入：

- PIT 历史退市证券全集的授权数据验证；
- 行业和市值中性化；
- 停牌、涨跌停、交易成本、滑点、换手率和容量；
- 真实样本的样本外显著性、置信区间和独立证据复核；
- 5D/60D IC 衰减稳健性矩阵；
- 生产 Provider、数据库持久化、API 和准入流程。

## 8. 四项生产门禁

| 门禁 | 当前状态 |
|---|---|
| 独立标签或证据复核 | `not_met` |
| 实时数据契约与授权 | `not_met` |
| PIT 版本与历史公司池 | `engineering_evidence_only` |
| 扣费样本外显著性与可复现性 | `not_met` |

最终状态固定为 `not production ready`。合成测试只证明工程语义，不支持收益、
显著性或可交易性结论。

## 9. 验证命令

财务定向测试：

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests/test_amr_financial_evaluation.py `
  tests/test_amr_financial_track_m.py -q
```

主测试目录回归：

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```
