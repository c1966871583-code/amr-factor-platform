# AMR财务因子有效性检测：工程交接说明

> **实现状态**：主仓兼容半成品
> **生产数据**：未连接
> **测试数据**：全部为确定性合成数据
> **检测结论**：仅形成有效性证据，不代表正式准入

## 1. 文件清单

### 新增

| 文件 | 作用 |
|---|---|
| `backend/amr/evaluation_financial.py` | 财务PIT对齐、月末快照、审计与专用评估入口 |
| `backend/amr/evaluation_financial_track_m.py` | M-E01至M-E07冻结检验族与BH-FDR |
| `backend/amr/evaluation_pipeline.py` | 按`FactorType`分派量价和财务评估 |
| `tests/test_amr_financial_evaluation.py` | 财务定向合成测试 |
| `tests/test_amr_financial_track_m.py` | 独立形成上下文、血缘和M轨道检验族测试 |
| `docs/AMR_FINANCIAL_FACTOR_EVALUATION.md` | 设计和使用说明 |
| `docs/AMR_FINANCIAL_FACTOR_EVALUATION_HANDOFF.md` | 本交接报告 |
| `docs/AMR_FINANCIAL_TRACK_M_START.md` | 轨道M启动记录与生产门禁 |

### 修改

| 文件 | 变更 |
|---|---|
| `backend/amr/evaluation_core.py` | 增加默认仍为`("price_volume",)`的允许类型参数，使财务包装器复用公共统计与结果 |

该修改不改变任何现有量价调用的默认行为。

## 2. 时点对齐规则

1. 直接消费冻结`FinancialBatch`，不修改契约；
2. 不执行`definition`或任何用户动态公式；
3. 首版从未来收益数据中选择每个自然月最后一个可用评价日；
4. 仅使用`effective_date <= evaluation_date`的记录；
5. 同一证券、同一报告期保留当时已生效的最新版本；
6. 再从可用报告期中选择最新报告期；
7. 修订只从其新生效日开始作用；
8. 不用未来记录回填过去；
9. 每只证券独立选择，支持异步披露；
10. `data_age_days = evaluation_date - report_period`；
11. 超过配置阈值的记录记为陈旧并排除；
12. 原始因子值、报告期、发布时间、生效时间和年龄保留在对齐结果中。

## 3. 最终采用的首版方法

| 方法 | 解决问题 | 适用理由 |
|---|---|---|
| 月末截面 | 避免日度重复低频财务值 | 财务数据更新慢且异步 |
| 财务覆盖率 | 识别披露、缺失和陈旧导致的样本偏差 | 以所选未来收益股票池为分母 |
| 截面MAD | 降低极端财务比率影响 | 稳健且可解释 |
| Rank IC | 检验排序与未来收益的单调关系 | 对厚尾和尺度稳健 |
| Pearson IC | 检验线性关系 | 作为Rank IC补充 |
| ICIR | 衡量IC时间稳定性 | 与公共量价结构一致 |
| HAC t值 | 修正IC序列自相关 | 财务值低频重复、收益可能重叠 |
| IC正向比例 | 衡量方向稳定性 | 避免均值被少数时期主导 |
| 滚动稳定性 | 识别衰减与阶段差异 | 复用公共稳定性工具 |
| 分位数组收益 | 检验经济量级 | 直观展示排序效果 |
| High-Low及单调性 | 避免只看相关系数 | 识别非单调和两端驱动 |

## 4. 暂缓方法及原因

| 方法 | 原因 |
|---|---|
| 行业/市值中性化 | 冻结输入没有行业和市值控制序列 |
| Fama-MacBeth | 缺少统一控制变量契约和公共回归入口 |
| 公告事件研究 | 异步事件与重叠收益窗口复杂，首版选择月末截面 |
| Rank正态标准化 | Rank IC已对尺度稳健，且主仓暂无统一标准化接口 |
| 复杂非线性模型 | 可解释性较低且增加过拟合风险 |
| 动态IC/IR权重 | 属于组合构建，不属于有效性检测 |
| 交易成本和容量 | 属于扩展经济检验，不是首版核心 |

## 5. 状态和原因

### Gate状态

- `ready`：对齐与质量条件满足；
- `warning`：可检测但存在陈旧、低覆盖、日期不足或小截面；
- `blocked`：无PIT快照、无匹配、常数因子或样本不足；
- `not_run`：没有未来收益或目标期限；
- `not_applicable`：不是财务证券级因子。

### 主要原因码

```text
NO_PIT_FINANCIAL_SNAPSHOTS
FUTURE_FINANCIAL_DATA_EXCLUDED
STALE_FINANCIAL_DATA_EXCLUDED
FINANCIAL_REVISIONS_RESOLVED
SUPERSEDED_REPORT_PERIODS_EXCLUDED
FINANCIAL_COVERAGE_LOW
ALIGNMENT_NO_MATCH
NO_VALID_PAIRS
FACTOR_CONSTANT
INSUFFICIENT_OBSERVATIONS
INSUFFICIENT_DATES
LOW_CROSS_SECTION
```

## 6. 定向测试

命令：

```powershell
.\.venv\Scripts\python.exe -m pytest `
  tests/test_amr_financial_evaluation.py `
  tests/test_amr_financial_track_m.py -q
```

结果：

```text
24 passed
```

覆盖：

- 生效前不可使用；
- 生效后可以使用；
- 未来记录不能回填；
- 修订只从新生效日开始使用；
- 最新可用报告期选择；
- 不同证券不串值；
- 陈旧数据识别；
- 月末频率避免日度重复；
- MAD保留原始审计值；
- 常数因子；
- 低覆盖率；
- 样本不足；
- 空因子值；
- 无未来收益；
- 公共IC、HAC、分组和统一结果；
- 统一流程财务分派；
- 输入不被原地修改；
- 输出确定性；
- 量价统一分派保持原行为。
- 独立评价日历不受收益标签缺失反向影响；
- 历史公司池先形成，随后才左连接未来收益；
- 逐行血缘sidecar、样本掩码和指纹稳定；
- TARGET等未登记角色不能进入轨道M；
- M-E01至M-E07固定为七项BH-FDR检验族。

## 7. 回归测试

修改前主测试基线：

```text
587 passed, 4 skipped
```

加入财务轨道M测试后：

```text
611 passed, 4 skipped
```

全仓无约束收集：

```text
628 passed, 4 skipped, 2 failed
```

两项失败是仓库既有样例：

1. `examples/negative_submissions/buggy_reversal`：设计上用于展示错误方向；
2. `submissions/momentum_20d`：现有实现窗口与测试预期不一致。

两项均未被本次修改触及。

## 8. 统一流程接入

```python
from backend.amr.evaluation_pipeline import evaluate_bundle

run = evaluate_bundle(bundle, horizon="20")
```

分派：

```text
PRICE_VOLUME
→ 原align_price_volume_bundle
→ 原evaluate_price_volume_security_level

FINANCIAL
→ align_financial_bundle
→ 公共evaluate_price_volume_security_level统计内核
→ SecurityLevelEvaluationResult
```

财务模块通过显式允许类型调用公共内核；量价调用不传该参数，因此默认语义不变。

## 9. 已知限制

- 月末日期来自未来收益数据中的最后可用日期；
- 默认陈旧阈值550天需要业务确认；
- 冻结契约只有日期，没有公告时刻，无法区分盘前和盘后；
- 不包含行业和市值控制；
- 只评估上游已计算的`factor_value`；
- 未连接真实Provider或生产数据；
- 当前工作在可写副本，来源仓未被修改；
- 全仓pytest需要`--import-mode=importlib`以避开同名测试模块收集冲突。

## 10. 后续建议

1. 负责人确认默认月末评价和550天陈旧阈值；
2. 将工作副本变更回迁至正式开发分支；
3. 如上游可提供行业、市值控制数据，增加中性化和Fama-MacBeth；
4. 增加不同未来收益期限的IC衰减报告；
5. 在只读真实Provider就绪后运行影子数据验收；
6. 将`FinancialTimingAudit`纳入正式持久化结果；
7. 由P0-6人工审核决定是否准入，评估器不得自动准入。
