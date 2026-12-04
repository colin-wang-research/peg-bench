# PEG-Bench

**审计预测排名与成本后决策表现之间的差异**

[English](README.md) · [最新论文 PDF](paper/main.pdf) · [研究代码](research/kdd2027/README.md) · [冻结实验记录](evidence/completed_20261103/README.md) · [验证报告](release_validation/README.md)

PEG-Bench 是一个离线评估研究项目：从预测出发，记录动作、各候选独立的状态与成本，再判断比较结果究竟能支持什么结论。本文按 **START：Situation（背景）、Task（任务）、Action（实施）、Result（结果）、Takeaways（总结与下一步）** 介绍项目，也说明实际开发架构和当前完成程度。

**截至 2026-12-04 的公开版本：**研究代码的 74 项测试通过；历史根目录测试为 16 项通过、2 项因缺失模块无法导入。论文是可编译的工作预印本。以下分别说明已完成实验、可运行代码及仍不完整的历史材料。

## S — Situation：项目背景与问题来源

常规预测榜单通常按误差或相关性排名，但决策系统还需要确定行动、持续维护状态并支付成本。因此，预测更准确的模型，未必拥有更好的现金损益或库存成本表现。同时，看到不同的领先模型，也不等于证明了统计显著差异，更不等于证明选型规则能带来额外收益。

项目最初研究加密货币限价订单簿上的预测与成本后排名。核查过程中发现，历史代理评分、非重叠金融现金账本、库存仿真衡量的是不同对象，不能直接互换排名、数值或置信区间。

历史代理贡献的计算形式为：

```text
仓位 × h 步前向对数收益 − 费用/冲击代理 × 仓位变化绝对值
```

其中，重叠前向标签没有被重建成完整持仓时间表，历史冲击波动率代理还使用了当前前向目标。历史字段 `sharpe` 是按样本数缩放的代理分数，不是年化投资组合夏普比率。主表先在日期内部汇总、再跨日期平均；另一个映射审计使用拼接后的数据。公开版本保留这些记录及其局限，不将其解释成已验证的真实交易收益。

## T — Task：需要完成的研究与工程任务

| 研究问题 | 需要提供的证据 | 单靠它不能证明什么 |
| --- | --- | --- |
| 本次评估中谁领先？ | 单位、成本与决策规则明确的预测排名和成本后排名 | 优势会持续，或策略能够盈利 |
| 候选差异是否能与抽样波动区分？ | 配对差值、区间、明确的重抽样与多重比较规则 | 在任意时间依赖下都具有正确覆盖率 |
| 冻结后的选型规则是否改善决策？ | 先锁定模型与规则，再独立评估测试结果 | 事后挑出的测试集赢家代表有效选型 |

工程目标是让上述问题可检查：每个候选保留自己的状态，对齐共同外部路径，避免重复计费，区分决策时信息与随后才出现的结果，保存协议、数值与校验值。研究目标则是验证这些机制能支持哪些结论，并保留其失败情形。

## A — Action：实际开发架构与实施方式

### 当前软件形态

当前系统是一组 **Python 命令行研究程序**，通过本地文件保存协议和结果。参考评价器可以组合调用，各领域实验也有独立实现。目前还没有统一的金融、云计算与零售任务适配器 API。

下面画的是已实现的参考账本数据流；不能将它理解成所有实验都在调用同一个引擎。

```mermaid
flowchart LR
    I["对齐的 session CSV\n当前观测与已可用的预测"] --> L["reference_replay.py\n动作映射 + 候选自身 ReplayState"]
    O["随后观测到的价格"] -->|"仅用于结果核算"| L
    L -->|"LedgerEvent 回调"| R["recorded_replay.py\nevents.csv / daily.csv / summary.json"]
    P["预先声明的比较方案\n日期、权重、对比项、块长度"] --> B["paired_inference.py\n配对日期块区间"]
    R -->|"对齐后的每日记录"| B
    B --> E["差值、区间\n假设与来源记录"]
```

实际调用中，`recorded_replay.record_session()` 调用 `reference_replay.replay()`，通过事件回调写出记录。`run_software_demo.py` 使用合成数据把记录、核算和配对分析串起来运行。

- **决策信息边界：**`Mapping.target()` 只接收当前 `Decision`、该候选的前一期持仓及配置费用。下一期价格独立存放在 `MarketStep` 中，动作确定后才进入结果核算。代码检查声明的预测可用时间、时间顺序和价格连续性，但不能因此证明上游特征没有泄漏。
- **状态独立：**每个候选、每个实体需要独立的 `ReplayState`，其中包含现金、持仓、累计费用及边界信息。同一 session 按顺序分块时携带状态，结束时只平仓一次；没有共享组合约束时，不同实体可以分别处理。
- **可比记录：**逐事件与 UTC 日期汇总保留市场路径指纹及覆盖信息。推断模块检查共同日期、实体权重、市场路径和终点规则，对已实现的配对日结果重抽样，不在 bootstrap 内重跑策略。
- **参考账本范围：**使用当前价格核算及线性费用，没有交易所订单撮合、已验证成交、排队、融资或内生市场冲击模型。

### 代码模块与真实职责

下表所列代码位于 [`research/kdd2027/`](research/kdd2027/)。

| 模块 | 实际实现 | 与参考路径的关系 |
| --- | --- | --- |
| [`reference_replay.py`](research/kdd2027/reference_replay.py)、[`recorded_replay.py`](research/kdd2027/recorded_replay.py)、[`paired_inference.py`](research/kdd2027/paired_inference.py) | 连续 session 状态核算、可比较账本记录、配对日期块分析 | 上图所示的可组合参考路径，核心逻辑只使用 Python 标准库 |
| [`financial_empirical.py`](research/kdd2027/financial_empirical.py) | 匹配快照预测器训练与评价，向量化现金核算、滞后价差费用和独立配对分析 | 仅将不含价差的费用核算部分与标量参考账本核对；完整实证核算另行实现 |
| [`cloud_empirical.py`](research/kdd2027/cloud_empirical.py)、[`cloud_transfer.py`](research/kdd2027/cloud_transfer.py) | 容量决策仿真及额外机器上的冻结模型评价 | 独立容量状态模拟器，与金融脚本共享文件和哈希辅助函数 |
| [`retail_empirical.py`](research/kdd2027/retail_empirical.py) | 2011 年观测销量库存情景 | 独立库存模拟器，共享文件辅助函数，不复用金融账本 |
| [`minimal_mechanism/`](research/kdd2027/minimal_mechanism/README.md)、[`finite_mdp.py`](research/kdd2027/finite_mdp.py) | 有限任务策略拟合、精确价值、统计与选型检查，以及独立的精确 MDP 参照 | 各自定义状态转移和奖励的受控合成任务 |
| [`prospective_20261103/dependence.py`](research/kdd2027/prospective_20261103/dependence.py) | 生成持续性路径，以精确有限时域真值检查区间覆盖率 | 独立的评价器校准实验 |
| [`prospective_20261103/retail_replication.py`](research/kdd2027/prospective_20261103/retail_replication.py) | 冻结协议、开发预测器与映射、锁定选型、评估 2010 年窗口 | 独立整数库存实现，明确一天交货及终点处理规则 |
| [`prospective_20261103/profile_pipeline.py`](research/kdd2027/prospective_20261103/profile_pipeline.py) | 测量真实模型推理、核算、bootstrap、输出和进程开销 | 独立合成管线，进程并行处理互相独立的实体 |

参考记录器跨日不重置仓位；匹配金融实验则在各评估日结束时平仓。领域实验的状态边界各自定义，不能把这些差别省略成“统一回测”。

`prospective_20261103` 是规划阶段留下的目录名，其中三个实验**已经于 2026-11-03 完成**，不是待执行实验。

### 技术栈与目录

已验证环境为 Linux 上的 **Python 3.10、NumPy、pandas、SciPy、scikit-learn、LightGBM 和 CPU PyTorch**。`openpyxl` 读取零售工作簿，`psutil` 采样资源占用，Matplotlib 输出数值图的 PDF/SVG，LaTeX 构建论文。直接依赖版本见 [requirements](research/kdd2027/requirements.txt)。

协议、选型锁定和汇总使用 JSON，表格使用 CSV，数值路径使用 NPZ。源码与结果使用哈希记录来源，冻结源码保留原始字节以维持实验校验有效。运行基准和绘制统计图不依赖模型 API。

| 目录 | 职责与现状 |
| --- | --- |
| [`research/kdd2027/`](research/kdd2027/README.md) | 当前支持运行的研究代码、测试、冻结协议和小型历史结果汇总 |
| [`evidence/completed_20261103/`](evidence/completed_20261103/README.md) | 11 月冻结结果与审计；`PUBLIC_MANIFEST.json` 列出 310 个交付文件 |
| [`paper/`](paper/README.md) | 最新 23 页工作预印本、LaTeX、图表与历史附属证据 |
| [`release_validation/`](release_validation/README.md) | 编译、测试、完整性与审阅记录，同时保存已知失败 |
| [`src/`](src/)、[`configs/`](configs/)、[`scripts/`](scripts/)、[`tests/`](tests/) | 早期实现与工具；部分历史命令依赖未能恢复的 `peg_bench` 包 |
| [`artifact_snapshot/`](artifact_snapshot/)、[`paper_tables/`](paper_tables/)、[`review_bundle/`](review_bundle/) | 历史代理评分证据及审计，与新的现金、库存账本区分 |
| [`docs/`](docs/) | 早期研究的 GitHub Pages 展示页；最新论文以 `paper/main.pdf` 为准 |

### 如何运行

在 Linux 上从新克隆开始，使用已验证的 Python 3.10 环境和研究依赖文件：

```bash
git clone https://github.com/computational-decision-lab/peg-bench.git
cd peg-bench
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r research/kdd2027/requirements.txt
python -m pip check
make test-research
make check-evidence
```

74 项研究测试使用合成输入，不需要商业行情或下载数据集。仅用 Python 标准库即可运行一个从账本到配对分析的完整示例：

```bash
# 输出路径必须尚不存在；再次运行请换一个新目录。
python -S research/kdd2027/run_software_demo.py --output-dir /tmp/peg-demo-new
```

示例生成 session 账本、比较方案、配对结果和清单。它是软件检查，不是新增实证结果。安装 TeX Live 与 `latexmk` 后，执行 `make paper` 可重建论文。

完整实验按 [各领域说明](research/kdd2027/README.md)、[有限任务流程](research/kdd2027/minimal_mechanism/README.md) 和 [11 月扩展流程](research/kdd2027/prospective_20261103/README.md) 运行。零售需要官方 UCI 输入，云计算需要来源轨迹，金融需要授权且格式匹配的快照。使用新输出目录，不覆盖冻结证据。公开包省略了六个较大的合成性能测试输入，它们可由记录的种子重新生成。

## R — Result：实际完成情况与研究结果

以下每行是独立研究，其指标、时间窗口和重抽样单位不能互换。数值来源见 [论文](paper/main.pdf)、[历史任务汇总](research/kdd2027/experiments/) 和 [11 月证据](evidence/completed_20261103/)。

| 已完成研究 | 实际发现 | 结论边界 |
| --- | --- | --- |
| 匹配金融实验，4 个测试日 | 5 秒跨度、验证集选定的 combined 映射、3 bps 加滞后价差下，VQ64−LightGBM 平均每日现金差 **+66.7 USDT**；一天块的逐项 95% 区间 **[−83.7, 245.5]** | 区间跨零，平均现金结果仍为负；快照构造与事件可用时刻未验证 |
| 2011 年零售窗口 | LightGBM 模拟成本比 Ridge 低 **2.57%**，配对日期块区间不跨零 | 单一观测销量情景中的探索性比较，不是因果商业节约 |
| 云容量仿真 | 模型相对表现随两个测试日期发生反转 | 对日期敏感的仿真证据，不是已验证的生产成本节约 |
| 独立 episode 有限任务 | 16、64、256 个 episode 的名义 95% 区间覆盖率为 **92.0%、94.2%、94.2%**，主成本下选型增益为零 | 16 episode 存在欠覆盖；较大样本估计在 Monte Carlo 不确定性内与 95% 相容，不构成保证 |
| 依赖路径校准 | 持续性 **0.98**、256 天时，一天/四天块的零差异覆盖率为 **47.6% / 77.0%** | 固定短块在该受控过程中失效，不能据此认定真实数据覆盖率 |
| 2010 年冻结零售评价 | 选定映射后的 LightGBM 成本比 Ridge 低 **3.90%**；MSE 与效用规则都选 LightGBM，选型增益为**零** | 与 2011 年来自同一商家，不是跨业务验证，也不是新增排名反转 |
| 完整管线性能测量 | **14 个配置 × 3 次重复 = 42 次运行**；百万事件 **1.180–3.770 秒**，最大采样进程树 RSS **532.2 MiB** | 两个八特征小型 Ridge 预测器，缓存与主机负载未控制，不代表真实市场吞吐或一般并行加速 |

**2026-12-04 发布验证记录：**

- **74 项研究测试通过：**参考核算与推断 29 项、实证核算 8 项、有限任务评价 11 项、机制训练 6 项、11 月扩展 20 项；依赖检查通过。
- **22 项网站检查通过。**历史根测试为 **16 项通过、2 项导入错误**。`make test` 仍会遇到这些错误；当前研究入口为 `make test-research`。
- **310 个冻结证据文件、65 个复制的源码/协议/汇总文件**通过哈希检查。论文源码包已独立编译，提取的正文与交付 PDF 一致；没有越界文本、overfull 或未解析引用，仍有 4 条 underfull 排版警告。
- Claude Opus 对所提供的文稿和结果进行审阅，未发现确定的阻塞性数值或科学范围问题。这不等于执行了实验或保证论文录用，详见 [审阅记录及限定说明](release_validation/opus_review.md)。

## T — Takeaways：现阶段判断与下一步

已实现的评价器能让比较过程可审计，但正确核算本身不能保证推断校准，也不能保证模型选择产生增益。欠覆盖与零选择增益是保留在论文中的研究发现。

| 方面 | 当前状态 | 下一项具体工作 |
| --- | --- | --- |
| 参考账本、配对推断、合成验证 | 已实现并测试 | 扩展时明确任务语义并补对应检查 |
| 统一软件架构 | 可组合参考路径加多个独立任务程序 | 公共任务接口属于后续重构，当前尚未实现 |
| 历史预处理包 | 缺少 `peg_bench.data.window_index`、`panel_builder`，其他历史命令也引用缺失模块 | 恢复原始源码，或另行实现与验证；不能仅凭测试通过声称复现历史实现 |
| 金融完整重建 | 匹配预测、完整配置及原始事件时序材料不齐 | 获取权威输入和时序来源后，再判断是否能完整回放及排除泄漏 |
| 统计与推广证据 | 已记录短块欠覆盖与同商家限制 | 冻结新的区间方法实验，并评估未查看时期或其他商家 |
| 论文 | 可构建的工作预印本 | 按具体投稿目标调整模板、篇幅及匿名要求 |

缺失历史源码的排查见 [导入问题记录](release_validation/legacy_import_diagnosis.json)。归档的 [`reproduce_tables.py`](artifact_snapshot/scripts/reproduce_tables.py) 仅输出带原机器路径的来源映射，不会重新生成表格。历史汇总支持检查，不支持完整评分路径重放；边界见 [发布范围](RELEASE_SCOPE.md)。

代码采用 [MIT 许可](LICENSE)。外部数据遵守各自条款，UCI 零售衍生数据保留 [CC BY 4.0 来源说明](evidence/completed_20261103/README.md)。公开包不含商业原始行情及由其重建的完整 L2 张量。[Hugging Face 证据镜像](https://huggingface.co/datasets/colin-wang-research/peg-bench) 下载需批准并登录，运行合成示例不需要它。

[早期研究展示页](https://computational-decision-lab.github.io/peg-bench/) · [当前论文源码](paper/README.md) · [完整验证报告](release_validation/README.md)
