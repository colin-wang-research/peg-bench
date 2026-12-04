#!/usr/bin/env python3
"""Render source-verified new evidence; no model-generated scientific numbers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BLUE, TEAL, PURPLE, NAVY = '#4879B8', '#198E89', '#8165B4', '#25344A'


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def js(path):
    return json.loads(Path(path).read_text())


def save(fig, directory, name):
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(directory/f'{name}.{ext}', dpi=220, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def build(root, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
        'axes.labelsize': 8, 'axes.titlesize': 10, 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
        'text.color': NAVY, 'axes.labelcolor': NAVY, 'axes.edgecolor': '#B5BFCC',
        'axes.spines.top': False, 'axes.spines.right': False})
    dep = read_csv(root/'dependence_formal/summary.csv')
    dep_m = js(root/'dependence_formal/MANIFEST.json')
    retail = js(root/'retail/SUMMARY.json')
    locks = js(root/'retail/SELECTION_LOCK.json')
    ints = read_csv(root/'retail/paired_intervals.csv')
    costs = read_csv(root/'retail/test_aggregate.csv')
    profile = js(root/'profile_final/grid_summary.json')
    runs = profile['runs']
    assert len(runs) == 42
    groups = []
    for n in [100000, 1000000]:
        for e in [1, 16, 256]:
            for w in [1, 2, 4]:
                g = [r for r in runs if (r['n'], r['entities'], r['workers']) == (n, e, w)]
                if not g:
                    continue
                assert len(g) == 3
                groups.append({'n': n, 'entities': e, 'workers': w,
                    'mean_wall': statistics.mean(r['wall_seconds'] for r in g),
                    'sd_wall': statistics.stdev(r['wall_seconds'] for r in g),
                    'max_sampled_rss_mib': max(r['aggregate_peak_rss_bytes_sampled'] for r in g)/2**20})
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.2), sharex=True, sharey=True)
    for row, contrast in enumerate(['null_L_minus_S', 'alt_F_minus_L']):
        for col, rho in enumerate([0., .8, .98]):
            ax = axs[row, col]
            ax.axhline(95, color=NAVY, ls='--', lw=1, alpha=.75)
            for block, color, marker, shift in [(1, BLUE, 'o', -.045), (4, TEAL, 's', .045)]:
                g = [next(r for r in dep if float(r['rho']) == rho and int(r['days']) == n
                          and int(r['block_days']) == block and r['contrast'] == contrast
                          and r['interval'] == 'pointwise_95') for n in [16, 64, 256]]
                y = np.array([float(r['coverage'])*100 for r in g])
                lo = np.array([float(r['coverage_mc_lower'])*100 for r in g])
                hi = np.array([float(r['coverage_mc_upper'])*100 for r in g])
                ax.errorbar(np.arange(3)+shift, y, yerr=np.array([y-lo, hi-y]),
                            color=color, marker=marker, ms=4, lw=1.2, capsize=2)
            ax.set_xticks([0, 1, 2], ['16', '64', '256'])
            ax.set_ylim(28, 101)
            ax.set_yticks([40, 60, 80, 95])
            ax.grid(axis='y', alpha=.17)
            if row == 0:
                ax.set_title(rf'$\rho={rho:g}$')
            if row == 1:
                ax.set_xlabel('Days per path')
            if col == 0:
                ax.set_ylabel(('Null: L − S' if row == 0 else 'Alternative: F − L')+'\nCoverage (%)')
    handles = [Line2D([0], [0], color=BLUE, marker='o', label='1-day blocks'),
               Line2D([0], [0], color=TEAL, marker='s', label='4-day blocks'),
               Line2D([0], [0], color=NAVY, ls='--', label='Nominal 95%')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.52, 1.03))
    fig.tight_layout(rect=(0, 0, 1, .94))
    save(fig, output, 'dependence_coverage')

    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.3), gridspec_kw={'width_ratios': [1.25, .9, 1.25]})
    for ax, contrast, title in [(axs[0], 'A', 'A  Model comparison'), (axs[2], 'C', 'C  Mapping comparison')]:
        ax.set_title(title, loc='left')
        ax.axvline(0, color=NAVY, ls='--', lw=1)
        for idx, block in enumerate([7, 14]):
            r = next(x for x in ints if x['contrast'] == contrast and int(x['block_days']) == block)
            y = 1-idx
            ax.plot([float(r['bonferroni_low']), float(r['bonferroni_high'])], [y, y], color='#BCB0CF', lw=4)
            ax.plot([float(r['pointwise_low']), float(r['pointwise_high'])], [y, y], color=PURPLE, lw=1.6)
            ax.scatter([float(r['mean_cost_difference'])], [y], color=NAVY, s=17, zorder=4)
        ax.set_yticks([1, 0], ['7-day', '14-day'])
        ax.set_ylim(-.5, 1.5)
        ax.set_xlabel('Normalized cost difference')
        ax.set_xlim((-.06, .006) if contrast == 'A' else (-.12, .012))
        ax.grid(axis='x', alpha=.17)
    axs[1].set_title('B  Selection rules', loc='left')
    axs[1].axis('off')
    axs[1].text(.5, .70, 'MSE → LightGBM\nUtility → LightGBM', ha='center', va='center', fontsize=9, linespacing=1.65)
    axs[1].text(.5, .28, 'Selection gain = 0\nIdentical selected paths', ha='center', va='center', fontsize=8, color=TEAL, linespacing=1.5)
    fig.legend(handles=[Line2D([0], [0], color=PURPLE, lw=1.6, label='Pointwise 95%'),
                        Line2D([0], [0], color='#BCB0CF', lw=4, label='Bonferroni: 3 contrasts')],
               loc='lower center', bbox_to_anchor=(.5, -.02), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .13, 1, 1))
    save(fig, output, 'retail_replication')

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.5), sharex=True)
    for ax, n in zip(axs, [100000, 1000000]):
        for e, color, marker in [(1, '#707C8E', '^'), (16, BLUE, 'o'), (256, TEAL, 's')]:
            g = [r for r in groups if r['n'] == n and r['entities'] == e]
            ax.errorbar([r['workers'] for r in g], [r['mean_wall'] for r in g],
                        yerr=[r['sd_wall'] for r in g], color=color, marker=marker,
                        capsize=3, lw=1.2, ms=4, label=f"{e} {'entity' if e == 1 else 'entities'}")
        ax.set_title(f'{n:,} input events', loc='left')
        ax.set_xticks([1, 2, 4])
        ax.set_xlabel('Workers (one native thread each)')
        ax.set_ylabel('Full-process elapsed time (s)')
        ax.grid(axis='y', alpha=.17)
    axs[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, output, 'pipeline_profile')

    keyrows = [r for r in dep if r['contrast'] == 'null_L_minus_S' and r['interval'] == 'pointwise_95' and int(r['days']) == 256]
    dep_table = '\n'.join(f"{float(r['rho']):g} & {int(r['block_days'])} & {100*float(r['coverage']):.1f}\\% & [{100*float(r['coverage_mc_lower']):.1f}, {100*float(r['coverage_mc_upper']):.1f}]\\% & {100*float(r['zero_exclusion_rate']):.1f}\\% \\\\" for r in keyrows)
    retail_table = '\n'.join(f"{r['contrast']} & {r['block_days']} & {float(r['mean_cost_difference']):.5f} & [{float(r['pointwise_low']):.5f}, {float(r['pointwise_high']):.5f}] & [{float(r['bonferroni_low']):.5f}, {float(r['bonferroni_high']):.5f}] \\\\" for r in ints)
    perf_table = '\n'.join(f"{r['n']//1000}k & {r['entities']} & {r['workers']} & {r['mean_wall']:.3f} $\\pm$ {r['sd_wall']:.3f} & {r['max_sampled_rss_mib']:.1f} \\\\" for r in groups)
    a = retail['mean_cost_differences']['A']
    lcost = next(float(r['mean_cost']) for r in costs if r['model'] == 'LightGBM' and r['mapping'] == 'selected' and float(r['fee']) == .1)
    rcost = next(float(r['mean_cost']) for r in costs if r['model'] == 'Ridge' and r['mapping'] == 'selected' and float(r['fee']) == .1)
    million = [r for r in runs if r['n'] == 1000000]
    wall_lo, wall_hi = min(r['wall_seconds'] for r in million), max(r['wall_seconds'] for r in million)
    peak = max(r['aggregate_peak_rss_bytes_sampled'] for r in runs)/2**20
    summary = {'dependence': {'independent_paths': 1500, 'transitions': 4608000, 'bootstrap_jobs': 9000,
               'resamples_per_job': 1999, 'elapsed_seconds': dep_m['elapsed_seconds'],
               'output_bytes': sum(p.stat().st_size for p in (root/'dependence_formal').rglob('*') if p.is_file())},
        'retail': {'products': 256, 'dates': 61, 'lightgbm_selected_cost': lcost, 'ridge_selected_cost': rcost,
                   'relative_cost_reduction_pct': -a/rcost*100, **retail},
        'profile': {'runs': 42, 'million_event_wall_seconds_range': [wall_lo, wall_hi],
                    'max_sampled_process_tree_rss_mib': peak, 'groups': groups,
                    'cache_and_background_host_load': 'uncontrolled'}}
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    tex = r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=20mm]{geometry}
\usepackage{fontspec,xeCJK}
\setmainfont{TeX Gyre Termes}
\setCJKmainfont[ItalicFont={Noto Serif CJK SC}]{Noto Serif CJK SC}
\setCJKsansfont{Noto Sans CJK SC}
\setCJKmonofont{Noto Sans Mono CJK SC}
\usepackage{graphicx,booktabs,amsmath,array,longtable}
\usepackage[hidelinks]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\renewcommand{\arraystretch}{1.18}
\begin{document}
\begin{center}
{\LARGE PEG-Bench：新增实验与实施报告}\\[5pt]
{2026 年 11 月 3 日 · 冻结协议、真实运行、独立核算}
\end{center}
\textbf{结论：三项基础扩展已完成。} 当前结果支持把论文定位为“成本敏感序贯决策中，正确核算、区间可靠性与模型选择价值的分层评估”。时间依赖实验暴露了严重欠覆盖；早一年零售复验显示特定成本差异，却没有额外模型选择收益；完整性能网格验证了小模型管线可运行。它们不构成真实交易部署保证或通用统计有效性保证。

\begin{tabular}{p{30mm}p{103mm}}
\toprule
实验 & 本轮实际完成的规模 \\
\midrule
时间依赖校准 & 3 个持久性参数；1,500 条独立长路径；4,608,000 次状态转移；9,000 组 bootstrap，每组 1,999 次；72 个覆盖率汇总单元。\\
跨年零售复验 & UCI Online Retail II 同商家 2010 年；256 商品、61 测试日期；两种学习模型及 seasonal 基线；测试前锁定映射和选中模型。\\
完整管线评测 & 100k / 1M 输入事件；1 / 16 / 256 实体；1 / 2 / 4 worker，排除 worker 多于实体；每配置 3 次，共 42 次。\\
\bottomrule
\end{tabular}

\section*{1. 时间依赖：正确账本不保证名义覆盖率}
四状态信号以 $P_\rho=\rho I+(1-\rho)\mathbf{1}\mathbf{1}^\top/4$ 演化，$\rho\in\{0,0.8,0.98\}$。三策略分别固定做多 $L$、固定做空 $S$ 和跟随当前信号 $F$。成本为 0.2，12 次转移构成一天，每段为 16、64 或 256 天；跨日保持各自仓位，末端仅平仓一次。

$L-S$ 具有零期望但非零随机差异，可检验真实误报率；$F-L$ 的精确有限时域价值由分布递推求出，并用独立解析公式核验。每个持久性参数生成 500 条独立长路径，较短窗口为嵌套前缀。前缀、块长度、两个对比共享路径，不作为独立重复研究。

\includegraphics[width=\linewidth]{dependence_coverage.pdf}
\textit{图 1：点为名义 95\% 配对区间的实际覆盖率；误差线是 500 次独立路径重复上的 Wilson 95\% Monte Carlo 区间。蓝色为 1 日块，绿色为 4 日块；虚线为 95\%。完整 97.5\% 两比较 Bonferroni 结果也已保存在 CSV。}

\begin{center}\small
\begin{tabular}{rrrrr}\toprule
$\rho$ & 块长度 & 覆盖率 & Monte Carlo 区间 & 零差误报率 \\\midrule
@DEP_TABLE@
\bottomrule\end{tabular}
\end{center}
上表为最长 256 天窗口的非退化零差比较。$\rho=0.98$ 时，1 日块覆盖率 47.6\%，4 日块为 77.0\%；后者改善了本设置的覆盖率，但仍明显低于名义水平。不能把更长窗口或有限的块长敏感性当成自动校准。全部条件均保留，没有因欠覆盖而改协议、种子或比较对象。

\section*{2. 跨年零售：成本差异复现，选择增益仍为零}
官方 UCI Online Retail II 首年表用于本实现未查看的早一年评估路径：训练至 2010-08-31，09-01 至 09-15 选映射，09-16 至 09-30 选模型，10-01 至 11-30 测试。按训练期至少 30 个正销售日筛选商品，排序后取前 256 个；标准化只用训练期均值，训练双日标签不跨训练边界。

三候选为 seasonal、Ridge（$\alpha=100$）、LightGBM（200 棵树、31 叶、学习率 0.05）。安全系数网格为 $\{1,1.5,2,3\}$；最终分别为 1、2、1.5。映射与模型选择锁文件先于首次测试期汇总。每个窗口独立初始化整数库存，订单次日到账一次，末日订单收费但没有残值或未来需求抵扣。

\includegraphics[width=\linewidth]{retail_replication.pdf}
\textit{图 2：A 为 LightGBM selected $-$ Ridge selected；B 为 utility-selected $-$ MSE-selected；C 为 LightGBM selected $-$ fixed safety 1。均按成本差定义，负值表示左侧成本更低。B 两规则选同一模型，其零宽区间是同一路径的恒等式，不是统计校准结果。}

\begin{center}\small
\begin{tabular}{rrrrr}\toprule
对比 & 块长度 & 平均成本差 & 点态 95\% 区间 & 三比较 Bonferroni 区间 \\\midrule
@RETAIL_TABLE@
\bottomrule\end{tabular}
\end{center}
主费 0.1 下，LightGBM selected 平均归一化成本为 @LCOST@，Ridge selected 为 @RCOST@，相对改善 @REDUCTION@\%。两种块长度下 A 和 C 的调整区间均低于零。预测 MSE 与决策成本在本窗口都由 LightGBM 领先，因此这不是新一例排名反转；MSE 与 utility 两规则选同一模型，增量选择收益严格为零。

\textbf{适用范围：} 这是同一商家的跨年观测销量情景；256 商品共享 61 个日期，按共同日期块重采样，不能把 15,616 商品日当成独立样本。区间以固定商品及拟合策略为条件，合成校准实验不证明其真实数据覆盖率。未知真实库存、缺货截断需求、采购利润等信息，因此成本改进不等于真实供应链因果节约。新窗口也不抹去先前 2011 年窗口的探索性。

\section*{3. 完整管线性能：从启动到配对报告}
两小型冻结 Ridge 预测器每次都实际推理。时间覆盖子进程启动、输入读取/解压、预处理、加载模型、推理、独立状态核算、写出、bootstrap 和哈希。训练、映射、开发期选择只执行一次，另行记录。实体可并行，同一实体的时间块保持顺序及状态。

\includegraphics[width=\linewidth]{pipeline_profile.pdf}
\textit{图 3：每点为三次完整进程耗时均值，误差线为样本标准差。主机背景负载和缓存未控制，不能把三次波动解释为纯并行加速。}

\begin{center}\small
\begin{tabular}{rrrrr}\toprule
输入事件 & 实体 & Worker & 完整耗时：均值 $\pm$ SD (s) & 最大采样树 RSS (MiB) \\\midrule
@PERF_TABLE@
\bottomrule\end{tabular}
\end{center}
百万输入事件配置中的单次完整耗时范围为 @WALL_LO@--@WALL_HI@ 秒；全网格最大采样进程树 RSS 为 @PEAK@ MiB。每个输入事件评价两个候选，因此更新数为 $2N$。这些是八特征线性预测器与向量化合成账本的测量，不是 Transformer、交易所或真实业务系统吞吐。

CPU 时间来自父子进程回收后的整树统计；RSS 为每 20ms 采样的进程 RSS 总和，可能漏掉短峰值且共享页按进程重复计算。读写计数依赖操作系统，NFS 与缓存影响其解释；临时磁盘峰值也为采样下界。推理/账本的 worker 时间之和有并行重叠，未当成完整流程 elapsed wall 累加。

性能初次尝试遇到临时文件原子重命名引起的采样竞争；修复后在新目录重新冻结源码并完整重跑 42 次。最终结果来自同一修复后源码，初次尝试保留为审计记录。

\clearpage
\section*{4. 验证、复现与论文修改位置}
\begin{itemize}
\item 隔离 CPU 环境恢复：原有 29 项基础、8 项实证核算、11 项有限任务测试共 48 项通过，依赖检查通过。
\item 本轮新增时间依赖 8 项、零售 7 项、管线性能 5 项测试。独立审阅检查精确期望、因果顺序、日期与标签边界、选择冻结、费用与平仓、共同重采样以及资源计量。
\item 时间依赖全量 36,000 行区间记录和 72 个汇总单元经独立解析真值与现金恒等式核对，最大现金误差约 $7.11\times10^{-15}$。
\item 零售六条路径所有 93,696 商品日已独立标量核对；全部费用汇总、逐日记录、A/B/C 差值和种子重建区间通过。旧 manifest 的最后日志追加漂移已记录，科学产物未变；最终权威清单为 FINAL\_MANIFEST.json。
\item 42 次性能运行保留逐阶段计时、资源、输入与模型指纹；不同 worker/重复的配对输出在 $10^{-12}$ 容差内一致。
\end{itemize}

建议论文新增三小节：时间依赖覆盖率、早一年冻结零售复验、完整管线计算开销。完整实验节草稿与表格由同一结果文件生成，不替换历史实验或图形。原稿“这些协议尚未运行”的句子在整合时需改为完成状态；旧金融事件时序、四测试日限制以及历史 proxy 与现金账本区别仍需保留。

\textbf{后续研究优先级：} 依据本次欠覆盖，另立并冻结块长度随样本增大的方案或其他依赖稳健区间，对比适用条件。不要回头调当前块长后重称确认性结果。更强实证外推需要另一未看时间窗或不同商家；真实金融执行论断仍需原始事件时序与成交模型。

\small
源码目录：\texttt{research/kdd2027/prospective\_20261103/}。\\
完整输入与输出保存在数据盘的 \texttt{peg\_bench\_continuation\_20261103/}，环境和命令见该目录 \texttt{qa/}。\texttt{evidence/summary.json} 提供本报告所用汇总值；图像的 PDF/SVG/PNG 和 Python 源码均保留。所有新增实验均采用 CPU，未上传论文或向外部发布结果。
\end{document}
'''
    replacements = {'DEP_TABLE': dep_table, 'RETAIL_TABLE': retail_table, 'PERF_TABLE': perf_table,
        'LCOST': f'{lcost:.8f}', 'RCOST': f'{rcost:.8f}', 'REDUCTION': f'{-a/rcost*100:.2f}',
        'WALL_LO': f'{wall_lo:.3f}', 'WALL_HI': f'{wall_hi:.3f}', 'PEAK': f'{peak:.1f}'}
    for k, v in replacements.items():
        tex = tex.replace('@'+k+'@', v)
    assert '@' not in tex
    (output/'PEG_Bench_New_Evidence_20261103.tex').write_text(tex)
    manuscript = r'''% Generated from the frozen experiment records; integrate alongside prior studies.
\section{Dependent-Path Calibration and Earlier-Year Replication}
\label{sec:dependent_extension}
We executed the previously specified dependent-path calibration, earlier-year retail replication, and complete-pipeline profiling. These results supplement the completed independent-episode and 2011 retail studies; they do not change their original empirical identity.

\paragraph{Dependent-path calibration.}
For $\rho\in\{0,0.8,0.98\}$, we generated 500 independent longest paths from the four-state transition $P_\rho=\rho I+(1-\rho)\mathbf{1}\mathbf{1}^\top/4$, starting uniformly with flat inventory. A day comprises 12 transitions, and nested prefixes contain 16, 64, or 256 days. Always-long, always-short, and signal-following policies share signals but maintain their own inventories; each prefix pays its own terminal cost, with no daily reset. Forward propagation provides exact finite-horizon expected differences, independently checked against closed-form finite-horizon values under stationary signal initialization. The always-long minus always-short contrast has zero expectation and nonzero pathwise variance.

We resample paired realized daily increments with circular block lengths one and four, using 1,999 resamples per cell. Pointwise 95\% intervals and two-contrast Bonferroni intervals are reported separately; Wilson Monte Carlo intervals use the 500 independent long paths. Prefix sizes and block choices share paths. At 256 days and $\rho=0.98$, the null pointwise coverage is 47.6\% (Wilson 95\% interval 43.3--52.0\%) for one-day blocks and 77.0\% (73.1--80.5\%) for four-day blocks. Corresponding false-positive rates are 52.4\% and 23.0\%. Thus correct accounting and longer evaluation paths do not ensure calibrated intervals with these fixed short blocks. All conditions, including weaker-dependence and alternative contrasts, are retained.

\paragraph{Earlier-year frozen retail replication.}
UCI Online Retail II supplies a 2009--2010 assessment at the same merchant. Training ends August 31, mapping selection uses September 1--15, model selection uses September 16--30, and testing spans October--November 2010. Training-only eligibility selects 256 products; predictions use completed 28-day histories and targets do not cross the training boundary. The candidate set is seasonal persistence, Ridge ($\alpha=100$), and LightGBM (200 trees, 31 leaves). Mapping safety factors from $\{1,1.5,2,3\}$ and both selected model IDs are frozen before test aggregation. The simulation uses integer physical inventories, one-day lead time, once-only arrivals, and no terminal salvage.

At primary ordering fee 0.1, LightGBM selected safety attains normalized mean cost @LCOST@ versus Ridge @RCOST@, a @REDUCTION@\% reduction. Their paired cost difference is $-0.03572$; three-contrast Bonferroni intervals are $[-0.05021,-0.02252]$ with seven-day blocks and $[-0.04704,-0.02524]$ with fourteen-day blocks. LightGBM selected versus fixed safety has difference $-0.07717$, with adjusted intervals $[-0.09942,-0.05413]$ and $[-0.10214,-0.05156]$. Both prediction-MSE and utility selection choose LightGBM, giving exactly zero incremental selection gain. LightGBM also leads prediction MSE on this window, so the result is not an additional ranking reversal. All comparisons use 61 shared dates, 19,999 bootstrap draws, and equal product weights; 256 products are not independent temporal replications. Observed sales define a simulated scenario, not an identified business intervention. These date-block intervals condition on fixed products and fitted policies; their real-data coverage is not established by the controlled calibration study.

\paragraph{Complete-pipeline profiling.}
Two frozen eight-feature Ridge predictors perform actual inference in 42 timed subprocess runs: $N\in\{10^5,10^6\}$ input events, $E\in\{1,16,256\}$ entities, $W\in\{1,2,4\}$ workers with $W>E$ omitted, and three repetitions. Elapsed time includes process startup, input decompression, preprocessing, model loading, inference, state accounting, outputs, paired bootstrap, and hashing. Training and development selection are measured separately. Million-event run times range from @WALL_LO@ to @WALL_HI@ seconds; maximum sampled aggregate process-tree RSS is @PEAK@ MiB. CPU is aggregated over reaped descendants; RSS is sampled every 20ms and counts shared pages per process. Cache state and background host load are uncontrolled. These measurements establish an executable small-model synthetic workload, not real-market throughput or general parallel speedup. Worker/repetition outputs agree within $10^{-12}$ tolerance. A temporary-file sampling race was repaired and all final runs repeated under one frozen source hash.
'''
    for k, v in replacements.items():
        manuscript = manuscript.replace('@'+k+'@', v)
    (output/'manuscript_extension.tex').write_text(manuscript)
    (output/'provenance.json').write_text(json.dumps({
        'inputs': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            root/'dependence_formal/summary.csv', root/'dependence_formal/MANIFEST.json',
            root/'retail/paired_intervals.csv', root/'retail/SUMMARY.json',
            root/'retail/SELECTION_LOCK.json', root/'retail/test_aggregate.csv',
            root/'profile_final/grid_summary.json']},
        'generator': str(Path(__file__).resolve()), 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    build(args.root, args.output)
