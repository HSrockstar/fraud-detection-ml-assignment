"""把选做实验的真实指标加入课程实验报告。"""

import json

from .common import ROOT, plot_setup


def append_blocks(blocks, result, first_section, figure_number):
    oof = result["oof"]

    def heading(text):
        blocks.append({"type": "heading", "level": 3, "text": text})

    def para(text):
        blocks.append({"type": "paragraph", "text": text})

    heading(f"2.6.{first_section}  从零实现逻辑回归")
    para("我们用 NumPy 实现 Sigmoid、负对数似然、梯度和 Hessian，求解牛顿方向后用回溯线搜索更新参数。目标函数为平均二元交叉熵加权重平方和除以 2Cn，其中 C=1，n 为训练样本数，截距不参与惩罚。手写版和 sklearn 的 L-BFGS 版共用折内预处理和开发集三折，使用相同的目标函数。")
    blocks.append({"type": "equation", "text": "J(w,b) = −Σᵢ[yᵢ ln pᵢ + (1−yᵢ) ln(1−pᵢ)] / n + ‖w‖² / (2Cn)"})
    para("将截距列并入设计矩阵 X，记 θ=(wᵀ,b)ᵀ，D 为截距位置取 0、其余对角元素均为 1 的对角矩阵，则梯度和 Hessian 为：")
    blocks.append({"type": "equation", "text": "g = Xᵀ(p−y)/n + Dθ/(Cn)"})
    blocks.append({"type": "equation", "text": "H = Xᵀdiag[pᵢ(1−pᵢ)]X/n + D/(Cn)"})
    para("每次求解 HΔ=g，再按 θ←θ−ηΔ 更新参数；回溯线搜索逐步减小 η，直到目标函数下降。通过求解线性方程得到更新方向，避免显式计算矩阵的逆。")
    rows = []
    for name, label in [("scratch", "NumPy 牛顿法"), ("sklearn", "sklearn L-BFGS")]:
        elapsed = sum(fold[f"{name}_fit_seconds"] for fold in result["folds"])
        rows.append([
            label, f"{oof[name]['roc_auc']:.6f}", f"{oof[name]['average_precision']:.6f}",
            f"{oof[name]['log_loss']:.6f}", f"{elapsed:.2f}",
        ])
    blocks.append({"type": "table", "headers": ["算法", "OOF AUC", "OOF AP", "对数损失", "拟合 秒"],
                   "rows": rows, "keep_together": True})
    max_diff = max(fold["max_absolute_probability_difference"] for fold in result["folds"])
    iterations = [fold["scratch_iterations"] for fold in result["folds"]]
    scratch_steps = "、".join(map(str, iterations))
    skl_steps = "、".join(str(fold["sklearn_iterations"]) for fold in result["folds"])
    para(f"两种实现的折外概率平均绝对差为 {result['mean_absolute_probability_difference']:.2e}，最大差为 {max_diff:.2e}。手写版各折迭代 {scratch_steps} 次，库版本为 {skl_steps} 次。牛顿法每步构造并求解 Hessian，迭代次数和单步成本均与 L-BFGS 不同，表中耗时为三折拟合之和。")
    heading(f"2.6.{first_section + 1}  样本量与输入扰动的鲁棒性")
    para("对逻辑回归和 XGBoost 做单因素对照。样本量实验从每折训练数据分层构建 10%、25%、50%、100% 的嵌套子集，两种模型在相同子集重新拟合，在完整、干净的验证折评估。扰动实验固定全样本训练的模型，用相同随机数扰动验证折的六列连续特征。噪声标准差相当于当折训练 IQR 的 0.10、0.25、0.50 倍。异常值实验随机选取 1%、5%、10% 的验证样本，每行将一个随机连续特征替换为当折训练 Q3 加 10 倍 IQR。")
    size_10 = [oof[f"size_0.10_{model}"]["roc_auc"] for model in ("logistic", "xgb")]
    clean = [oof[f"size_1.00_{model}"] for model in ("logistic", "xgb")]
    noise = [oof[f"noise_0.50_{model}"] for model in ("logistic", "xgb")]
    outliers = [oof[f"outliers_0.10_{model}"] for model in ("logistic", "xgb")]
    auc_drop = [(base["roc_auc"] - noisy["roc_auc"], base["roc_auc"] - extreme["roc_auc"])
                for base, noisy, extreme in zip(clean, noise, outliers)]
    para(f"样本量从 10% 增至 100% 时，逻辑回归的 OOF AUC 从 {size_10[0]:.4f} 变为 {clean[0]['roc_auc']:.4f}，XGBoost 从 {size_10[1]:.4f} 变为 {clean[1]['roc_auc']:.4f}。相对干净输入，最强噪声下两者 AUC 分别下降 {auc_drop[0][0]:.4f} 和 {auc_drop[1][0]:.4f}。10% 异常值下，分别下降 {auc_drop[0][1]:.4f} 和 {auc_drop[1][1]:.4f}。")
    para(f"在 10% 异常值条件下，逻辑回归的 AP 从 {clean[0]['average_precision']:.3f} 降至 {outliers[0]['average_precision']:.3f}，XGBoost 从 {clean[1]['average_precision']:.3f} 降至 {outliers[1]['average_precision']:.3f}。极端输入可沿逻辑回归的线性得分继续放大，树模型在超出最外侧分裂阈值后仍走同一分支。这一结构差异与本实验中两者受异常值影响的大小一致。逐折指标见实验附件。")
    figure(result)
    blocks.append({
        "type": "figure", "path": "figures/robustness.png",
        "caption": f"图 {figure_number} 样本量、噪声和异常值对开发集 AUC 的影响",
    })


def figure(result):
    plt = plot_setup()
    oof = result["oof"]
    protocol = result["protocol"]
    settings = [
        ("size", protocol["sample_fractions"], "训练样本比例", True),
        ("noise", [0.0, *protocol["noise_sigmas_in_training_iqr"]], "噪声标准差 / IQR", False),
        ("outliers", [0.0, *protocol["outlier_row_fractions"]], "异常样本比例", True),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.25), layout="constrained")
    for ax, (prefix, levels, xlabel, percent) in zip(axes, settings):
        for model, label, color, marker in (
            ("logistic", "逻辑回归", "#356694", "o"),
            ("xgb", "XGBoost", "#BB563B", "s"),
        ):
            keys = [f"{prefix}_{level:.2f}" if level else "size_1.00" for level in levels]
            ax.plot(levels, [oof[f"{key}_{model}"]["roc_auc"] for key in keys],
                    marker=marker, color=color, linewidth=2, label=label)
        ticks = [0.0, 0.05, 0.10] if prefix == "outliers" else levels
        ax.set_xticks(ticks, [f"{level:.0%}" if percent else f"{level:.2f}" for level in ticks])
        ax.set_xlabel(xlabel, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.locator_params(axis="y", nbins=5)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("OOF ROC-AUC", fontsize=14)
    axes[0].legend(fontsize=11, loc="lower right")
    fig.savefig(ROOT / "reports/figures/robustness.png")
    plt.close(fig)


def append_latest(blocks):
    """从归档结果生成后续实验章节，不在报告构建时调用比赛接口。"""
    def optional(name):
        path = ROOT / "reports" / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def para(text):
        blocks.append({"type": "paragraph", "text": text})

    def heading(text):
        blocks.append({"type": "heading", "level": 3, "text": text})

    blend = optional("blend_submission.json")
    capacity = optional("leaf_capacity.json")
    shallow = optional("shallow_blend_submission.json")
    glm = optional("glm_submission.json")
    cat_glm = optional("cat_glm_submission.json")
    public_oof = optional("public_oof_blend.json")
    retune = optional("public_oof_blend_retune.json")
    progress = optional("competition_progress.json")
    llm = optional("llm_pilot_v1/metrics.json")
    diagnostic = optional("retail_rule_diagnostic.json")
    if blend and capacity and shallow:
        heading("2.6.4  数值档位编码、树容量与 GLM 起点")
        para("数值档位实验保留原始数值，将部分连续列拆为整数档和小数档，分别提取取值层面的风险信息。XGBoost 使用交叉拟合目标编码，CatBoost 将档位作为类别输入，两模型按 7∶3 融合。相关公开实验项目也收录为方法参考[7]；本节成绩来自本项目训练与提交记录。")
        para(f"固定编码、学习率和正则化后，三叶 XGBoost 的 OOF AUC 为 {capacity['best']['oof_auc']:.6f}，比深度 3 的参照提高 {capacity['best']['delta_vs_depth3']:.6f}。输入已包含平滑风险信息时，较浅的树能够通过简单分段修正风险得分；本组结果提示，增加单棵树的复杂度并不总能改善排序。")
        rows = [["整数与小数档 7∶3", f"{blend['oof_auc']:.6f}", f"{blend['kaggle_submission']['public_score']:.5f}"],
                ["极浅树融合", f"{shallow['oof_auc']:.6f}", f"{shallow['kaggle_submission']['public_score']:.5f}"]]
        for result, label in [(glm, "GLM 起点 XGBoost"), (cat_glm, "XGBoost + GLM 起点 CatBoost")]:
            if result:
                rows.append([label, f"{result['oof_auc']:.6f}", f"{result['kaggle_submission']['public_score']:.5f}"])
        blocks.append({"type": "table", "headers": ["自训方案", "三折 OOF AUC", "实测公榜 AUC"], "rows": rows,
                       "caption": "数值档位与提升模型的后续对照"})
        if glm or cat_glm:
            para("GLM 起点实验先拟合逻辑回归，将其 logit 传给提升树作为初始得分，后续树拟合可加基准尚未解释的部分。")
        if cat_glm:
            para(f"XGBoost 与 GLM 起点 CatBoost 各占 50% 时，本地 OOF AUC 达到 {cat_glm['oof_auc']:.6f}，公榜为 {cat_glm['kaggle_submission']['public_score']:.5f}。相同开发集上，这一结果高于档位 7∶3 的 {blend['oof_auc']:.6f}，公榜却低于后者的 {blend['kaggle_submission']['public_score']:.5f}。")
        para(f"极浅树融合的本地 AUC 为 {shallow['oof_auc']:.6f}，公榜为 {shallow['kaggle_submission']['public_score']:.5f}，也未超过档位 7∶3。局部选型得到的小幅提升，需要结合不同评估样本检验其稳定性。")

    if progress or public_oof:
        heading("2.6.5  自训加性网络与公开预测融合")
    if progress:
        additive = progress['self_trained_additive']
        para(f"后续自训加性样条网络将数值与折内风险编码展开为分段线性基函数，实测公榜 AUC 为 {additive['public_score']:.5f}。该轮脚本另以种子 42 划分开发集五折，并提供可加结构与八维交互结构。当前材料保留脚本及提交记录，未保留逐折预测和本地分数，故只列其公榜成绩。该划分与课程主实验不同。")
    if public_oof:
        para(f"公开 OOF 融合使用 Alex Chilton 以 CC0 发布的两份 LightGBM 预测[10]，将团队 7∶3 预测与两份公开预测分别按 10%、40%、50% 做名次加权。对齐课程开发集后的 AUC 为 {public_oof['selected_dev_auc']:.6f}，公榜为 {public_oof['kaggle_submission']['public_score']:.5f}。公开 OOF 来自作者自己的训练划分，因此该对齐分数单独记录，不作为相同三折下的模型对照。")
    if retune and public_oof:
        para(f"进一步将三路权重调为 15%、45%、40% 后，对齐 AUC 为 {retune['chosen_dev_auc']:.6f}，仅增加 {retune['chosen_dev_auc'] - public_oof['selected_dev_auc']:.6f}；比赛预测与已提交结果的 Spearman 相关系数为 {retune['chosen_spearman_vs_submitted']:.5f}。该候选没有上传，保留原提交作为比赛结果。")
    if progress:
        submitted = {row['reference']: row for row in progress['api_submissions']}
        mixed = [(58755561, "Board Model V35 95% + 自训风险率 GLM 5%"),
                 (58777421, "Board Model V35 95% + 自训加性网络 5%")]
        rows = [[label, "公开与自训混合", f"{submitted[ref]['public_score']:.5f}"]
                for ref, label in mixed if ref in submitted]
        rows.append(["Malyshev V44 / Areeb V16 / goodpjw2008 V40（45∶45∶10）", "三路均为公开预测",
                     f"{progress['latest_public_blend']['public_score']:.5f}"])
        blocks.append({"type": "table", "headers": ["比赛融合方案", "预测来源", "实测公榜 AUC"],
                       "rows": rows, "caption": "公开预测参与的比赛融合结果"})
        para(f"三路公开预测分别来自 Malyshev Danil V44、Areeb Ali V16 和 goodpjw2008 V40[11—13]。每份预测按平均秩转换为百分位，再以 45%、45%、10% 相加，提交编号为 {progress['latest_public_blend']['reference']}，公榜为 {progress['latest_public_blend']['public_score']:.5f}；等权融合为 0.95566。前两份原版分别提交也为 0.95567，三路融合在公榜五位小数精度上与之持平。")
        para(f"以上公榜成绩采用截至 {progress['checked_at_utc'][:10]} 的已归档核验记录。三路公开融合没有配套的权重选型 OOF；其输出表达相对风险排序。课程自训的独立测试结论、后续自训成绩和公开预测组合的成绩分别对应各自的评估范围。")

    if diagnostic or llm:
        heading("2.6.6  分组误差诊断与 GPT 小样本对照")
    if diagnostic:
        subgroup = diagnostic['results']['零标记线上零售']
        submission = diagnostic['kaggle_submission']
        para(f"针对零标记线上零售交易，另按交易间隔调整风险分数。在已用于首轮评价的历史留出集中，该子组有 {subgroup['rows']:,} 笔交易、{subgroup['frauds']} 笔欺诈，AUC 从 {subgroup['baseline_auc']:.6f} 变为 {subgroup['adjusted_auc']:.6f}。配对重抽样的差值 95% 区间为 [{subgroup['paired_bootstrap_95pct'][0]:.6f}, {subgroup['paired_bootstrap_95pct'][1]:.6f}]，跨过 0；实际公榜为 {submission['public_score']:.5f}，低于原档位 7∶3 的 {submission['baseline_public_score']:.5f}。这项规则未改善比赛成绩，分组分析用于定位误差。")
    if llm:
        scores = llm['metrics_at_common_threshold_0_5']
        label = f"{llm['model']}_{llm['reasoning_effort']}"
        interval = llm['bootstrap']['gpt_minus_selected_auc_95_ci']
        para(f"GPT 小样本对照从既有留出集抽取 {llm['evaluation_rows']} 笔交易，其中 {llm['evaluation_normal']} 笔正常、{llm['evaluation_fraud']} 笔欺诈。GPT 的样本 AUC 为 {scores[label]['roc_auc']:.6f}，原树融合在同批样本上为 {scores['selected']['roc_auc']:.6f}；配对差值 95% 区间为 [{interval[0]:.6f}, {interval[1]:.6f}]，未显示稳定的排序改善。该样本提高了欺诈比例，AP、损失及精确率等按原留出类别比例加权，结果只用于本次小样本对照。")
