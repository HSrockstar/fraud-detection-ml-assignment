from __future__ import annotations

import json
import re
from shutil import copyfile

import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix

from .common import ROOT, TARGET, config, plot_setup, write_json
from .paths import PROJECT_ROOT, generated_report_dir

LABELS = {"logistic_baseline": "逻辑回归", "tree_baseline": "决策树", "xgb_baseline": "XGBoost 基线", "cat_baseline": "CatBoost 基线", "xgb_tuned": "XGBoost 调参", "xgb_engineered": "XGBoost 特征工程", "xgb_target_encoded": "XGBoost 目标编码", "selected": "最终选择"}


def read_json(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def plots(comparison, holdout, selection):
    plt = plot_setup()
    import seaborn as sns
    data = pd.read_parquet(ROOT / "artifacts/evaluation/holdout_predictions.parquet")
    y = data[TARGET]
    names = comparison.name.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    position = np.arange(len(names))
    for ax, metric, title in zip(axes, ["roc_auc", "average_precision"], ["ROC-AUC", "Average Precision"]):
        ax.barh(position-0.18, [comparison.set_index("name").loc[n, metric] for n in names], height=0.35, label="开发集 OOF", color="#4276AA")
        ax.barh(position+0.18, [holdout[n]["oof_threshold"][metric] for n in names], height=0.35, label="独立测试集", color="#E6A34A")
        ax.set_yticks(position, [LABELS.get(n, n) for n in names]); ax.set_title(title); ax.legend()
        ax.grid(axis="x", alpha=0.2); ax.set_axisbelow(True)
        if metric == "roc_auc": ax.set_xlim(0.85, 0.97)
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/model_comparison.png"); plt.close(fig)
    for kind in ["roc", "pr"]:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        for name in names + ["selected"]:
            label = LABELS.get(name, name)
            if kind == "roc":
                RocCurveDisplay.from_predictions(y, data[name], name=label, ax=ax)
            else:
                PrecisionRecallDisplay.from_predictions(y, data[name], name=label, ax=ax)
        ax.set_title("独立测试集 ROC 曲线" if kind == "roc" else "独立测试集 Precision Recall 曲线")
        ax.legend(fontsize=8); ax.grid(alpha=0.2)
        fig.tight_layout(); fig.savefig(ROOT / f"reports/figures/{kind}_curves.png"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, threshold in zip(axes, [0.5, selection["f1_threshold"]]):
        matrix = confusion_matrix(y, data.selected >= threshold)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["正常", "欺诈"], yticklabels=["正常", "欺诈"])
        ax.set(title=f"阈值 {threshold:.3f}", xlabel="预测类别", ylabel="真实类别")
    fig.suptitle("真实类别与预测类别对比（最终选择模型）")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/confusion_matrix.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for target, color in [(0, "#4276AA"), (1, "#D45B55")]:
        values = data.loc[y == target, "selected"].clip(1e-6, 1)
        ax.hist(values, bins=np.geomspace(1e-6, 1, 60), histtype="step", density=True, color=color, label="真实欺诈" if target else "真实正常", linewidth=1.5)
    ax.axvline(selection["f1_threshold"], color="black", linestyle="--", label="开发集选择的 F1 阈值")
    ax.set(xscale="log", yscale="log", title="独立测试集预测概率分布", xlabel="预测欺诈概率", ylabel="密度（各类别分别归一化）"); ax.legend()
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/prediction_distribution.png"); plt.close(fig)
    best = next(iter(selection["weights"]))
    importance = read_json(f"../artifacts/{best}/feature_importance.json")
    importance = pd.Series(importance).sort_values().tail(12)
    fig, ax = plt.subplots(figsize=(9, 4.3))
    importance.plot.barh(ax=ax, color="#4276AA")
    ax.set(title=f"{LABELS.get(best,best)} 第一折特征重要性", xlabel="模型重要性（用于解释关联）")
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/feature_importance.png"); plt.close(fig)
    trials = pd.read_csv(ROOT / "reports/optimization_trials.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(trials.number, trials.value, "o-", color="#4276AA", label="本次搜索分数")
    ax.plot(trials.number, trials.value.cummax(), "--", color="#D45B55", label="累计最优")
    ax.set(title="XGBoost 超参数搜索（开发集第 0 折）", xlabel="试验序号", ylabel="ROC-AUC"); ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(ROOT / "reports/figures/optimization.png"); plt.close(fig)


def run():
    eda, env, selection, holdout, optimization = [read_json(n) for n in ["eda_summary.json", "environment.json", "selection.json", "holdout_metrics.json", "optimization.json"]]
    comparison = pd.read_csv(ROOT / "reports/model_comparison.csv")
    cfg = config()
    team = json.loads((PROJECT_ROOT / "configs/team.json").read_text(encoding="utf-8"))
    plots(comparison, holdout, selection)
    blocks = []
    def heading(text, level=1): blocks.append({"type": "heading", "level": level, "text": text})
    def para(text): blocks.append({"type": "paragraph", "text": text})
    def table(headers, rows, caption=None): blocks.append({"type": "table", "headers": headers, "rows": rows, "caption": caption})
    def figure(name, caption): blocks.append({"type": "figure", "path": "figures/" + name + ".png", "caption": caption})
    def equation(text): blocks.append({"type": "equation", "text": text})
    blocks.append({"type": "title", "text": "信用卡欺诈预测与分类模型比较"})
    blocks.append({"type": "subtitle", "text": "机器学习课程项目 2 实验报告"})
    table(["姓名 / 学号", "具体任务及贡献"], [[f"{m['name']} / {m['student_id']}", m["contribution"]] for m in team])
    chosen = " + ".join(f"{LABELS.get(n,n)} × {w:.1f}" for n,w in selection["weights"].items())
    final = holdout["selected"]["oof_threshold"]
    heading("一、课题综述")
    heading("1.1  课题简介", 2)
    para("信用卡交易中，欺诈交易只占少数。风险模型需要根据金额、商户、验证方式和交易行为，预测每笔交易属于欺诈的可能性，并将高风险交易排在前面，为复核和拦截提供依据。标签 is_fraud 取 1 表示欺诈、取 0 表示正常，模型输出连续风险分数，再根据阈值形成分类结果。")
    para("本项目使用 Kaggle Playground Series S6E11 的公开比赛数据[1]，在相同数据划分上比较逻辑回归、决策树、XGBoost 和 CatBoost。逻辑回归检验风险因素的线性组合，决策树和树提升模型学习非线性关系；随后通过参数优化、特征编码和预测融合改善分类效果。")
    progress_path = ROOT / "reports/competition_progress.json"
    progress = read_json("competition_progress.json") if progress_path.exists() else None
    round2_path = ROOT / "reports/round2/selection.json"
    if round2_path.exists():
        round2 = json.loads(round2_path.read_text(encoding="utf-8"))
    heading("1.2  课题目标", 2)
    para("实验首先建立统一的预处理、交叉验证和独立测试流程，再比较四类基础模型，并针对 XGBoost 开展参数与特征优化。比赛以 ROC-AUC 衡量风险排序，课程实验同时分析精确率、召回率、F1 和平均精确率。拓展部分包括 NumPy 逻辑回归、三种神经网络、样本量与扰动实验、数值档位编码及比赛预测融合。")
    heading("1.3  课题数据集", 2)
    para(f"数据来自 Kaggle 官方比赛，共 {eda['train_rows']:,} 条有标签样本和 {eda['competition_test_rows']:,} 条比赛测试样本。去除 id 与 is_fraud 后有 {eda['feature_count']} 个输入特征，包括 13 个数值特征、5 个字符串类别特征和 6 个布尔标记。id 只用于对应样本，不参与训练。比赛测试标签不公开，所有本地评估均来自官方训练数据的内部划分。")
    para(f"开发集欺诈比例为 {eda['dev_fraud_fraction']:.4%}，约每 60 笔交易出现一笔欺诈；全部预测为正常即可取得 {eda['all_normal_accuracy_on_dev']:.4%} 的准确率，却完全无法发现欺诈。因此准确率作为辅助指标，不能单独用于选择模型。")
    figure("class_balance", "图 1 开发集类别分布")
    heading("二、实验设计与结果")
    heading("2.1  数据准备与预处理", 2)
    para(f"以随机种子 {cfg['seed']} 按标签分层预留 20% 独立测试数据，即 {eda['holdout_rows']:,} 条；其余 {eda['dev_rows']:,} 条作为开发集。课程主实验、第二轮神经网络及数值档位系列共用开发集固定 {cfg['n_splits']} 折。每次用两折训练、一折预测，合并得到每条开发样本的折外预测（out-of-fold，OOF）。参数、融合权重和分类阈值均由开发集选择。")
    table(["数据范围", "样本数", "用途"], [
        ["开发集", f"{eda['dev_rows']:,}", "固定三折，模型与参数选择"],
        ["首轮独立测试集", f"{eda['holdout_rows']:,}", "首轮方案冻结后评价"],
        ["比赛测试集", f"{eda['competition_test_rows']:,}", "无公开标签，生成连续分数提交"],
    ], "课程实验的数据划分与用途")
    para(f"开发集共有 {eda['total_dev_missing']} 个缺失值，未发现完全相同的重复特征行。逻辑回归使用数值列中位数填补、标准化和类别独热编码；决策树及 XGBoost 保留数值尺度，对字符串类别进行独热编码；CatBoost 原生处理类别特征。填补、缩放和类别词表均只在对应训练数据上拟合，验证集的新类别采用未知值处理。金额等长尾变量保留原值，避免把可能有用的欺诈信号当作异常删除。")
    para("开发集探索包括数值分布、类别欺诈比例和相关性。布尔标记按 0/1 输入模型。开发集与比赛测试集的数值 KS 统计量较小，所检查的数值列未呈现明显的单变量分布偏移。")
    figure("feature_distributions", "图 2 开发集中关联较强的数值特征分布")
    para("CVV 重试次数、商户风险和交易速度与欺诈标签的边际关联较强。不同验证方式和商户类型的欺诈比例也有差异，模型需要同时利用数值风险与交易情境。")
    heading("2.2  模型搭建", 2)
    table(["方法", "基本原理", "关键设置"], [
        ["逻辑回归", "线性特征组合经 Sigmoid 映射为概率，使用 L2 正则化", "C=1，最多 1000 次迭代"],
        ["决策树", "递归划分特征空间，在叶节点形成分类概率", "最大深度 8，叶节点至少 100 样本，类别平衡权重"],
        ["XGBoost", "逐轮拟合损失梯度，组合多棵树以刻画非线性和交互", "GPU hist，基线深度 5，学习率 0.04，L2=10"],
        ["CatBoost", "梯度提升树，原生支持类别特征并施加正则化", "GPU，深度 6，学习率 0.04，L2=8"],
    ])
    para("逻辑回归建立可加的线性基准，决策树刻画分段规则，树提升模型进一步学习非线性关系与字段交互。轻量对照使用 CPU，主要树提升训练使用 GPU。")
    para("逻辑回归先计算线性得分，再经 Sigmoid 函数转换为欺诈概率。设 xᵢ 为预处理后的特征向量，w 和 b 分别为系数与截距，则：")
    equation("pᵢ = σ(wᵀxᵢ + b) = 1 / [1 + exp(−wᵀxᵢ − b)]")
    para("决策树通过分裂特征空间降低节点内的不纯度；XGBoost 和 CatBoost 逐轮加入新树，修正当前预测的损失。本项目用独热表示和原生类别处理利用交易情境，并以相同数据条件比较其效果。GPU 训练配置分别依据两种模型的文档设置[3][4]。")
    heading("2.3  模型训练与评估", 2)
    para(f"运行环境为 Windows、Python {env['python']}、{env['gpu']}。主要依赖版本为 scikit-learn {env['packages']['scikit-learn']}、XGBoost {env['packages']['xgboost']} 和 CatBoost {env['packages']['catboost']}。GPU 自检实际完成两类模型的训练与预测，并核对训练设备；完整版本锁定在 requirements-lock.txt。")
    para("树提升训练在每个外层训练折内部再分出 10% 用于早停，随后按选定轮数重训整个外层训练折。外层验证折不参与早停。主指标 ROC-AUC 衡量风险排序；Average Precision 总结精确率召回率曲线，对少数欺诈类别更敏感；同时记录准确率、Precision、Recall、F1 和对数损失。分类阈值在开发集折外预测上按 F1 最大化选择，并原样用于独立测试集。")
    equation("Precision = TP / (TP + FP)     Recall = TP / (TP + FN)")
    equation("F1 = 2 × Precision × Recall / (Precision + Recall)")
    para("TP 为正确识别的欺诈数，FP 为误报的正常交易数，FN 为漏报的欺诈数。ROC-AUC 使用连续分数衡量正负样本的排序；AP 对各召回率增量对应的精确率加权汇总[2]。在欺诈占比很低时，同时观察 AP 和阈值指标，有助于解释高 AUC 下仍然存在的误报与漏报。")
    table(["实验", "OOF AUC", "折间标准差", "OOF AP", "耗时 秒"], [[LABELS.get(r['name'],r['name']), f"{r['roc_auc']:.6f}", f"{r['std_fold_auc']:.6f}", f"{r['average_precision']:.6f}", f"{r['seconds']:.1f}"] for _,r in comparison.iterrows()])
    para("开发集 OOF 用于选择参数、权重和阈值；方案冻结后，在独立测试集上评估。OOF 每折使用开发集的三分之二训练，测试评估模型使用完整开发集训练，轮数固定为三折所选轮数的中位数。模型优劣在同一评估阶段内比较。")
    table(["实验", "测试 AUC", "测试 AP", "Precision", "Recall", "F1"], [[LABELS.get(n,n), *[f"{holdout[n]['oof_threshold'][m]:.4f}" for m in ['roc_auc','average_precision','precision','recall','f1']]] for n in comparison.name.tolist()+["selected"]])
    heading("2.4  结果可视化与模型对比", 2)
    figure("model_comparison", "图 3 开发集与独立测试集性能对比")
    para("逻辑回归提供了较强的线性基准，说明部分风险因素可以通过近似可加的关系解释。单棵决策树受到分段划分和有限复杂度的约束，排序信息较粗。树提升模型通过多轮弱学习器组合表达细粒度非线性关系，其收益需要结合 AUC、AP 和训练成本共同判断。")
    para(f"独立测试中，逻辑回归 AUC 为 {holdout['logistic_baseline']['oof_threshold']['roc_auc']:.6f}，单棵决策树为 {holdout['tree_baseline']['oof_threshold']['roc_auc']:.6f}。XGBoost 基线为 {holdout['xgb_baseline']['oof_threshold']['roc_auc']:.6f}，调参后为 {holdout['xgb_tuned']['oof_threshold']['roc_auc']:.6f}，在相同调参配置下加入目标编码后为 {holdout['xgb_target_encoded']['oof_threshold']['roc_auc']:.6f}；与 CatBoost 融合后达到 {final['roc_auc']:.6f}、AP 为 {final['average_precision']:.6f}。特征表示和模型组合的改善在这一轮测试上均有体现。")
    para("决策树使用类别平衡权重，使少数类在训练损失中获得更高权重，也会改变输出概率的尺度。因此各模型使用各自在开发集选择的阈值计算分类指标，同时保留默认 0.5 阈值结果；AUC 直接使用连续预测，不依赖阈值。")
    figure("pr_curves", "图 4 独立测试集精确率召回率曲线")
    figure("confusion_matrix", "图 5 真实类别与预测类别对比")
    para(f"最终方案的开发集 F1 阈值为 {selection['f1_threshold']:.6f}。在独立测试集上，该阈值对应 Precision={final['precision']:.4f}、Recall={final['recall']:.4f}、F1={final['f1']:.4f}。默认 0.5 阈值与该阈值的混淆矩阵并列展示，可观察误报与漏报之间的变化。比赛提交保留连续概率，阈值变化本身不改变 ROC-AUC。")
    default = holdout['selected']['default_threshold']
    para(f"阈值从 0.5 降至 {selection['f1_threshold']:.6f} 后，识别出的欺诈从 {default['confusion_matrix'][1][1]:,} 笔增加到 {final['confusion_matrix'][1][1]:,} 笔，漏报从 {default['confusion_matrix'][1][0]:,} 笔降至 {final['confusion_matrix'][1][0]:,} 笔；误报则从 {default['confusion_matrix'][0][1]:,} 笔增至 {final['confusion_matrix'][0][1]:,} 笔。F1 从 {default['f1']:.4f} 升至 {final['f1']:.4f}，显示提高召回率需要承担更多复核量。")
    heading("2.5  模型优化与分析", 2)
    heading("2.5.1  XGBoost 超参数搜索", 3)
    para(f"XGBoost 参数优化使用 {optimization['completed_trials']} 次 Optuna 搜索[5]，范围包括深度 3 至 7、学习率 0.025 至 0.09、子样本比例、列采样比例、叶节点约束及 L1/L2 正则化。搜索使用开发集第 0 折，选定参数再在完整三折上评估。")
    table(["参数", "搜索选定值"], [[key, f"{value:.6g}" if isinstance(value,float) else str(value)] for key,value in optimization["best_params"].items()])
    figure("optimization", "参数搜索过程")
    heading("2.5.2  手工特征与交叉拟合目标编码", 3)
    para("手工特征包括交易金额与账户余额比值、金额和距离对数、时刻正余弦、夜间交易标记、风险标记计数，以及商户风险与交易速度的交互项。这些特征由单条交易的输入计算。特征工程对照固定模型参数与数据划分，观察新增表示的作用。")
    para("另设目标编码实验，在保留原始数值与独热特征的基础上，为每个原始特征增加平滑欺诈率编码。scikit-learn TargetEncoder 使用 5 折内部交叉拟合和平滑强度 20[6]，训练编码通过 fit_transform(X, y) 生成，外层验证、早停子集与最终测试样本均仅调用 transform。编码在每一次实际训练内重新拟合，不使用外层验证或独立测试标签。")
    base = comparison.set_index("name")
    delta = base.loc["xgb_tuned", "roc_auc"] - base.loc["xgb_baseline", "roc_auc"]
    para(f"调参使 XGBoost 的 OOF AUC 提高 {delta:.6f}。同参数下，手工特征模型的 AUC 为 {base.loc['xgb_engineered','roc_auc']:.6f}，调参模型为 {base.loc['xgb_tuned','roc_auc']:.6f}；后续选型采用原始表示加目标编码。")
    te_delta = base.loc["xgb_target_encoded", "roc_auc"] - base.loc["xgb_tuned", "roc_auc"]
    para(f"交叉拟合目标编码从重复取值中提取平滑的风险信息，相对同参数调参模型提高 OOF AUC {te_delta:.6f}。训练编码由内部交叉拟合生成，使每条训练样本的编码来自其他样本的标签。")
    para(f"目标编码模型的折间 AUC 标准差为 {base.loc['xgb_target_encoded','std_fold_auc']:.6f}，原始 XGBoost 基线为 {base.loc['xgb_baseline','std_fold_auc']:.6f}。编码依赖重复取值的样本频率，各折少数类和取值覆盖的变化会影响估计；平滑与内部交叉拟合用于控制这种波动。")
    heading("2.5.3  首轮模型融合", 3)
    para(f"融合选择比较单模型与 XGBoost/CatBoost 的概率加权平均，权重步长为 0.1，采用门槛为相对最佳单模型提高至少 0.00005 AUC。冻结方案为 {chosen}，OOF AUC={selection['oof_metrics']['roc_auc']:.6f}。")
    figure("feature_importance", "所选方案成员模型的特征重要性")
    para("重要性图来自目标编码 XGBoost 的第一折模型，用于观察模型实际利用的字段。数值档位和目标编码的作用还需要结合相同划分下的对照结果判断，下一节进一步比较输入表示、模型容量和预测组合。")
    heading("2.6  拓展探索", 2)
    from .extensions_reporting import append_blocks as append_extensions, append_latest
    extension_path = ROOT / "reports/extensions/results.json"
    if extension_path.exists():
        append_extensions(blocks, read_json("extensions/results.json"), first_section=1, figure_number=8)
    if round2_path.exists():
        from .neural_reporting import append_blocks
        append_blocks(blocks)
    append_latest(blocks)
    heading("三、实验总结")
    para(f"本项目建立了从预处理、折外选型到冻结评估的信用卡欺诈分类流程。目标编码与树模型融合使首轮独立测试 ROC-AUC 达到 {final['roc_auc']:.6f}，AP 达到 {final['average_precision']:.6f}。数值档位实验表明，保留原始数值的同时提取重复取值的风险信息，是本任务中有效的输入表示。")
    if extension_path.exists():
        para("手写逻辑回归复现了库版本的分类性能。样本量曲线与输入扰动对照补充了干净验证集上的模型比较，并量化了测试条件变化对少数类识别的影响。")
    if round2_path.exists():
        para(f"TabM 为树模型提供了补充排序信息，第二轮融合的开发集 OOF AUC 达到 {round2['oof_metrics']['roc_auc']:.6f}。神经网络、数值档位和浅树对照表明，选择模型既要考虑其单独的识别效果，也要考察与已有模型的互补性；后续应检验小幅改善在更多固定划分上的稳定性。")
    if progress:
        para(f"比赛探索将公开预测按名次融合，取得实测公榜 AUC {progress['latest_public_blend']['public_score']:.5f}。该成绩体现公开预测的组合效果；团队自训实验的结论由各自的本地评估和提交记录支持。")
    heading("参考文献")
    for text in [
        "[1] Kaggle. Predicting Credit Card Fraud. https://www.kaggle.com/competitions/playground-series-s6e11",
        "[2] scikit-learn. Model evaluation and cross-validation documentation. https://scikit-learn.org/stable/modules/model_evaluation.html",
        "[3] XGBoost. GPU support documentation. https://xgboost.readthedocs.io/en/stable/gpu/index.html",
        "[4] CatBoost. Training on GPU. https://catboost.ai/docs/en/features/training-on-gpu",
        "[5] Optuna. Documentation. https://optuna.readthedocs.io/",
        "[6] scikit-learn. TargetEncoder and internal cross fitting. https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html",
        "[7] JamesAyCheese. Credit Card Fraud Detection Kaggle Playground S6E11. https://github.com/jamesaycheese/kaggle-credit-card-fraud",
        *(["[8] Gorishniy et al. Revisiting Deep Learning Models for Tabular Data. https://github.com/yandex-research/rtdl-revisiting-models", "[9] Gorishniy et al. TabM Advancing Tabular Deep Learning With Parameter Efficient Ensembling. https://github.com/yandex-research/tabm"] if round2_path.exists() else []),
        *(["[10] Alex Chilton. S6E11 OOF Predictions. CC0-1.0. https://www.kaggle.com/datasets/alexchilton/s6e11-oof-predictions", *[f"[{i}] {member['author']}. {member['title']}. V{member['version']}. {member['url']}" for i, member in enumerate(progress["public_inputs"], 11)]] if progress else []),
    ]: para(text)
    figure_no = table_no = 0
    table_titles = {
        "方法": "基础分类模型的原理与参数", "参数": "XGBoost 搜索选定的参数",
        "实验": "相同开发集三折下的传统模型比较", "算法": "NumPy 与库实现的逻辑回归对照",
        "方案": "神经网络与树模型的开发集 OOF 比较",
    }
    for block in blocks:
        if block['type'] == 'figure':
            figure_no += 1
            block['caption'] = f"图 {figure_no}  " + re.sub(r'^图\s*\d+\s*', '', block['caption'])
        elif block['type'] == 'table' and block['headers'][0] != '姓名 / 学号':
            table_no += 1
            caption = block.get('caption') or table_titles.get(block['headers'][0], '实验结果比较')
            if block['headers'][1] == '测试 AUC':
                caption = '首轮独立测试结果（各模型使用开发集选择的阈值）'
            block['caption'] = f"表 {table_no}  " + caption
    output = generated_report_dir(ROOT)
    if output != ROOT / "reports":
        for block in blocks:
            if block["type"] == "figure":
                dest = output / block["path"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                copyfile(ROOT / "reports" / block["path"], dest)
    write_json(output / "report_content.json", blocks)
    markdown = []
    for b in blocks:
        if b["type"] == "title": markdown.append("# " + b["text"])
        elif b["type"] == "subtitle": markdown.append("*" + b["text"] + "*")
        elif b["type"] == "equation": markdown.append(b["text"])
        elif b["type"] == "heading": markdown.append("#" * (b["level"]+1) + " " + b["text"])
        elif b["type"] == "paragraph": markdown.append(b["text"])
        elif b["type"] == "figure": markdown.append(f"![{b['caption']}]({b['path']})\n\n{b['caption']}")
        elif b["type"] == "table":
            if b.get("caption"): markdown.append(b["caption"])
            markdown.append("\n".join(["| " + " | ".join(b["headers"]) + " |", "| " + " | ".join(["---"] * len(b["headers"])) + " |"] + ["| " + " | ".join(str(c) for c in row) + " |" for row in b["rows"]]))
    (output / "实验报告.md").write_text("\n\n".join(markdown)+"\n", encoding="utf-8")
    print(f"本轮报告正文与图表：{output}", flush=True)
