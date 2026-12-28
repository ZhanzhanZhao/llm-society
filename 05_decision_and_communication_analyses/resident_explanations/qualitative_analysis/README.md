# Qualitative Analysis

论文 Appendix E：扎根理论（Grounded Theory）编码的**汇总与后处理**。逐条 thinking 的原始编码仍在各实验 run 目录下的 `qualitative_analysis/`；本目录只保留跨模型、跨条件的聚合结果。

当前覆盖 4 个模型 × 两个条件（`no_bbs_var0.7` / `with_bbs_var0.7`），共 8 组。

## Layout

```text
qualitative_analysis/
├── README.md
├── qualitative.sh                         # 正式 coding 入口示例（抽样 20%）
├── summaries/                             # Open / Axial / Selective Coding 摘要
│   ├── qualitative_analysis_summary.md
│   └── qualitative_analysis_summary.json
├── comparison/                            # 词表主题 + TF-IDF 条件比较
└── postprocessing/                        # 后处理 phase 1（无新 Judge）
    ├── unit_summaries/                    # 每组核心范畴与理论
    ├── condition_comparisons/             # 同模型 no_bbs vs with_bbs
    ├── cross_model/                       # 跨模型 presence 矩阵（出现与否，非频率）
    ├── quantitative_linkage/              # 与定量指标的三角对照
    └── reports/                           # phase1 总览、论文可用性评级
```

## Pipeline

1. **Coding（Judge）** — `qualitative.sh` 或 `scripts/run_qualitative_analysis.py`：从轨迹抽样 thinking，做开放 / 主轴 / 选择编码。原始输出写回各 run 目录。
2. **Lexicon 比较** — `scripts/compare_qualitative_results.py` → `comparison/`
3. **后处理** — `scripts/run_qualitative_postprocessing.py` → `postprocessing/`

当前仓库保存的是 phase 1 产物。语义归一（`normalized_codes/`）、phase 2（codebook 标注、时间维、留言板统计）和 phase 3 轻量稳健性未包含；见 `postprocessing/reports/paper_suitability.md`。
