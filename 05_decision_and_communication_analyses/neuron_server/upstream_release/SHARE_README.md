# 论文神经元实验交接包

包含代码、结果、276神经元checkpoint及两份特征数据，不包含预训练模型。

## 解压

将全部文件放在同一目录，先执行：

```bash
tar -xzf paper_neuron_experiments.tar.gz
python -m pip install zstandard
python unpack_features.py
```

特征解压脚本会检查SHA-256，并将两个.pt文件写入项目external_data目录。
也可用zstd命令或支持.tar.gz/.zst的软件解压；解压出的两个.pt文件应放到项目external_data下。
请预留至少21GB的解压空间；同时保留压缩包时需要额外空间。

模型需要自行准备，并放到项目external_data/Qwen3-8B，或在该位置建立指向模型的链接。
项目内README.md介绍代码入口，EXPERIMENT_DATA_INDEX.md介绍数据与结果。

## 校验

```bash
sha256sum -c SHA256SUMS
```

两份大型特征的原始SHA-256和精确大小见ARCHIVE_REPORT.json。
交接包不包含个人来源备份；平台配置中的API_KEY_MAP已清空。其他原始代码与实验结果保持不变。
