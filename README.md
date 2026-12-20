# Research10

## 数据与运行记录

- `catalog/files.csv` 保存 2026-12-20 对四个 Research10 主目录和三个散落笔记本的逐文件快照。检索包含子目录和分页。保留同名版本与重复内容，路径中的账号已替换。原始录制、逐试次数据和未公开材料沿用原访问权限。此仓库不是原始数据镜像。
- `catalog/readback.csv` 是已实际下载并按长度及 SHA-256 核对的二进制子集。其余二进制文件指纹来自 Drive 元数据。唯一的原生文档记载 R7 代码，指纹基于原生段落文本以 LF 连接的 UTF-8 字节，大小列沿用提供方记录。
- `catalog/github_before_sync.csv` 为首次推送前的相关仓库引用和默认树概览。零引用表示本次 Git 未列出引用。`catalog/adjacent_collections.csv` 是相邻专题目录盘点，未将其项目专用实验并入本项目。
- `history/extracted.csv` 将各轮汇总表关联到原包的 SHA-256 和成员名。`history/cloud.csv` 保留外部验证所选汇总对象的数值字段和原始层级。历史表保持上游单位与比较方向，各研究存在重复人群和探索性分析。文件核对不等于独立复算。进度与停止条件见 `history/decisions.tsv`。
- 公开派生汇总涉及 Stieger 等 [Figshare v1](https://doi.org/10.6084/m9.figshare.13123148.v1) 和 [原始研究](https://doi.org/10.1038/s41597-021-00883-1)，Forenzo 与 He [Figshare v1](https://doi.org/10.1184/R1/23677098.v1)，Kumar 等 [原始研究](https://doi.org/10.1093/pnasnexus/pgae076)。源数据许可与署名按各发布方执行。未改变源数据或稿件。

## 核对与恢复

使用 Python 3.12。恢复工具要求本地已有授权的 S8-Timing-Recovery、S7-Complete、StiegerEvents-Later 和 62 份 Session 5 时钟与轨迹 ZIP，保留文件名。源目录和空目标目录需位于同一文件系统。恢复后保持源文件只读。计算前检查历史脚本与校验值。

```bash
python audit/check.py
python audit/restore_s8.py /path/to/authorized/archives /path/to/empty-directory
```

`python audit/check.py --mirror /path/to/authorized/files` 按内容核对完整私有二进制副本，缺失时返回非零。无需公开访问令牌、用户账号或 Drive 文件链接。
