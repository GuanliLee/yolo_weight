# 腕部已确认补标微调：第二轮实测

本轮已把确认的 **26 个补标框、3 处几何修正**接入实际训练，两组各完成 6 个 epoch，并完成 12 个逐轮权重的固定验证和三个候选的连续视频回归。已导出两份可独立加载的实验权重；它们仍有类别或视频序列回退，**当前 7994/7995 继续使用原 H，没有替换服务**。

## 实际结果

所有模型固定为 Ultralytics 8.4.90、FP32、one-to-many、640 方形输入、`rect=False`、`conf=0.25`、`iou=0.45`、`max_det=100`。本轮比较基线是相同推理配置的 H，不重复计算上一轮预处理修正的收益。

| 同一评估口径 | 当前 H | 强回放第 6 轮 | 轻回放第 3 轮 |
|---|---:|---:|---:|
| TRAIN 新补标 26 个对象，IoU≥0.50 | 17 | **20** | 18 |
| TRAIN 新补标 26 个对象，IoU≥0.75 | 14 | **17** | 15 |
| TRAIN 新补标 26 个对象，IoU≥0.90 | 7 | **8** | 7 |
| 固定 VAL 939 个已标对象，IoU≥0.50 | 925 | 925 | 925 |
| 固定 VAL，IoU≥0.75 | 910 | **911** | 910 |
| 固定 VAL，IoU≥0.90 | 810 | 812 | **813** |

强回放第 6 轮在 TRAIN 新学会匹配后排椰子拿铁（class13）、后排百事可乐（class19）、此前误分为 class61 的怡能果汁（class65），24 张复核图共 120 个已标对象从 111 个匹配提高到 114 个。该结果是**训练拟合诊断**，不能解释为泛化准确率提高。其余未学会的对象仍包括同一帧中的远景物品；这批标签没有成为独立验证集。

两份权重都没有稳定全面优于 H：强回放仍有 class7 王老吉的严格定位回退，轻回放仍有 class46 手持风扇的严格定位回退。两个选定开发完整面板仍为 4 TP/1 FP，17 个确认负区域仍有 1 个 FP。所有 12 个 checkpoint 均未通过预先固定的逐类、逐目标、多个 IoU/置信度无回退门槛。VAL 仅有部分已标对象，不能将未匹配预测判为 FP，也没有完整 precision/recall 或抓取成功率。

[最终评估与逐类回退](../outputs/wrist71_reviewed_round2_20261025_v1/evaluation/final_evaluation_recommendation.json) · [TRAIN 学习示例](../outputs/wrist71_reviewed_round2_20261025_v1/visualizations/train_fit_before_after.jpg)

## 实验权重

| 文件 | 用途 | SHA-256 |
|---|---|---|
| [wrist71_reviewed12_epoch6_candidate.pt](../outputs/wrist71_reviewed_round2_20261025_v1/models/wrist71_reviewed12_epoch6_candidate.pt) | 已确认新对象拟合较好的实验候选 | `64890510bd22a2c43b7cbb7de31cff66632c30654d7d749d3985cdb5ea69b419` |
| [wrist71_reviewed4_epoch3_candidate.pt](../outputs/wrist71_reviewed_round2_20261025_v1/models/wrist71_reviewed4_epoch3_candidate.pt) | 固定 VAL 严格定位计数较好的实验候选 | `f058a615d465d6f7152ed45fe7c2977fa275d5c0ce8cfc2f7b123311ed746c97` |

每份约 44.3 MB，已移除优化器，保留原生双头和完整 71 类。导出前后 768 个状态张量逐值完全一致，24 张原图的预测列表与源 checkpoint 精确一致。H 的 TRAIN 基线也在同一 GPU/运行环境重新执行，计数与原 HTTP 记录一致，避免将接口坐标保留位数差异算成训练收益。

固定推理配置见 [candidate config](../configs/wrist71_reviewed_round2_candidate_v1.json)。本轮没有把实验权重改名覆盖原 `best.pt`、当前 H 或 V42。原 H SHA 为 `d99997c12ab7779ff9f1dd86988491fb318ab5794967b4a56f83645200993f12`。

## 监督与训练确实接入

完整保留原 4,713 张 TRAIN、71 类，24 张复核图的有效正例从 94 个变为 120 个；全 TRAIN 从 8,459 个有效正例变为 8,485 个。其余 4,689 张的 GT、unknown 与已审背景数组逐值一致。原 17 个纠错、415 个补标和既有 atomic patch 只应用一次，随后才替换这 24 图的最终监督，避免重复加标。

45 处待确认区域没有变成类别或背景。24 张图全部未审核内容以一个原图全幅 unknown sentinel 表达，随原生增强变换；GT 正例优先保留。原 TRAIN 审核背景的 53 个有效区域逐值保留。VAL 的 17 个负区域没有用于训练。新标签仍是 AI 交叉复核的部分监督，`human_verified=false`，不是独立人工金标准。

冻结 0–15 层、BN 与 V42 teacher，训练第 16 层起的 9,887,682 个参数，学习率 1e-5、batch=4。保留原双头 loss，新增教师几何保护只作用于这 24 图的已知 GT 框内，避免教师旧预测抵消新监督；框外仍保持全部 71 类。CPU native loss 测试和真实 GPU probe 均核验正例梯度保留、未知区域未赋类 BCE 梯度为零、teacher 的 GT 几何保护有效。

| 训练 | 审核图每轮观测次数 | 每轮总样本 | 轮次 | 实际累计审核样本 | 耗时 |
|---|---:|---:|---:|---:|---:|
| reviewed4 | 4 | 4,792 | 6 | 576 | 580.3 秒 |
| reviewed12 | 12 | 4,984 | 6 | 1,728 | 610.4 秒 |

训练前四个 batch 的零优化器反向传播 probe 覆盖全部 26 个新增和 3 个修正操作，以及原审核背景/patch。最终 best/last 的 177 个冻结参数张量、372 个 BN 缓冲与 H 逐值相同，可训张量确实更新。原始 10,732 个图像/标签文件的 SHA 全部未变。

使用有效预约 `r-783f023c` 内两张空闲 H200；其它已占用 GPU 保留，5090 用于服务的 GPU 未参与训练。本轮没有执行机器人或读取 TEST。

[训练执行报告](../outputs/wrist71_reviewed_round2_20261025_v1/training_execution_report.json) · [监督审计](../outputs/wrist71_reviewed_round2_20261025_v1/supervision_audit/cpu_supervision_audit.json) · [最终冻结审计](../outputs/wrist71_reviewed_round2_20261025_v1/training_final_audit.json)

## 连续视频回归

八段视频、1,668 帧均为已归档 TRAIN 来源，作为固定时序回归诊断；没有连续实例可见性和 ID 真值。两种检测结果仍按相同低阈值 0.10 送入 ByteTrack，真实检测展示阈值为 0.25，预测不计入真实观测覆盖。

| 诊断 | H | 强回放第 6 轮 | 轻回放第 3 轮 |
|---|---:|---:|---:|
| 原始检测含目标商品的帧数 | 401 | 402 | 401 |
| ByteTrack 真实观测含目标的帧数 | 405 | 406 | 406 |
| 目标同 ID 额外观测片段代理 | 8 | 8 | 8 |
| 同类 IoU≥0.85 重叠框对 | 0 | 0 | 0 |

汇总数的小幅增加不能掩盖逐序列回退：强回放第 6 轮在草莓酸奶左视角仍有退步；轻回放第 3 轮也有草莓酸奶左视角和 Tropicana 左视角退步。另测强回放第 4 轮同样未通过逐序列门槛。三个视频候选均不满足完整准入，线上保持 H。

[全部视频诊断](../outputs/wrist71_reviewed_round2_20261025_v1/evaluation/all_video_comparison.json)

本轮没有继续用更高学习率或 ROI 裁剪追逐这几个剩余对象：现有证据不能证明它们缺少可用网格，部分是类别混淆；同一图片的重复裁剪也不增加独立泛化证据。后续应先记录每个目标的 TAL 分配数/软标签权重，并补充这些 SKU 的近景、多视角与易混淆包装样本，再做下一轮对照。
