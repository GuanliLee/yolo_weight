# Head-camera104-SKU YOLO26m, focus v3

试用候选：整体分数提高，但尚未通过全部旧类别与重点组保留检查。不要当作已验收的正式替代版。

用途：头部相机整图检测104种商品，重点优化白盒Vita Extra Coconut、ClipLight、Dr Pepper与Arizona。类别ID保持不变，蓝盒Vita Coconut9、白盒Vita Extra Coconut95分开。

权重文件：yolo26m_head_104sku_20261122_focus_candidate.pt
选中检查点：head_focus_deep_last
训练：100服务器物理6卡，先解冻后部颈部（冻结前19个模块），再解冻更深层（冻结前10个模块）。特征层BN运行统计保持，全部104类数据回放。具体超参数及实际训练轮数见各阶段audit。

训练文件2444张，其中真实头部整图2308张；新加入318张API标注整图，来自197段新训练录像。另有104张商品参考裁剪和32张空白背景裁剪，不算新增头部整图。670个旧训练目标标签并行独立复核，修正用于第二阶段；此选中检查点是否已经合入旧标签修正：True。原始数据文件和验证标签不覆盖修改。

固定129张未遮罩验证图、1169商品框：正确1058，错认44，漏检67，额外误报68。SKU召回率90.50%、精确率90.43%、F1 90.47%。IoU>=.50且SKU相同才算正确。未通过全部保留条件。其他类别正确数减少：Panda Toy 19→18；Cestbon 12→11。Arizona组正确58/73，基线59/73；该组错误预测13，基线10。旧权重继续保留。 单个案例变化见逐例报告。

推理：
```bash
python infer_head104.py --source /path/to/head.jpg --device 0 --output /path/to/results
```
参数imgsz960、conf.25、iou.45、rectFalse、end2endFalse、max_det100。使用原生Ultralytics模型，无在线API依赖。已验证环境见environment_versions.json。文件可以放在本脚本同目录，或共享yolo_weight根目录。
类别表随权重提供，推理读取权重内的model.names；不要继续使用旧71类脚本硬编码的类别表。

API标注模型gpt-6.1-sol，结合独立商品裁剪复核与助手样图检查，不是人工金标准。只计入可确认SKU的商品，未知/严重遮挡区域单独忽略。开发集不是新现场验收；不可把原生遮罩验证mAP当作这里的现场准确率。历史初始化模型全部训练来源未重新审计。

本版本为独立测试权重，没有自动替换现有服务或腕部R模型。
