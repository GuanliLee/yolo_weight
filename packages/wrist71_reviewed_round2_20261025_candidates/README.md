# 腕部补标微调实验权重

两组各6轮已实际训练完成。这两份是实验候选，仍有类别/视频序列回退，未替换线上H。

- wrist71_reviewed12_epoch6_candidate.pt：补标TRAIN目标匹配17→20/26；固定VAL匹配925/911/812（IoU .5/.75/.9）。
- wrist71_reviewed4_epoch3_candidate.pt：补标TRAIN目标18/26；固定VAL925/910/813。
- 同配置H基线：VAL925/910/810。新26的提升是训练拟合，不是独立泛化成绩。

推理固定Ultralytics8.4.90、FP32、imgsz640、rect=False、end2end=False、conf=.25、iou=.45、max_det100，输出raw_xyxy。保留71类和原生双头；每份44.3MB，已去优化器，导出与源checkpoint状态和24图输出精确一致。

当前推荐服务仍为192.168.10.103:7994检测及7995跟踪，权重H d99997c12ab7779ff9f1dd86988491fb318ab5794967b4a56f83645200993f12。详细记录见本目录experiment_report.md和inference_config.json。
