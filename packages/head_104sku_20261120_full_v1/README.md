# Head-camera104-SKU YOLO test candidate

用途：头部相机货架整图检测，同一张图识别多个商品。基础框架为原生 Ultralytics YOLO26m，104类英文类别表见 classes104.json。

权重：/home/liguanli/wrist104_20261109/head104_full_20261120/release_head104_full_v1/yolo26m_head_104sku_20261120_full_v1_best.pt
本轮选中检查点：head_best，原始位置：/home/liguanli/wrist104_20261109/head104_full_20261120/runs/head104_full_v1/weights/best.pt。

训练在100服务器物理6卡完成。头部训练整图1932张，其中独立录像关键帧503张、光流及外观一致性筛选的真实相邻帧1429张；另有104张旧训练商品参考裁剪和32张空白背景裁剪，总训练文件2068张。相邻帧不等于新增独立场景。

原始头部验证图129张、已确认商品框1169个，正确1021、错认59、漏检89、额外误报80。工作点conf≥0.25、IoU≥0.50；SKU召回率87.34%，精确率88.02%，F1 87.68%。完整逐类统计与退步项见 evaluation_summary.json。

实际头部训练覆盖104/104类，验证覆盖104/104类。标注来自gpt-6.1-sol API与助手复核，不是人工金标准；无法确认的包装区域记录为忽略区。主指标在未遮罩原图计算，原生遮罩验证mAP仅为辅助指标。

数据按录像隔离。历史头部71类模型作为初始化，保留70个同名类别；旧34类ENONE没有错误映射成现在的旺仔牛奶。历史初始化权重的全部训练来源未重新审计，本轮属于既有场景开发集比较，不能代替新现场验收。

推理示例：
```bash
cd /home/liguanli/wrist104_20261109/head104_full_20261120/release_head104_full_v1
/home/liguanli/wrist104_20261109/runtime/venv/bin/python infer_head104.py --source /path/to/head.jpg --device cpu --output /path/to/results
```

参数：imgsz=960 conf=0.25 iou=0.45 rect=False end2end=False max_det=100。
无需沿用旧71类脚本的类别表或框校正。现有腕部R模型及服务未替换。

追加试验：现场新增58张清晰训练帧，唯一训练文件2126张、真实头部整图1990张；现场图4倍采样，追加低学习率训练12轮。与基础版在同129张原图对比，追加版正确1026框但误报增加，未通过综合保留条件，最终仍推荐基础版（正确1021框）。最新对比见evaluation_summary.json和离线HTML报告。

较新现场25张原图：正确114/161商品，SKU召回率70.81%、精确率74.03%；当前整体87.34%召回不等于新现场同等效果，建议继续收集不同环境。
