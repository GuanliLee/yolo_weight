Wrist held-object YOLO: field-test candidate, 2026-11-10

建议先测：yolo26m_wrist_held_101sku_104ids_20261110_v5_candidate.pt
稳定对照：yolo26m_wrist_held_101sku_104ids_20261110_v3b_baseline.pt

用途：夹爪闭合后、商品已抬离货架、背景相对空旷时的腕部商品识别。
基础框架：Ultralytics YOLO26m，原生可加载权重，保留104个原始类别ID，实际训练/启用101类。
暂缓ID：88 Strawberry Ginger Ale、97 Tropicana Apple、98 Tropicana Pineapple。
请使用本目录classes104.json；不要套用旧42类或71类的类别表。

当前完成的对比（相同图片、相同推理参数）：
1. 已观察过的闭合后主窗口：309张正样本。
   V3B：286/309 = 92.56%；V5候选：293/309 = 94.82%。
2. 全部已观察的回归集合：3548张正样本 + 868张空夹爪图片。
   V3B：3337/3548 = 94.05%；V5候选：3346/3548 = 94.31%。
   空夹爪误报：V3B 65/868；V5候选 42/868。
   旧76类正确数：V3B 2701/2869；V5候选 2694/2869，净少对7张。

因此该版用于现场测试，尚不作为正式验收版。新一轮清晰夹持数据的训练与独立验证仍在推进。
上述是单帧结果，不能换算为“五帧三票”的真实成功率；空夹爪集合主要是历史/较早阶段画面，不能据此宣称闭合抓空已充分验证。
标签来自模型辅助标注及视觉复核，并非人工金标准。

推理环境：训练与评估使用ultralytics==8.4.90。请在已有YOLO Python环境中运行；requirements.txt列出对应版本。

测试V5：
cd /srv/projects/shared/yolo_weight/wrist_held_101sku_20261110_test
python infer_wrist101.py --weights ../yolo26m_wrist_held_101sku_104ids_20261110_v5_candidate.pt --source /path/to/test_images --device 0 --output results_v5 --save-images

测试V3B对照：
python infer_wrist101.py --weights ../yolo26m_wrist_held_101sku_104ids_20261110_v3b_baseline.pt --source /path/to/test_images --device 0 --output results_v3b --save-images

--source可以是单张图片、图片目录或视频。没有GPU时可用--device cpu。GPU编号由你当前环境的可见设备决定。
脚本逐帧输出held_predictions.jsonl，held_object为识别结果；no_reliable_detection表示没有可靠检测，不等同于确认空夹爪。
推理参数固定为imgsz=640, conf=0.25, iou=0.45, rect=False, end2end=False, max_det=100，并使用held_policy.json选择夹持区域目标。
如直接集成YOLO，请保持这些参数与101个启用ID；原有五帧三票逻辑继续由现有程序处理。

MODEL_INFO.json记录权重来源与评估参数；known_regression_metrics.json记录对比明细。旧权重与在线服务没有覆盖或改动。
