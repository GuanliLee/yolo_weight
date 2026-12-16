L 版 104 SKU 腕部 YOLO 权重说明
上传日期：2026-11-20；训练版本：2026-11-19 L。

权重位置：
/srv/projects/shared/yolo_weight/yolo26m_wrist_held_104sku_20261119_l_recommended.pt

配套目录：
/srv/projects/shared/yolo_weight/wrist_held_104sku_20261119_l

用途：腕部近距离商品识别，主要用于判断夹爪抓住的 SKU。模型类别 ID 为 0–103，完整类别表见 classes104.json。白盒为 Vita Extra Coconut，蓝盒为 Vita Coconut。
训练包含头部商品裁剪图与腕部图；不能把验证集结果直接解释为整幅货架中所有商品的识别率。

版本选择：本次上传当前保留的 L 基线。11 月 20 日的 N1、O1 试训出现新增退步，因此未作为本次交付权重。L 没有使用后续 M/N/O 新增数据。

已完成的评估（本次上传不重新评估）：
- 固定现场回放：447/510，87.65%，覆盖 84 类；白盒 5/7。
- 验证集商品图：1473/1549，95.09%；验证空图误报 15/210。
- 验证 mAP50–95：95.62%。验证集覆盖 103 类，缺少 Schweppes C。
- 现场回放是反复使用的开发诊断数据，与早期训练素材可能重合，不是独立验收测试。验证集包含商品裁剪图和腕部图。
- 白盒、空夹爪和部分旧类别错误仍存在，具体见 evaluation_results.json。

推理环境：此前测试使用 Python 3.10、Ultralytics 8.4.90、PyTorch 2.10.0+cu128。请在已有兼容环境执行；本次没有修改服务器 Python 环境。

图片推理命令（先按服务器要求进入分配的 GPU 环境；device=0 指该环境内的 GPU）：
python /srv/projects/shared/yolo_weight/wrist_held_104sku_20261119_l/infer.py --source /path/to/test.jpg --device 0 --output ./runs/wrist104_l

视频推理：
python /srv/projects/shared/yolo_weight/wrist_held_104sku_20261119_l/infer.py --source /path/to/video.mp4 --device 0 --output ./runs/wrist104_l

CPU 测试可改为 --device cpu。
默认参数：imgsz=640，conf=0.25，iou=0.45，end2end=False，rect=False，max_det=100。
infer.py 运行单帧 YOLO，保存带框图片/视频与标签；不包含机器人原 7 帧融合逻辑，也不实现新的 3/5 投票。
输出位于指定目录下的 predict 文件夹；已有结果时自动递增目录名。

文件：classes104.json、inference_config.json、infer.py、requirements.txt、evaluation_results.json，以及从原 L 训练目录取出的训练参数/数据说明。
本次仅新增权重和配套文件，原有权重及运行服务配置保持原状。
