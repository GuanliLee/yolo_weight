头部相机三种肥皂 YOLO 数据集与模型（2026-11-05）

服务器：ligl@INTERNAL_HOST
项目目录：/opt/shared_assets/ligl/head_soap3_20261105
推荐权重：/opt/shared_assets/ligl/head_soap3_20261105/models/yolo26m_head_soap3_20261105_best.pt

任务：检测头部相机画面中所有可见的三类肥皂盒，包括货架上的商品和夹爪拿起的商品；输出矩形框、类别和置信度。
这是独立的 3 类检测模型，其编号不能套用之前的 71 类模型：
  0 = Lux Soap
  1 = Safeguard Soap
  2 = Dettol Soap

数据来源：robot@INTERNAL_HOST:/data/zerith_data/20261105_scene9999；仅使用 videos/rs/cam_high.mp4。
30 段录像，原始画面 640×480，每段等间隔抽取 12 帧，共 360 张候选。
按用户要求移除严重遮挡、只露出边角和抓取转换阶段的不清晰候选，共排除 112 张；正式数据集保留 248 张完整头部画面。
按整段录像隔离：18 段训练、6 段验证、6 段测试。每种采集任务的第 4、8 段验证，第 7、10 段测试，其余训练。
另从同一划分内生成经标注确认不含肥皂的右侧背景裁剪图，包含垃圾袋和其他盒子；裁剪图不算独立采集样本。
标注由视觉模型辅助生成，随后检查全部分段预览并复核疑难帧；不是独立人工金标准。
实际数据统计：{"train": {"images": 184, "instances": [260, 260, 266], "backgrounds": 36}, "val": {"images": 56, "instances": [88, 88, 90], "backgrounds": 6}, "test": {"images": 56, "instances": [88, 88, 90], "backgrounds": 6}}

目录：
  raw/       头部原视频和采集元数据
  dataset/   images、labels、data.yaml、train/val/test 清单
  manifests/ 抽帧来源、时间、原始任务背景、划分、类别和标注清单
  review/    标注原始回复、可视化标注预览、复核记录和测试预测
  source/    可复现抽帧、标注、构建、训练、评估和推理脚本
  reports/   含回传的训练配置、学习曲线与结果表；完整训练运行保存在 100 服务器
  models/    清晰命名的交付权重和类别表

训练服务器：INTERNAL_HOST；数据与交付权重保存服务器：INTERNAL_HOST。
100 训练运行目录：/srv/runtime/scratch/liguanli/head_soap3_20261105/yolo26m_head_soap3_v1
训练：YOLO26m，从之前的头部 sku71_v42_best.pt 迁移初始化，新建三类输出。
输入 960，batch=8，AdamW，初始学习率 0.0005，冻结前 10 层，最多 60 轮，patience=15；混合精度关闭。
轻微色彩、旋转、缩放、平移增强，mosaic=0.25；不做水平/垂直翻转。
实际完成 60 轮；按验证集选 best，固定权重后评估测试集，未依据测试集重新训练或选权重。

测试 mAP50：0.9930；mAP50-95：0.9510。
固定推理阈值 conf=0.25、NMS IoU=0.60，正确匹配要求同类且框 IoU>=0.50：
  Lux Soap: TP=88, FP=0, FN=0, precision=1.0000, recall=1.0000
  Safeguard Soap: TP=88, FP=0, FN=0, precision=1.0000, recall=1.0000
  Dettol Soap: TP=90, FP=0, FN=0, precision=1.0000, recall=1.0000
测试图构成：{'full_head': 50, 'background_crop': 6}；背景裁剪图额外误检 0 个。

评估边界：三类都来自同一天、同一固定货架，背景与摆放高度相似。按录像隔离能避免同段帧混用，但不能据此证明对新机位、新货架或不同包装版本的泛化。
抓取移动画面存在模糊与遮挡，框定位指标也受模型辅助标注的误差影响。
这是本场景首版，尚未替换机器人线上模型。

在 102 上推理：
cd /opt/shared_assets/ligl/head_soap3_20261105
CUDA_VISIBLE_DEVICES=GPU-eec0cab7-0a2a-a75b-b3aa-262ce1206556 /opt/shared_assets/ligl/wrist42_training_20261027/runtime/yolo_python source/infer.py /path/to/images --device 0 --output predictions
CPU：将 --device 0 改为 --device cpu，并可省略 CUDA_VISIBLE_DEVICES。
输入支持图片、目录、视频；输出标注 JPG 和 detections.jsonl。默认 imgsz=960、conf=0.25、rect=False、end2end=False。
已在 102 上用交付权重和上述脚本完成 CPU 实际推理检查：1 张测试图检出 6 个目标，三类各 2 个。
训练环境：Ultralytics 8.4.90；PyTorch 2.10.0+cu128；Python 3.10.19。

训练复现需使用本目录 data.yaml、相同源模型和 source/train.py；旧源模型的 NumPy pickle 模块名兼容处理已记录在 train.py 中。
