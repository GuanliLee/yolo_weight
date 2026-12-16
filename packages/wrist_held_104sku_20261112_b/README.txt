104-SKU wrist held-object test candidate — 2026-11-12

权重路径：/srv/projects/shared/yolo_weight/yolo26m_wrist_held_104sku_20261112_b_epoch03_candidate.pt
配套目录：/srv/projects/shared/yolo_weight/wrist_held_104sku_20261112_b/
原始模型：100服务器 /home/liguanli/wrist104_20261109/v7_clear104_20261111/models/reviewed_b_epoch03.pt
状态：用户要求上传的现场测试候选，不是已验收正式版。V6 权重继续保留用于对照。

用途：腕部相机单帧商品识别，优先在夹爪闭合、已抬离货架且背景较空旷时使用。
框架：Ultralytics YOLO26m，104 类，原始 ID 0..103。使用本目录 classes104.json。
蓝盒 Vita Coconut 与白盒 Vita Extra Coconut 为不同类别，不合并。
Tropicana Apple 包含用户确认的 Strawberry Orange / Fruit Medley 两款包装。

相同开发集对比：1454张有物体图片 + 194张空夹爪图片。
V6：1365/1454 = 93.88%；空夹爪误报7/194。
本轮B第3轮：1376/1454 = 94.64%；空夹爪误报2/194。
27张改对、16张退步；13类正确张数减少，未通过各类均不退步条件。
固定45张现场困难诊断：V6正确2张，本轮正确3张；白盒3张仍为0/3。
以上开发/已暴露困难诊断结果不是独立现场准确率，不代表已经达到95%+。
104类均参加训练；开发正样本只覆盖102类，Schweppes C和Arizona Green Tea无本轮开发正样本。

推理命令（先激活现有YOLO环境，ultralytics==8.4.90）：
cd /srv/projects/shared/yolo_weight/wrist_held_104sku_20261112_b
python infer_wrist104.py --weights ../yolo26m_wrist_held_104sku_20261112_b_epoch03_candidate.pt --source /path/to/test_images --device 0 --output results_b_epoch03 --save-images

V6同参数对照：
python infer_wrist104.py --weights ../yolo26m_wrist_held_104sku_20261110_v6_candidate.pt --source /path/to/test_images --device 0 --output results_v6 --save-images

--source 支持单图、目录和视频；无可见GPU时用 --device cpu。
--device 0 指当前进程可见的第1张GPU，请遵守服务器现有设备分配。
输出：held_predictions.jsonl（最终夹持物结果）及逐帧效果图。
no_reliable_detection 仅表示没有可靠目标，不等同于确认夹爪为空。
参数：imgsz=640, conf=0.25, iou=0.45, max_det=100, rect=False, end2end=False。
沿用 held_policy.json 选择腕部夹持物；没有加入或修改五帧三票逻辑。

wrist104_visual_report_20261112.html 是离线实图报告，159张真实图片，打开无需登录。
MODEL_INFO.json 为来源、参数及已知限制；requirements.txt 为原实验依赖版本。
本次仅新增候选文件与配套资料，没有修改在线服务加载路径或覆盖V6。
