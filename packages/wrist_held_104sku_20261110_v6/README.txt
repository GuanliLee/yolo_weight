104-SKU wrist held-object candidate — 2026-11-10

Weight on H200 / 101:
/srv/projects/shared/yolo_weight/yolo26m_wrist_held_104sku_20261110_v6_candidate.pt
Support folder:
/srv/projects/shared/yolo_weight/wrist_held_104sku_20261110_v6/

用途：夹爪闭合后、商品抬离货架、背景较空旷时的腕部单帧识别。
框架：Ultralytics YOLO26m；实际104类均有训练样本，保留原始ID 0..103。
最终保留原101类参数与共享骨干、框回归和统计量；新增ID88/98取新增类训练第2轮的分类输出参数，ID97取第3轮。合并后是一份原生YOLO权重，并重新完成完整开发集/回归评估。
ID97 Tropicana Apple 同时包括 Strawberry Orange 和 Fruit Medley 两款包装。
新增 ID88 Strawberry Ginger Ale、ID97 Tropicana Apple、ID98 Tropicana Pineapple。
训练服务器100，物理GPU6；训练图片（不计重采样重复）7626张，其中负样本726张。
ID88仅有20张完整包装辅助训练裁剪图，无通过筛选的闭爪持物正样本；绿色罐身上部与普通姜汁汽水相似，当前视角不能保证分辨。

独立预留录像测试：420/481 = 87.32%；闭爪空手误报0/0 = 未覆盖。
实际覆盖95类，269帧未满足既定质量/操作窗口条件，未纳入主指标。缺失测试类别见fresh_test_coverage.json。
标注为GPT5.6辅助及助手视觉复核，并非人工金标准；数据来自已有录像，不代表新的线上场景验收。
本批独立测试没有实际闭合空夹爪样本，不能从0/0得出零误报。
这是现场测试候选版，尚未宣称104类均达95%或已正式验收。各类分母和结果见网页报告。

推理命令（在已有YOLO环境运行，ultralytics==8.4.90）：
cd /srv/projects/shared/yolo_weight/wrist_held_104sku_20261110_v6
python infer_wrist104.py --weights ../yolo26m_wrist_held_104sku_20261110_v6_candidate.pt --source /path/to/images --device 0 --output results_104 --save-images

--source支持图片、目录或视频；无可见GPU时用--device cpu。
固定参数：imgsz=640, conf=0.25, iou=0.45, max_det=100, rect=False, end2end=False。
沿用held_policy.json选择腕部夹持区域内的候选框；不修改你已有的五帧三票逻辑。
no_reliable_detection只表示未检出可靠目标，不等同于确认夹爪为空。
请使用随附classes104.json，不要套用旧42/71类表。

报告：wrist104_training_report.html，双击打开，无需登录、无需网络。
完整分母、训练覆盖、模型来源及固定评估参数均保存在本目录JSON文件。
