# 机器人商品识别 · YOLO 权重与推理

本仓库提供机器人头部和腕部相机的商品识别模型，以及实拍货架、Isaac 仿真和桌面任务的配套文件。YOLO 在输入图像中定位商品，输出边界框、SKU 和置信度。通用头部模型还提供可选的裁图分类与检测框复核流程。

## 选哪个模型

| 使用场景 | 推荐权重或方案 | 正确识别率 | 验证范围 |
| --- | --- | ---: | --- |
| 桌面头部 · 抓取和放置 | [2026-12-16 放置优化版](weights/table/yolo26m_table_head_104sku_20261216_place_best.pt) · 单 YOLO | **91.94%**（719/782） | 198 张头部图，覆盖 97 个 SKU |
| 桌面头部 · 放置阶段 | [同一放置优化版](weights/table/yolo26m_table_head_104sku_20261216_place_best.pt) · 单 YOLO | **90.11%**（328/364） | 上述测试中的 100 张放置图 |
| 桌面头部 · 抓取阶段 | [同一放置优化版](weights/table/yolo26m_table_head_104sku_20261216_place_best.pt) · 单 YOLO | **93.54%**（391/418） | 上述测试中的 98 张抓取图 |
| 腕部 · 近景商品与夹持物 | [Itoen / Ginger Ale R 版](weights/wrist/yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt) · 单 YOLO | **95.22%**（1475/1549） | 腕部正样本验证，覆盖 103 个 SKU |
| 头部 · 通用商品 | [Focus4 检测权重](weights/head/yolo26m_head_104sku_20261122_focus4.pt) · 单 YOLO | **91.79%**（1073/1169） | 129 张头部验证图，覆盖 104 个 SKU |
| 头部 · 通用商品加强识别 | [Focus4 完整复核包](packages/head_104sku_20261122_focus4_candidate/) · YOLO + 裁图分类与框复核 | **95.64%**（1118/1169） | 同一批 129 张头部验证图 |
| 实拍主货架 · 远景 | [2026-12-01 实拍货架版](weights/shelf/yolo26m_shelf_head_104sku_20261201_real_reviewed.pt) · 单 YOLO | **92.71%**（445/480） | 主货架前三层清晰可见的前排商品 |
| Isaac 仿真货架 | [实拍与仿真联合训练版](weights/isaac/yolo26m_isaac_104sku_20261124_real_sim.pt) · 单 YOLO | **90.97%**（655/720） | 15 张仿真留出图，覆盖 24 个 SKU |

正确识别率按`位置与 SKU 均匹配的商品数 ÷ 已标注商品数`计算。上述模型的权重类表包含 104 个 SKU，实际参测范围见表。各场景的相机、样本和推理流程不同，选型时优先匹配自己的相机和任务。同批头部验证中，Focus4 完整复核比单 YOLO 多认对 45 件商品。

桌面放置版从抓取与放置录像补入 58 张经过筛选的训练图，重点补充 Arizona Raspberry Tea 和 Monster Black，再用同一组 198 张图复测。全批认对 719 件，错认 39 件，漏检 24 件，另有 25 个额外误报。放置场景的逐 SKU 结果可以查阅[复测表](evaluation/table_place_20261216_per_sku.csv)。

## 安装与下载

需要 Python、Git 和 Git LFS。下面以 **Bash** 为例，命令在仓库根目录执行。GPU 推理环境的 PyTorch 构建需与主机驱动兼容。交付记录使用 Ultralytics 8.4.90。

只试桌面单 YOLO 时，可以按需下载一份权重。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/GuanliLee/yolo_weight.git
cd yolo_weight

git lfs pull --include="weights/table/yolo26m_table_head_104sku_20261216_place_best.pt"
python -m pip install ultralytics==8.4.90
```

测试其他单 YOLO 权重时，把 `--include` 改成表中对应的 `weights/...` 路径。需要全部权重及发布包时运行 `git lfs pull`。

## 推理示例

### 桌面头部 · 单 YOLO

将 `source` 换成你的头部相机原图路径，也可以输入图片目录。命令保存带框结果图，以及含类别 ID、归一化边界框和置信度的文本文件。运行结束后，终端会显示输出目录。

```bash
yolo predict \
  model=weights/table/yolo26m_table_head_104sku_20261216_place_best.pt \
  source=/path/to/table_image.jpg \
  imgsz=960 conf=0.10 iou=0.45 rect=False end2end=False \
  agnostic_nms=True max_det=180 device=0 \
  save=True save_txt=True save_conf=True
```

`imgsz=960` 控制网络的推理尺寸，`conf=0.10` 是该桌面版本的评估阈值。`iou=0.45` 用于去重，桌面评估时匹配预测框与人工标注框的 IoU 阈值是 `0.50`。`device=0` 选择第一张可见 GPU，CPU 测试可用 `device=cpu`。

### 腕部 · 图片或视频

输入腕部相机的图片或视频。配套脚本采用 `imgsz=640`、`conf=0.25` 和 `iou=0.45`，保存检测结果及置信度。

```bash
git lfs pull --include="weights/wrist/yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt"

python packages/wrist_104sku_20261120_itoen_ginger_r/infer.py \
  --source /path/to/wrist_video.mp4 \
  --weights weights/wrist/yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt \
  --device 0 --output runs/wrist104_r
```

### 头部通用 · Focus4 完整复核

YOLO 生成候选框后，分类模型根据框内裁图复核 SKU，框质量模型用于筛选候选框。运行完整流程需要包内的检测权重、辅助权重、配置与 `teacher/` 文件。脚本输出标注图和 JSON。

```bash
HEAD_PACKAGE=packages/head_104sku_20261122_focus4_candidate
git lfs pull --include="${HEAD_PACKAGE}/**"

python "${HEAD_PACKAGE}/infer_head104_retention.py" \
  --model-dir "${HEAD_PACKAGE}" \
  --source /path/to/head_images \
  --output runs/head_focus4 --device cuda:0
```

Focus4 单 YOLO 与 Isaac 仿真版的命令见[模型使用说明](docs/YOLO_MODELS.md#推理用法)。实拍货架包提供[单图推理脚本](packages/shelf_head_reviewed_20261201/predict.py)，输出商品 SKU、坐标和置信度。

## 仓库目录

| 目录或文件 | 内容 |
| --- | --- |
| [`weights/table/`](weights/table/) | 桌面抓取和放置用的头部相机检测权重 |
| [`weights/head/`](weights/head/) · [`weights/wrist/`](weights/wrist/) | 通用头部及腕部检测权重 |
| [`weights/shelf/`](weights/shelf/) · [`weights/isaac/`](weights/isaac/) | 实拍货架与 Isaac 仿真检测权重 |
| [`weights/desk/`](weights/desk/) · [`weights/soap/`](weights/soap/) | 桌面 8 SKU 分割与 3 类肥皂专项权重，各用自己的类表 |
| [`weights/auxiliary/`](weights/auxiliary/) | 裁图分类、检测框质量复核等辅助权重，按配套流程加载 |
| [`packages/`](packages/) | 按版本归档的推理脚本、类表、参数和评估文件，保留脚本依赖的相对路径 |
| [`evaluation/`](evaluation/) | 桌面版本的逐 SKU 测试数据 |
| [`weights/manifest.json`](weights/manifest.json) · [`weights/SHA256SUMS`](weights/SHA256SUMS) | 统一文件名、历史别名和 SHA-256 校验值 |

需要从旧文件名查新路径时，使用[完整权重索引](docs/WEIGHT_CATALOG.md)。按包调用时，以对应的类表和推理配置为准。
