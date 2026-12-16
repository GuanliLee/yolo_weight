# YOLO 权重与评估说明

整理日期为 2026-12-16。检测部署以权重文件名、配套脚本和推理参数为准。使用独立分类或复核的方案时，按对应发布包加载辅助权重。

## 权重清单

| 场景 | 权重文件 | 配套内容 |
| --- | --- | --- |
| **头部相机 · 桌面抓取和放置** | [`yolo26m_table_head_104sku_20261216_place_best.pt`](../weights/table/yolo26m_table_head_104sku_20261216_place_best.pt) | 101 的 YOLO 共享目录。单 YOLO，104 类 |
| **腕部相机 · 近景及夹持物** | [`yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt`](../weights/wrist/yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt) | 101 的 YOLO 共享目录。脚本位于 `wrist_104sku_20261120_itoen_ginger_r/` |
| **头部相机 · 通用商品** | [`yolo26m_head_104sku_20261122_focus4.pt`](../weights/head/yolo26m_head_104sku_20261122_focus4.pt) | 101 的 YOLO 共享目录。完整复核流程位于 `head_104sku_20261122_focus4_candidate/` |
| **头部相机 · 实拍主货架远景** | [`yolo26m_shelf_head_104sku_20261201_real_reviewed.pt`](../weights/shelf/yolo26m_shelf_head_104sku_20261201_real_reviewed.pt) | 12 月 1 日货架评估交付包。单 YOLO，104 类 |
| **固定机位 · 展会双货架** | [`yolo26m_shelf_cctv_104sku_20261204_refined.pt`](../weights/shelf/yolo26m_shelf_cctv_104sku_20261204_refined.pt) | 12 月 4 日货架专项交付包。适用于固定机位画面的两侧货架 |
| **Isaac 仿真货架** | [`yolo26m_isaac_104sku_20261124_real_sim.pt`](../weights/isaac/yolo26m_isaac_104sku_20261124_real_sim.pt) | 101 的 YOLO 共享目录。单 YOLO，实拍与仿真联合训练 |
| **桌面 8 类 SKU 分割** | [`yolo26l_desk_8sku_20261103_incremental_seg.pt`](../weights/desk/yolo26l_desk_8sku_20261103_incremental_seg.pt) | 101 的 YOLO 共享目录。使用 `desk_drinks8_aug_v2/` 中的类表、推理脚本和后处理 |
| **头部相机 · 三类肥皂** | [`yolo26m_head_3sku_20261105_soap.pt`](../weights/soap/yolo26m_head_3sku_20261105_soap.pt) | 三类肥皂交付包。类序是 Lux Soap、Safeguard Soap、Dettol Soap |

克隆后在仓库根目录运行 `git lfs pull`，即可取回 `weights/` 和配套包里的权重。下面的 Bash 命令使用 `REPO_DIR=.` 指向当前仓库。

## 推理用法

已验证的推理环境使用 Ultralytics 8.4.90。安装 PyTorch 时按目标主机的 GPU 驱动和 CUDA 环境选用兼容构建。读取模型的 `names` 或交付目录中的类表可获取类别编号，桌面 8 类和三类肥皂模型分别使用自己的类表。

以下命令在仓库根目录执行。

```bash
REPO_DIR=.
```

### 桌面头部相机

使用头部 RGB 原图。推荐权重在整图上运行一次 YOLO。下面的命令输出检测图，并把类别编号、归一化框和置信度保存到文本文件。

```bash
REPO_DIR=.
yolo predict \
  model="${REPO_DIR}/weights/table/yolo26m_table_head_104sku_20261216_place_best.pt" \
  source=/path/to/table_images \
  imgsz=960 conf=0.10 iou=0.45 rect=False end2end=False \
  agnostic_nms=True max_det=180 device=0 save=True save_txt=True save_conf=True
```

桌面放置优化版的 SHA-256 为 `2802913f6fbd44085a0c4e35a2b32d31cd6265cfaa951454f37819f89ba99aae`。在 Linux 上用 `sha256sum` 核对权重。

### 腕部相机

腕部 R 版的配套脚本支持图片和视频。脚本使用 `imgsz=640`、`conf=0.25`、`iou=0.45`。现场 7 帧回放成绩包含上游多帧判定。

```bash
python "${REPO_DIR}/packages/wrist_104sku_20261120_itoen_ginger_r/infer.py" \
  --source /path/to/wrist_video.mp4 --weights "${REPO_DIR}/weights/wrist/yolo26m_wrist_104sku_20261120_itoen_ginger_r.pt" --device 0
```

### 头部通用商品

Focus4 的单 YOLO 命令如下。

```bash
yolo predict \
  model="${REPO_DIR}/weights/head/yolo26m_head_104sku_20261122_focus4.pt" \
  source=/path/to/head_images \
  imgsz=960 conf=0.25 iou=0.45 end2end=False device=0 save=True
```

完整流程依赖发布包里的 SKU 分类、框质量复核和 `teacher/` 文件。使用发布包目录作为 `--model-dir`。

```bash
HEAD_PACKAGE="${REPO_DIR}/packages/head_104sku_20261122_focus4_candidate"
python "${HEAD_PACKAGE}/infer_head104_retention.py" \
  --model-dir "${HEAD_PACKAGE}" --source /path/to/head_images \
  --output /path/to/predictions --device cuda:0
```

### 实拍主货架与 Isaac 仿真

下面的命令用于 Isaac 联合训练版。测试 12 月 1 日实拍主货架权重时，填写对应发布包中的模型路径。

```bash
yolo predict \
  model="${REPO_DIR}/weights/isaac/yolo26m_isaac_104sku_20261124_real_sim.pt" \
  source=/path/to/shelf_images \
  imgsz=1280 conf=0.25 iou=0.45 rect=False end2end=False \
  max_det=200 device=0 save=True
```

## 桌面放置版变更与复测

本轮新增 58 张经筛选的训练图，其中 40 张来自放置阶段。新增标注包含 20 个 Arizona Raspberry Tea 和 8 个 Monster Black 实例。先在训练集上微调两个 SKU 的分类输出，再用固定的 198 张图复测各种更新幅度。推荐权重按放置成绩和回归检查选出。

| 评估项 | 上一版 | 2026-12-16 放置优化版 |
| --- | ---: | ---: |
| 桌面全部 198 张图 | 711/782 · 90.92% | **719/782 · 91.94%** |
| 放置场景 100 张图 | 320/364 · 87.91% | **328/364 · 90.11%** |
| 抓取场景 98 张图 | 391/418 · 93.54% | 391/418 · 93.54% |
| 放置 · Arizona Raspberry Tea | 3/9 | **9/9** |
| 放置 · Monster Black | 0/2 | **2/2** |
| 全批错认 / 漏检 / 额外误报 | 45 / 26 / 25 | **39 / 24 / 25** |

198 张图覆盖 97 个 SKU。除两类重点商品之外的 95 个参测 SKU 均通过逐类检查，认对件数达到上一版水平，错报件数未增加。另两组历史评估中，Arizona Fruit Punch 和 Starry Soda 各少认对 1 件。Monster Black 的放置结果目前来自 2 个样本。

## 指标和适用范围

| 评估 | 正确识别率 | 样本范围 |
| --- | ---: | --- |
| 桌面放置优化版 | **91.94%** | 198 张桌面头部图，97 个参测 SKU，782 件商品。供版本回归比较 |
| 腕部 R 版验证 | **95.22%** | 1,549 个腕部正样本，103 个参测 SKU |
| 腕部 R 版现场回放 | **87.84%** | 510 个目标与手别案例，84 个参测 SKU，采用 7 帧判定 |
| Focus4 单 YOLO | **91.79%** | 129 张头部历史验证图，104 个参测 SKU，1,169 件商品 |
| Focus4 完整复核 | **95.64%** | 同一批 129 张头部验证图，运行配套分类和框复核 |
| 实拍主货架复核版 | **92.71%** | 480 件主货架前三层的清晰前排商品 |
| 展会双货架专项版 | **82.27%** | 6 个不同场景，认对 399/485 件 |
| Isaac 联合训练版 | **90.97%** | 15 张仿真留出图，24 个参测 SKU，认对 655/720 件 |

**正确识别率**按同时匹配商品位置和 SKU 的件数除以已标注商品数。错认指匹配到了商品位置但 SKU 不符，漏检指已标注商品没有匹配框。额外误报指评分范围内没有对应标注的预测框。桌面评估的框匹配使用 IoU 0.50，预测按置信度 0.10 计分。

桌面数据按源录像划分训练与测试，标注由视觉模型辅助完成，并复核了重点错例。198 张图用于多版回归筛选。现场补货验收以新录像为准，使用原始相机分辨率和实际光照，并覆盖未参测的 SKU。货架远景分数的计分区域是主货架前三层的清晰前排商品。曾经的仿真 **48/48** 来自一张主货架图及配套分类复核流程。

[返回快速开始](../README.md)
