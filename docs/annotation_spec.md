# 包裹实例分割与多属性标注规范（V2.1：Shapes + Attributes）

本规范用于 **Stage 1（通用包裹分割定位）+ Stage 2（局部 4 通道 RGBM 多属性识别，输出 13 维：`pkg:5 + mat:7 + dmg:1`）** 两阶段架构的数据标注与 CVAT 管理。

> **版本变更说明**：已移除 `occluded` 与 `deformed` 属性，当前仅保留 **3 个业务属性（`package_type`、`material_type`、`damage`）+ 1 个审核标记（`needs_review`）**。

---

## 1. 标注标签与多边形规则

- **唯一标签**：`package`（类型：`polygon`）
- **有效标注区域（ROI）**：
  - 仅标注**主传送带有效 ROI 内**的包裹；**不要**标注护栏外背景（如 `1536×1280` 机位右侧 `x ≥ 1200` 的黄色铁笼/金属支架/地面、2D 机位左右红色护栏外区域）、背景传送带、灯条、机械臂或人员。
  - 训练集与推理端对护栏外区域保持一致的 ROI 掩码/过滤规范，避免带外误检。
- **非包裹杂物与粘连垫片**：
  - 仅垫在或粘附在包裹下方/侧面的**散落纸板垫片、脱落面单、胶带、碎屑**，不属于独立包裹，**不要**单独勾勒为 `package`。
- **实例完整度与边界**：
  - 主传送带内露出面积约 **≥ 10%** 且肉眼可辨认为包裹的实例均需标注。
  - 被其他包裹压住时，只沿**可见部分**的真实边界勾勒多边形（不要脑补被遮挡部分）。
  - 紧邻或堆叠的多件包裹务必逐个拆开，禁止合并成一个大多边形。
  - 多边形顶点数 ≥ 3，不得自交；空图（无包裹）保持 0 个多边形，作为负样本保留。

---

## 2. 属性定义与判定优先级（共 3 个业务属性 + 1 个审核标记）

### 2.1 `package_type`（单选 `select` — 几何形状，5 类）

| 取值 | 判定标准 | 典型示例 |
|---|---|---|
| `box` | 刚性箱体形状，有明显平面和棱边 | 瓦楞纸箱、泡沫箱、`box_in_bag`（袋内明显呈方盒硬棱角） |
| `bag` | 柔性软包，无明显硬棱边，轮廓随内容物塌陷/贴合 | 普通快递塑料袋、气泡袋、扁平真空袋 |
| `mail` | 薄扁信封/文件封，规则矩形、厚度极薄、四边封口（便于业务侧直接剔除） | 顺丰/邮政牛皮纸文件封、薄平信封、塑料文件封 |
| `cylindrical` | 外观呈明显曲面/柱面，在传送带上**易滚动** | 卷成筒状的快递袋、圆筒包裹、气泡膜/纸筒卷 |
| `irregular` | 无法归入上述 4 类的异形/非标外形 | 裸露不规则物品、严重凸起且非箱/非筒的复合包裹 |

> **优先级规则**：`cylindrical > mail > box > bag > irregular`。  
> 只要外观呈明显柱面/易滚动，即使外层是塑料袋或气泡膜，也必须标 **`cylindrical` + 对应材质**；规则矩形超薄信封/文件封优先标 **`mail`**（不挑纸/塑料材质），实现几何与材质解耦。

---

### 2.2 `material_type`（单选 `select` — 表层材质/工艺，7 类）

| 取值 | 判定标准 | 典型示例 |
|---|---|---|
| `paper` | 薄纸类外包装，无明显瓦楞厚度 | 牛皮纸袋、顺丰/邮政纸质文件封（`mail`） |
| `cardboard` | 瓦楞纸板材质，具硬挺度 | 标准瓦楞纸箱、飞机盒（`box`） |
| `plastic` | 普通薄膜/快递塑料袋（PE/PVC 等） | 常规灰/白/粉/紫快递袋、套在硬盒外的塑料膜 |
| `bubble` | 表面有明显气泡颗粒感或较厚缓冲层 | 气泡袋、覆膜气泡信封（`bubble_bag`） |
| `foam` | 白色/浅色颗粒感明显泡沫材料 | EPS 泡沫箱（`bubble_box`） |
| `vacuum` | **抽真空紧绷包装**，袋面紧贴内容物、常见紧绷褶皱与高光折痕 | 真空压缩衣物袋、紧绷透明/半透真空件 |
| `other` | 不属于以上 6 类 | 编织袋、木箱、金属件、无外包装裸件 |

> **优先级规则**：**`vacuum > plastic`**。抽真空紧绷塑料包装统一标 `vacuum`，不要标 `plastic`。  
> 若纸箱外套普通快递袋（`box_in_bag`），取最外层可见材质标 `plastic`（同时 `package_type` 标 `box`）。

---

### 2.3 `damage`（复选 `checkbox` — 破损缺陷，1 维二分类）

| 取值 | 定义 | 典型视觉特征 | 示例 |
|---|---|---|---|
| `true` | **包裹存在明显破损**（物理破口或严重损毁） | 撕裂、划破、洞穿、胶带裂开/爆箱并露内容物、严重压烂开裂 | 箱角撞裂开口、塑料袋划破见衣物/内盒、严重破损封口 |
| `false` | **正常完好包裹** | 表面完整无破口（轻微折痕、自然褶皱或未破口的轻微挤压标 `false`） | 正常纸箱、普通起皱快递袋 |

---

### 2.4 `needs_review`（复选 `checkbox` — 审核分流辅助标记）

- 规则预填存在不确定性、模型低置信度、或命中高价值/稀缺类别（`cylindrical`、`mail`、`foam`、`vacuum`、`damage=true`）时自动设为 `true`。
- 审核员在 CVAT 中按 `needs_review == true` 过滤优先核对；确认全部 3 个业务属性无误后**取消勾选**。
- 该字段仅用于数据质量管理，**不作为模型预测输出**。

---

## 3. 旧 COCO 标注 → V2.1 属性映射规则

当前 5 个精标数据源（`bs`、`aq`、`cx`、`d3`、`nc`）由 [build_stage2_5src.py](file:///home/oddeye/projects/yolo-seg-attr/tools/build_stage2_5src.py) 按以下规则映射生成 Stage 2 清单（`data/stage2_5src/manifest.jsonl`）：

| 旧类别 / 条件 | `package_type` | `material_type` | `damage` | `needs_review` |
|---|---|---|---|---|
| `box` | `box` | `cardboard` | 原 `broken` | `false`（若 `broken`/`roll` 则 `true`） |
| `bubble_box` | `box` | `foam` | 原 `broken` | `false`（若 `broken`/`roll` 则 `true`） |
| `box_in_bag` | `box` | `plastic` | 原 `broken` | `true` |
| `mail` | `mail` | `paper` | 原 `broken` | `true`（核对纸封/气泡封） |
| `bag` | `bag` | 命中 `vacuum_ids.json` → `vacuum`，否则 `plastic` | 原 `broken` | 命中 `vacuum` 为 `false`，其余 `true` |
| `bubble_bag` | `bag` | 命中 `vacuum_ids.json` → `vacuum`，否则 `bubble` | 原 `broken` | 命中 `vacuum` 为 `false`，其余 `true` |
| 叠加：原 `roll == true` | 覆写为 `cylindrical` | 保持 | 保持 | `true` |
| 叠加：原 `broken == true` | 保持 | 保持 | `true` | `true`（人工核对破损） |

---

## 4. 本机 CVAT 管理与审核流程

本机已部署完整 CVAT（局域网访问 `http://10.0.0.11:8080`，本机访问 `http://localhost:8080`），并已通过 **Connected file share** 只读挂载本地数据目录（`yolo-seg-attr-data/`、`AI-Dataset/`、`ml_data/`），创建 Task 无需重复上传图片压缩包。

1. **创建 CVAT Project（导入标签规范）**：
   - 在 CVAT 界面新建 Project，切换到 **Raw** 标签页，直接粘贴 [cvat_labels.json](file:///home/oddeye/projects/yolo-seg-attr/docs/cvat_labels.json) 的内容并保存。

2. **创建 Task（直连本地共享目录）**：
   - 在 Project 下按数据源/批次创建 Task（如 `bs`、`aq`、`cx`、`d3`、`nc` 或新采集批次）。
   - 选择 **Connected file share**，直接勾选 `yolo-seg-attr-data/` 或 `AI-Dataset/` 下对应图片目录。

3. **导入预标 / 审核**：
   - 支持通过 Task → `Actions` → `Upload annotations`（格式 `CVAT 1.1` / `COCO 1.0`）导入已有标注，或使用 [stage2_prefill_cvat.py](file:///home/oddeye/projects/yolo-seg-attr/tools/stage2_prefill_cvat.py) 用 Stage 2 模型批量预填属性并自动标记低置信度样本。
   - 在 CVAT 顶部 **Filter** 中按优先级筛选审核：
     - `needs_review == true`：逐批复核，确认无误后取消勾选 `needs_review`。
     - 高价值稀缺类优先抽检：`damage == true`、`package_type == "cylindrical"`、`package_type == "mail"`、`material_type == "vacuum"`、`material_type == "foam"`。

4. **导出并回流训练**：
   - 审核完成后：`Actions` → `Export annotations` → 选择 **`CVAT for images 1.1`** 导出 `annotations.xml`（或通过 CVAT API 拉取）。
   - 同步更新 Stage 1 分割数据与 Stage 2 `manifest.jsonl`，随后在 Docker 环境中重训与评测：
     ```bash
     # Stage 2 重训（13 维 RGBM，context_scale=1.2）
     python3 train_stage2.py \
       --manifest data/stage2_5src/manifest.jsonl \
       --backbone convnext_tiny --imgsz 224 --context-scale 1.2 \
       --epochs 50 --out-dir runs/stage2/convnext_tiny_5src_cs120_13d

     # 端到端串联推理抽检
     python3 tools/infer_pipeline.py \
       --stage1 runs/stage1_seg/yolo11s_768_25x100_roi/weights/best.pt \
       --stage2 runs/stage2/convnext_tiny_5src_cs120_13d/best.pt \
       --source data/test3 --out-dir runs/pipeline_test3/check
     ```
