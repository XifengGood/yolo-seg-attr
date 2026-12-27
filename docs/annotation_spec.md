# 包裹实例分割与多属性标注规范（V2：Shapes + Attributes）

本规范用于 **Stage 1（通用包裹分割定位）+ Stage 2（局部 4 通道 RGBM 多属性识别）** 两阶段架构的数据标注与 CVAT 管理。

---

## 1. 标注标签与多边形规则

- **唯一标签**：`package`（类型：`polygon`）
- **标注区域**：仅标注主传送带有效 ROI 内的包裹；**不要**标注背景传送带、金属/红色机架、灯条、地面杂物、机械臂或人员。
- **实例完整度**：
  - 主传送带内露出面积约 **≥ 10%** 且肉眼可辨认为包裹的实例均需标注。
  - 被其他包裹压住时，只沿**可见部分**的真实边界勾勒多边形（不要脑补被遮挡部分）。
  - 紧邻多件包裹务必逐个拆开，禁止合并成一个大多边形。
  - 多边形顶点数 ≥ 3，不得自交；空图（无包裹）保持 0 个多边形，作为负样本保留。

---

## 2. 属性定义与判定优先级（共 5 个业务属性 + 1 个审核标记）

### 2.1 `package_type`（单选 `select` — 几何形状）

| 取值 | 判定标准 | 典型示例 |
|---|---|---|
| `box` | 刚性箱体形状，有明显平面和棱边 | 纸箱、泡沫箱、`box_in_bag`（袋内明显呈方盒硬棱角） |
| `bag` | 柔性软包，无明显硬棱边，轮廓随内容物塌陷/贴合 | 普通快递塑料袋、气泡袋、扁平真空袋 |
| `mail` | 薄扁信封/文件封，规则矩形、厚度极薄、四边封口（便于业务侧直接剔除） | 顺丰/邮政牛皮纸文件封、气泡信封、塑料文件封 |
| `cylindrical` | 外观呈明显曲面/柱面，在传送带上**易滚动** | 卷成筒状的快递袋、圆筒包裹、气泡膜卷筒 |
| `irregular` | 无法归入上述 4 类的异形/非标外形 | 裸露不规则物品、严重凸起且非箱/非筒的复合包裹 |

> **优先级规则**：`cylindrical > mail > box > bag > irregular`。  
> 只要外观呈明显柱面/易滚动，即使材质是塑料袋也必须标 **`cylindrical` + `plastic`**；规则矩形超薄信封/文件封优先标 **`mail`**（不挑纸/气泡/塑料材质），实现几何与材质彻底解耦。

---

### 2.2 `material_type`（单选 `select` — 表层材质/工艺）

| 取值 | 判定标准 | 典型示例 |
|---|---|---|
| `paper` | 薄纸类外包装，无明显瓦楞厚度 | 牛皮纸袋、顺丰/邮政纸质文件封（`mail`） |
| `cardboard` | 瓦楞纸板材质，具硬挺度 | 标准瓦楞纸箱、飞机盒（`box`） |
| `plastic` | 普通薄膜/快递塑料袋（PE/PVC 等） | 常规灰/白/粉快递袋、套在硬盒外的塑料膜 |
| `bubble` | 表面有明显气泡颗粒感或较厚缓冲层 | 气泡袋、覆膜气泡信封（`bubble_bag`） |
| `foam` | 白色/浅色颗粒感明显泡沫材料 | EPS 泡沫箱（`bubble_box`） |
| `vacuum` | **抽真空紧绷包装**，袋面紧贴内容物、常见高光折痕 | 真空压缩衣物袋、紧绷透明/半透真空件 |
| `other` | 不属于以上 6 类 | 编织袋、木箱、金属件、无外包装裸件 |

> **优先级规则**：**`vacuum` > `plastic`**。抽真空紧绷塑料包装统一标 `vacuum`，不要标 `plastic`。  
> 若纸箱外套普通快递袋（`box_in_bag`），取最外层可见材质标 `plastic`（同时 `package_type` 标 `box`）。

---

### 2.3 `occluded`（CVAT 原生多边形属性 — 快捷键 `Q` — 他物遮挡）

- `true`（虚线边框）：当前包裹被**其他包裹**（或传送带上其他异物）压住、遮挡。
- `false`（实线边框）：未被其他包裹遮挡。

> **重要界线**：仅被**画面边缘截断**（出框）**不算** `occluded`，必须保持 `false`。  
> **标注方式**：直接使用 CVAT 内置原生 `occluded` 属性（选中包裹按 **`Q`** 键一键切换，画布显示虚线），不再保留重复的右侧自定义勾选框。导出 CVAT 1.1 XML 时对应 `<polygon occluded="0|1">`。

---

### 2.4 `damage` 与 `deformed`（复选 `checkbox` — 完整性缺陷，可同时为 `true`）

| 属性 | 定义 | 典型视觉特征 | 示例 |
|---|---|---|---|
| `damage` | **表面完整性受损**（有物理破口） | 撕裂、划破、洞穿、胶带裂开/爆箱并露内容物 | 箱角撞裂开口、塑料袋划破见衣物 |
| `deformed` | **几何完整性受损**（明显形变） | 严重压扁、塌陷、弯折、凹陷、棱边扭曲（**未必破口**） | 纸箱中段压塌但未破、信封明显折弯 |

- 未破口仅压扁：`damage=false`, `deformed=true`
- 割裂开口但箱型方正：`damage=true`, `deformed=false`
- 压烂且开口露物：`damage=true`, `deformed=true`
- 正常完好包裹：`damage=false`, `deformed=false`

---

### 2.5 `needs_review`（复选 `checkbox` — 审核分流辅助标记）

- 规则预填存在不确定性、缺乏旧标签支撑（如 `d3` 密集场景缺 `occluded`、原 `broken=true` 需区分 `damage`/`deformed`、材质易混等）时自动设为 `true`。
- 审核员在 CVAT 中按 `needs_review == true` 过滤优先核对；确认全部 5 个属性无误后**取消勾选**。
- 该字段仅用于数据质量管理，**不作为模型预测输出**。

---

## 3. 旧标注 → 新属性 第一版规则预填表

`tools/cvat_io.py export` 会按以下规则将现有 COCO 标注自动预填为 `package` + 6 属性：

| 旧类别 / 条件 | `package_type` | `material_type` | `occluded` | `damage` | `deformed` | `needs_review` |
|---|---|---|---|---|---|---|
| `box` | `box` | `cardboard` | 原 `occluded` | 原 `broken` | `false` | 原有规则见下方 |
| `bubble_box` | `box` | `foam` | 原 `occluded` | 原 `broken` | `false` | 原有规则见下方 |
| `box_in_bag` | `box` | `plastic` | 原 `occluded` | 原 `broken` | `false` | `true` |
| `mail` | `mail` | `paper` | 原 `occluded` | 原 `broken` | `false` | `true`（区分纸封/气泡封） |
| `bag` | `bag` | `vacuum`（命中 `vacuum_ids.json`）/ `plastic` | 原 `occluded` | 原 `broken` | `false` | `true` |
| `bubble_bag` | `bag` | `vacuum`（命中 `vacuum_ids.json`）/ `bubble` | 原 `occluded` | 原 `broken` | `false` | `true` |
| 叠加：原 `roll == true` | 覆写为 `cylindrical` | 保持 | 保持 | 保持 | 保持 | `true` |
| 叠加：原 `broken == true` | 保持 | 保持 | 保持 | `true` | `false` | `true`（人工区分破损/变形/两者） |
| 叠加：来源为 `d3` 或 `ext` | 保持 | 保持 | 保持 | 保持 | 保持 | `true`（缺显式 `occluded`） |

> 默认基础规则：`box` 和 `bubble_box` 在 `aq / cx / nc` 且非 `roll`、非 `broken` 时 `needs_review=false`；其余情况均为 `true`。

---

## 4. CVAT 管理与导入/导出标准流程

1. **生成预填 XML**（本地执行）：
   ```powershell
   .\.env\python.exe tools\cvat_io.py export
   ```
   将在 `data/cvat_prefill/` 下生成：
   - 分数据源 XML：`aq/annotations.xml`、`cx/annotations.xml`、`d3/annotations.xml`、`nc/annotations.xml`（保留原始文件名，可直接与对应 `images/Train/` 上传）
   - 合并版 XML：`all_prefill.xml`（文件名为 `{src}_{orig_name}`，与 `data/yolo/images/` 对应）
   - 统计报告：`prefill_summary.md`

2. **创建 CVAT Project / Task**：
   - 在 CVAT 界面新建 Project，切换到 **Raw** 标签页，直接粘贴 [cvat_labels.json](file:///c:/Users/wj253/projects/5class-2attr-seg/docs/cvat_labels.json) 的内容并保存。
   - 在 Project 下按数据源创建 Task（如 `aq`、`cx`、`d3`、`nc`），上传对应目录下的 `images/Train/*.jpg`。

3. **导入预填标注**：
   - 打开 Task → `Actions` → `Upload annotations` → 格式选 **`CVAT 1.1`** → 选择对应的 `annotations.xml`。

4. **筛选审核（重点看高价值样本）**：
   - 在 CVAT 标注界面顶部 Filter 中输入：
     - `needs_review == true`：逐批复核预填样本，确认后取消勾选 `needs_review`。
     - 也可优先筛选 `damage == true`、`deformed == true`、`package_type == "cylindrical"`、`material_type == "vacuum"`、`material_type == "foam"`。

5. **导出并回流训练数据**：
   - 审核完成后：`Actions` → `Export annotations` → 格式选 **`CVAT for images 1.1`**，下载解压得到 `annotations.xml`。
   - 执行导入校验脚本：
     ```powershell
     .\.env\python.exe tools\cvat_io.py import --xml path\to\annotations.xml --out-dir data\v2_attrs
     ```
   - 脚本将严格校验枚举值与多边形合法性，并输出：
     - `data/v2_attrs/dataset.json`（规范化统一数据）
     - `data/v2_attrs/stage2_instances.jsonl`（供 VLM 复核与 Stage 2 RGBM 训练）
     - `data/v2_attrs/import_report.md`（属性分布与告警统计）
