# 3D train data: mail / bubble_box 拣选结果

来源：`YinChengNAS:/volume1/AI Dataset/3D_train_data`

拣选规则：YOLO 标签中包含 `mail`（class 2）或 `bubble_box`（class 5）的样本。同一张图里的其他类别标注一并保留。

## 数量

- 图像：4999
- 含 mail 的图像：1052（实例 3867）
- 含 bubble_box 的图像：3979（实例 14781）
- 同时含两类的图像：32
- 标签：4999
- 深度图：4646（另有 353 张深度图在 NAS 上对当前账号不可读，见 `unreadable_depths.txt`）
  - BJ_SF_data/BJ_SF_20260524-20260530_909：1
  - HX_YTA_data/HX_YTA_20260228-20260323_4542：45
  - HX_YTA_data/HX_YTA_20260307-20260325_8401：307

## 目录

保留原始数据集相对路径，包含：

- `images/` 彩色图
- `depths/` 深度图
- `labels/` YOLO 分割标签
- `annotations/*_selected.json` 仅含本次拣选图像的 COCO 标注
- `gt_planes/*_selected.json` 对应的平面真值（如原数据集有）
- `manifest.csv` 逐样本清单
- `summary.json` 统计

原始完整 `annotations/*.json` 与 `gt_planes/*.json` 也一并保留，便于对照。

## 类别 ID

YOLO：`0 bag, 1 box, 2 mail, 3 bubble_bag, 4 box_in_bag, 5 bubble_box, 6 object_round, 7 object_broken, 8 object_irregular, 9 debris, 10 object_special`
