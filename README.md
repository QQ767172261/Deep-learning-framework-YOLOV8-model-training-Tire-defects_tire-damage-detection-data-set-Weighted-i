深度学习框架YOLOV8模型训练 轮胎缺陷/轮胎损坏检测数据集 铁轨轮胎缺陷损伤检测数据集的权重推理识别 轮胎出现的鼓包，裂纹，碎片，侧面划痕/切口
@[toc]

以下文字及代码仅供参考学习使用。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c84d5603bfe2479d800b5f32973a29b6.png)


数据集描述：

轮胎缺陷/轮胎损坏检测数据集


4类别：鼓包，裂纹，碎片，侧面划痕/切口

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4c27a79293f7461290c42ec7f9ef3a00.png)
1

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bc82d8bc43354eb192c9402ccee7aba7.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/779b3ffc093243b69a857e4fac2e547f.png)
数据集描述：
### **轮胎缺陷检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **总图片数量** | 2,154 张 |
| **训练集数量** | 1,723 张（约占 80%） |
| **验证集数量** | 431 张（约占 20%） |
| **数据格式支持** | YOLO 系列通用（YOLOv5 - YOLOv12） |
| **配置文件** |  `data.yaml` |



---

### **类别信息表（英文 & 中文）**

| 英文类别 | 中文类别 | 图片数量 | 标注框总数 |
|----------|----------|-----------|-------------|
| Debris   | 碎片     | 1,239     | 1,599       |
| Ground   | 地面     | 501       | 564         |
| Side     | 侧面     | 181       | 188         |
| Side_cut | 侧切     | 439       | 493         |
| **总计** | ——       | **2,154** | **2,844**   |

非常好！您提供的 **轮胎缺陷检测数据集** 是一个结构清晰、标注规范的高质量工业缺陷检测数据集，适用于 YOLO 系列模型（YOLOv5–YOLOv12）进行训练和部署。

下面我将为您 **从零开始，完整、详细地提供**：

✅ CUDA + Anaconda 环境搭建  
✅ Python 虚拟环境与依赖安装  
✅ 数据集结构说明与 `data.yaml` 配置  
✅ 使用 YOLOv8 训练代码（`train.py`）  
✅ 推理代码（`detect.py`）  
✅ 评估代码（`val.py`）  
✅ 性能分析建议 + 工业质检应用方向  

---

## 🛠️ 一、环境搭建（支持 GPU 加速）

### 1. 安装 NVIDIA 驱动和 CUDA

```bash
# 检查 GPU 是否可用
nvidia-smi
```

确保输出中显示：
- GPU 型号（如 RTX 3060、A100 等）
- CUDA Version（如 12.4）

> 若未安装，请前往 [NVIDIA 官网](https://www.nvidia.com/Download/index.aspx) 下载驱动。

---

### 2. 安装 Anaconda

下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)

安装完成后打开 **Anaconda Prompt**（Windows）或终端（Linux/macOS）。

---

### 3. 创建 Python 虚拟环境

```bash
# 创建名为 tire_defect 的环境
conda create -n tire_defect python=3.10

# 激活环境
conda activate tire_defect
```

---

### 4. 安装 PyTorch（支持 GPU）

访问 [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)，选择您的系统和 CUDA 版本。

例如（CUDA 11.8）：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

验证是否可用 GPU：

```python
python -c "import torch; print(torch.cuda.is_available())"
# 应输出 True
```

---

### 5. 安装 YOLOv8 和其他依赖

```bash
# 安装 Ultralytics YOLOv8（官方最新版）
pip install ultralytics

# 安装 OpenCV（图像处理）
pip install opencv-python opencv-python-headless

# 可视化与评估
pip install matplotlib seaborn numpy pandas tqdm tensorboard scikit-learn
```

验证安装：

```bash
yolo version
# 输出应类似：8.1.0
```

---

## 📁 二、数据集结构与 `data.yaml` 配置

### 文件结构（确定同学你已组织好）

```
datasets/
├── images/
│   ├── train/        # 1723 张
│   └── val/          # 431 张
├── labels/
│   ├── train/
│   └── val/
└── data.yaml
```

### ✅ `data.yaml` 内容（推荐英文类名）

```yaml
# data.yaml
train: ./datasets/images/train
val: ./datasets/images/val

# 类别数量
nc: 4

# 类别名称（英文，YOLO 官方推荐）
names: ['Debris', 'Ground', 'Side', 'Side_cut']
```

> 💡 提示：建议使用英文类名进行训练，避免中文路径或标签导致编码问题。推理时可映射为中文显示。

---

## 🚀 三、训练代码：`train.py`

```python
# train.py
from ultralytics import YOLO
import torch

# ================== 配置参数 ==================
DATA_CONFIG = 'datasets/data.yaml'                # 数据集配置文件
MODEL_NAME = 'yolov8s.pt'                         # 使用 small 模型（精度与速度平衡）
PROJECT = 'runs/tire_defect'                      # 项目保存路径
EXPERIMENT_NAME = 'yolov8s_tire_defect'           # 实验名称
EPOCHS = 300                                      # 工业缺陷建议更多轮次
BATCH_SIZE = 32                                   # 根据显存调整（建议 ≥ 8GB GPU）
IMG_SIZE = 640                                    # 输入尺寸（可尝试 1280 提升小缺陷识别）
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

# ================ 加载预训练模型 ================
model = YOLO(MODEL_NAME)

# ================ 开始训练 ================
results = model.train(
    data=DATA_CONFIG,
    epochs=EPOCHS,
    batch=BATCH_SIZE,
    imgsz=IMG_SIZE,
    project=PROJECT,
    name=EXPERIMENT_NAME,
    exist_ok=True,
    device=DEVICE,
    workers=8,
    optimizer='AdamW',              # 对小样本、不平衡数据更稳定
    lr0=0.001,                      # 初始学习率
    lrf=0.1,                        # 最终学习率 = lr0 * lrf
    momentum=0.937,
    weight_decay=0.0005,
    patience=50,                    # 早停：50 轮无提升则停止
    save=True,
    save_period=10,
    cache=False,                    # 若内存充足可设为 True 加速
    single_cls=False,
    close_mosaic=20,                # 最后 20 轮关闭 Mosaic
    augment=True,
    fraction=1.0,
    hsv_h=0.015,    # 色彩增强
    hsv_s=0.7,      # 饱和度扰动（对橡胶表面有效）
    hsv_v=0.4,      # 明度扰动（模拟光照变化）
    degrees=0.0,
    translate=0.1,
    scale=0.5,
    shear=0.0,
    flipud=0.0,
    fliplr=0.5      # 左右翻转增强
)

print("✅ 训练完成！")
print(f"最佳模型保存路径：{PROJECT}/{EXPERIMENT_NAME}/weights/best.pt")
```

> 📌 训练完成后，最佳模型保存在：
> ```
> runs/tire_defect/yolov8s_tire_defect/weights/best.pt
> ```

---

## 🔍 四、推理代码：`detect.py`

```python
# detect.py
from ultralytics import YOLO
import cv2
import os

# 中文类别映射（用于显示）
class_names_zh = ['碎片', '地面', '侧面', '侧切']

# ================== 配置参数 ==================
MODEL_PATH = 'runs/tire_defect/yolov8s_tire_defect/weights/best.pt'
SOURCE = 'test_images/'            # 可为图片、视频、摄像头、文件夹
CONF_THRESHOLD = 0.25              # 缺陷检测建议低阈值以提高召回
IOU_THRESHOLD = 0.45
SHOW_RESULT = True
SAVE_RESULT = True
OUTPUT_DIR = 'runs/detect/tire_output'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================ 加载模型 ================
model = YOLO(MODEL_PATH)

# ================ 推理 ================
results = model.predict(
    source=SOURCE,
    conf=CONF_THRESHOLD,
    iou=IOU_THRESHOLD,
    save=SAVE_RESULT,
    project=OUTPUT_DIR,
    name='detection',
    exist_ok=True,
    imgsz=640,
    device=0 if torch.cuda.is_available() else 'cpu',
    show=SHOW_RESULT,
    stream=True
)

# ================ 遍历结果并支持中文显示 ================
for r in results:
    # 获取原始图像
    im = r.orig_img.copy()

    # 手动绘制中文标签（OpenCV 不支持中文，需用 PIL）
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np

    pil_image = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    
    try:
        # 使用系统字体（Windows）或指定路径
        font = ImageFont.truetype("simhei.ttf", 20)  # 黑体，需确保字体存在
    except:
        font = ImageFont.load_default()

    for box in r.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        cls_id = int(box.cls.cpu().numpy())
        conf = float(box.conf.cpu().numpy())

        label = f"{class_names_zh[cls_id]} {conf:.2f}"

        # 绘制框和文本
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, y1 - 20), label, fill="red", font=font)

    # 转回 OpenCV 格式
    im_result = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    if SHOW_RESULT:
        cv2.imshow('Tire Defect Detection', im_result)
        if cv2.waitKey(1) == ord('q'):
            break

    if SAVE_RESULT and hasattr(r, 'path'):
        filename = os.path.basename(r.path).rsplit('.', 1)[0] + '_detected.jpg'
        cv2.imwrite(os.path.join(OUTPUT_DIR, filename), im_result)

cv2.destroyAllWindows()
print(f"✅ 推理完成！结果保存在: {OUTPUT_DIR}")
```

> ✅ 支持输入类型：
> - 图片：`'defect_001.jpg'`
> - 文件夹：`'test_images/'`
> - 视频：`'production_line.mp4'`
> - 摄像头：`0`

---

## 📊 五、评估代码：`val.py`

```python
# val.py
from ultralytics import YOLO

# ================== 配置参数 ==================
MODEL_PATH = 'runs/tire_defect/yolov8s_tire_defect/weights/best.pt'
DATA_CONFIG = 'datasets/data.yaml'
SPLIT = 'val'
IMG_SIZE = 640
BATCH_SIZE = 32
CONF_THRESHOLD = 0.001
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

# ================ 加载模型 ================
model = YOLO(MODEL_NAME)  # 或加载 best.pt

# ================ 评估 ================
metrics = model.val(
    data=DATA_CONFIG,
    split=SPLIT,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    conf=CONF_THRESHOLD,
    iou=0.6,
    device=DEVICE,
    plots=True,           # 生成 PR 曲线、混淆矩阵等
    save_json=True        # 生成 predictions.json
)

# ================ 打印关键指标 ================
print("\n" + "="*50)
print("📊 轮胎缺陷检测模型评估结果")
print("="*50)
print(f"mAP@0.5:        {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95:   {metrics.box.map:.4f}")
print(f"Precision:      {metrics.box.precision.mean():.4f}")
print(f"Recall:         {metrics.box.recall.mean():.4f}")
print(f"F1 Score:       {metrics.box.f1.mean():.4f}")

# 按类别输出 AP
for i, name in enumerate(['Debris', 'Ground', 'Side', 'Side_cut']):
    print(f"{name} AP50:     {metrics.box.ap[i]:.4f}")

print("="*50)
```

> 📈 输出图表：
> - `PR_curve.png`（分析各类别召回率）
> - `confusion_matrix.png`
> - `results.png`（loss 和 mAP 曲线）

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1406da602c554989abcc5e64f4d8ce32.png)


---




