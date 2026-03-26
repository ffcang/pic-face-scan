# 人脸提取程序

基于InsightFace的高精度人脸检测与识别程序，支持人脸检测、人脸识别、人脸特征提取等功能。

## 功能特性

### InsightFace版本（推荐）
- **人脸检测**: 使用RetinaFace/SCRFD模型进行高精度人脸检测
- **人脸识别**: 使用ArcFace模型进行人脸识别
- **人脸特征提取**: 提取512维人脸特征向量
- **人脸对齐**: 5点人脸关键点检测
- **属性分析**: 性别和年龄预测（可选）
- **批量处理**: 支持批量处理文件夹中的图片

### Haar分类器版本（备用）
- **多模型融合检测**:
  - DNN深度学习模型：使用SSD（Single Shot MultiBox Detector）深度学习模型
  - Haar级联分类器：作为备用检测器，使用多种参数组合进行检测
  - 模型融合：结合多个模型的检测结果，提高召回率和准确率
- **高级图像预处理**:
  - CLAHE自适应直方图均衡化：处理光照不均的图像
  - 双边滤波：去噪同时保留边缘细节
  - Gamma校正：处理过暗或过亮的图像
  - 多版本预处理：对每张图像生成多个预处理版本，提高检测覆盖率
- **人脸验证机制**:
  - 眼睛检测验证：检测眼睛来验证是否为真实人脸
  - 宽高比验证：人脸宽高比通常在0.7-1.3之间
  - 清晰度验证：使用拉普拉斯方差评估图像清晰度
  - 颜色分布验证：检查人脸区域的颜色是否合理
- **改进的非极大值抑制**:
  - 基于置信度的NMS算法
  - 多轮NMS确保最终结果不重叠
  - 智能合并重叠的检测结果
- **置信度评分系统**:
  - 综合检测置信度和验证评分
  - 可调节的最小置信度阈值
  - 输出每个检测结果的置信度

## 模型说明

### Buffalo模型包（InsightFace）

InsightFace提供多个预训练模型包：

| 模型包 | 大小 | 速度 | 精度 | 适用场景 |
|--------|------|------|------|----------|
| buffalo_l | ~330MB | 慢 | 最高 | 服务器部署，高精度需求 |
| buffalo_m | ~160MB | 中 | 高 | 通用场景 |
| buffalo_s | ~80MB | 快 | 中 | 移动端，实时应用 |
| buffalo_sc | ~20MB | 最快 | 低 | 边缘设备 |

每个模型包包含：
- **人脸检测模型**: RetinaFace或SCRFD
- **人脸识别模型**: ArcFace (w600k)
- **人脸属性模型**: 性别和年龄预测

## 安装

### 1. 环境要求

- Python 3.8+
- OpenCV 4.5+
- ONNX Runtime

### 2. 安装依赖

```bash
# 基础安装
pip install -r requirements.txt

# 或手动安装
pip install insightface onnxruntime opencv-python numpy

# GPU支持（可选）
pip install onnxruntime-gpu
```

### 3. 验证安装

```python
import insightface
print(insightface.__version__)
```

## 使用方法

### 命令行使用

#### InsightFace版本（推荐）

```bash
# 基本用法
python insightface_extractor.py --input test_images --output output_faces

# 指定置信度阈值
python insightface_extractor.py --input test_images --output output_faces --confidence 0.6

# 使用GPU加速
python insightface_extractor.py --input test_images --output output_faces --device cuda

# 指定模型包
python insightface_extractor.py --input test_images --output output_faces --model buffalo_m

# 调整检测尺寸（影响精度和速度）
python insightface_extractor.py --input test_images --output output_faces --det-size 960
```

#### Haar分类器版本

```bash
# 基本用法
python face_extractor.py --input test_images --output output_faces

# 指定置信度阈值（0-1，默认0.8）
python face_extractor.py --input test_images --output output_faces --confidence 0.7
```

### 参数说明

#### InsightFace版本

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --input | 输入图片文件夹路径 | 必需 |
| --output | 输出人脸文件夹路径 | output_faces |
| --confidence | 最小置信度阈值 (0-1) | 0.5 |
| --device | 运行设备 (cpu/cuda) | cpu |
| --det-size | 检测输入尺寸 | 640 |
| --model | 模型包名称 | buffalo_l |

#### Haar分类器版本

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --input | 输入图片文件夹路径 | 必需 |
| --output | 输出人脸文件夹路径 | output_faces |
| --confidence | 最小置信度阈值 (0-1) | 0.8 |

### Python API使用

#### InsightFace版本

```python
from insightface_extractor import InsightFaceExtractor
import cv2

# 初始化
extractor = InsightFaceExtractor(
    device='cpu',
    det_size=(640, 640),
    det_thresh=0.5,
    model_pack='buffalo_l'
)

# 检测人脸
img = cv2.imread('test.jpg')
faces = extractor.detect_faces(img)

for face in faces:
    print(f"边界框: {face['bbox']}")
    print(f"置信度: {face['det_score']}")
    print(f"关键点: {face['kps']}")
    print(f"特征向量维度: {len(face['embedding']) if face['embedding'] else 0}")

# 批量处理
stats = extractor.extract_faces_from_directory(
    'input_dir',
    'output_dir',
    min_confidence=0.5
)
print(f"提取人脸数: {stats['total_faces']}")
```

#### Haar分类器版本

```python
from face_extractor import FaceExtractor
import cv2

# 初始化
extractor = FaceExtractor()

# 检测人脸
img = cv2.imread('test.jpg')
faces = extractor.detect_faces(img)

for face in faces:
    print(f"边界框: {face['rect']}")
    print(f"置信度: {face['confidence']}")

# 批量处理
extractor.extract_faces_from_directory('input_dir', 'output_dir', min_confidence=0.5)
```

### 人脸比对示例

```python
import cv2
import numpy as np
from insightface_extractor import InsightFaceExtractor

extractor = InsightFaceExtractor()

# 读取两张人脸图片
img1 = cv2.imread('face1.jpg')
img2 = cv2.imread('face2.jpg')

# 获取特征向量
emb1 = extractor.get_face_embedding(img1)
emb2 = extractor.get_face_embedding(img2)

# 计算相似度
if emb1 is not None and emb2 is not None:
    similarity = extractor.compare_faces(emb1, emb2)
    print(f"相似度: {similarity:.4f}")
    
    if similarity > 0.4:
        print("同一人")
    else:
        print("不同人")
```

### 绘制检测结果

```python
import cv2
from insightface_extractor import InsightFaceExtractor

extractor = InsightFaceExtractor()

img = cv2.imread('test.jpg')
faces = extractor.detect_faces(img)

# 绘制边界框和关键点
result = extractor.draw_faces(img, faces, draw_kps=True, draw_score=True)

cv2.imwrite('result.jpg', result)
```

## API文档

### InsightFaceExtractor类

#### 初始化参数

```python
InsightFaceExtractor(
    device='cpu',           # 运行设备: 'cpu', 'cuda'
    det_size=(640, 640),    # 检测输入尺寸
    det_thresh=0.5,         # 检测阈值
    model_pack='buffalo_l'  # 模型包名称
)
```

#### 方法

##### detect_faces(img)

检测图像中的人脸。

**参数**:
- `img`: BGR格式的numpy数组

**返回**: 人脸信息列表，每个元素包含：
- `bbox`: 边界框 [x1, y1, x2, y2]
- `kps`: 5个关键点坐标
- `det_score`: 检测置信度
- `embedding`: 512维特征向量
- `gender`: 性别 (可选)
- `age`: 年龄 (可选)

##### extract_face_image(img, bbox, padding=0.0)

截取人脸区域（仅保留五官，不添加padding）。

**参数**:
- `img`: 原始图像
- `bbox`: 人脸边界框
- `padding`: 边界扩展比例（默认0.0，不添加padding）

**返回**: 人脸图像numpy数组

##### get_face_embedding(img)

获取人脸特征向量。

**参数**:
- `img`: 人脸图像

**返回**: 512维特征向量或None

##### compare_faces(embedding1, embedding2)

比较两个人脸的相似度。

**参数**:
- `embedding1`: 第一个特征向量
- `embedding2`: 第二个特征向量

**返回**: 相似度分数 (0-1)

##### draw_faces(img, faces, draw_kps=True, draw_score=True)

绘制人脸检测结果。

**参数**:
- `img`: 原始图像
- `faces`: 人脸信息列表
- `draw_kps`: 是否绘制关键点
- `draw_score`: 是否绘制置信度

**返回**: 绘制后的图像

##### extract_faces_from_directory(input_dir, output_dir, min_confidence=0.5, min_face_size=30)

批量提取人脸。

**参数**:
- `input_dir`: 输入目录
- `output_dir`: 输出目录
- `min_confidence`: 最小置信度
- `min_face_size`: 最小人脸尺寸

**返回**: 统计信息字典

## 性能优化

### 1. 模型选择

- **高精度场景**: 使用 buffalo_l，det_size=960
- **平衡场景**: 使用 buffalo_m，det_size=640
- **实时场景**: 使用 buffalo_s，det_size=480
- **边缘设备**: 使用 buffalo_sc，det_size=320

### 2. GPU加速

```bash
# 安装CUDA版本的ONNX Runtime
pip install onnxruntime-gpu

# 使用GPU运行
python insightface_extractor.py --input test_images --output output_faces --device cuda
```

### 3. 批处理优化

对于大量图片，建议：
- 使用较小的det_size
- 使用buffalo_m或buffalo_s模型
- 启用GPU加速

## 模型管理

### 模型下载和配置

使用 `model_manager.py` 工具管理模型：

```bash
# 查看已下载的模型
python model_manager.py --list

# 下载指定模型
python model_manager.py --download buffalo_l

# 强制重新下载
python model_manager.py --download buffalo_l --force

# 指定模型目录
python model_manager.py --model-dir "D:\models" --list

# 清理所有模型
python model_manager.py --clean
```

### 模型存储位置

#### 默认自动下载位置

**Windows系统**:
```
C:\Users\<用户名>\.insightface\models\
```

**Linux/Mac系统**:
```
~/.insightface/models/
```

#### 自定义模型目录

可以通过设置环境变量 `INSIGHTFACE_ROOT` 来指定自定义模型目录：

```python
import os
os.environ['INSIGHTFACE_ROOT'] = r"D:\workspace-trae\pic1\models"
```

## 输出说明

- 支持的图片格式：jpg, jpeg, png, bmp, webp
- 输出文件名格式：原始文件名_face_序号.jpg
- 每个检测结果都会显示置信度分数
- 默认padding为0.0，只保留检测到的人脸区域

## 常见问题

### Q: 模型下载失败？

A: InsightFace会自动下载模型到 `~/.insightface/models/` 目录。如果下载失败，可以：
1. 使用 `model_manager.py` 工具手动下载
2. 手动下载模型包并放置到该目录

### Q: 检测速度慢？

A: 尝试以下优化：
1. 使用较小的模型包 (buffalo_m/buffalo_s)
2. 减小det_size参数
3. 使用GPU加速

### Q: 检测不到人脸？

A: 可能原因：
1. 置信度阈值过高，尝试降低--confidence参数
2. 人脸过小，尝试增大--det-size参数
3. 图片质量问题，确保图片清晰度足够

### Q: 内存不足？

A: 尝试：
1. 使用较小的模型包
2. 减小det_size
3. 分批处理图片

## 许可证

本项目基于MIT许可证开源。

## 参考资料

- [InsightFace官方仓库](https://github.com/deepinsight/insightface)
- [ArcFace论文](https://arxiv.org/abs/1801.07698)
- [RetinaFace论文](https://arxiv.org/abs/1905.00641)
