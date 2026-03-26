"""
InsightFace人脸提取程序
支持人脸检测、人脸识别、人脸特征提取等功能
"""

import cv2
import os
import argparse
import numpy as np
from typing import List, Tuple, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class InsightFaceExtractor:
    """
    基于InsightFace的人脸提取器
    
    功能:
    - 人脸检测: 使用RetinaFace/SCRFD等模型检测人脸
    - 人脸识别: 使用ArcFace模型进行人脸识别
    - 人脸特征提取: 提取512维人脸特征向量
    - 人脸对齐: 5点或106点人脸关键点检测
    """
    
    def __init__(self, 
                 device: str = 'cpu',
                 det_size: Tuple[int, int] = (640, 640),
                 det_thresh: float = 0.5,
                 model_pack: str = 'buffalo_l'):
        """
        初始化InsightFace人脸提取器
        
        Args:
            device: 运行设备 ('cpu', 'cuda', 'mps')
            det_size: 检测输入尺寸
            det_thresh: 检测阈值
            model_pack: 模型包名称 ('buffalo_l', 'buffalo_m', 'buffalo_s', 'buffalo_sc')
        """
        self.device = device
        self.det_size = det_size
        self.det_thresh = det_thresh
        self.model_pack = model_pack
        
        self.app = None
        self._init_insightface()
    
    def _init_insightface(self):
        """初始化InsightFace模型"""
        try:
            from insightface.app import FaceAnalysis
            
            # 设置自定义模型目录（通过环境变量）
            custom_model_dir = r"D:\workspace-trae\pic1\models"
            if os.path.exists(custom_model_dir):
                os.environ['INSIGHTFACE_ROOT'] = custom_model_dir
                logger.info(f"使用自定义模型目录: {custom_model_dir}")
            
            logger.info(f"正在加载InsightFace模型包: {self.model_pack}")
            logger.info(f"运行设备: {self.device}")
            
            self.app = FaceAnalysis(
                name=self.model_pack,
                providers=['CPUExecutionProvider'] if self.device == 'cpu' else ['CUDAExecutionProvider']
            )
            
            self.app.prepare(ctx_id=0, det_size=self.det_size, det_thresh=self.det_thresh)
            
            logger.info("InsightFace模型加载成功!")
            logger.info(f"检测阈值: {self.det_thresh}")
            logger.info(f"检测尺寸: {self.det_size}")
            
        except ImportError as e:
            logger.error(f"InsightFace库未安装: {e}")
            logger.info("请运行: pip install insightface onnxruntime")
            raise
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise
    
    def detect_faces(self, img: np.ndarray) -> List[Dict]:
        """
        检测图像中的人脸
        
        Args:
            img: BGR格式的图像数组
            
        Returns:
            人脸信息列表，每个元素包含:
            - bbox: 人脸边界框 [x1, y1, x2, y2]
            - kps: 5个人脸关键点
            - det_score: 检测置信度
            - landmark_3d_68: 68个3D关键点(可选)
            - pose: 人脸姿态(可选)
            - embedding: 512维特征向量
        """
        if self.app is None:
            raise RuntimeError("模型未初始化")
        
        faces = self.app.get(img)
        
        results = []
        for face in faces:
            face_info = {
                'bbox': face.bbox.astype(int).tolist(),
                'kps': face.kps.astype(int).tolist() if face.kps is not None else None,
                'det_score': float(face.det_score),
                'embedding': face.embedding.tolist() if face.embedding is not None else None,
                'gender': int(face.gender) if hasattr(face, 'gender') else None,
                'age': int(face.age) if hasattr(face, 'age') else None,
            }
            results.append(face_info)
        
        return results
    
    def extract_face_image(self, img: np.ndarray, bbox: List[int], 
                          padding: float = 0.0) -> np.ndarray:
        """
        从图像中截取人脸区域（仅保留五官，不添加padding）
        
        Args:
            img: 原始图像
            bbox: 人脸边界框 [x1, y1, x2, y2]
            padding: 边界扩展比例（默认0.0，不添加padding）
            
        Returns:
            截取的人脸图像
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(img.shape[1], x2 + pad_w)
        y2 = min(img.shape[0], y2 + pad_h)
        
        return img[y1:y2, x1:x2]
    
    def get_face_embedding(self, img: np.ndarray) -> Optional[np.ndarray]:
        """
        获取人脸特征向量
        
        Args:
            img: 人脸图像
            
        Returns:
            512维特征向量，如果没有检测到人脸则返回None
        """
        faces = self.detect_faces(img)
        if len(faces) > 0:
            return np.array(faces[0]['embedding'])
        return None
    
    def compare_faces(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        比较两个人脸的相似度
        
        Args:
            embedding1: 第一个人脸特征向量
            embedding2: 第二个人脸特征向量
            
        Returns:
            相似度分数 (0-1)
        """
        embedding1 = embedding1 / np.linalg.norm(embedding1)
        embedding2 = embedding2 / np.linalg.norm(embedding2)
        
        similarity = np.dot(embedding1, embedding2)
        
        return float(similarity)
    
    def draw_faces(self, img: np.ndarray, faces: List[Dict], 
                   draw_kps: bool = True, draw_score: bool = True) -> np.ndarray:
        """
        在图像上绘制人脸检测结果
        
        Args:
            img: 原始图像
            faces: 人脸信息列表
            draw_kps: 是否绘制关键点
            draw_score: 是否绘制置信度
            
        Returns:
            绘制后的图像
        """
        result = img.copy()
        
        for face in faces:
            bbox = face['bbox']
            x1, y1, x2, y2 = bbox
            
            cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            if draw_score and 'det_score' in face:
                score_text = f"{face['det_score']:.2f}"
                cv2.putText(result, score_text, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            if draw_kps and face['kps'] is not None:
                for kp in face['kps']:
                    cv2.circle(result, tuple(kp), 2, (0, 0, 255), -1)
        
        return result
    
    def extract_faces_from_directory(self, input_dir: str, output_dir: str,
                                    min_confidence: float = 0.5,
                                    min_face_size: int = 30) -> Dict:
        """
        从目录中提取所有人脸
        
        Args:
            input_dir: 输入图片目录
            output_dir: 输出人脸目录
            min_confidence: 最小置信度阈值
            min_face_size: 最小人脸尺寸
            
        Returns:
            统计信息字典
        """
        os.makedirs(output_dir, exist_ok=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        
        stats = {
            'total_images': 0,
            'total_faces': 0,
            'failed_images': 0,
            'results': []
        }
        
        files = os.listdir(input_dir)
        image_files = [f for f in files if any(f.lower().endswith(ext) for ext in image_extensions)]
        stats['total_images'] = len(image_files)
        
        logger.info(f"开始处理 {len(image_files)} 张图片...")
        
        for filename in image_files:
            image_path = os.path.join(input_dir, filename)
            
            try:
                img = cv2.imread(image_path)
                if img is None:
                    logger.warning(f"无法读取图片: {filename}")
                    stats['failed_images'] += 1
                    continue
                
                logger.info(f"正在处理: {filename}")
                
                faces = self.detect_faces(img)
                
                valid_faces = []
                for face in faces:
                    bbox = face['bbox']
                    w = bbox[2] - bbox[0]
                    h = bbox[3] - bbox[1]
                    
                    if (face['det_score'] >= min_confidence and 
                        w >= min_face_size and h >= min_face_size):
                        valid_faces.append(face)
                
                if len(valid_faces) == 0:
                    logger.info(f"  未检测到符合条件的人脸")
                    continue
                
                base_name = os.path.splitext(filename)[0]
                
                for i, face in enumerate(valid_faces):
                    face_img = self.extract_face_image(img, face['bbox'])
                    
                    if face_img.shape[0] > min_face_size and face_img.shape[1] > min_face_size:
                        output_filename = f"{base_name}_face_{i+1}.jpg"
                        output_path = os.path.join(output_dir, output_filename)
                        
                        cv2.imwrite(output_path, face_img)
                        
                        logger.info(f"  已保存: {output_filename} (置信度: {face['det_score']:.2f})")
                        
                        stats['total_faces'] += 1
                        stats['results'].append({
                            'source': filename,
                            'output': output_filename,
                            'confidence': face['det_score'],
                            'bbox': face['bbox']
                        })
                
            except Exception as e:
                logger.error(f"处理图片 {filename} 时出错: {e}")
                stats['failed_images'] += 1
                continue
        
        logger.info(f"\n人脸提取完成！")
        logger.info(f"处理图片: {stats['total_images']} 张")
        logger.info(f"提取人脸: {stats['total_faces']} 个")
        logger.info(f"失败图片: {stats['failed_images']} 张")
        
        return stats


def main():
    parser = argparse.ArgumentParser(description='InsightFace人脸提取程序')
    parser.add_argument('--input', type=str, required=True, help='输入图片文件夹路径')
    parser.add_argument('--output', type=str, default='output_faces', help='输出人脸文件夹路径')
    parser.add_argument('--confidence', type=float, default=0.5, help='最小置信度阈值 (0-1)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='运行设备')
    parser.add_argument('--det-size', type=int, default=640, help='检测输入尺寸')
    parser.add_argument('--model', type=str, default='buffalo_l', 
                       choices=['buffalo_l', 'buffalo_m', 'buffalo_s', 'buffalo_sc'],
                       help='模型包名称')
    args = parser.parse_args()
    
    try:
        extractor = InsightFaceExtractor(
            device=args.device,
            det_size=(args.det_size, args.det_size),
            det_thresh=args.confidence,
            model_pack=args.model
        )
        
        extractor.extract_faces_from_directory(
            args.input, 
            args.output,
            min_confidence=args.confidence
        )
        
    except Exception as e:
        logger.error(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
