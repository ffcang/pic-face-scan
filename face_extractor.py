import cv2
import os
import argparse
import numpy as np

class FaceExtractor:
    def __init__(self):
        self.cascades = {}
        self.face_detector = None
        
        self._setup_haar_cascades()
        self._setup_face_detector()
    
    def _setup_haar_cascades(self):
        """设置Haar级联分类器"""
        cascade_files = {
            'face_default': 'haarcascade_frontalface_default.xml',
            'face_alt': 'haarcascade_frontalface_alt.xml',
            'face_alt2': 'haarcascade_frontalface_alt2.xml',
            'face_alt_tree': 'haarcascade_frontalface_alt_tree.xml',
            'eye': 'haarcascade_eye.xml',
            'eye_tree': 'haarcascade_eye_tree_eyeglasses.xml',
            'profileface': 'haarcascade_profileface.xml',
        }
        
        for name, filename in cascade_files.items():
            path = os.path.join(cv2.data.haarcascades, filename)
            if os.path.exists(path):
                self.cascades[name] = cv2.CascadeClassifier(path)
        
        print(f"Haar分类器已加载: {len(self.cascades)} 个")
    
    def _setup_face_detector(self):
        """设置深度学习人脸检测器"""
        model_dir = os.path.join(os.path.dirname(__file__), 'models')
        os.makedirs(model_dir, exist_ok=True)
        
        model_paths = {
            'res10': os.path.join(model_dir, 'res10_300x300_ssd_iter_140000_fp16.caffemodel'),
            'deploy': os.path.join(model_dir, 'deploy.prototxt'),
        }
        
        if os.path.exists(model_paths['res10']) and os.path.exists(model_paths['deploy']):
            try:
                self.face_detector = cv2.dnn.readNetFromCaffe(
                    model_paths['deploy'], 
                    model_paths['res10']
                )
                print("DNN人脸检测模型加载成功")
                return
            except Exception:
                pass
        
        self._download_face_detector_model(model_paths)
    
    def _download_face_detector_model(self, model_paths):
        """下载人脸检测模型"""
        import urllib.request
        
        urls = {
            'res10': 'https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000_fp16.caffemodel',
            'deploy': 'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt'
        }
        
        try:
            for key, url in urls.items():
                if not os.path.exists(model_paths[key]):
                    urllib.request.urlretrieve(url, model_paths[key])
            
            self.face_detector = cv2.dnn.readNetFromCaffe(
                model_paths['deploy'], 
                model_paths['res10']
            )
            print("DNN人脸检测模型加载成功")
        except Exception:
            print("DNN模型不可用，将使用Haar分类器")
    
    def preprocess_image(self, img):
        """多策略图像预处理"""
        processed = []
        
        processed.append(('original', img.copy()))
        
        try:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge([l, a, b])
            img_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            processed.append(('clahe', img_clahe))
        except Exception:
            pass
        
        try:
            img_bilateral = cv2.bilateralFilter(img, 9, 75, 75)
            processed.append(('bilateral', img_bilateral))
        except Exception:
            pass
        
        try:
            for gamma in [0.8, 1.2]:
                invGamma = 1.0 / gamma
                table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
                img_gamma = cv2.LUT(img, table)
                processed.append((f'gamma_{gamma}', img_gamma))
        except Exception:
            pass
        
        return processed
    
    def detect_faces_dnn(self, img, confidence_threshold=0.5):
        """使用DNN模型检测人脸"""
        if self.face_detector is None:
            return []
        
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), [104, 177, 123], False, False)
        self.face_detector.setInput(blob)
        detections = self.face_detector.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > confidence_threshold:
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                x1 = max(0, min(x1, w - 1))
                y1 = max(0, min(y1, h - 1))
                x2 = max(0, min(x2, w - 1))
                y2 = max(0, min(y2, h - 1))
                
                faces.append({
                    'rect': (x1, y1, x2 - x1, y2 - y1),
                    'confidence': float(confidence),
                    'source': 'dnn'
                })
        
        return faces
    
    def detect_faces_haar(self, img):
        """使用Haar分类器检测人脸 - 多参数组合"""
        all_faces = []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        
        cascade_names = ['face_default', 'face_alt', 'face_alt2']
        scale_factors = [1.05, 1.1, 1.15, 1.2]
        min_neighbors_list = [3, 4, 5, 6]
        
        for cascade_name in cascade_names:
            if cascade_name not in self.cascades:
                continue
            
            cascade = self.cascades[cascade_name]
            
            for scale_factor in scale_factors:
                for min_neighbors in min_neighbors_list:
                    try:
                        faces = cascade.detectMultiScale(
                            gray,
                            scaleFactor=scale_factor,
                            minNeighbors=min_neighbors,
                            minSize=(30, 30),
                            maxSize=(400, 400)
                        )
                        
                        for (x, y, w, h) in faces:
                            all_faces.append({
                                'rect': (int(x), int(y), int(w), int(h)),
                                'confidence': 0.7,
                                'source': f'haar_{cascade_name}'
                            })
                    except Exception:
                        continue
        
        if 'profileface' in self.cascades:
            try:
                faces = self.cascades['profileface'].detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                )
                for (x, y, w, h) in faces:
                    all_faces.append({
                        'rect': (int(x), int(y), int(w), int(h)),
                        'confidence': 0.6,
                        'source': 'haar_profile'
                    })
            except Exception:
                pass
        
        return all_faces
    
    def detect_skin_regions(self, img):
        """检测皮肤区域"""
        try:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            mask1 = cv2.inRange(hsv, lower_skin, upper_skin)
            
            lower_skin2 = np.array([170, 20, 70], dtype=np.uint8)
            upper_skin2 = np.array([180, 255, 255], dtype=np.uint8)
            mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            
            mask = cv2.bitwise_or(mask1, mask2)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            return mask
        except Exception:
            return None
    
    def verify_face(self, img, face_rect):
        """多维度验证人脸"""
        x, y, w, h = face_rect
        h_img, w_img = img.shape[:2]
        
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = max(1, min(w, w_img - x))
        h = max(1, min(h, h_img - y))
        
        face_roi = img[y:y+h, x:x+w]
        
        if face_roi.size == 0:
            return 0.0
        
        scores = []
        
        aspect_ratio = w / h if h > 0 else 0
        aspect_score = 1.0 if 0.6 <= aspect_ratio <= 1.4 else 0.3
        scores.append(aspect_score * 0.1)
        
        try:
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray_face, cv2.CV_64F).var()
            sharpness_score = min(laplacian_var / 100.0, 1.0)
            scores.append(sharpness_score * 0.1)
        except Exception:
            scores.append(0.05)
        
        if 'eye' in self.cascades:
            try:
                eyes = self.cascades['eye'].detectMultiScale(
                    gray_face, 1.1, 3, minSize=(8, 8)
                )
                eye_score = min(len(eyes) / 2.0, 1.0) * 0.4
                scores.append(eye_score)
            except Exception:
                scores.append(0.1)
        
        try:
            skin_mask = self.detect_skin_regions(face_roi)
            if skin_mask is not None:
                skin_ratio = np.sum(skin_mask > 0) / (face_roi.shape[0] * face_roi.shape[1])
                skin_score = 1.0 if 0.1 <= skin_ratio <= 0.8 else 0.3
                scores.append(skin_score * 0.2)
        except Exception:
            scores.append(0.05)
        
        try:
            mean_color = np.mean(face_roi, axis=(0, 1))
            color_score = 1.0 if np.all(mean_color > 15) and np.all(mean_color < 245) else 0.3
            scores.append(color_score * 0.1)
        except Exception:
            scores.append(0.05)
        
        try:
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray_face], [0], None, [256], [0, 256])
            hist = hist.flatten() / hist.sum()
            hist = hist[hist > 0]
            entropy = -np.sum(hist * np.log2(hist + 1e-10))
            entropy_score = min(entropy / 5.0, 1.0)
            scores.append(entropy_score * 0.1)
        except Exception:
            scores.append(0.05)
        
        return sum(scores)
    
    def non_max_suppression(self, faces, overlap_thresh=0.4):
        """改进的非极大值抑制"""
        if len(faces) == 0:
            return []
        
        if len(faces) == 1:
            return faces
        
        boxes = []
        scores_list = []
        for f in faces:
            x, y, w, h = f['rect']
            boxes.append([x, y, x + w, y + h])
            scores_list.append(f.get('confidence', 0.5))
        
        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores_list, dtype=np.float32)
        
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        area = (x2 - x1) * (y2 - y1)
        idxs = np.argsort(scores)[::-1]
        
        pick = []
        while len(idxs) > 0:
            i = idxs[0]
            pick.append(i)
            
            if len(idxs) == 1:
                break
            
            xx1 = np.maximum(x1[i], x1[idxs[1:]])
            yy1 = np.maximum(y1[i], y1[idxs[1:]])
            xx2 = np.minimum(x2[i], x2[idxs[1:]])
            yy2 = np.minimum(y2[i], y2[idxs[1:]])
            
            w_inter = np.maximum(0, xx2 - xx1)
            h_inter = np.maximum(0, yy2 - yy1)
            inter_area = w_inter * h_inter
            
            iou = inter_area / (area[idxs[1:]] + area[i] - inter_area)
            
            idxs = np.delete(idxs, np.concatenate(([0], np.where(iou > overlap_thresh)[0] + 1)))
        
        return [faces[i] for i in pick]
    
    def extract_faces_from_image(self, img, min_confidence=0.8):
        """从单张图像中提取人脸"""
        h, w = img.shape[:2]
        
        scale = 1.0
        max_size = 1200
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)))
        
        all_faces = []
        
        processed_images = self.preprocess_image(img)
        
        for name, processed_img in processed_images:
            dnn_faces = self.detect_faces_dnn(processed_img, confidence_threshold=0.35)
            for face in dnn_faces:
                all_faces.append(face)
            
            haar_faces = self.detect_faces_haar(processed_img)
            for face in haar_faces:
                all_faces.append(face)
        
        if not all_faces:
            return [], 1.0
        
        all_faces = self.non_max_suppression(all_faces, overlap_thresh=0.3)
        
        verified_faces = []
        for face_data in all_faces:
            x, y, w, h = face_data['rect']
            base_conf = face_data['confidence']
            
            verification_score = self.verify_face(img, (x, y, w, h))
            
            final_confidence = base_conf * 0.4 + verification_score * 0.6
            
            if final_confidence >= min_confidence:
                verified_faces.append({
                    'rect': (x, y, w, h),
                    'confidence': final_confidence
                })
        
        verified_faces.sort(key=lambda f: f['confidence'], reverse=True)
        verified_faces = self.non_max_suppression(verified_faces, overlap_thresh=0.5)
        
        result = [(f['rect'][0], f['rect'][1], f['rect'][2], f['rect'][3], f['confidence']) for f in verified_faces]
        
        return result, scale
    
    def extract_faces(self, input_dir, output_dir, min_confidence=0.8):
        """提取指定文件夹中所有图片的人脸"""
        os.makedirs(output_dir, exist_ok=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        
        total_faces = 0
        
        if not os.path.exists(input_dir):
            print(f"错误: 输入目录不存在: {input_dir}")
            return
        
        files = os.listdir(input_dir)
        if not files:
            print(f"警告: 输入目录为空: {input_dir}")
            return
        
        image_files = [f for f in files if any(f.lower().endswith(ext) for ext in image_extensions)]
        print(f"\n开始处理 {len(image_files)} 张图片...")
        
        for filename in image_files:
            image_path = os.path.join(input_dir, filename)
            
            try:
                img = cv2.imread(image_path)
                if img is None:
                    print(f"无法读取图片: {filename}")
                    continue
                
                print(f"正在处理: {filename}")
                
                faces, scale = self.extract_faces_from_image(img, min_confidence)
                
                for i, face in enumerate(faces):
                    x, y, w, h, confidence = face
                    
                    x = int(x / scale)
                    y = int(y / scale)
                    w = int(w / scale)
                    h = int(h / scale)
                    
                    padding = max(15, int(min(w, h) * 0.15))
                    x1 = max(0, x - padding)
                    y1 = max(0, y - padding)
                    x2 = min(img.shape[1], x + w + padding)
                    y2 = min(img.shape[0], y + h + padding)
                    
                    face_img = img[y1:y2, x1:x2]
                    
                    if face_img.shape[0] > 25 and face_img.shape[1] > 25:
                        base_name = os.path.splitext(filename)[0]
                        output_filename = f"{base_name}_face_{i+1}.jpg"
                        output_path = os.path.join(output_dir, output_filename)
                        
                        cv2.imwrite(output_path, face_img)
                        print(f"  已保存: {output_filename} (置信度: {confidence:.2f})")
                        total_faces += 1
                
                if len(faces) == 0:
                    print(f"  未检测到符合条件的人脸")
                    
            except Exception as e:
                print(f"处理图片 {filename} 时出错: {e}")
                continue
        
        print(f"\n人脸提取完成！共提取 {total_faces} 个人脸")

def main():
    parser = argparse.ArgumentParser(description='人脸提取程序')
    parser.add_argument('--input', type=str, required=True, help='输入图片文件夹路径')
    parser.add_argument('--output', type=str, default='output_faces', help='输出人脸文件夹路径')
    parser.add_argument('--confidence', type=float, default=0.8, help='最小置信度阈值 (0-1)')
    args = parser.parse_args()
    
    try:
        extractor = FaceExtractor()
        extractor.extract_faces(args.input, args.output, args.confidence)
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
