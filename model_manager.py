"""
InsightFace模型下载和配置工具
"""

import os
import urllib.request
import hashlib
from pathlib import Path


class ModelManager:
    """模型管理器"""
    
    # 模型包下载链接
    MODEL_URLS = {
        'buffalo_l': 'https://github.com/deepinsight/insightface/releases/download/v0.7.3/buffalo_l.zip',
        'buffalo_m': 'https://github.com/deepinsight/insightface/releases/download/v0.7.3/buffalo_m.zip',
        'buffalo_s': 'https://github.com/deepinsight/insightface/releases/download/v0.7.3/buffalo_s.zip',
        'buffalo_sc': 'https://github.com/deepinsight/insightface/releases/download/v0.7.3/buffalo_sc.zip',
    }
    
    # 备用下载链接（使用raw链接）
    MODEL_URLS_BACKUP = {
        'buffalo_l': 'https://raw.githubusercontent.com/deepinsight/insightface/master/models/buffalo_l.zip',
        'buffalo_m': 'https://raw.githubusercontent.com/deepinsight/insightface/master/models/buffalo_m.zip',
        'buffalo_s': 'https://raw.githubusercontent.com/deepinsight/insightface/master/models/buffalo_s.zip',
        'buffalo_sc': 'https://raw.githubusercontent.com/deepinsight/insightface/master/models/buffalo_sc.zip',
    }
    
    # 模型包大小（MB）
    MODEL_SIZES = {
        'buffalo_l': 330,
        'buffalo_m': 160,
        'buffalo_s': 80,
        'buffalo_sc': 20,
    }
    
    def __init__(self, model_dir: str = None):
        """
        初始化模型管理器
        
        Args:
            model_dir: 模型存储目录，默认为 ~/.insightface/models
        """
        if model_dir is None:
            # 默认路径
            home = Path.home()
            self.model_dir = home / '.insightface' / 'models'
        else:
            self.model_dir = Path(model_dir)
        
        self.model_dir.mkdir(parents=True, exist_ok=True)
        print(f"模型目录: {self.model_dir}")
    
    def download_model(self, model_pack: str, force: bool = False):
        """
        下载指定的模型包
        
        Args:
            model_pack: 模型包名称
            force: 是否强制重新下载
        """
        if model_pack not in self.MODEL_URLS:
            print(f"错误: 不支持的模型包 '{model_pack}'")
            print(f"支持的模型包: {list(self.MODEL_URLS.keys())}")
            return False
        
        # 检查模型是否已存在
        model_path = self.model_dir / model_pack
        if model_path.exists() and not force:
            print(f"模型已存在: {model_path}")
            return True
        
        # 下载模型
        url = self.MODEL_URLS[model_pack]
        size_mb = self.MODEL_SIZES[model_pack]
        
        print(f"正在下载模型: {model_pack}")
        print(f"模型大小: ~{size_mb}MB")
        print(f"下载地址: {url}")
        
        try:
            # 下载ZIP文件
            zip_path = self.model_dir / f"{model_pack}.zip"
            urllib.request.urlretrieve(url, zip_path)
            
            print(f"下载完成: {zip_path}")
            
            # 解压
            import zipfile
            print(f"正在解压...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.model_dir)
            
            # 删除ZIP文件
            zip_path.unlink()
            
            print(f"解压完成: {model_path}")
            return True
            
        except Exception as e:
            print(f"下载失败: {e}")
            # 尝试备用链接
            if model_pack in self.MODEL_URLS_BACKUP:
                print("尝试备用下载链接...")
                url = self.MODEL_URLS_BACKUP[model_pack]
                print(f"备用地址: {url}")
                
                try:
                    zip_path = self.model_dir / f"{model_pack}.zip"
                    urllib.request.urlretrieve(url, zip_path)
                    
                    print(f"下载完成: {zip_path}")
                    
                    import zipfile
                    print(f"正在解压...")
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(self.model_dir)
                    
                    zip_path.unlink()
                    
                    print(f"解压完成: {model_path}")
                    return True
                except Exception as e2:
                    print(f"备用链接也失败: {e2}")
            
            return False
    
    def list_models(self):
        """列出已下载的模型"""
        print("\n已下载的模型:")
        print("-" * 50)
        
        models = []
        for item in self.model_dir.iterdir():
            if item.is_dir():
                size = sum(f.stat().st_size for f in item.rglob('*') if f.is_file()) / (1024 * 1024)
                models.append({
                    'name': item.name,
                    'size_mb': f"{size:.2f}",
                    'path': str(item)
                })
        
        if not models:
            print("未找到已下载的模型")
        else:
            for model in models:
                print(f"名称: {model['name']}")
                print(f"大小: {model['size_mb']} MB")
                print(f"路径: {model['path']}")
                print("-" * 50)
        
        return models
    
    def clean_models(self):
        """清理所有模型"""
        import shutil
        
        print(f"正在清理模型目录: {self.model_dir}")
        
        for item in self.model_dir.iterdir():
            if item.is_dir():
                shutil.rmtree(item)
                print(f"已删除: {item.name}")
        
        print("清理完成")
    
    def get_model_path(self, model_pack: str) -> str:
        """
        获取模型路径
        
        Args:
            model_pack: 模型包名称
            
        Returns:
            模型完整路径
        """
        return str(self.model_dir / model_pack)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='InsightFace模型管理工具')
    parser.add_argument('--model-dir', type=str, help='模型存储目录')
    parser.add_argument('--download', type=str, help='下载指定的模型包')
    parser.add_argument('--list', action='store_true', help='列出已下载的模型')
    parser.add_argument('--clean', action='store_true', help='清理所有模型')
    parser.add_argument('--force', action='store_true', help='强制重新下载')
    args = parser.parse_args()
    
    manager = ModelManager(args.model_dir)
    
    if args.download:
        manager.download_model(args.download, args.force)
    elif args.list:
        manager.list_models()
    elif args.clean:
        manager.clean_models()
    else:
        print("请指定操作:")
        print("  --download <模型包>  下载模型")
        print("  --list              列出已下载的模型")
        print("  --clean             清理所有模型")
        print("\n支持的模型包: buffalo_l, buffalo_m, buffalo_s, buffalo_sc")


if __name__ == "__main__":
    main()
