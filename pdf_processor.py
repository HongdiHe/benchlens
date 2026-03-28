"""
PDF处理模块
负责PDF文件的查找、验证和管理
"""

import os
from typing import List, Optional
from pathlib import Path


class PDFManager:
    """PDF文件管理器"""

    def __init__(self, default_directory: Optional[str] = None):
        """
        初始化PDF管理器

        Args:
            default_directory: 默认PDF目录
        """
        self.default_directory = default_directory

    @staticmethod
    def is_valid_pdf(file_path: str) -> bool:
        """
        检查文件是否为有效的PDF文件

        Args:
            file_path: 文件路径

        Returns:
            是否为有效PDF
        """
        if not os.path.exists(file_path):
            return False

        # 检查文件扩展名
        if not file_path.lower().endswith('.pdf'):
            return False

        # 检查文件大小（至少应该有几个字节）
        if os.path.getsize(file_path) < 10:
            return False

        # 可以添加更多验证，比如检查PDF文件头
        try:
            with open(file_path, 'rb') as f:
                header = f.read(5)
                # PDF文件应该以%PDF-开头
                if not header.startswith(b'%PDF-'):
                    return False
        except (IOError, OSError, PermissionError) as e:
            print(f"读取PDF文件头失败: {e}")
            return False

        return True

    def find_pdfs_in_directory(self, directory: str, recursive: bool = False) -> List[str]:
        """
        在指定目录中查找所有PDF文件

        Args:
            directory: 目录路径
            recursive: 是否递归搜索子目录

        Returns:
            PDF文件路径列表
        """
        pdf_files = []

        try:
            if not os.path.exists(directory):
                print(f"目录不存在: {directory}")
                return []

            if recursive:
                # 递归搜索
                for root, dirs, files in os.walk(directory):
                    for file in files:
                        file_path = os.path.join(root, file)
                        if self.is_valid_pdf(file_path):
                            pdf_files.append(file_path)
            else:
                # 只搜索当前目录
                for file in os.listdir(directory):
                    file_path = os.path.join(directory, file)
                    if os.path.isfile(file_path) and self.is_valid_pdf(file_path):
                        pdf_files.append(file_path)

            # 按文件名排序
            pdf_files.sort()

        except Exception as e:
            print(f"搜索PDF文件时出错: {e}")

        return pdf_files

    def get_pdf_info(self, pdf_path: str) -> dict:
        """
        获取PDF文件信息

        Args:
            pdf_path: PDF文件路径

        Returns:
            文件信息字典
        """
        if not self.is_valid_pdf(pdf_path):
            return {"error": "无效的PDF文件"}

        try:
            file_size = os.path.getsize(pdf_path)
            file_name = os.path.basename(pdf_path)

            return {
                "file_name": file_name,
                "file_path": pdf_path,
                "file_size": file_size,
                "file_size_mb": round(file_size / (1024 * 1024), 2),
                "valid": True
            }
        except Exception as e:
            return {"error": f"获取文件信息失败: {e}"}

    def get_default_pdfs(self) -> List[str]:
        """
        获取默认目录中的所有PDF文件

        Returns:
            PDF文件路径列表
        """
        if self.default_directory:
            return self.find_pdfs_in_directory(self.default_directory)
        return []

    def filter_valid_pdfs(self, file_paths: List[str]) -> List[str]:
        """
        过滤有效的PDF文件

        Args:
            file_paths: 文件路径列表

        Returns:
            有效的PDF文件路径列表
        """
        valid_pdfs = []
        for file_path in file_paths:
            if self.is_valid_pdf(file_path):
                valid_pdfs.append(file_path)
            else:
                print(f"跳过无效文件: {file_path}")
        return valid_pdfs

    @staticmethod
    def get_file_size_summary(pdf_paths: List[str]) -> dict:
        """
        获取PDF文件集合的大小摘要

        Args:
            pdf_paths: PDF文件路径列表

        Returns:
            大小摘要信息
        """
        total_size = sum(os.path.getsize(path) for path in pdf_paths if os.path.exists(path))
        return {
            "total_files": len(pdf_paths),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "average_size_mb": round(total_size / (1024 * 1024) / len(pdf_paths), 2) if pdf_paths else 0
        }
