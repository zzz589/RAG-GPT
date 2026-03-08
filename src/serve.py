"""
文件服务器

创建 HTTP 服务器，用于访问 PDF 文件
支持从多个目录提供文件服务
"""
import http.server  # HTTP 服务器
import socketserver  # 套接字服务器
import yaml  # YAML 配置文件处理
import os
from pyprojroot import here  # 项目根目录

# 加载配置文件
with open(here("configs/app_config.yml"), encoding='utf-8') as cfg:
    app_config = yaml.load(cfg, Loader=yaml.FullLoader)

# 服务器配置
PORT = app_config["serve"]["port"]  # 服务器端口
DIRECTORY1 = app_config["directories"]["data_directory"]  # 数据目录 1 (data/docs)
DIRECTORY2 = app_config["directories"]["data_directory_2"]  # 数据目录 2 (data/docs_2)


class SingleDirectoryHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """
    单目录 HTTP 请求处理器

    扩展 SimpleHTTPRequestHandler，设置服务目录为 DIRECTORY1
    """

    def __init__(self, *args, **kwargs):
        """
        初始化 SingleDirectoryHTTPRequestHandler

        参数:
            args: 基类的其他位置参数
            kwargs: 基类的其他关键字参数
        """
        super().__init__(*args, directory=DIRECTORY1, **kwargs)


class MultiDirectoryHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """
    多目录 HTTP 请求处理器

    扩展 SimpleHTTPRequestHandler，允许从 DIRECTORY1 和 DIRECTORY2 提供文件服务
    根据请求路径中的第一个目录组件来确定从哪个目录提供文件
    """

    def translate_path(self, path):
        """
        将请求的路径转换为实际文件路径

        参数:
            path (str): 请求的路径

        返回:
            str: 转换后的文件路径
        """
        # 分割路径以获取第一个目录组件
        parts = path.split('/', 2)
        if len(parts) > 1:
            first_directory = parts[1]
            # 检查第一个目录是否匹配目标目录
            if first_directory == os.path.basename(DIRECTORY1):
                path = os.path.join(DIRECTORY1, *parts[2:])

            elif first_directory == os.path.basename(DIRECTORY2):
                path = os.path.join(DIRECTORY2, *parts[2:])
            else:
                # 如果路径的第一部分不是目录，检查两个目录中是否存在该文件
                file_path1 = os.path.join(DIRECTORY1, first_directory)
                file_path2 = os.path.join(DIRECTORY2, first_directory)
                if os.path.isfile(file_path1):
                    return file_path1
                elif os.path.isfile(file_path2):
                    return file_path2
        # 如果没有匹配，使用默认目录
        return super().translate_path(path)


if __name__ == "__main__":
    # 创建 TCP 服务器，使用 MultiDirectoryHTTPRequestHandler
    with socketserver.TCPServer(("", PORT), MultiDirectoryHTTPRequestHandler) as httpd:
        print(f"Serving at port {PORT}")
        # 启动服务器，持续运行
        httpd.serve_forever()
