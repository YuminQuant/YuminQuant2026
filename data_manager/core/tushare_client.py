import os
from .config_manager import ConfigManager  # 【修改后】使用相对路径导入同一个文件夹下的模块

class TushareClient:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            import tushare as ts

            cls._instance = super(TushareClient, cls).__new__(cls)
            config = ConfigManager().config
            token = os.environ.get('TUSHARE_TOKEN') or config['api']['tushare_token']
            cls._instance.pro = ts.pro_api(token=token)
        return cls._instance

    @property
    def api(self):
        return self.pro
