"""
启动 Python Agent 服务
用于微信网关连接
"""
import uvicorn
from app.query_process.api.query_service import app

if __name__ == "__main__":
    print("=" * 50)
    print("启动 Python Agent 服务")
    print("地址: http://127.0.0.1:8001")
    print("健康检查: http://127.0.0.1:8001/health")
    print("=" * 50)
    uvicorn.run(app, host="127.0.0.1", port=8001)
