# 新增必要的导入
import json
import os
import sqlite3
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from loguru import logger


DB_PATH = os.environ.get("SCALE_DATA_DB_PATH", "/app/data_file/scale_data.db")


# 定义数据模型（非必填字段设置为Optional）
class Point(BaseModel):
    x: Optional[str] = None
    y: Optional[str] = None


class ValuePoint(Point):
    value: Optional[str] = None


class ScaleData(BaseModel):
    objectid: str  # 唯一必填字段，作为索引
    ana_areas: Optional[List[Point]] = Field(default_factory=list)
    center_point: Optional[Point] = None
    start_point: Optional[ValuePoint] = None
    end_point: Optional[ValuePoint] = None
    scales: Optional[List[ValuePoint]] = Field(default_factory=list)


# 定义查询参数模型（用于路径参数验证）
class ObjectIdParams(BaseModel):
    objectId: str


# 数据库初始化（单表结构）
def _connect_db():
    """统一连接入口: WAL 模式 + busy_timeout, 多进程安全"""
    conn = sqlite3.connect(DB_PATH)
    # [多进程] WAL 模式允许读写并发(不阻塞读), busy_timeout 等待写锁而非立即报错
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_scale_db():
    """初始化刻度数据单表数据库"""
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)

    conn = _connect_db()
    cursor = conn.cursor()

    # 创建单表，以objectid为唯一索引
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS scale_data (
        objectid TEXT PRIMARY KEY,
        ana_areas TEXT,             
        center_point TEXT,          
        start_point TEXT,           
        end_point TEXT,             
        scales TEXT,
        update_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')

    conn.commit()
    conn.close()


# 数据转换工具函数
def serialize_data(data) -> Optional[str]:
    """
    将对象序列化为JSON字符串
    - None值返回None
    - 列表对象会逐个调用model_dump()
    - 单个模型对象直接调用model_dump()
    """
    if data is None:
        return None
    if isinstance(data, list):
        # 如果是列表，遍历每个元素并转换为字典
        return json.dumps([item.model_dump() for item in data] if data else [])
    # 如果是单个Pydantic模型对象
    return json.dumps(data.model_dump())


def deserialize_list(data_str: Optional[str]) -> List:
    """将JSON字符串反序列化为列表"""
    if not data_str:
        return []
    try:
        return json.loads(data_str)
    except json.JSONDecodeError:
        return []


def deserialize_dict(data_str: Optional[str]) -> Dict:
    """将JSON字符串反序列化为字典"""
    if not data_str:
        return {}
    try:
        return json.loads(data_str)
    except json.JSONDecodeError:
        return {}


# 数据保存/更新方法（供内部调用）
def save_or_update_data(data: ScaleData) -> Dict:
    """
    保存或更新刻度数据
    存在相同objectid则更新，否则插入新记录
    """
    conn = None
    try:
        init_scale_db()
        conn = _connect_db()
        cursor = conn.cursor()

        # 序列化数据为JSON字符串
        ana_areas_str = serialize_data(data.ana_areas)
        center_point_str = serialize_data(data.center_point)
        start_point_str = serialize_data(data.start_point)
        end_point_str = serialize_data(data.end_point)
        scales_str = serialize_data(data.scales)

        # 执行INSERT OR REPLACE，实现存在则更新，不存在则插入
        cursor.execute('''
        INSERT OR REPLACE INTO scale_data (
            objectid, ana_areas, center_point, start_point, end_point, scales, update_time
        ) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (
            data.objectid,
            ana_areas_str,
            center_point_str,
            start_point_str,
            end_point_str,
            scales_str
        ))

        conn.commit()
        return {
            "code": 200,
            "status": "success",
            "message": f"数据已{'更新' if cursor.rowcount == 0 else '保存'}",
        }

    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(f"数据操作失败, 错误信息: {str(e)}")
        return {
            "code": 500,
            "status": "failure",
            "message": f"数据操作失败: {str(e)}",
        }
    finally:
        if conn:
            conn.close()


# 数据查询方法（供内部调用）
def get_scale_data(objectId: str) -> Dict:
    """
    根据objectid查询刻度数据
    返回与ScaleData结构一致的字典
    """
    conn = None
    try:
        init_scale_db()
        conn = _connect_db()
        conn.row_factory = sqlite3.Row  # 启用行工厂，方便按列名访问
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM scale_data WHERE objectid = ?",
            (objectId,)
        )
        row = cursor.fetchone()

        if not row:
            logger.warning(f"objectId {objectId} 不存在")
            return {}

        result = {
            "objectid": row["objectid"],
            "ana_areas": deserialize_list(row["ana_areas"]),
            "center_point": deserialize_dict(row["center_point"]),
            "start_point": deserialize_dict(row["start_point"]),
            "end_point": deserialize_dict(row["end_point"]),
            "scales": deserialize_list(row["scales"]),
            "update_time": row["update_time"]
        }
        logger.info(f"scala data objectId {objectId} 存在,value:{result}")
        return result
    finally:
        if conn:
            conn.close()


# 添加查询所有数据的方法（可选）
def get_all_scale_data() -> List[Dict]:
    """获取所有刻度数据"""
    conn = None
    try:
        init_scale_db()
        conn = _connect_db()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM scale_data ORDER BY update_time DESC")
        rows = cursor.fetchall()

        result = []
        for row in rows:
            result.append({
                "objectid": row["objectid"],
                "ana_areas": deserialize_list(row["ana_areas"]),
                "center_point": deserialize_dict(row["center_point"]),
                "start_point": deserialize_dict(row["start_point"]),
                "end_point": deserialize_dict(row["end_point"]),
                "scales": deserialize_list(row["scales"]),
                "update_time": row["update_time"]
            })

        return result
    finally:
        if conn:
            conn.close()
