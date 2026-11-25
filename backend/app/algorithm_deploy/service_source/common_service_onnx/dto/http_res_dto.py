from dataclasses import dataclass
from typing import Union, Dict, List

@dataclass
class BladeDataDTO:
    confidence: int
    x1: int
    y1: int
    x2: int
    y2: int
    blade_ratio: float
    class_: str = "blade"          # 默认叶片类别

@dataclass
class DefectDataDTO:
    confidence: int
    x1: int
    y1: int
    x2: int
    y2: int
    extra_info: dict = None        # 默认空字典
    defect_name: str = ""          # 默认空字符串
    defect_desc: str = ""          # 默认空字符串
    class_: str = "crack"          # 默认裂纹类别
    # crack_main_axis_angle: float = 0.0  # 裂纹主轴角度
    angle_with_blade: float = 0.0  # 裂纹主轴与叶片主轴的夹角
    crack_type: int = 2  # 裂纹类型：0-展向裂纹，1-弦向裂纹，2-其他
    crack_length: float = 0.0  # 裂纹最小外接矩形的长
    crack_width: float = 0.0  # 裂纹最小外接矩形的宽
    distance_up: float = None  # 裂纹中心到叶片上边界的距离
    distance_down: float = None  # 裂纹中心到叶片下边界的距离
    distance_left: float = None  # 裂纹中心到叶片左边界的距离
    distance_right: float = None  # 裂纹中心到叶片右边界的距离

    fingerprint: str = None         # 裂纹指纹编码

    def __post_init__(self):
        if self.extra_info is None:
            self.extra_info = {}

@dataclass
class AnalysisDataDTO:
    image_tag: str
    blade_data: list[BladeDataDTO]
    defect_data: list[DefectDataDTO]

@dataclass
class HttpResBodyDTO:
    code: int
    request_id: str
    message: str
    time: int
    data: Dict[str, Union[int, List[AnalysisDataDTO]]]