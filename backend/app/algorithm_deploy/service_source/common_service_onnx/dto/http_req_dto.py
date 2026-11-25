from dataclasses import dataclass
from typing import Optional, List

@dataclass
class ModelParamDTO:
    conf: float
    iou: float
    location: Optional[List[int]] = None
    launch_flag: int = 0

@dataclass
class ExtraArgsDTO:
    model: str
    param: ModelParamDTO

@dataclass
class HttpReqBodyDTO:
    task_tag: str
    image_type: str
    images: list[str]
    extra_args: list[ExtraArgsDTO]
    request_id: str = ""
