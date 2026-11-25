from dataclasses import dataclass, field
from typing import Optional, Dict, Any,List


@dataclass
class ObjectListDTO:
    objectId: str
    typeList: list[str]
    imageNormalUrlPath: str
    imageUrlList: list[str]
    scaleData: Optional[Dict[str, Any]] = None
    pos: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class SgccReqBodyDTO:
    requestHostIp: str
    requestHostPort: str
    requestId: str
    objectList: list[ObjectListDTO]


