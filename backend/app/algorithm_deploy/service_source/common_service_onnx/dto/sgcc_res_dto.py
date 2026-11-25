from dataclasses import dataclass, field
from typing import List


@dataclass
class AreaPointDTO:
    x: int
    y: int


@dataclass
class PosItemDTO:
    areas: List[AreaPointDTO] = field(default_factory=list)


@dataclass
class SgccResultItemDTO:
    type: str
    value: str
    code: str = "2000"
    resImageUrl: str = ""
    pos: List[PosItemDTO] = field(default_factory=list)
    conf: float = 0.0
    desc: str = "正常"


@dataclass
class SgccObjectResultDTO:
    objectId: str
    results: List[SgccResultItemDTO] = field(default_factory=list)


@dataclass
class SgccResBodyDTO:
    requestId: str
    resultsList: List[SgccObjectResultDTO] = field(default_factory=list)
