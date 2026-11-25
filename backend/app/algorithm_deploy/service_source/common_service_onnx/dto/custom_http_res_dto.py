from dataclasses import dataclass
from dto.http_res_dto import BladeDataDTO

@dataclass
class CustomBladeDataDTO(BladeDataDTO):
    inverted_Y: bool = False
    longest_chord: bool = False

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            'confidence': self.confidence,
            'x1': self.x1,
            'y1': self.y1,
            'x2': self.x2,
            'y2': self.y2,
            'class': self.class_,
            'blade_ratio': self.blade_ratio,
            'inverted_Y': self.inverted_Y,
            'longest_chord': self.longest_chord
        }