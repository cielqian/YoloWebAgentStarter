from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class InferencerConfigDTO:
    id: str
    depend: Optional[str]
    inference_file: str
    inference_class: str
    response_file: str
    response_class: str
    inference_class_type: Optional[type] = None
    response_class_type: Optional[type] = None
    model_tags: List[str] = field(default_factory=list)
    source_dir: Optional[str] = None

    def __str__(self):
        return f"id={self.id}, depend={self.depend}, model_tags={self.model_tags}, inference_file={self.inference_file}, inference_class={self.inference_class}, response_file={self.response_file}, response_class={self.response_class}"