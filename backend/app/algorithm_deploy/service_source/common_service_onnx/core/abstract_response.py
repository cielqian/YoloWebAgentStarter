from abc import ABC, abstractmethod
from typing import List, Dict, Any
from dto.inference_context import InferenceContext

class AbstractResponseBuilder (ABC):
    """抽象类"""


    @abstractmethod
    def sync_response(self, inference_ctxs: List[InferenceContext])  -> Dict[str, Any]:
        """
            同步返回
        Args:
            inference_ctxs:

        Returns:

        """
        pass

    @abstractmethod
    def async_response(self, inference_ctxs: List[InferenceContext]) -> Dict[str, Any]:
        """
            异步返回
        Args:
            inference_ctxs:

        Returns:

        """
        pass