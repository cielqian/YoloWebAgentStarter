class ReqConfigDTO:
    conf_threshold: float
    iou_threshold: float
    model_tag: str

    def __init__(self, conf_threshold=None, iou_threshold=None, extra=None, model_tag='default'):
        self.conf_threshold = float(conf_threshold) if conf_threshold is not None else None
        self.iou_threshold =  float(iou_threshold) if iou_threshold is not None else None
        self.extra = extra or {}
        self.model_tag = model_tag