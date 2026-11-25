class InferenceContext:
    image_id: str = "",
    base64_image: str = None,
    bytes_image: bytes = None,
    object_id: str = None,
    skip_inference: bool = False,
    pre_procceed_data = {},
    core_procceed_data = {},
    post_procceed_data = {}

    def __init__(self):
        self.object_id = None
        self.skip_inference = False
        self.pre_procceed_data = {}
        self.core_procceed_data = {}
        self.post_procceed_data = {}
