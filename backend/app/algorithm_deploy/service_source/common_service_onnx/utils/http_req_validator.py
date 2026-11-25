from dto.http_req_dto import HttpReqBodyDTO, ExtraArgsDTO, ModelParamDTO
from dataclasses import asdict

class HttpReqParamValidator:
    def validate(self, req_body):
        """验证请求数据的格式和内容，并转换为DTO对象返回
        
        Args:
            req_body (dict): 请求体数据
            
        Returns:
            HttpReqBodyDTO: DTO对象
            
        Raises:
            ValueError: 当数据验证失败时抛出
        """
        if not req_body:
            raise ValueError("请求体不能为空")

        # 验证必要字段
        request_id = req_body.get('request_id')
        task_tag = req_body.get('task_tag')
        image_type = req_body.get('task_tag')
        image_type = req_body.get('image_type')
        images = req_body.get('images')
        extra_args = req_body.get('extra_args')

        # if not request_id:
            # raise ValueError("缺少request_id字段")

        if not task_tag:
            raise ValueError("缺少task_tag字段")

        if not image_type:
            raise ValueError("缺少image_type字段")

        if image_type not in ["base64", "path"]:
            raise ValueError("不支持的image_type，目前仅支持base64或path")

        # 验证images字段：必须是非空数组
        if not images or not isinstance(images, list):
            raise ValueError("images字段必须为非空数组")

        if not extra_args or not isinstance(extra_args, list):
            raise ValueError("extra_args字段必须为非空数组")

        # 创建DTO对象
        # 转换 extra_args 字段
        # 注意：images 字段是字符串列表，直接使用
        # 注意：extra_args 字段是 ExtraArgsDTO 列表
        # 注意：param 字段是 ModelParamDTO 对象
        extra_args_dto = [
            ExtraArgsDTO(
                model=item.get('model', 'default_model'),  # 默认值
                param=ModelParamDTO(
                    conf=item.get('param', {}).get('conf', 0.5),
                    iou=item.get('param', {}).get('iou', 0.25),
                    location=item.get('param', {}).get('location'),
                    launch_flag=item.get('param', {}).get('launch_flag', 0)
                )
            )
            for item in extra_args
        ]

        dto = HttpReqBodyDTO(
            task_tag=task_tag,
            image_type=image_type,
            images=images,  # 字符串列表
            extra_args=extra_args_dto,  # ExtraArgsDTO 列表
            request_id=request_id
        )

        return dto