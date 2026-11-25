from dto.sgcc_req_dto import SgccReqBodyDTO, ObjectListDTO
from dataclasses import asdict

class SgccReqParamValidator:
    def validate(self, req_body):
        """验证请求数据的格式和内容，并转换为DTO对象返回
        
        Args:
            req_body (dict): 请求体数据
            
        Returns:
            SgccReqBodyDTO: DTO对象
            
        Raises:
            ValueError: 当数据验证失败时抛出
        """
        if not req_body:
            raise ValueError("请求体不能为空")

        # 验证必要字段
        requestHostIp = req_body.get('requestHostIp')
        requestHostPort = req_body.get('requestHostPort')
        requestId = req_body.get('requestId')
        objectList = req_body.get('objectList')

        if not requestHostIp:
            raise ValueError("requestHostIp")

        if not requestHostPort:
            raise ValueError("requestHostPort")
        
        if not requestId:
            raise ValueError("requestId")

        if not objectList or not isinstance(objectList, list):
            raise ValueError("objectList字段必须为非空数组")

        # 验证objectList字段
        object_list_dto = [
            ObjectListDTO(
                objectId = item.get('objectId'),
                typeList = item.get('typeList'),
                imageNormalUrlPath = item.get('imageNormalUrlPath'),
                imageUrlList = item.get('imageUrlList'),
                scaleData=item.get('scaleData') or item.get('scale_data'),
                pos=item.get('pos') or [],
            )
            for item in objectList
        ]

        dto = SgccReqBodyDTO(
            requestHostIp = requestHostIp,
            requestHostPort = requestHostPort,
            requestId = requestId,
            objectList = object_list_dto
        )

        return dto