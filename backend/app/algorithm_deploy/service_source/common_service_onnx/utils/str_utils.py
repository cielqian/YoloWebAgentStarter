import json

class StrUtils:
    """字符串处理工具类"""

    @staticmethod
    def is_valid_json(json_str):
        """判断字符串是否为有效的 JSON"""
        try:
            json.loads(json_str)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    @staticmethod
    def get_json_val(json_str, json_key):
        """
        获取 JSON 字符串中的指定键的值"""
        try:
            json_obj = json.loads(json_str)
            return json_obj.get(json_key)
        except (json.JSONDecodeError, ValueError):
            return ""

    @staticmethod
    def isempty(obj, _seen=None):
        """
        递归判断对象是否为“空”。

        规则：
        - None                 -> True
        - 数值类型 (int,float,complex) -> False（0 不算空）
        - bool                 -> False（False 不算空）
        - str, bytes, bytearray -> 长度为 0 则为空
        - 容器类型 (list, tuple, set, frozenset)：
            - 长度为 0          -> True
            - 长度为 1          -> 递归判断第一个元素是否为空
            - 长度 > 1          -> False
        - dict：
            - 长度为 0          -> True
            - 长度 > 0          -> False（不递归判断值，因为键值对语义不同）
        - 其他实现了 __len__ 的对象 -> 长度为 0 则为空，否则 False
        - 其他对象             -> False

        参数：
            obj: 要判断的对象
            _seen: 内部参数，用于检测循环引用（防止无限递归）
        """
        # 处理循环引用
        if _seen is None:
            _seen = set()
        obj_id = id(obj)
        if obj_id in _seen:
            # 已经处理过这个对象，为了避免无限递归，认为非空（或可根据需求返回 False）
            return False
        _seen.add(obj_id)

        try:
            # 1. None
            if obj is None:
                return True

            # 2. 数值类型（int, float, complex）永远不是空
            if isinstance(obj, (int, float, complex)):
                return False

            # 3. 布尔类型 False 不是空
            if isinstance(obj, bool):
                return False

            # 4. 字符串 / bytes / bytearray
            if isinstance(obj, (str, bytes, bytearray)):
                return len(obj) == 0

            # 5. 字典：只判断长度（不递归判断值）
            if isinstance(obj, dict):
                return len(obj) == 0

            # 6. 集合类型（set, frozenset）：长度0为空，长度1递归判断元素，长度>1非空
            if isinstance(obj, (set, frozenset)):
                length = len(obj)
                if length == 0:
                    return True
                if length == 1:
                    # 取出唯一元素（set 无序，但只有一个元素，取任意一个）
                    elem = next(iter(obj))
                    return StrUtils.isempty(elem, _seen)
                return False

            # 7. 序列类型（list, tuple）以及任何其他支持 len 且可索引的类型
            #    我们优先尝试按序列处理（支持下标索引取第一个元素）
            try:
                length = len(obj)
                if length == 0:
                    return True
                if length == 1:
                    # 尝试取第一个元素（支持 list, tuple, str, bytes, 以及其他序列）
                    first = obj[0]
                    return StrUtils.isempty(first, _seen)
                return False
            except TypeError:
                # 没有 __len__ 或 不支持下标，则忽略，走最后的默认逻辑
                pass

            # 8. 其他类型（无法获取长度）-> 不认为是空
            return False

        finally:
            # 从 seen 中移除当前对象（避免影响其他分支的递归判断）
            _seen.discard(obj_id)
