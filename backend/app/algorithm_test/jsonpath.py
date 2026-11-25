"""极简 JSONPath 子集与算法服务请求渲染。

parse_config 的字段绑定只需要 $ 根路径、点取属性、[n] 索引与 [*] 通配这四种
能力,不值得为此引入第三方库;解析失败抛 ValidationError 而不是静默返回空。
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.core.errors import ValidationError

_PATH_TOKEN = re.compile(r"\.([A-Za-z_][A-Za-z0-9_-]*)|\[(\d+)\]|\[\*\]|\['([^']+)'\]|\[\"([^\"]+)\"\]")


def jsonpath_query(data: Any, path: str) -> list[Any]:
    """按 JSONPath 子集取值,返回匹配列表(0..n 个);$ 与首个 . 可省略。

    支持:$.a.b / $.a[0].b / $.a[*].b / $['k'] / a.b(相对) —— 与向导里对象树生成的形态一致。
    """

    cleaned = path.strip()
    if cleaned.startswith("$"):
        cleaned = cleaned[1:]
    if not cleaned:
        return [data]
    if not cleaned.startswith((".", "[")):
        cleaned = f".{cleaned}"
    current: list[Any] = [data]
    offset = 0
    while offset < len(cleaned):
        match = _PATH_TOKEN.match(cleaned, offset)
        if match is None:
            raise ValidationError("jsonpath_invalid", f"无法解析的 JSONPath 片段: {cleaned[offset:]!r} (path={path!r})")
        offset = match.end()
        name, index, quoted, dquoted = match.groups()
        if name is not None or quoted is not None or dquoted is not None:
            key = name if name is not None else (quoted if quoted is not None else dquoted)
            next_values: list[Any] = []
            for item in current:
                if isinstance(item, dict) and key in item:
                    next_values.append(item[key])
            current = next_values
        elif index is not None:
            position = int(index)
            current = [item[position] for item in current if isinstance(item, list) and -len(item) <= position < len(item)]
        else:  # [*]
            flattened: list[Any] = []
            for item in current:
                if isinstance(item, list):
                    flattened.extend(item)
            current = flattened
    return current


def _replace_placeholders(value: Any, context: dict[str, str], missing: list[str]) -> Any:
    """递归替换字符串里的 {{占位符}};dict 中替换后仍含占位符的字符串字段被剔除。"""

    if isinstance(value, str):
        def substitute(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in context:
                return context[key]
            missing.append(key)
            return match.group(0)

        return re.sub(r"\{\{(\w+)\}\}", substitute, value)
    if isinstance(value, dict):
        replaced: dict[str, Any] = {}
        for key, item in value.items():
            result = _replace_placeholders(item, context, missing)
            if _contains_placeholder(result):
                continue
            replaced[key] = result
        return replaced
    if isinstance(value, list):
        return [_replace_placeholders(item, context, missing) for item in value]
    return value


def _contains_placeholder(value: Any) -> bool:
    if isinstance(value, str):
        return bool(re.search(r"\{\{\w+\}\}", value))
    if isinstance(value, dict):
        return any(_contains_placeholder(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_placeholder(item) for item in value)
    return False


def render_request(request_config: dict, context: dict[str, str], *, strict: bool = False) -> tuple[str, dict[str, str], dict, list[str]]:
    """渲染一次服务调用:返回 (url, headers, body_dict, 未匹配占位符列表)。

    context 由调用方组装({{image_url}}/{{object_id}}/{{type}}/{{request_id}}/{{host}} 等)。
    非严格模式下,含未匹配占位符的字符串字段会从 body 中剔除(与任务执行的
    "占位符未匹配到值会跳过该字段" 约定一致);strict 模式直接报错,用于校验配置。
    """

    url_template = str(request_config.get("url_template") or "")
    if not url_template:
        raise ValidationError("request_url_missing", "request_config.url_template is required.")
    missing: list[str] = []

    def render_text(template: str) -> str:
        def substitute(match: re.Match[str]) -> str:
            key = match.group(1)
            if key in context:
                return context[key]
            missing.append(key)
            return match.group(0)

        return re.sub(r"\{\{(\w+)\}\}", substitute, template)

    url = render_text(url_template)
    headers = {
        str(key): render_text(str(item))
        for key, item in (request_config.get("headers") or {}).items()
    }
    body_template = request_config.get("body_template")
    if isinstance(body_template, str):
        body: Any = json.loads(render_text(body_template))
    else:
        body = _replace_placeholders(body_template if isinstance(body_template, dict) else {}, context, missing)
    if strict and missing:
        unique = sorted(set(missing))
        raise ValidationError("request_placeholder_unresolved", f"占位符未匹配到值: {', '.join(unique)}")
    return url, headers, body, sorted(set(missing))
