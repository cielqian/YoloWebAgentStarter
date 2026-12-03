from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.ids import new_id
from app.core.models import SourceImageTag, SourceTag, TagTemplate
from app.tag_library.schemas import TagTemplateCreate, TagTemplateOut, TagTemplateUpdate


def list_templates(session: Session) -> list[TagTemplateOut]:
    rows = session.scalars(select(TagTemplate).order_by(TagTemplate.name)).all()
    return [TagTemplateOut.model_validate(row) for row in rows]


def _validated_material_types(session: Session, names: list[str] | None) -> list[str] | None:
    """校验素材类型名称存在于库;空列表归一为 None。"""
    if not names:
        return None
    from app.material_type.service import validate_names

    return validate_names(session, names)


def create_template(session: Session, payload: TagTemplateCreate) -> TagTemplateOut:
    template = TagTemplate(
        id=new_id("tagtpl"),
        name=payload.name,
        color=payload.color,
        values=payload.values,
        description=payload.description,
        material_types=_validated_material_types(session, payload.material_types),
    )
    session.add(template)
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        raise ConflictError("tag_template_conflict", "同名标签已存在。") from None
    session.refresh(template)
    return TagTemplateOut.model_validate(template)


def update_template(session: Session, template_id: str, payload: TagTemplateUpdate) -> TagTemplateOut:
    template = session.get(TagTemplate, template_id)
    if template is None:
        raise NotFoundError("tag_template_not_found", "标签不存在。")
    changes = payload.model_dump(exclude_unset=True)
    if "material_types" in changes:
        changes["material_types"] = _validated_material_types(session, changes["material_types"])
    # 取值改名映射(旧值→新值)单独取出,不作为模板字段写入
    value_renames: dict[str, str] = changes.pop("value_renames", None) or {}
    old_name = template.name
    name_changed = "name" in changes and changes["name"] != old_name
    for field, value in changes.items():
        setattr(template, field, value)
    # 改名/取值变更实时传播到所有数据源标签与历史标注;同一事务,任一重名冲突整体回滚
    try:
        if name_changed:
            session.execute(update(SourceTag).where(SourceTag.template_id == template.id).values(name=template.name))
        if value_renames:
            new_values = list(template.values or [])
            for old_value, new_value in value_renames.items():
                # 只校验新值在新枚举内(旧值允许是已从枚举移除的历史值,便于事后补迁移)
                if new_value in new_values:
                    session.execute(
                        update(SourceImageTag)
                        .where(
                            SourceImageTag.value == old_value,
                            SourceImageTag.tag_id.in_(select(SourceTag.id).where(SourceTag.template_id == template.id)),
                        )
                        .values(value=new_value)
                    )
        session.commit()
    except IntegrityError:
        session.rollback()
        raise ConflictError("tag_template_conflict", "同名标签已存在(改名将与其他数据源标签冲突)。") from None
    session.refresh(template)
    return TagTemplateOut.model_validate(template)


def delete_template(session: Session, template_id: str) -> None:
    template = session.get(TagTemplate, template_id)
    if template is None:
        raise NotFoundError("tag_template_not_found", "标签不存在。")
    # 解除数据源标签的关联(软引用);已被图片使用的标签保留,未被使用的由后续同步清理
    session.execute(update(SourceTag).where(SourceTag.template_id == template_id).values(template_id=None))
    session.delete(template)
    session.commit()


def _template_matches(template: TagTemplate, dataset_types: list[str]) -> bool:
    """标签关联的素材类型与数据源素材类型有交集才同步;未关联任何类型的标签不同步。"""
    linked = template.material_types or []
    return bool(linked) and bool(set(linked) & set(dataset_types))


def reconcile_source_tags(session: Session, source_dataset_id: str, *, cleanup: bool = False) -> list[TagTemplateOut]:
    """把与数据源素材类型匹配的标签库模板落库为该数据源的标签(SourceTag)。

    关联键是 template_id(0047 之前按名字匹配,历史数据由迁移/首读按名字认领补关联):
    - 已关联:颜色/枚举取值始终以模板为准;名字不在此覆盖(由改名传播统一处理),数据源本地改名得以保留;
    - 未关联但同名的(自建/历史):按名字认领并建立关联,避免同步时重复新建;
    - cleanup=True 时清理已不匹配、且未被任何图片使用的标签(被使用的保留,避免破坏既有标注)。
    """
    from app.core.models import SourceDataset

    dataset = session.get(SourceDataset, source_dataset_id)
    if dataset is None:
        raise NotFoundError("source_dataset_not_found", "数据源不存在。")
    dataset_types = list(dataset.material_types or [])
    templates = [item for item in session.scalars(select(TagTemplate).order_by(TagTemplate.name)) if _template_matches(item, dataset_types)]
    template_ids = {item.id for item in templates}
    all_tags = list(session.scalars(select(SourceTag).where(SourceTag.source_dataset_id == source_dataset_id)))
    by_template = {tag.template_id: tag for tag in all_tags if tag.template_id}
    by_name = {tag.name: tag for tag in all_tags}
    for template in templates:
        tag = by_template.get(template.id)
        if tag is None:
            candidate = by_name.get(template.name)
            if candidate is not None and candidate.template_id not in template_ids:
                tag = candidate
                tag.template_id = template.id
            else:
                tag = SourceTag(id=new_id("stag"), source_dataset_id=source_dataset_id, name=template.name, color=template.color, values=template.values, template_id=template.id)
                session.add(tag)
                by_name[tag.name] = tag
        tag.color = template.color
        tag.values = template.values
    if cleanup:
        used_tag_ids = {row[0] for row in session.execute(select(SourceImageTag.tag_id).distinct())}
        for tag in all_tags:
            if tag.template_id in template_ids or tag.id in used_tag_ids:
                continue
            session.delete(tag)
    session.commit()
    return [TagTemplateOut.model_validate(item) for item in templates]


def sync_to_dataset(session: Session, source_dataset_id: str) -> list[TagTemplateOut]:
    """把标签库同步到某数据源:只同步与数据源素材类型匹配的标签(含枚举值)。

    同时清掉数据源里已不匹配、且未被任何图片使用的标签,让打标界面只看到本类型相关的标签;
    已被使用的标签保留,避免破坏既有图片标注。
    """
    return reconcile_source_tags(session, source_dataset_id, cleanup=True)
