from __future__ import annotations


def test_tag_template_crud_and_sync(client):
    client.post("/api/material-types", json={"name": "可见光"})
    created = client.post("/api/tag-templates", json={"name": "光线", "color": "#f59e0b", "values": ["强", "弱"], "material_types": ["可见光"]})
    assert created.status_code == 201, created.text
    template = created.json()
    assert template["values"] == ["强", "弱"]

    duplicate = client.post("/api/tag-templates", json={"name": "光线"})
    assert duplicate.status_code == 409

    updated = client.patch(f"/api/tag-templates/{template['id']}", json={"values": ["强", "中", "弱"]})
    assert updated.status_code == 200
    assert updated.json()["values"] == ["强", "中", "弱"]

    listed = client.get("/api/tag-templates").json()
    assert [item["name"] for item in listed] == ["光线"]

    # 同步到数据源:创建同名枚举标签
    dataset = client.post("/api/source-datasets", json={"name": "tag-lib-src", "material_types": ["可见光"]}).json()
    synced = client.post(f"/api/tag-templates/sync/{dataset['id']}")
    assert synced.status_code == 200
    tags = client.get(f"/api/source-datasets/{dataset['id']}/tags").json()
    assert len(tags) == 1
    assert tags[0]["name"] == "光线"
    assert tags[0]["values"] == ["强", "中", "弱"]

    # 库更新取值后再同步:数据源标签同步刷新
    client.patch(f"/api/tag-templates/{template['id']}", json={"values": ["弱"]})
    client.post(f"/api/tag-templates/sync/{dataset['id']}")
    tags = client.get(f"/api/source-datasets/{dataset['id']}/tags").json()
    assert tags[0]["values"] == ["弱"]

    removed = client.delete(f"/api/tag-templates/{template['id']}")
    assert removed.status_code == 204
    assert client.get("/api/tag-templates").json() == []


def _png_bytes() -> bytes:
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (4, 4), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_tag_template_rename_propagates(client):
    """模板改名实时传播到所有数据源标签,图片标注跟随新名,且不产生重复标签。"""
    client.post("/api/material-types", json={"name": "可见光"})
    template = client.post(
        "/api/tag-templates", json={"name": "光线", "color": "#f59e0b", "values": ["强", "弱"], "material_types": ["可见光"]}
    ).json()
    ds1 = client.post("/api/source-datasets", json={"name": "源一", "material_types": ["可见光"]}).json()
    ds2 = client.post("/api/source-datasets", json={"name": "源二", "material_types": ["可见光"]}).json()

    tags1 = client.get(f"/api/source-datasets/{ds1['id']}/tags").json()
    assert [item["name"] for item in tags1] == ["光线"]
    client.get(f"/api/source-datasets/{ds2['id']}/tags")

    # 在源一上标注两张图(挂枚举值"强")
    tag_id = tags1[0]["id"]
    upload = client.post(
        f"/api/source-datasets/{ds1['id']}/images/upload",
        files=[("files", ("a.png", _png_bytes(), "image/png")), ("files", ("b.png", _png_bytes(), "image/png"))],
    )
    assert upload.status_code == 201, upload.text
    image_ids = [item["id"] for item in client.get(f"/api/source-datasets/{ds1['id']}/images").json()["items"]]
    client.post(
        f"/api/source-datasets/{ds1['id']}/images/batch-tags",
        json={"image_ids": image_ids, "tag_ids": [tag_id], "tag_values": {tag_id: "强"}},
    )

    # 改名"光线"→"光照"
    renamed = client.patch(f"/api/tag-templates/{template['id']}", json={"name": "光照"})
    assert renamed.status_code == 200, renamed.text

    for ds in (ds1, ds2):
        tags = client.get(f"/api/source-datasets/{ds['id']}/tags").json()
        assert [item["name"] for item in tags] == ["光照"], f"{ds['name']} 未跟随改名"
    # 图片标注跟随新名
    page = client.get(f"/api/source-datasets/{ds1['id']}/images").json()
    for item in page["items"]:
        assert [tag["name"] for tag in item["tags"]] == ["光照"]

    # 再次同步:按 template_id 关联,不再新建重复标签
    client.post(f"/api/tag-templates/sync/{ds1['id']}")
    tags = client.get(f"/api/source-datasets/{ds1['id']}/tags").json()
    assert len(tags) == 1 and tags[0]["name"] == "光照"

    # 改名与其他数据源自建标签重名 → 409,模板名与所有数据源标签均回滚
    ds3 = client.post("/api/source-datasets", json={"name": "源三", "material_types": ["可见光"]}).json()
    client.get(f"/api/source-datasets/{ds3['id']}/tags")
    local = client.post(f"/api/source-datasets/{ds3['id']}/tags", json={"name": "天气", "color": "#22c55e"})
    assert local.status_code == 201, local.text
    conflict = client.patch(f"/api/tag-templates/{template['id']}", json={"name": "天气"})
    assert conflict.status_code == 409
    assert [item["name"] for item in client.get("/api/tag-templates").json()] == ["光照"]
    assert [item["name"] for item in client.get(f"/api/source-datasets/{ds1['id']}/tags").json()] == ["光照"]
    assert sorted(item["name"] for item in client.get(f"/api/source-datasets/{ds3['id']}/tags").json()) == ["光照", "天气"]


def test_tag_template_value_rename_propagates(client):
    """枚举取值一对一改名(带 value_renames)时,历史标注值一并迁移;不带映射则保留原值。"""
    client.post("/api/material-types", json={"name": "可见光"})
    template = client.post(
        "/api/tag-templates", json={"name": "光线", "color": "#f59e0b", "values": ["强", "弱"], "material_types": ["可见光"]}
    ).json()
    dataset = client.post("/api/source-datasets", json={"name": "源", "material_types": ["可见光"]}).json()
    tag = client.get(f"/api/source-datasets/{dataset['id']}/tags").json()[0]

    upload = client.post(
        f"/api/source-datasets/{dataset['id']}/images/upload",
        files=[("files", ("a.png", _png_bytes(), "image/png")), ("files", ("b.png", _png_bytes(), "image/png"))],
    )
    assert upload.status_code == 201, upload.text
    image_ids = [item["id"] for item in client.get(f"/api/source-datasets/{dataset['id']}/images").json()["items"]]
    applied = client.post(
        f"/api/source-datasets/{dataset['id']}/images/batch-tags",
        json={"image_ids": image_ids, "tag_ids": [tag["id"]], "tag_values": {tag["id"]: "强"}},
    )
    assert applied.status_code == 200, applied.text

    # 不带映射改枚举:定义更新,历史标注保留原值"强"
    client.patch(f"/api/tag-templates/{template['id']}", json={"values": ["高", "弱"]})
    page = client.get(f"/api/source-datasets/{dataset['id']}/images").json()
    assert [tag["value"] for item in page["items"] for tag in item["tags"]] == ["强", "强"]

    # 带映射"强"→"高":历史标注值迁移
    mapped = client.patch(
        f"/api/tag-templates/{template['id']}", json={"values": ["高", "弱"], "value_renames": {"强": "高"}}
    )
    assert mapped.status_code == 200, mapped.text
    page = client.get(f"/api/source-datasets/{dataset['id']}/images").json()
    assert [tag["value"] for item in page["items"] for tag in item["tags"]] == ["高", "高"]
    # 迁移后按新值过滤能命中
    strong = client.get(
        f"/api/source-datasets/{dataset['id']}/images",
        params={"tag_ids": tag["id"], "tag_values": f'{{"{tag["id"]}": "高"}}'},
    ).json()
    assert strong["total"] == 2


def test_material_type_crud_and_source_dataset_attribute(client):
    """素材类型库 CRUD + 数据源多选属性 + 改名/删除级联。"""
    # 库:创建/重名 409
    first = client.post("/api/material-types", json={"name": "可见光图片", "description": "白天拍摄"})
    assert first.status_code == 201, first.text
    visible = first.json()
    assert client.post("/api/material-types", json={"name": "可见光图片"}).status_code == 409
    infrared = client.post("/api/material-types", json={"name": "红外视频"}).json()

    listed = client.get("/api/material-types").json()
    assert [item["name"] for item in listed] == ["可见光图片", "红外视频"]

    # 数据源:创建带素材类型;未知类型 409
    created = client.post(
        "/api/source-datasets",
        json={"name": "风机巡检素材", "material_types": ["可见光图片", "红外视频"]},
    )
    assert created.status_code == 201, created.text
    dataset_id = created.json()["id"]
    assert created.json()["material_types"] == ["可见光图片", "红外视频"]

    unknown = client.post("/api/source-datasets", json={"name": "bad", "material_types": ["不存在"]})
    assert unknown.status_code == 409
    assert "素材类型不存在" in unknown.json()["error"]["message"]

    # 更新多选
    updated = client.patch(f"/api/source-datasets/{dataset_id}", json={"material_types": ["可见光图片"]})
    assert updated.json()["material_types"] == ["可见光图片"]

    # 类型改名 → 数据源引用级联更新
    renamed = client.patch(f"/api/material-types/{visible['id']}", json={"name": "可见光照片"})
    assert renamed.status_code == 200
    after_rename = next(item for item in client.get("/api/source-datasets").json() if item["id"] == dataset_id)
    assert after_rename["material_types"] == ["可见光照片"]

    # 删除类型 → 数据源引用清理
    client.patch(f"/api/source-datasets/{dataset_id}", json={"material_types": ["可见光照片", "红外视频"]})
    assert client.delete(f"/api/material-types/{infrared['id']}").status_code == 204
    after_delete = next(item for item in client.get("/api/source-datasets").json() if item["id"] == dataset_id)
    assert after_delete["material_types"] == ["可见光照片"]

    assert client.delete(f"/api/material-types/{visible['id']}").status_code == 204
    assert client.get("/api/material-types").json() == []


def test_tag_sync_filters_by_material_types(client):
    """数据源只加载与其素材类型匹配的标签;未关联类型的标签不同步。"""
    client.post("/api/material-types", json={"name": "叶片"})
    client.post("/api/material-types", json={"name": "红外"})
    client.post("/api/tag-templates", json={"name": "叶标签", "color": "#f59e0b", "material_types": ["叶片"]})
    client.post("/api/tag-templates", json={"name": "红标签", "color": "#22c55e", "material_types": ["红外"]})
    client.post("/api/tag-templates", json={"name": "未关联", "color": "#3157d5"})

    blade = client.post("/api/source-datasets", json={"name": "叶源", "material_types": ["叶片"]}).json()
    tags = client.get(f"/api/source-datasets/{blade['id']}/tags").json()
    assert [item["name"] for item in tags] == ["叶标签"]

    infrared = client.post("/api/source-datasets", json={"name": "红源", "material_types": ["红外"]}).json()
    tags = client.get(f"/api/source-datasets/{infrared['id']}/tags").json()
    assert [item["name"] for item in tags] == ["红标签"]

    untyped = client.post("/api/source-datasets", json={"name": "无源"}).json()
    assert client.get(f"/api/source-datasets/{untyped['id']}/tags").json() == []

    # 同步端点同样按类型过滤
    synced = client.post(f"/api/tag-templates/sync/{blade['id']}")
    assert [item["name"] for item in synced.json()] == ["叶标签"]


def test_tag_material_types_validated(client):
    """关联的素材类型必须存在于素材类型库。"""
    bad = client.post("/api/tag-templates", json={"name": "坏", "color": "#f59e0b", "material_types": ["不存在"]})
    assert bad.status_code == 409
