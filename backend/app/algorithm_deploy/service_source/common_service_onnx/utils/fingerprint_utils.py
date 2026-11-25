from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np


@dataclass
class FingerprintConfig:
    """指纹比较配置（与 blade_defect_detect.FingerprintConfig 一致）。

    [2026-10 校正] 生成端 F4a/F4c 已改为除以叶片轴长（原除以箭头线长, 量纲
    放大到 ±3 且跨天不稳定, 贡献跨天正对距离的 89.6%）。本处四个 hard 阈值
    按新量纲正样本对(同机组同一缺陷, 239 指纹/45 机组)差值 p99×1.1 重定。
    注意1: blade_defect_detect 侧的同名配置需同步。
    注意2: 旧库存指纹的 F4a/F4c 为旧量纲(±3), 与新指纹的 F4a 硬筛必然互拒,
    升级后存量告警会各重报一次, 之后新指纹之间正常合并。
    """
    hard_arrow_along_threshold: float = 0.61   # 新量纲(轴长归一化)正对 p99(0.55)×1.1
    hard_arrow_cross_threshold: float = 0.16   # 新量纲(轴长归一化)正对 p99(0.14)×1.1
    hard_le_te_ratio_threshold: float = 0.42   # 正对 p99(0.38)×1.1
    min_identity_factors_for_match: int = 1

    cluster_span_arrow_along: float = 0.25
    cluster_span_arrow_cross: float = 0.30
    cluster_span_le_te_ratio: float = 0.12

    # [权重重校 2026-11] 依据 20261102 批次+语料库合并调参, 三个独立集同向验证:
    #   F3 夹角 AUC=0.717 最强但原权重仅 0.08; F2/F4c 跨天漂移大(p90 0.32/0.13)清零;
    #   F6 生长折减保护后区分度好加倍。效果: 新批次跨天 17%->35%, 语料 62%->67%,
    #   真实告警月度 16.4%->18.6%, 同图误匹持平 14/45。
    #   F2/F4c 因子仍计算并编码, 仅不参与距离(数据积累后可重新校准)。
    weight_along_axis: float = 0.08
    weight_angle_with_blade: float = 0.08
    weight_arrow_along: float = 0.12      # 0.24 -> 0.12
    weight_arrow_cross: float = 0.0       # 0.10 -> 0.0
    weight_le_te_ratio: float = 0.0       # 0.35 -> 0.0
    weight_crack_ratio: float = 0.70      # 0.35 -> 0.70

    # [F7 形状因子 2026-10] 坐标系无关的裂纹形态；权重按 239 指纹正/负对校准:
    # tortuosity AUC=0.551, solidity AUC=0.569 → 小权重；fragment AUC=0.333(无信息) → 0
    weight_tortuosity: float = 0.05       # F7a 走形度(轮廓/外接矩形面积)
    weight_solidity: float = 0.08         # F7b 致密度(轮廓/凸包面积)
    weight_fragment: float = 0.0          # F7c 碎片数(校准无判别力, 保留字段兼容)

    # [合并优化 2026-10 二轮-第4项] 单因子差值封顶后再平方: 单因子大漂移不再
    # 支配整体距离(残差分析: 跨天失败对被 1~2 个因子的平方差放大杀掉, 其余因子吻合)
    diff_cap: float = 0.4
    # [第1项] F6 生长折减: 长宽比在 growth_factor 倍以内按裂纹生长折减(裂纹只会变长)
    crack_ratio_growth_discount: float = 0.5
    crack_ratio_growth_factor: float = 2.0
    # [第5项] 时间先验分档阈值: (最大间隔天数, 阈值), 隔天宽/隔月紧; 无时间信息时用 match_threshold
    time_gap_tiers: tuple = ((3.0, 0.17), (14.0, 0.13), (float("inf"), 0.10))

    def threshold_for_gap(self, days):
        """按两条指纹的时间间隔(天)取分档匹配阈值; days=None 用 match_threshold"""
        if days is None:
            return self.match_threshold
        for max_days, th in self.time_gap_tiers:
            if days <= max_days:
                return th
        return self.match_threshold

    match_threshold: float = 0.13
    # [惩罚重校 2026-11-05] 0.12→0.03。原值随因子权重线性放大(0.12×w), F6 权重
    # 加倍至 0.70 后, "一方 F6=None"(小裂纹门控帧)的惩罚项达 0.084, 把指纹几乎
    # 相同的同裂纹帧推开。0.03 为四数据集扫描甜点: 1105批次 65.4%→69.2%,
    # 1102批次 52.1%→58.3%, 语料库 66.5%→71.1%, 真实告警月度 18.6%→19.8%,
    # 同图误匹护栏持平(14/45); 0.02 以下护栏开始恶化(15→21)。
    missing_factor_penalty_asymmetric: float = 0.03
    normalize_to_full_weights: bool = True

    hard_crack_ratio_threshold: float = 0.76  # F6 硬约束（相对差值 |r1-r2|/(r1+r2), 0.30 -> 正对 p99(0.69)×1.1）

    min_crack_length_for_angle: float = 30.0
    strip_width_fraction: float = 0.15
    min_axis_length_px: float = 100.0
    min_width_ratio: float = 1.3


_DEFAULT_CONFIG = FingerprintConfig()


def passes_hard_filter(fp1, fp2, config: FingerprintConfig = _DEFAULT_CONFIG) -> bool:
    """硬预筛：检查两个指纹是否可能是同一裂纹。

    身份因子 = F6(crack_ratio) + F2(=le_te_ratio) + F4a/F4c。
    [优化2] F6=crack_ratio 是尺度稳定锚（不受 root/tip/箭头/LE-TE 推断影响，
            且裂纹属性中总能算得出），因此不再因 F1(沿轴)/physical-coords 缺失
            而整体拒绝——只要双方都具备任一可比身份因子即放行进入软打分，
            避免"叶片局部/退化帧指纹被直接杀死"。
    F6 仅在双方都有时作为硬约束（相对差 |r1-r2|/(r1+r2)）。
    F2(=F5) 仅在双方 LE/TE 已识别且 le_te_ratio 都算得出时作硬约束。
    F4 仅在双方 arrow_visible 且值非 None 时作硬约束。
    """
    # 只要双方具备任一可比身份因子即可继续（crack_ratio 通常双方都有）
    has_any = False
    if fp1.crack_ratio is not None and fp2.crack_ratio is not None:
        has_any = True
    if (fp1.le_te_resolved and fp2.le_te_resolved
            and fp1.le_te_ratio is not None and fp2.le_te_ratio is not None):
        has_any = True
    if (fp1.arrow_visible and fp2.arrow_visible
            and fp1.arrow_along is not None and fp2.arrow_along is not None):
        has_any = True
    if not has_any:
        return False

    if fp1.crack_ratio is not None and fp2.crack_ratio is not None:
        r1, r2 = fp1.crack_ratio, fp2.crack_ratio
        denom = r1 + r2
        if denom > 1e-6 and abs(r1 - r2) / denom > config.hard_crack_ratio_threshold:
            return False

    if fp1.le_te_resolved and fp2.le_te_resolved:
        if fp1.le_te_ratio is not None and fp2.le_te_ratio is not None:
            # [优化3] LE/TE 翻转保护：即使 r 与 1-r 互换也不判为悬殊
            d = min(abs(fp1.le_te_ratio - fp2.le_te_ratio),
                    abs(fp1.le_te_ratio - (1 - fp2.le_te_ratio)))
            if d > config.hard_le_te_ratio_threshold:
                return False

    if fp1.arrow_visible and fp2.arrow_visible:
        if fp1.arrow_along is not None and fp2.arrow_along is not None:
            # 沿轴 / 垂直轴有符号偏移，对称容忍反向（符号翻转）
            d = min(abs(fp1.arrow_along - fp2.arrow_along),
                    abs(fp1.arrow_along + fp2.arrow_along))
            if d > config.hard_arrow_along_threshold:
                return False
        if fp1.arrow_cross is not None and fp2.arrow_cross is not None:
            d = min(abs(fp1.arrow_cross - fp2.arrow_cross),
                    abs(fp1.arrow_cross + fp2.arrow_cross))
            if d > config.hard_arrow_cross_threshold:
                return False

    return True


def compute_fingerprint_distance(fp1, fp2, config: FingerprintConfig = _DEFAULT_CONFIG) -> float:
    """软打分：计算两个指纹的加权距离。值越小表示越相似。

    加权 F1（along_axis）+ F3（angle_with_blade）+ F4a（arrow_along）
    + F4c（arrow_cross）+ F2(=F5)（le_te_ratio）+ F6（crack_ratio）。

    缺失身份因子（一方有另一方无）向分子加入 penalty × weight 惩罚项。
    normalize_to_full_weights=True 时用全部权重之和归一化。
    """
    factors = {}
    missing_penalty_weight = 0.0

    if fp1.along_axis is not None and fp2.along_axis is not None:
        factors['along_axis'] = (abs(fp1.along_axis - fp2.along_axis), config.weight_along_axis)

    # F6 稳定锚：裂纹长宽比（任何帧都能算，不依赖任何脆弱推断）
    if fp1.crack_ratio is not None and fp2.crack_ratio is not None:
        r1, r2 = fp1.crack_ratio, fp2.crack_ratio
        denom = r1 + r2
        rel = abs(r1 - r2) / denom if denom > 1e-6 else 0.0
        # [第1项] 生长折减: 2 倍以内的长宽比差异可能只是裂纹生长, 折减其惩罚
        if config.crack_ratio_growth_discount < 1.0:
            lo, hi = min(r1, r2), max(r1, r2)
            if hi <= lo * config.crack_ratio_growth_factor + 1e-9:
                rel *= config.crack_ratio_growth_discount
        factors['crack_ratio'] = (rel, config.weight_crack_ratio)
    elif (fp1.crack_ratio is None) != (fp2.crack_ratio is None):
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_crack_ratio

    if (fp1.le_te_ratio is not None and fp2.le_te_ratio is not None
            and fp1.le_te_resolved and fp2.le_te_resolved):
        # [优化3] LE/TE 翻转保护：对称取 min(d, 1-d)
        d = min(abs(fp1.le_te_ratio - fp2.le_te_ratio),
                abs(fp1.le_te_ratio - (1 - fp2.le_te_ratio)))
        factors['le_te_ratio'] = (d, config.weight_le_te_ratio)
    elif fp1.le_te_resolved != fp2.le_te_resolved:
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_le_te_ratio

    angle_diff = abs(fp1.angle_with_blade - fp2.angle_with_blade)
    angle_diff = min(angle_diff, 180 - angle_diff)
    factors['angle_with_blade'] = (angle_diff / 180.0, config.weight_angle_with_blade)

    if fp1.arrow_visible and fp2.arrow_visible:
        if fp1.arrow_along is not None and fp2.arrow_along is not None:
            d = min(abs(fp1.arrow_along - fp2.arrow_along),
                    abs(fp1.arrow_along + fp2.arrow_along))
            factors['arrow_along'] = (d, config.weight_arrow_along)
    elif fp1.arrow_visible != fp2.arrow_visible:
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_arrow_along

    if fp1.arrow_visible and fp2.arrow_visible:
        if fp1.arrow_cross is not None and fp2.arrow_cross is not None:
            d = min(abs(fp1.arrow_cross - fp2.arrow_cross),
                    abs(fp1.arrow_cross + fp2.arrow_cross))
            factors['arrow_cross'] = (d, config.weight_arrow_cross)
    elif fp1.arrow_visible != fp2.arrow_visible:
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_arrow_cross

    # [F7 形状因子] 坐标系无关；getattr 兼容业务侧旧对象（无该属性按缺失处理）
    t1 = getattr(fp1, 'tortuosity', None)
    t2 = getattr(fp2, 'tortuosity', None)
    if t1 is not None and t2 is not None:
        factors['tortuosity'] = (abs(t1 - t2), config.weight_tortuosity)
    elif (t1 is None) != (t2 is None):
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_tortuosity

    s1 = getattr(fp1, 'solidity', None)
    s2 = getattr(fp2, 'solidity', None)
    if s1 is not None and s2 is not None:
        factors['solidity'] = (abs(s1 - s2), config.weight_solidity)
    elif (s1 is None) != (s2 is None):
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_solidity

    g1 = getattr(fp1, 'fragment_count', None)
    g2 = getattr(fp2, 'fragment_count', None)
    if g1 is not None and g2 is not None:
        factors['fragment'] = (min(abs(g1 - g2) / 2.0, 1.0), config.weight_fragment)
    elif (g1 is None) != (g2 is None):
        missing_penalty_weight += config.missing_factor_penalty_asymmetric * config.weight_fragment

    if not factors:
        return 1.0

    # [第4项] 单因子差值封顶: min(diff, cap) 后再平方, 单因子异常不否决整体
    cap = config.diff_cap
    weighted_sum = sum(w * min(diff, cap) ** 2 for diff, w in factors.values()) + missing_penalty_weight
    if config.normalize_to_full_weights:
        all_weights = (config.weight_along_axis + config.weight_angle_with_blade +
                       config.weight_arrow_along + config.weight_arrow_cross +
                       config.weight_le_te_ratio + config.weight_crack_ratio +
                       config.weight_tortuosity + config.weight_solidity + config.weight_fragment)
        return float(np.sqrt(weighted_sum / all_weights))
    else:
        total_weight = sum(w for _, w in factors.values())
        return float(np.sqrt(weighted_sum / total_weight))


def pairwise_span_ok(fp1, fp2, config: FingerprintConfig = _DEFAULT_CONFIG) -> bool:
    """检查两个指纹的 F4a/F4c/F2(=F5) pairwise 差值是否在 cluster_span 阈值内。

    任一分量双方都有值且差值超阈值 → 返回 False。
    一方或双方缺失 → 不约束（返回 True）。
    """
    if fp1.arrow_along is not None and fp2.arrow_along is not None:
        if abs(fp1.arrow_along - fp2.arrow_along) > config.cluster_span_arrow_along:
            return False
    if fp1.arrow_cross is not None and fp2.arrow_cross is not None:
        if abs(fp1.arrow_cross - fp2.arrow_cross) > config.cluster_span_arrow_cross:
            return False
    if fp1.le_te_ratio is not None and fp2.le_te_ratio is not None:
        if abs(fp1.le_te_ratio - fp2.le_te_ratio) > config.cluster_span_le_te_ratio:
            return False
    return True


def decode_fingerprint_code(code: str):
    """将指纹编码字符串解析为指纹对象，用于 find_best_match 等比较函数。

    支持两种格式：
      [新] "F1|F2|F3|F4a|F4c|flags|F6r"（_encode_fingerprint 的新格式）：
           flags 显式编码布尔标志（bit0=uses_physical，bit1=le_te_resolved，
           bit2=arrow_visible），F6r=crack_ratio 稳定锚。
      [旧] "F1|F2|F3|F4a|F4c"（5 段，历史数据）：无 flags / crack_ratio。
           向后兼容：布尔标志按旧逻辑从数值反推，crack_ratio=None。
    字段缺失用 'x' 占位。
    """
    parts = code.split("|")

    def _parse(i):
        v = parts[i].strip() if i < len(parts) else 'x'
        return None if v == 'x' else float(v)

    f1 = _parse(0)
    f2 = _parse(1)
    f3 = _parse(2)
    f4a = _parse(3)
    f4c = _parse(4)

    def _parse_int(i):
        v = _parse(i)
        return None if v is None else int(round(v))

    # [兼容] 旧 5 段格式：无 flags/F6，全部用数值反推；F4a/F4c 旧量纲同样置 None
    if len(parts) <= 5:
        fp = SimpleNamespace()
        fp.along_axis = f1
        fp.le_te_ratio = f2
        fp.angle_with_blade = f3 if f3 is not None else 0.0
        fp.arrow_along = None
        fp.arrow_cross = None
        fp.crack_ratio = None
        fp.uses_physical_coords = f1 is not None
        fp.le_te_resolved = f2 is not None
        fp.arrow_visible = f4a is not None and f4c is not None
        fp.blade_index = 0
        fp.direction_lowconf = False
        fp.tortuosity = None
        fp.solidity = None
        fp.fragment_count = None
        return fp

    # 新格式：显式标志位 + F6
    f6ix_raw = parts[5].strip()
    f6_r = _parse(6)

    # [存量兼容] 编码段数即量纲版本: 7 段 = F4a/F4c 旧量纲(除以箭头线长, ±3),
    # 10 段 = 新量纲(除以叶片轴长, |值|<=0.85)。两种尺度同池比较必然硬筛互拒,
    # 旧编码的 F4a/F4c 置 None(按缺失处理, 靠 F1/F2/F3/F6 合并), 避免存量告警全部重报。
    if len(parts) <= 7:
        f4a = None
        f4c = None

    try:
        flags = int(float(f6ix_raw)) if f6ix_raw not in ('', 'x') else 0
    except (TypeError, ValueError):
        flags = 0
    uses_physical = bool(flags & 1)
    le_te_resolved = bool(flags & 2)
    arrow_visible = bool(flags & 4)
    # bit3 = 方向低置信(该帧 F1/F4a/F4c 已编码为 x); 旧格式无此位, 默认 False
    direction_lowconf = bool(flags & 8)

    fp = SimpleNamespace()
    fp.along_axis = f1
    fp.le_te_ratio = f2
    fp.angle_with_blade = f3 if f3 is not None else 0.0
    fp.arrow_along = f4a
    fp.arrow_cross = f4c
    fp.crack_ratio = f6_r
    fp.uses_physical_coords = uses_physical
    fp.le_te_resolved = le_te_resolved
    fp.arrow_visible = arrow_visible
    fp.blade_index = 0
    fp.direction_lowconf = direction_lowconf
    # [F7 形状因子] 第 8~10 段；旧 7 段编码补 None（软打分按缺失处理）
    fp.tortuosity = _parse(7)
    fp.solidity = _parse(8)
    fp.fragment_count = _parse_int(9)
    return fp


def find_best_match(target_fp, candidates, config: FingerprintConfig = _DEFAULT_CONFIG,
                    time_gap_days=None):
    """从一组指纹中查找与目标指纹最匹配的一个。

    先硬预筛过滤，再对通过的候选计算软打分距离，返回距离最小的匹配。
    所有候选均不通过硬预筛或距离超过阈值时返回 None。

    [第5项] time_gap_days: 两条指纹的时间间隔(天); 提供时调用方应按
    config.threshold_for_gap(time_gap_days) 判定距离是否匹配(返回值仍不含阈值判定)。

    Args:
        target_fp: 目标指纹
        candidates: list[指纹对象]，待匹配的候选指纹列表
        config: 比较配置
        time_gap_days: 可选, 时间间隔天数(仅透传语义, 不影响返回的距离本身)

    Returns:
        (best_index, best_distance, best_fp) or None
    """
    best_idx = None
    best_dist = float('inf')
    best_fp = None

    for i, cand in enumerate(candidates):
        if not passes_hard_filter(target_fp, cand, config):
            continue
        d = compute_fingerprint_distance(target_fp, cand, config)
        if d < best_dist:
            best_dist = d
            best_idx = i
            best_fp = cand

    if best_idx is not None:
        return best_idx, best_dist, best_fp
    return None


def match_fingerprints(current_fingerprints, reference_fingerprints,
                       config: FingerprintConfig = _DEFAULT_CONFIG):
    """匹配两组指纹。

    流程：
      1. 硬预筛（passes_hard_filter）
      2. 软打分（compute_fingerprint_distance）
      3. 贪心+冲突仲裁：同一 ref 只能被一个 cur 选中
      4. 距离 < match_threshold 才认为匹配成功

    Args:
        current_fingerprints: list[指纹对象]，当前图片的裂纹列表
        reference_fingerprints: list[指纹对象]，参考裂纹列表

    Returns:
        list[tuple[int, int | None]]: (cur_idx, ref_idx or None)
    """
    candidates = []
    for ci, cur in enumerate(current_fingerprints):
        for ri, ref in enumerate(reference_fingerprints):
            if not passes_hard_filter(cur, ref, config):
                continue
            d = compute_fingerprint_distance(cur, ref, config)
            if d < config.match_threshold:
                candidates.append((d, ci, ri))

    candidates.sort(key=lambda x: x[0])

    matched_cur = set()
    matched_ref = set()
    result = []
    for ci in range(len(current_fingerprints)):
        result.append((ci, None))

    result_map = {}
    for d, ci, ri in candidates:
        if ci in matched_cur or ri in matched_ref:
            continue
        result_map[ci] = ri
        matched_cur.add(ci)
        matched_ref.add(ri)

    final = []
    for ci in range(len(current_fingerprints)):
        final.append((ci, result_map.get(ci)))
    return final
