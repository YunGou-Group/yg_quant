export const MONO_RULE = "全期组均收益与组序的 Spearman 相关。正值表示高分组占优，负值表示低分组占优。组合搜索默认筛选绝对值 ≥ 0.80。";
export const ASYM_RULE = "按秩单调性选择多头端，正向取最高组，反向取最低组。多头相对基准的超额收益除以多空价差，仅描述样本内表现。";

export const COLUMN_HINTS = {
  mono_score: MONO_RULE,
  long_contribution: "(最高组 − 股票池等权) / (最高组 − 最低组)，不随因子方向翻转。",
  directional_long_contribution: ASYM_RULE,
  shape_days: "所有分组与等权基准同时有收益的交易日数。",
};

export function presentShape(kind, value) {
  if (value == null || String(value).trim() === "") return null;
  const number = Number(value);
  if (!Number.isFinite(number)) return null;
  if (kind === "mono") {
    const verdict = number > 0 ? "正向" : number < 0 ? "反向" : "无秩相关";
    return { verdict, tone: Math.abs(number) >= 0.8 ? "good" : "warn", rule: MONO_RULE };
  }
  if (kind === "asym") {
    const verdict = (number * 100).toFixed(1) + "%";
    return { verdict, tone: number < 0 || number > 1 ? "warn" : "", rule: ASYM_RULE };
  }
  return null;
}
