<script setup>
import { computed } from "vue";
import ChartGallery from "./charts/ChartGallery.vue";
import {
  BARRA_STYLE_KEYS,
  BARRA_STYLE_LABELS,
  flattenEvalResult,
} from "./charts/seriesUtils.js";
import { icirValue, fmt } from "../format.js";
import { presentShape } from "../factorShape.js";

const props = defineProps({
  data: { type: Object, default: null },
  schema: { type: Object, default: null },
});

function fieldHint(metricName, fieldName) {
  const metric = (props.schema?.metrics || []).find((item) => item.name === metricName);
  const field = (metric?.fields || []).find((item) => item.name === fieldName);
  if (!field) return "";
  return `${field.dimension}：${field.meaning}`;
}

const series = computed(() => flattenEvalResult(props.data));

function exposureStyleItems(scalars) {
  if (!scalars) return [];
  return BARRA_STYLE_KEYS.map((key) => {
    const comparable = `mean_abs_std_${key}` in scalars;
    const value = comparable ? scalars[`mean_abs_std_${key}`] : scalars[`ma_abs_${key}`] ?? scalars[`mean_abs_${key}`];
    const label = BARRA_STYLE_LABELS[key] || key;
    return {
      label: comparable ? `标准化 |β| ${label}` : `|maβ| ${label}`,
      value,
      title: fieldHint("exposure", comparable ? `mean_abs_std_${key}` : `ma_abs_${key}`),
    };
  });
}

function attributionStyleItems(scalars) {
  if (!scalars) return [];
  return BARRA_STYLE_KEYS.map((key) => {
    const value = scalars[`cum_attr_${key}`];
    const label = BARRA_STYLE_LABELS[key] || key;
    return {
      label: `累计 ${label}`,
      value,
      title: fieldHint("attribution", `cum_attr_${key}`),
    };
  });
}

const kpis = computed(() => {
  const data = props.data;
  if (!data) return [];
  const metrics = data.metrics || {};
  const ic = metrics.rank_ic || {};
  const icir = metrics.icir || {};
  const trend = metrics.long_short_term_consistency || {};
  const quantile = metrics.quantile || {};
  const shape = metrics.factor_shape?.scalars || {};
  const monoView = presentShape("mono", shape.mono_score);
  const asymView = presentShape("asym", shape.directional_long_contribution);
  const coverage = metrics.coverage_rate || {};
  const exp = metrics.exposure?.scalars || {};
  const attr = metrics.attribution?.scalars || {};
  const market = data.market || {};
  const marketLabel = market.label || "沪深300";
  const marketKpis = data.market
    ? [
        {
          label: `${marketLabel}区间`,
          value: market.scalars?.cum_last,
          title: "评估窗内指数收盘累计收益，只表示市场状态，不是超额、也不是因子远期收益",
        },
        {
          label: "大盘最大回撤",
          value: market.scalars?.max_drawdown,
          title: "评估窗内指数从高点回撤的最小值",
        },
      ]
    : [];
  const groups = [
    {
      title: "预测力",
      items: [
        { label: `RankIC均值(${data.horizon})`, value: ic.scalars?.mean, title: fieldHint("rank_ic", "mean") },
        { label: "ICIR", value: icirValue(ic, icir), title: fieldHint("icir", "icir") },
        { label: "RankIC_20均值", value: metrics.rank_ic_20?.scalars?.mean, title: fieldHint("rank_ic_20", "mean") },
        { label: "RankIC_20 IR", value: metrics.rank_ic_ir_20?.scalars?.icir, title: fieldHint("rank_ic_ir_20", "icir") },
        { label: "IC_20均值", value: metrics.ic_20?.scalars?.mean, title: fieldHint("ic_20", "mean") },
        { label: "IC_20 IR", value: metrics.ic_ir_20?.scalars?.icir, title: fieldHint("ic_ir_20", "icir") },
        { label: "纯化IC均值", value: metrics.pure_ic?.scalars?.mean, title: fieldHint("pure_ic", "mean") },
        { label: "纯化ICIR", value: metrics.pure_ic?.scalars?.icir, title: fieldHint("pure_ic", "icir") },
        { label: "分层价差", value: quantile.scalars?.spread, title: fieldHint("quantile", "spread") },
        { label: "单调性", value: quantile.scalars?.monotonicity, title: fieldHint("quantile", "monotonicity") },
      ],
    },
    {
      title: "分层形态",
      items: [
        {
          label: "形态有效日",
          value: shape.shape_days,
          title: fieldHint("factor_shape", "shape_days"),
        },
        {
          label: "高分组贡献",
          value: shape.long_contribution,
          title: fieldHint("factor_shape", "long_contribution"),
        },
        {
          label: "秩单调性",
          value: shape.mono_score,
          title: fieldHint("factor_shape", "mono_score"),
          verdict: monoView?.verdict,
          tone: monoView?.tone,
          rule: monoView?.rule,
        },
        {
          label: "多头贡献",
          value: shape.directional_long_contribution,
          title: fieldHint("factor_shape", "directional_long_contribution"),
          verdict: asymView?.verdict,
          tone: asymView?.tone,
          rule: asymView?.rule,
        },
      ],
    },
    { title: "市场", items: marketKpis },
    {
      title: "风格暴露",
      items: [
        ...exposureStyleItems(exp),
        { label: "行业哑变量", value: exp.n_industries, title: fieldHint("exposure", "n_industries") },
        { label: "|maβ| 行业", value: exp.ma_abs_industry, title: fieldHint("exposure", "ma_abs_industry") },
        { label: "主行业", value: exp.top_industry, title: fieldHint("exposure", "top_industry") },
        { label: "|maβ| 主行业", value: exp.ma_abs_top_industry, title: fieldHint("exposure", "ma_abs_top_industry") },
      ],
    },
    {
      title: "风格归因",
      items: [
        ...[
          ["因子收益", "factor_return"], ["风格贡献", "attr_style"],
          ["行业贡献", "attr_industry"], ["特异贡献", "residual"], ["样本差异", "sample_effect"],
        ].map(([label, key]) => ({
          label: `日均${label} (BP)`,
          value: attr[`mean_${key}`] == null ? null : (attr[`mean_${key}`] * 10000).toFixed(2),
          title: "每个有效评估日的远期贡献均值，持有期大于一天时窗口重叠",
        })),
        { label: "有效归因日", value: attr.n_days },
        { label: "平均覆盖率", value: attr.mean_attr_coverage == null ? null : (attr.mean_attr_coverage * 100).toFixed(2) + "%" },
        { label: "日均覆盖股票数", value: attr.mean_attr_count },
        { label: "累计因子收益", value: attr.cum_factor, title: fieldHint("attribution", "cum_factor") },
        { label: "累计模型解释收益", value: attr.cum_explained, title: fieldHint("attribution", "cum_explained") },
        { label: "累计风格贡献", value: attr.cum_attr_style, title: fieldHint("attribution", "cum_attr_style") },
        { label: "累计行业贡献", value: attr.cum_attr_industry, title: fieldHint("attribution", "cum_attr_industry") },
        { label: "累计特异贡献", value: attr.cum_residual, title: fieldHint("attribution", "cum_residual") },
        { label: "累计样本差异", value: attr.cum_sample_effect, title: fieldHint("attribution", "cum_sample_effect") },
        { label: "特异贡献波动", value: attr.residual_std },
        { label: "特异贡献相关性", value: attr.residual_corr },
        ...attributionStyleItems(attr),
      ],
    },
    {
      title: "时效 / 覆盖",
      items: [
        { label: "RankIC正值比例", value: ic.scalars?.positive_ratio, title: fieldHint("rank_ic", "positive_ratio") },
        { label: "RankIC_20正值比例", value: metrics.rank_ic_20?.scalars?.positive_ratio, title: fieldHint("rank_ic_20", "positive_ratio") },
        { label: "长短窗一致性", value: trend.scalars?.last ?? trend.scalars?.mean, title: fieldHint("long_short_term_consistency", "last") },
        { label: "覆盖率", value: coverage.scalars?.mean ?? coverage.scalars?.coverage_mean, title: fieldHint("coverage_rate", "mean") },
      ],
    },
  ];
  return groups
    .map((group) => ({
      ...group,
      items: group.items.filter((item) => {
        if (item.value == null || item.value === "") return false;
        if (typeof item.value === "string") return true;
        return !Number.isNaN(item.value);
      }),
    }))
    .filter((group) => group.items.length);
});
</script>

<template>
  <div>
    <div class="kpi-groups">
      <section v-for="group in kpis" :key="group.title" class="kpi-group">
        <div class="kpi-title">{{ group.title }}</div>
        <div class="kpis">
          <div v-for="item in group.items" :key="item.label" class="kpi" :title="item.title">
            <div class="n">{{ fmt(item.value) }}</div>
            <div v-if="item.verdict" class="verdict" :class="item.tone">{{ item.verdict }}</div>
            <div class="l">{{ item.label }}</div>
            <div v-if="item.rule" class="rule">{{ item.rule }}</div>
          </div>
        </div>
      </section>
    </div>
    <ChartGallery v-if="data" :series="series" :horizon="data.horizon" />
  </div>
</template>

<style scoped>
.kpi-groups {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 8px 0 16px;
}

.kpi-group {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 10px 12px 12px;
}

.kpi-title {
  margin-bottom: 8px;
  color: var(--muted);
  font-size: 12px;
  font-weight: 600;
}

.kpis {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.kpi {
  background: #243044;
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 10px 14px;
  min-width: 120px;
  cursor: help;
}

.kpi .n {
  font-size: 18px;
  font-variant-numeric: tabular-nums;
}

.kpi .l {
  color: var(--muted);
  font-size: 12px;
}

.verdict {
  margin-top: 2px;
  font-size: 12px;
}

.verdict.good { color: #3dd68c; }
.verdict.warn { color: #e6b35a; }
.verdict.bad { color: #ff8b80; }

.rule {
  max-width: 240px;
  margin-top: 4px;
  color: var(--muted);
  font-size: 11px;
  line-height: 1.35;
  white-space: normal;
}
</style>
