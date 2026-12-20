<script setup>
import { computed } from "vue";
import ChartPanel from "./ChartPanel.vue";
import { PLOT_COLORS } from "./plotTheme.js";
import { asXY, orderedStyleKeys, styleLabel } from "./seriesUtils.js";

const props = defineProps({ series: { type: Object, default: () => ({}) } });

/** 只画均线，避免 10 条日频叠在一起看不清。 */
const standardized = computed(() => orderedStyleKeys(props.series, "std_beta_").length > 0);
const traces = computed(() => {
  const s = props.series || {};
  const prefix = standardized.value ? "std_beta_" : "beta_";
  const keys = orderedStyleKeys(s, `ma_${prefix}`).length
    ? orderedStyleKeys(s, `ma_${prefix}`)
    : orderedStyleKeys(s, prefix);
  return keys
    .map((styleKey, index) => {
      const ma = asXY(s[`ma_${prefix}${styleKey}`]);
      const daily = asXY(s[`${prefix}${styleKey}`]);
      const xy = ma.y.some((v) => v != null) ? ma : daily;
      if (!xy.x.length) return null;
      return {
        ...xy,
        name: styleLabel(styleKey),
        mode: "lines",
        line: { color: PLOT_COLORS[index % PLOT_COLORS.length], width: 2 },
      };
    })
    .filter(Boolean);
});
</script>

<template>
  <ChartPanel :title="standardized ? '标准化风格 β（控制其他风格和行业）' : '风格暴露 β'" :traces="traces" />
</template>
