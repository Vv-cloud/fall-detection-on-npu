import fs from "node:fs/promises";
import path from "node:path";
import {
  Presentation,
  PresentationFile,
  layers,
  shape,
  text,
} from "@oai/artifact-tool";

const W = 1280;
const H = 720;
const FONT = "Microsoft YaHei";
const COLORS = {
  ink: "#111111",
  muted: "#5F6368",
  light: "#F2F4F7",
  lighter: "#FAFBFC",
  line: "#D8DDE5",
  blue: "#3D8DFF",
  blueLight: "#EAF2FF",
  green: "#218A5A",
  greenLight: "#E9F7F0",
  amber: "#B86B00",
  amberLight: "#FFF3DD",
  red: "#C33A3A",
  redLight: "#FDECEC",
  white: "#FFFFFF",
};

const frame = { left: 0, top: 0, width: W, height: H };

function t(name, value, left, top, width, height, size = 22, options = {}) {
  return text([value], {
    name,
    position: { left, top },
    width,
    height,
    style: {
      fontSize: `${size}px`,
      typeface: FONT,
      color: options.color ?? COLORS.ink,
      alignment: options.alignment ?? "left",
      verticalAlignment: options.verticalAlignment ?? "top",
      autoFit: options.autoFit ?? "shrinkText",
      wrap: "square",
      bold: options.bold ?? false,
      insets: options.insets ?? { top: 0, right: 0, bottom: 0, left: 0 },
    },
  });
}

function box(name, left, top, width, height, fill = COLORS.light, radius = true, lineFill = "none") {
  return shape({
    name,
    geometry: radius ? "roundRect" : "rect",
    fill,
    line: { style: "solid", width: lineFill === "none" ? 0 : 1, fill: lineFill },
    position: { left, top },
    width,
    height,
  });
}

function line(name, left, top, width, height = 0, fill = COLORS.line, thickness = 2) {
  return shape({
    name,
    geometry: "straightConnector1",
    fill: "none",
    line: { style: "solid", width: thickness, fill },
    position: { left, top },
    width,
    height: height === 0 ? 0.03 : height,
  });
}

function dot(name, left, top, diameter = 14, fill = COLORS.blue) {
  return shape({
    name,
    geometry: "ellipse",
    fill,
    line: { style: "solid", width: 0, fill: "none" },
    position: { left, top },
    width: diameter,
    height: diameter,
  });
}

function pageChrome(title, page, kicker = "PHASEFALL · 华为专项赛道") {
  return [
    t(`kicker-${page}`, kicker, 42, 28, 420, 24, 13, { color: COLORS.blue, bold: true }),
    t(`title-${page}`, title, 42, 62, 1160, 62, 42, { bold: true }),
    line(`title-line-${page}`, 42, 136, 1196, 0, COLORS.line, 1),
    t(`page-${page}`, String(page).padStart(2, "0"), 1175, 668, 62, 22, 13, {
      color: COLORS.muted,
      alignment: "right",
    }),
  ];
}

function addSlide(presentation, elements, name) {
  const slide = presentation.slides.add();
  slide.background.fill = COLORS.white;
  slide.compose(
    layers({ name, width: "fill", height: "fill" }, elements),
    { frame, baseUnit: 1 },
  );
  return slide;
}

function metricCard(name, x, y, value, label, note, fill = COLORS.light) {
  return [
    box(`${name}-bg`, x, y, 250, 145, fill),
    t(`${name}-value`, value, x + 22, y + 18, 206, 55, 40, { bold: true }),
    t(`${name}-label`, label, x + 22, y + 76, 206, 28, 18, { bold: true }),
    t(`${name}-note`, note, x + 22, y + 108, 206, 22, 13, { color: COLORS.muted }),
  ];
}

function stageBlock(name, x, y, width, index, title, body, accent = COLORS.blue) {
  return [
    box(`${name}-bg`, x, y, width, 205, COLORS.lighter, true, COLORS.line),
    box(`${name}-accent`, x, y, 8, 205, accent, false),
    t(`${name}-index`, index, x + 26, y + 22, 60, 26, 16, { color: accent, bold: true }),
    t(`${name}-title`, title, x + 26, y + 60, width - 52, 44, 27, { bold: true }),
    t(`${name}-body`, body, x + 26, y + 114, width - 52, 68, 17, {
      color: COLORS.muted,
      autoFit: "shrinkText",
    }),
  ];
}

function addCover(presentation) {
  addSlide(presentation, [
    box("cover-blue", 0, 0, 18, H, COLORS.blue, false),
    t("cover-kicker", "校企协同数字技术大赛 · 华为专项赛道", 55, 45, 780, 34, 20, {
      color: COLORS.blue,
      bold: true,
    }),
    t("cover-title", "PhaseFall", 55, 158, 840, 105, 78, { bold: true }),
    t("cover-subtitle", "面向边缘 NPU 的跌倒过程检测系统", 55, 278, 900, 66, 39, {
      bold: true,
    }),
    t(
      "cover-thesis",
      "不把“躺下”当作答案，而是用人体框、姿态、运动和时序状态机复核完整跌倒过程。",
      55,
      397,
      830,
      100,
      25,
      { color: COLORS.muted },
    ),
    box("cover-tag", 948, 122, 250, 360, COLORS.ink),
    t("cover-tag-num", "4", 986, 160, 170, 92, 66, { color: COLORS.white, bold: true }),
    t("cover-tag-title", "类证据", 986, 252, 170, 42, 26, { color: COLORS.white, bold: true }),
    t("cover-tag-body", "外观\n人体框\n姿态\n运动时序", 986, 316, 170, 132, 23, {
      color: COLORS.white,
    }),
    t("cover-footer", "竞赛路线实施版 · 2026-07", 55, 651, 500, 28, 16, { color: COLORS.muted }),
  ], "phasefall-cover");
}

function addProblem(presentation) {
  const elements = [
    ...pageChrome("跌倒不是一个姿势，而是一段过程", 2),
    t(
      "problem-lead",
      "单帧分类最容易把弯腰、坐下、躺床误报为跌倒；竞赛方案必须回答“如何发生、是否持续、是否恢复”。",
      42,
      162,
      1130,
      56,
      24,
      { color: COLORS.muted },
    ),
    line("process-line", 88, 357, 1070, 0, COLORS.ink, 2),
  ];
  const xs = [82, 355, 628, 901];
  const labels = [
    ["01", "稳定站立", "身体中心与框高稳定"],
    ["02", "快速下降", "中心点速度出现突变"],
    ["03", "横向展开", "宽高比与骨架方向变化"],
    ["04", "倒地持续", "低位状态持续且未恢复"],
  ];
  labels.forEach((item, i) => {
    elements.push(
      dot(`process-dot-${i}`, xs[i], 350, 16, i === 3 ? COLORS.red : COLORS.blue),
      t(`process-no-${i}`, item[0], xs[i], 278, 80, 26, 15, {
        color: i === 3 ? COLORS.red : COLORS.blue,
        bold: true,
      }),
      t(`process-title-${i}`, item[1], xs[i], 392, 225, 42, 26, { bold: true }),
      t(`process-body-${i}`, item[2], xs[i], 449, 225, 62, 17, { color: COLORS.muted }),
    );
  });
  elements.push(
    box("problem-conclusion", 42, 568, 1196, 70, COLORS.blueLight),
    t(
      "problem-conclusion-text",
      "核心判断：候选单帧只负责“发现可疑”，时序融合才负责“确认事件”。",
      68,
      589,
      1144,
      34,
      23,
      { color: COLORS.blue, bold: true },
    ),
  );
  addSlide(presentation, elements, "problem-as-process");
}

function addConstraints(presentation) {
  const elements = [
    ...pageChrome("赛题约束决定技术路线", 3),
    t(
      "constraints-lead",
      "我们优先解决能否在真实摄像头与华为 NPU 上稳定复现，而不是只追求离线分类分数。",
      42,
      158,
      1150,
      44,
      22,
      { color: COLORS.muted },
    ),
  ];
  const cards = [
    ["01", "边缘运行", "总参数≤20M；FP32≤80MB；NPU 存储≤20MB。CPU 回退不能冒充 NPU。"],
    ["02", "实时视频", "相机输入≥1080P；赛题要求端侧推理≤100ms，团队额外验收端到端 p95。"],
    ["03", "复杂场景", "弯腰、坐下、躺床、遮挡与多人场景都要进入负样本与事件测试。"],
    ["04", "弱光扩展", "RGB 为当前主线；IR 输入契约已实现，未采集真实数据前不宣称收益。"],
  ];
  const positions = [
    [42, 232],
    [656, 232],
    [42, 438],
    [656, 438],
  ];
  cards.forEach((card, i) => {
    const [x, y] = positions[i];
    elements.push(
      box(`constraint-${i}`, x, y, 582, 164, COLORS.lighter, true, COLORS.line),
      t(`constraint-no-${i}`, card[0], x + 22, y + 20, 56, 28, 16, {
        color: COLORS.blue,
        bold: true,
      }),
      t(`constraint-title-${i}`, card[1], x + 90, y + 18, 440, 38, 27, { bold: true }),
      t(`constraint-body-${i}`, card[2], x + 22, y + 72, 530, 70, 17, {
        color: COLORS.muted,
      }),
    );
  });
  addSlide(presentation, elements, "constraints");
}

function addArchitecture(presentation) {
  const elements = [
    ...pageChrome("目标架构：轻量前端 + 四路证据 + 事件输出", 4),
    t(
      "arch-lead",
      "数据只沿一个主链路流动；每一层都能单独测试、替换和产生验收证据。",
      42,
      158,
      1120,
      42,
      22,
      { color: COLORS.muted },
    ),
  ];
  const stages = [
    ["01", "输入与人体前端", "RGB / 可选 IR\n人体框 + ROI"],
    ["02", "多路特征", "外观分类\n姿态几何\n运动统计"],
    ["03", "时序融合", "固定窗口\n迟滞与恢复\n多人独立轨迹"],
    ["04", "边缘输出", "NPU 推理\n事件 JSON\n报警与回放"],
  ];
  stages.forEach((stage, i) => {
    const x = 42 + i * 304;
    elements.push(
      ...stageBlock(`arch-${i}`, x, 267, 262, stage[0], stage[1], stage[2], i === 3 ? COLORS.green : COLORS.blue),
    );
    if (i < 3) {
      elements.push(
        line(`arch-arrow-${i}`, x + 270, 368, 26, 0, COLORS.ink, 2),
        shape({
          name: `arch-arrowhead-${i}`,
          geometry: "triangle",
          fill: COLORS.ink,
          line: { style: "solid", width: 0, fill: "none" },
          position: { left: x + 286, top: 361, width: 14, height: 14 },
          width: 14,
          height: 14,
          rotation: 90,
        }),
      );
    }
  });
  elements.push(
    box("arch-bottom", 42, 548, 1196, 82, COLORS.ink),
    t(
      "arch-bottom-text",
      "验收闭环：输入清单 → 模型哈希 → 混淆矩阵 → 事件 TP/FP/FN → 板端 Provider / p95 / 内存证据",
      67,
      573,
      1148,
      35,
      20,
      { color: COLORS.white, bold: true },
    ),
  );
  addSlide(presentation, elements, "architecture");
}

function addRouteChoice(presentation) {
  const elements = [
    ...pageChrome("路线评判：保留可落地的，冻结缺证据的", 5),
    t(
      "route-lead",
      "每个思路都按准确率价值、部署风险和当前证据成熟度评判。",
      42,
      158,
      1050,
      40,
      22,
      { color: COLORS.muted },
    ),
  ];
  const rows = [
    ["单帧外观分类", "保留为候选信号", "已有 ONNX 与历史基线，但不能单独确认事件", COLORS.blueLight, COLORS.blue],
    ["姿态 + 运动时序", "主线强化", "能解释跌倒过程，并降低静态躺卧误报", COLORS.greenLight, COLORS.green],
    ["RGB / IR 双模态", "条件式扩展", "输入适配已实现；真实 IR 数据缺失前不承诺增益", COLORS.amberLight, COLORS.amber],
    ["通用 INT8 量化", "当前冻结", "历史准确率下降 37.75 个百分点，不满足质量门槛", COLORS.redLight, COLORS.red],
  ];
  rows.forEach((row, i) => {
    const y = 226 + i * 102;
    elements.push(
      box(`route-row-${i}`, 42, y, 1196, 82, COLORS.lighter, true, COLORS.line),
      box(`route-tag-${i}`, 62, y + 18, 195, 46, row[3]),
      t(`route-tag-text-${i}`, row[1], 76, y + 29, 168, 25, 17, {
        color: row[4],
        alignment: "center",
        bold: true,
      }),
      t(`route-name-${i}`, row[0], 291, y + 25, 260, 34, 23, { bold: true }),
      t(`route-reason-${i}`, row[2], 574, y + 25, 630, 34, 18, { color: COLORS.muted }),
    );
  });
  addSlide(presentation, elements, "route-choice");
}

function addSignals(presentation) {
  const elements = [
    ...pageChrome("目标融合：四路证据共同回答“是否真的跌倒”", 6),
    t(
      "signals-lead",
      "同一人体轨迹内汇总证据；任何一路都不是绝对裁决器。",
      42,
      158,
      1000,
      42,
      22,
      { color: COLORS.muted },
    ),
  ];
  const signals = [
    ["A", "外观", "ROI 分类概率", "识别姿态语义"],
    ["B", "人体框", "宽高比、中心高度", "捕捉横向展开"],
    ["C", "姿态", "躯干角、髋膝关系", "提供可解释几何"],
    ["D", "运动", "下降速度、静止时长", "确认过程与持续"],
  ];
  signals.forEach((signal, i) => {
    const x = 42 + (i % 2) * 614;
    const y = 232 + Math.floor(i / 2) * 194;
    elements.push(
      box(`signal-${i}`, x, y, 582, 160, i === 3 ? COLORS.blueLight : COLORS.lighter, true, COLORS.line),
      box(`signal-letter-bg-${i}`, x + 22, y + 24, 58, 58, i === 3 ? COLORS.blue : COLORS.ink),
      t(`signal-letter-${i}`, signal[0], x + 22, y + 34, 58, 38, 26, {
        color: COLORS.white,
        alignment: "center",
        bold: true,
      }),
      t(`signal-title-${i}`, signal[1], x + 102, y + 20, 230, 42, 28, { bold: true }),
      t(`signal-feature-${i}`, signal[2], x + 102, y + 67, 430, 30, 18, {
        color: COLORS.blue,
        bold: true,
      }),
      t(`signal-purpose-${i}`, signal[3], x + 102, y + 106, 430, 30, 17, {
        color: COLORS.muted,
      }),
    );
  });
  elements.push(
    t("signals-formula", "事件分数 = 外观置信度 + 几何变化 + 下降证据 + 倒地持续 − 恢复证据", 42, 621, 1120, 34, 20, {
      bold: true,
    }),
  );
  addSlide(presentation, elements, "four-signals");
}

function addTemporal(presentation) {
  const elements = [
    ...pageChrome("目标时序：从候选帧到可报警事件", 7),
    t(
      "temporal-lead",
      "每个轨迹只保存短窗口特征，不缓存完整视频；延迟和内存均可界定。",
      42,
      158,
      1100,
      42,
      22,
      { color: COLORS.muted },
    ),
    line("temporal-main", 106, 342, 1048, 0, COLORS.ink, 2),
  ];
  const steps = [
    ["T−N", "采样", "人体 ROI\n姿态点\n运动量"],
    ["T−2", "累计", "下降趋势\n宽高比变化"],
    ["T−1", "候选", "外观置信度\n超过触发门槛"],
    ["T", "复核", "持续倒地\n未出现恢复"],
    ["EVENT", "输出", "报警事件\n证据摘要"],
  ];
  steps.forEach((step, i) => {
    const x = 83 + i * 234;
    elements.push(
      dot(`temporal-dot-${i}`, x, 334, 18, i === 4 ? COLORS.green : COLORS.blue),
      t(`temporal-label-${i}`, step[0], x - 8, 268, 120, 30, 16, {
        color: i === 4 ? COLORS.green : COLORS.blue,
        bold: true,
      }),
      t(`temporal-title-${i}`, step[1], x - 8, 382, 150, 40, 25, { bold: true }),
      t(`temporal-body-${i}`, step[2], x - 8, 432, 170, 88, 16, { color: COLORS.muted }),
    );
  });
  elements.push(
    box("temporal-memory", 42, 572, 1196, 66, COLORS.greenLight),
    t(
      "temporal-memory-text",
      "工程约束：固定窗口、迟滞阈值、冷却时间、轨迹超时；均进入配置与单元测试。",
      65,
      592,
      1148,
      30,
      20,
      { color: COLORS.green, bold: true },
    ),
  );
  addSlide(presentation, elements, "temporal-memory");
}

function addRgbIr(presentation) {
  const elements = [
    ...pageChrome("RGB 是当前主线，IR 是有条件的增强项", 8),
    t(
      "rgbir-lead",
      "IR 输入适配与来源门禁已经实现；真实 IR 数据缺失，效果与事件级指标仍为 BLOCKED。",
      42,
      158,
      1050,
      42,
      22,
      { color: COLORS.muted },
    ),
    box("rgb-panel", 42, 229, 566, 330, COLORS.lighter, true, COLORS.line),
    t("rgb-label", "当前主线", 70, 255, 170, 28, 16, { color: COLORS.blue, bold: true }),
    t("rgb-title", "RGB", 70, 299, 220, 65, 44, { bold: true }),
    t(
      "rgb-body",
      "✓ 已有训练与 ONNX 模型\n✓ 已有批量预测与准确率复测工具\n✓ 可接人体框、姿态和时序融合\n△ 仍需 ROI 对齐重训与事件集验证",
      70,
      384,
      482,
      130,
      20,
      { color: COLORS.muted },
    ),
    box("ir-panel", 630, 229, 608, 330, COLORS.amberLight, true, COLORS.amber),
    t("ir-label", "条件式扩展", 658, 255, 190, 28, 16, { color: COLORS.amber, bold: true }),
    t("ir-title", "IR / 热成像", 658, 299, 380, 65, 44, { bold: true }),
    t(
      "ir-body",
      "✓ 8/16 位与伪彩输入适配已实现\n✓ 真实来源与清单哈希门禁已实现\n△ 缺真实 IR 数据与独立事件评测\n× RGB 派生视频不计入真实 IR 证据",
      658,
      384,
      520,
      130,
      20,
      { color: COLORS.muted },
    ),
    t(
      "rgbir-rule",
      "进入主线的条件：在同一事件测试集上显著降低误报或漏报，并通过板端性能预算。",
      42,
      600,
      1160,
      38,
      20,
      { bold: true },
    ),
  ];
  addSlide(presentation, elements, "rgb-ir");
}

function addEngineering(presentation) {
  const elements = [
    ...pageChrome("不是概念图：关键工程链路已经进入仓库", 9),
    t(
      "eng-lead",
      "已完成的能力都有命令、输出结构和自动测试；未完成项不会伪造结果。",
      42,
      158,
      1080,
      42,
      22,
      { color: COLORS.muted },
    ),
  ];
  const done = [
    ["01", "实时 MVP", "视频输入、分类、姿态/运动规则、事件输出"],
    ["02", "批量预测", "按数据集运行，生成帧级与事件级结果"],
    ["03", "准确率复测", "固定清单、模型哈希、混淆矩阵、逐类指标"],
    ["04", "NPU 证据审计", "Provider、模型哈希、延迟、稳定性缺一即阻塞"],
    ["05", "ROI 数据工具", "框裁剪规范、清单构建、可复现划分"],
    ["06", "交付一致性", "文档、PPT、模型与报告的口径自动检查"],
  ];
  done.forEach((item, i) => {
    const col = i % 3;
    const row = Math.floor(i / 3);
    const x = 42 + col * 405;
    const y = 234 + row * 184;
    elements.push(
      box(`eng-${i}`, x, y, 373, 154, COLORS.lighter, true, COLORS.line),
      t(`eng-no-${i}`, item[0], x + 20, y + 18, 50, 24, 14, { color: COLORS.blue, bold: true }),
      t(`eng-title-${i}`, item[1], x + 20, y + 50, 330, 37, 24, { bold: true }),
      t(`eng-body-${i}`, item[2], x + 20, y + 96, 330, 42, 16, { color: COLORS.muted }),
    );
  });
  addSlide(presentation, elements, "engineering-status");
}

function addMetrics(presentation) {
  const slide = addSlide(presentation, [
    ...pageChrome("模型能力与正式报警必须分开", 10),
    t(
      "metric-lead",
      "Large 多尺度 Sobel + validation 双视图负责模型审计；非跌倒排除策略负责实际报警。",
      42,
      151,
      1150,
      48,
      20,
      { color: COLORS.muted },
    ),
    ...metricCard("metric-acc", 664, 233, "66.12%", "历史总体准确率", "test_report.json", COLORS.blueLight),
    ...metricCard("metric-macro", 936, 233, "57.90%", "历史 Macro-F1", "类别不均衡下更关键", COLORS.lighter),
    ...metricCard("metric-fall", 664, 404, "64.09%", "falling F1", "P 73.39% / R 56.88%", COLORS.greenLight),
    ...metricCard("metric-int8", 936, 404, "−37.75pp", "通用 INT8 准确率差", "因此不进入当前主线", COLORS.redLight),
    t(
      "metric-chart-note",
      "逐类 F1\n历史测试集",
      42,
      211,
      420,
      52,
      24,
      { bold: true },
    ),
    box("metric-real-banner", 42, 576, 1196, 62, COLORS.amberLight, true, COLORS.amber),
    t(
      "metric-real-text",
      "模型审计：Accuracy 77.06% · Macro-F1 68.63% · falling Recall 81.88%\n正式报警：Recall 91.88% · 漏检 29→13 · Accuracy 73.16%（多误报换少漏报）",
      65,
      584,
      1150,
      46,
      14,
      { color: COLORS.amber, bold: true },
    ),
  ], "historic-metrics");
  slide.charts.add("bar", {
    position: { left: 42, top: 268, width: 555, height: 292 },
    categories: ["standing", "bending", "sitting", "lying", "falling"],
    series: [{
      name: "F1",
      values: [0.71429, 0.17857, 0.62207, 0.73927, 0.64085],
      fill: COLORS.blue,
    }],
    hasLegend: false,
    dataLabels: { showValue: false, position: "outEnd" },
    chartFill: COLORS.white,
    chartLine: { style: "solid", width: 0, fill: COLORS.white },
    plotAreaFill: { type: "none" },
    plotAreaLine: { style: "solid", width: 0, fill: COLORS.white },
    xAxis: {
      visible: true,
      line: { style: "solid", width: 1, fill: COLORS.line },
      textStyle: { typeface: FONT, fontSize: "12px", color: COLORS.ink },
    },
    yAxis: {
      visible: true,
      numberFormatCode: "0%",
      min: 0,
      max: 1,
      majorUnit: 0.2,
      majorGridlines: { style: "solid", width: 1, fill: "#EDEDED" },
      line: { style: "solid", width: 0, fill: COLORS.white },
      textStyle: { typeface: FONT, fontSize: "12px", color: COLORS.ink },
    },
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 65 },
  });
}

function addEvidence(presentation) {
  const elements = [
    ...pageChrome("准确率必须分层验收，而不是只报一个数字", 11),
    t(
      "evidence-lead",
      "同一模型在四个层面形成证据链，最终以事件级表现和板端可复现性收口。",
      42,
      158,
      1120,
      42,
      22,
      { color: COLORS.muted },
    ),
  ];
  const headers = ["层级", "回答的问题", "核心指标", "当前状态"];
  const widths = [160, 410, 360, 218];
  let x = 42;
  headers.forEach((header, i) => {
    elements.push(
      box(`ev-head-bg-${i}`, x, 230, widths[i], 54, COLORS.ink, false),
      t(`ev-head-${i}`, header, x + 14, 246, widths[i] - 28, 25, 17, {
        color: COLORS.white,
        bold: true,
      }),
    );
    x += widths[i];
  });
  const rows = [
    ["分类层", "单张 ROI / full-frame 是否分对", "Accuracy、Macro-F1、混淆矩阵", "工具已就绪", COLORS.green],
    ["事件层", "一次跌倒是否被完整识别", "TP / FP / FN、事件延迟", "流水线已就绪", COLORS.green],
    ["场景层", "弯腰、躺床、遮挡是否误报", "每小时误报、逐场景召回", "需真实视频", COLORS.amber],
    ["板端层", "是否真在目标 NPU 稳定运行", "Provider、p95、内存、稳定性", "全节点回退 CPU", COLORS.red],
  ];
  rows.forEach((row, r) => {
    const y = 284 + r * 78;
    let rx = 42;
    for (let c = 0; c < 4; c += 1) {
      elements.push(
        box(`ev-cell-bg-${r}-${c}`, rx, y, widths[c], 78, r % 2 === 0 ? COLORS.lighter : COLORS.white, false, COLORS.line),
        t(`ev-cell-${r}-${c}`, row[c], rx + 14, y + 20, widths[c] - 28, 44, c === 1 ? 17 : 16, {
          color: c === 3 ? row[4] : COLORS.ink,
          bold: c === 0 || c === 3,
        }),
      );
      rx += widths[c];
    }
  });
  elements.push(
    box("evidence-rule", 42, 624, 1148, 40, COLORS.blueLight),
    t(
      "evidence-rule-text",
      "最终报告同时记录：模型 SHA-256、数据清单 SHA-256、数据形态、阈值和运行环境。",
      62,
      634,
      1108,
      24,
      17,
      { color: COLORS.blue, bold: true },
    ),
  );
  addSlide(presentation, elements, "evidence-layers");
}

function addNpu(presentation) {
  const elements = [
    ...pageChrome("NPU 验收采用“证据齐全才通过”", 12),
    t(
      "npu-lead",
      "本机已枚举 AMD NPU；混合 profile 全部落在 CPU，严格复测在预热前崩溃，状态仍为 BLOCKED。",
      42,
      151,
      1160,
      54,
      20,
      { color: COLORS.muted },
    ),
    box("npu-status", 42, 232, 348, 326, COLORS.redLight, true, COLORS.red),
    t("npu-status-label", "当前状态", 70, 262, 150, 28, 16, { color: COLORS.red, bold: true }),
    t("npu-status-value", "BLOCKED", 70, 312, 260, 70, 46, { color: COLORS.red, bold: true }),
    t(
      "npu-status-body",
      "AMD NPU / VitisAI EP 已枚举\n混合 profile：191 个节点全在 CPU\n严格复测预热前 Invalid NodeIndex 崩溃\n0 次推理；p95 与峰值存储均为空",
      70,
      408,
      270,
      116,
      18,
      { color: COLORS.muted },
    ),
  ];
  const checks = [
    ["1", "Provider 证据", "运行日志明确显示目标 NPU Provider；CPU 回退直接失败。"],
    ["2", "正确性证据", "模型哈希一致，板端输出与参考输出误差在门槛内。"],
    ["3", "性能证据", "报告 warm-up、p50 / p95、峰值内存、功耗与输入规格。"],
    ["4", "稳定性证据", "1080P 长时运行，无崩溃、泄漏和明显累计延迟。"],
  ];
  checks.forEach((check, i) => {
    const y = 232 + i * 96;
    elements.push(
      dot(`npu-check-dot-${i}`, 438, y + 24, 28, COLORS.blue),
      t(`npu-check-no-${i}`, check[0], 438, y + 28, 28, 20, 14, {
        color: COLORS.white,
        alignment: "center",
        bold: true,
      }),
      t(`npu-check-title-${i}`, check[1], 488, y + 8, 240, 32, 22, { bold: true }),
      t(`npu-check-body-${i}`, check[2], 488, y + 44, 710, 44, 17, { color: COLORS.muted }),
    );
  });
  elements.push(
    box("npu-bottom", 42, 594, 1196, 54, COLORS.ink),
    t(
      "npu-bottom-text",
      "严格审计脚本已落地：证据缺失输出 BLOCKED，CPU 回退或超限输出 FAIL。",
      66,
      610,
      1148,
      28,
      19,
      { color: COLORS.white, bold: true },
    ),
  );
  addSlide(presentation, elements, "npu-acceptance");
}

function addClose(presentation) {
  addSlide(presentation, [
    box("close-blue", 0, 0, 18, H, COLORS.blue, false),
    t("close-kicker", "PHASEFALL · NEXT", 55, 45, 400, 30, 17, { color: COLORS.blue, bold: true }),
    t("close-title", "三步收口竞赛闭环", 55, 130, 860, 90, 58, { bold: true }),
    t(
      "close-subtitle",
      "先补真实数据，再做 ROI / 时序提升，最后用目标 NPU 证据完成验收。",
      55,
      236,
      930,
      64,
      26,
      { color: COLORS.muted },
    ),
    ...stageBlock("close-1", 55, 364, 346, "01", "真实准确率", "固定官方数据清单\n复测分类与事件指标"),
    ...stageBlock("close-2", 425, 364, 346, "02", "误报攻坚", "真人框 ROI 对齐\n困难负样本与时序消融", COLORS.green),
    ...stageBlock("close-3", 795, 364, 346, "03", "板端闭环", "目标芯片导出\nProvider / p95 / 内存 / 稳定性", COLORS.amber),
    t("close-foot", "PhaseFall：以可解释过程降低误报，以严格证据证明落地。", 55, 631, 1060, 36, 22, {
      bold: true,
    }),
  ], "phasefall-close");
}

async function main() {
  const outputPath = path.resolve(process.argv[2] ?? "PhaseFall_初赛答辩.pptx");
  const workDir = path.resolve(process.argv[3] ?? path.dirname(outputPath));
  await fs.mkdir(path.dirname(outputPath), { recursive: true });
  await fs.mkdir(workDir, { recursive: true });

  const presentation = Presentation.create({ slideSize: { width: W, height: H } });
  addCover(presentation);
  addProblem(presentation);
  addConstraints(presentation);
  addArchitecture(presentation);
  addRouteChoice(presentation);
  addSignals(presentation);
  addTemporal(presentation);
  addRgbIr(presentation);
  addEngineering(presentation);
  addMetrics(presentation);
  addEvidence(presentation);
  addNpu(presentation);
  addClose(presentation);

  const speakerNotes = [
    "[Sources]\n- 比赛原文：校企协同数字技术大赛方案--华为专项赛道 (1).docx\n- docs/delivery/初赛解题文档.md\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 2、4、7 节\n[/Sources]",
    "[Sources]\n- 比赛原文：校企协同数字技术大赛方案--华为专项赛道 (1).docx\n- docs/delivery/初赛解题文档.md，第 1.2 节\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 3、4 节（目标架构）\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 2 节\n- models/fall_mobilenetv3_small_v1/export_report.json\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 4.2 节（目标融合）\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 4.3、4.4 节（目标时序）\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 5 节\n- docs/evaluation/红外与候选全链路评测.md\n[/Sources]",
    "[Sources]\n- README.md\n- docs/delivery/初赛解题文档.md，第 6.1 节\n[/Sources]",
    "[Sources]\n- models/fall_mobilenetv3_small_v1/test_report.json\n- models/fall_mobilenetv3_small_v1/export_report.json\n- evidence/accuracy/multiscale_edge_prior_exploratory.json\n- evidence/accuracy/le2i_video_level.json\n- https://huggingface.co/datasets/seanphan/le2i-sentinel-frames\n[/Sources]",
    "[Sources]\n- models/fall_mobilenetv3_small_v1/test_report.json\n- models/fall_mobilenetv3_small_v1/export_report.json\n- evidence/accuracy/formal_edge_prior_candidate_20260730.json\n- evidence/accuracy/le2i_video_level.json\n- https://huggingface.co/datasets/seanphan/le2i-sentinel-frames\n[/Sources]",
    "[Sources]\n- docs/evaluation/事件级评测规范.md\n- docs/evaluation/分类准确率复测规范.md\n- docs/evaluation/NPU严格验收规范.md\n[/Sources]",
    "[Sources]\n- docs/evaluation/NPU严格验收规范.md\n- evidence/npu/amd_vitisai_local_attempt_20260729.json\n- evidence/npu/amd_vitisai_operator_assignment_20260730.json\n- evidence/npu/amd_vitisai_ir_candidate_strict_20260730.json\n[/Sources]",
    "[Sources]\n- docs/delivery/初赛解题文档.md，第 9 节\n[/Sources]",
  ];
  presentation.slides.items.forEach((slide, index) => {
    slide.speakerNotes.textFrame.setText(speakerNotes[index]);
    slide.speakerNotes.setVisible(true);
  });

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(outputPath);
  const inspectSidecar = `${outputPath}.inspect.ndjson`;
  try {
    await fs.copyFile(inspectSidecar, path.join(workDir, "presentation.inspect.ndjson"));
    await fs.rm(inspectSidecar);
  } catch (error) {
    if (error?.code !== "ENOENT") throw error;
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, "0")}`;
    const png = await presentation.export({ slide, format: "png", scale: 1 });
    await fs.writeFile(
      path.join(workDir, `${stem}.png`),
      new Uint8Array(await png.arrayBuffer()),
    );
    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(workDir, `${stem}.layout.json`), await layout.text(), "utf8");
  }

  const montage = await presentation.export({ format: "webp", montage: true, scale: 0.7 });
  await fs.writeFile(
    path.join(workDir, "PhaseFall_初赛答辩_montage.webp"),
    new Uint8Array(await montage.arrayBuffer()),
  );
  await fs.writeFile(
    path.join(workDir, "sources.txt"),
    [
      "内部工程来源：README.md、docs/delivery/初赛解题文档.md、models/fall_mobilenetv3_small_v1/test_report.json、export_report.json",
      "IR 与 NPU 诊断：docs/evaluation/红外与候选全链路评测.md、evidence/npu/amd_vitisai_operator_assignment_20260730.json、evidence/npu/amd_vitisai_ir_candidate_strict_20260730.json",
      "外部数据来源：https://huggingface.co/datasets/simplexsigil2/omnifall",
      "版式来源：Codex Grid Layout Library；页面对象使用 @oai/artifact-tool 生成，保持可编辑。",
    ].join("\n"),
    "utf8",
  );
  console.log(JSON.stringify({ outputPath, workDir, slides: presentation.slides.items.length }));
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
