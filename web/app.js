"use strict";

(() => {
  const { Simulation, WIDTH, HEIGHT, MICRONS, DT, SUPPLY, MOBILITY, clamp, formatCellId } = LifeSimulation;
  const rhythm = new TissueRhythm(DT);
  const simulation = new Simulation(undefined, rhythm);
  const byId = id => document.getElementById(id);
  const tissue = byId("tissue");
  const chart = byId("chart");
  const trace = byId("pulse-chart");
  const dialog = byId("model-dialog");
  const supply = byId("supply");
  const mobility = byId("mobility");
  const layerButtons = Array.from(document.querySelectorAll("[data-layer]"));
  const presets = Array.from(document.querySelectorAll("[data-supply]"));
  const stateLabels = { stable: "稳定", dividing: "增殖倾向", stressed: "低营养" };
  const kindColors = { info: "nutrition", birth: "dividing", death: "death" };
  const stateColors = {
    active: { body: "#79ffda", nucleus: "#fffac2", edge: "#beffdf", halo: "#38ebbd" },
    stable: { body: "#58cbbc", nucleus: "#a4f0dd", edge: "#6edad0", halo: "#34a5a8" },
    dividing: { body: "#9dcd82", nucleus: "#d5eca2", edge: "#b1d987", halo: "#93ba7b" },
    stressed: { body: "#8c7ebf", nucleus: "#d4c2f0", edge: "#ac9bdf", halo: "#7968b2" },
  };
  const wavelengths = [
    [0.00, [37, 31, 72]],
    [0.25, [42, 57, 103]],
    [0.50, [38, 104, 132]],
    [0.75, [31, 146, 145]],
    [1.00, [105, 214, 172]],
  ];
  const palette = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const value = i / 255;
    const upperIndex = wavelengths.findIndex(([v]) => value <= v);
    if (upperIndex === 0) {
      palette.set(wavelengths[0][1], 0);
      continue;
    }
    const [low, lowColor] = wavelengths[upperIndex - 1];
    const [high, highColor] = wavelengths[upperIndex];
    const weight = (value - low) / (high - low);
    for (let channel = 0; channel < 3; channel++) {
      palette[i * 3 + channel] = lowColor[channel] * (1 - weight) + highColor[channel] * weight;
    }
  }

  const heatCanvas = document.createElement("canvas");
  heatCanvas.width = WIDTH;
  heatCanvas.height = HEIGHT;
  const heatContext = heatCanvas.getContext("2d");
  const heatPixels = heatContext.createImageData(WIDTH, HEIGHT);
  let heatTick = -1;
  let renderedEvent = null;
  let layer = "activity";
  let zoom = 1;
  let view = null;
  let selectedId = null;
  let running = false;
  let speed = 1;
  let lastFrame = 0;
  let elapsed = 0;
  let frame = 0;

  function cellSprite(type, variant) {
    const sprite = document.createElement("canvas");
    sprite.width = sprite.height = 96;
    const ctx = sprite.getContext("2d");
    const color = stateColors[type];
    ctx.translate(48, 48);

    const halo = ctx.createRadialGradient(0, 0, 9, 0, 0, 45);
    halo.addColorStop(0, color.halo + "7d");
    halo.addColorStop(0.63, color.halo + "27");
    halo.addColorStop(1, color.halo + "00");
    ctx.fillStyle = halo;
    ctx.fillRect(-48, -48, 96, 96);

    const body = ctx.createRadialGradient(-7, -10, 3, 0, 0, 31);
    body.addColorStop(0, color.body + "70");
    body.addColorStop(0.66, color.body + "37");
    body.addColorStop(1, color.body + "17");
    ctx.beginPath();
    const yScale = 0.80 + 0.075 * variant;
    for (let i = 0; i <= 48; i++) {
      const angle = i * Math.PI / 24;
      const radius = 28 + 2.6 * Math.sin(angle * 3 + variant) + 1.9 * Math.cos(angle * 5 + variant);
      const x = radius * Math.cos(angle);
      const y = yScale * radius * Math.sin(angle);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = body;
    ctx.fill();
    ctx.strokeStyle = color.edge + "b5";
    ctx.lineWidth = 2.1;
    ctx.stroke();
    ctx.beginPath();
    ctx.ellipse(-1 + variant * 2, -1.5, 10.5, 7.6, -0.52, 0, Math.PI * 2);
    ctx.fillStyle = color.nucleus + "b0";
    ctx.fill();
    ctx.beginPath();
    ctx.ellipse(-3 + variant * 2, -3, 3.2, 2.4, -0.35, 0, Math.PI * 2);
    ctx.fillStyle = color.nucleus;
    ctx.fill();
    return sprite;
  }

  const sprites = Object.fromEntries(
    Object.keys(stateColors).map(type => [type, [0, 1, 2].map(variant => cellSprite(type, variant))]),
  );

  function canvasFrame(canvas) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 1 || height < 1) return null;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const displayWidth = Math.round(width * ratio);
    const displayHeight = Math.round(height * ratio);
    if (canvas.width !== displayWidth || canvas.height !== displayHeight) {
      canvas.width = displayWidth;
      canvas.height = displayHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawHeat() {
    if (heatTick === simulation.tick) return;
    const pixels = heatPixels.data;
    for (let i = 0; i < simulation.field.length; i++) {
      const from = Math.round(simulation.field[i] * 255) * 3;
      const to = i * 4;
      pixels[to] = palette[from];
      pixels[to + 1] = palette[from + 1];
      pixels[to + 2] = palette[from + 2];
      pixels[to + 3] = 255;
    }
    heatContext.putImageData(heatPixels, 0, 0);
    heatTick = simulation.tick;
  }

  function drawGrid(ctx) {
    ctx.strokeStyle = "rgba(192, 221, 238, .16)";
    ctx.lineWidth = 0.11;
    ctx.setLineDash([0.45, 1.0]);
    ctx.beginPath();
    for (let x = 10; x < WIDTH; x += 10) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, HEIGHT);
    }
    for (let y = 10; y < HEIGHT; y += 10) {
      ctx.moveTo(0, y);
      ctx.lineTo(WIDTH, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawContours(ctx) {
    ctx.lineWidth = 0.14;
    const values = simulation.field;
    const cornerOffsets = [[0, 0], [1, 0], [1, 1], [0, 1]];
    for (const level of [0.26, 0.38, 0.50, 0.62, 0.74]) {
      ctx.strokeStyle = "rgba(219,247,242,.30)";
      ctx.beginPath();
      for (let y = 0; y < HEIGHT - 1; y++) {
        for (let x = 0; x < WIDTH - 1; x++) {
          const corners = cornerOffsets.map(([dx, dy]) => values[(y + dy) * WIDTH + x + dx]);
          const points = [];
          for (let j = 0; j < 4; j++) {
            const next = (j + 1) % 4;
            if ((corners[j] >= level) === (corners[next] >= level)) continue;
            const weight = (level - corners[j]) / (corners[next] - corners[j]);
            const [a, b] = cornerOffsets[j];
            const [cx, cy] = cornerOffsets[next];
            points.push([x + a + (cx - a) * weight, y + b + (cy - b) * weight]);
          }
          if (points.length === 4 && (corners.reduce((sum, n) => sum + n, 0) / 4 >= level) === (corners[0] >= level)) {
            points.push(points.shift());
          }
          for (let k = 0; k < points.length - 1; k += 2) {
            ctx.moveTo(...points[k]);
            ctx.lineTo(...points[k + 1]);
          }
        }
      }
      ctx.stroke();
    }
  }

  function drawCells(ctx, scale) {
    for (const cell of simulation.cells) {
      const state = simulation.state(cell);
      const variant = Math.floor(cell.style * 3);
      const active = layer === "activity" ? cell.activity : 0;
      const size = cell.radius * 1.70;
      ctx.save();
      ctx.translate(cell.x, cell.y);
      ctx.rotate(cell.style * 8);
      ctx.scale(...PulseOperator.axes(cell.strain));
      if (layer === "activity") ctx.globalAlpha = 0.50 + 0.5 * active;
      ctx.drawImage(sprites[state][variant], -size, -size, size * 2, size * 2);
      if (active > 0.01) {
        ctx.globalCompositeOperation = "lighter";
        ctx.globalAlpha = Math.min(1, 1.45 * active);
        ctx.drawImage(sprites.active[variant], -size, -size, size * 2, size * 2);
      }
      ctx.restore();
    }
    for (const event of simulation.events) {
      const age = simulation.time - event.time;
      if (!rhythm.input || event.type !== "death" || age > 0.55) continue;
      ctx.beginPath();
      ctx.strokeStyle = "rgba(240,142,145," + (0.60 * (1 - age / 0.72)) + ")";
      ctx.lineWidth = 0.15;
      ctx.arc(event.x, event.y, 0.86 + age, 0, Math.PI * 2);
      ctx.stroke();
    }
    const cell = simulation.cells.find(item => item.id === selectedId);
    if (!cell) return;
    const radius = cell.radius + 0.65;
    ctx.lineWidth = 1.25 / scale;
    ctx.strokeStyle = "#e5ffec";
    ctx.beginPath();
    ctx.arc(cell.x, cell.y, radius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cell.x + radius * 0.73, cell.y - radius * 0.73);
    ctx.lineTo(cell.x + radius * 1.55, cell.y - radius * 1.25);
    ctx.lineTo(cell.x + radius * 2.2, cell.y - radius * 1.25);
    ctx.stroke();
  }

  function drawScale(ctx, width, height, scale) {
    const distance = width < 390 ? 50 : 100;
    const bar = distance / MICRONS * scale;
    const x = 15;
    const y = height - 17;
    ctx.fillStyle = "#0c1927d9";
    ctx.fillRect(x - 4, y - 21, Math.max(bar, 42) + 8, 28);
    ctx.fillStyle = "#d6edf0";
    ctx.font = "10px Consolas, monospace";
    ctx.fillText(distance + " µm", x, y - 7);
    ctx.strokeStyle = "#d6edf0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, y - 3);
    ctx.lineTo(x, y);
    ctx.lineTo(x + bar, y);
    ctx.lineTo(x + bar, y - 3);
    ctx.stroke();
  }

  function renderTissue() {
    const target = canvasFrame(tissue);
    if (!target) return;
    const { ctx, width, height } = target;
    const marginX = width < 510 ? 15 : 28;
    const marginY = height < 280 ? 20 : 27;
    const scale = Math.min((width - 2 * marginX) / WIDTH, (height - 2 * marginY) / HEIGHT) * zoom;
    const left = (width - WIDTH * scale) / 2;
    const top = (height - HEIGHT * scale) / 2;
    view = { left, top, scale };

    ctx.fillStyle = "#0b1a29";
    ctx.fillRect(0, 0, width, height);
    ctx.save();
    ctx.translate(left, top);
    ctx.scale(scale, scale);
    ctx.beginPath();
    ctx.rect(0, 0, WIDTH, HEIGHT);
    ctx.clip();
    ctx.fillStyle = "#111e30";
    ctx.fillRect(0, 0, WIDTH, HEIGHT);
    if (layer === "activity") {
      const center = ctx.createRadialGradient(WIDTH / 2, HEIGHT / 2, 0, WIDTH / 2, HEIGHT / 2, 44);
      center.addColorStop(0, "#104245");
      center.addColorStop(0.65, "#0a2634");
      center.addColorStop(1, "#091a28");
      ctx.fillStyle = center;
      ctx.fillRect(0, 0, WIDTH, HEIGHT);
    } else if (layer !== "cells") {
      drawHeat();
      ctx.globalAlpha = layer === "overlay" ? 0.65 : 1;
      ctx.drawImage(heatCanvas, -0.5, -0.5, WIDTH + 1, HEIGHT + 1);
      ctx.globalAlpha = 1;
    }
    drawGrid(ctx);
    if (layer !== "nutrient") drawCells(ctx, scale);
    else drawContours(ctx);
    if (layer === "activity" && rhythm.input > 0.01) {
      ctx.fillStyle = "#ffbb68";
      ctx.globalAlpha = rhythm.input;
      ctx.beginPath();
      ctx.arc(WIDTH / 2, HEIGHT / 2, 0.6 + 1.6 * rhythm.input, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.restore();

    ctx.strokeStyle = "#597d91";
    ctx.lineWidth = 1;
    ctx.strokeRect(left, top, WIDTH * scale, HEIGHT * scale);
    if (zoom === 1 && width > 445) {
      ctx.fillStyle = "#a2bbcb";
      ctx.font = "9px Consolas, monospace";
      ctx.textAlign = "center";
      for (let x = 0; x < WIDTH; x += 20) {
        ctx.fillText(String(x * MICRONS), left + x * scale, top + HEIGHT * scale + 12);
      }
      ctx.textAlign = "right";
      for (let y = 0; y <= HEIGHT; y += 20) {
        ctx.fillText(String(y * MICRONS), left - 4, top + y * scale + 3);
      }
      ctx.textAlign = "left";
    }
    drawScale(ctx, width, height, scale);
  }

  function plotLine(ctx, points, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.9;
    ctx.lineJoin = "round";
    ctx.beginPath();
    let connected = false;
    for (const [x, y] of points) {
      if (y === null) {
        connected = false;
        continue;
      }
      if (connected) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      connected = true;
    }
    ctx.stroke();
    const last = points.at(-1);
    if (last && last[1] !== null) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(last[0], last[1], 3.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function renderChart() {
    const target = canvasFrame(chart);
    if (!target) return;
    const { ctx, width, height } = target;
    const points = simulation.history;
    const left = 42;
    const right = width - 42;
    const top = 13;
    const bottom = height - 23;
    const firstTime = points[0].time;
    const timeRange = Math.max(2, simulation.time - firstTime);
    const maxCells = Math.max(20, Math.ceil(Math.max(...points.map(point => point.alive)) / 50) * 50);
    const px = t => left + (t - firstTime) / timeRange * (right - left);
    const py = v => bottom - v * (bottom - top);

    ctx.font = "10px Consolas, monospace";
    ctx.fillStyle = "#587377";
    for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
      const y = py(fraction);
      ctx.strokeStyle = "#e6efee";
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(String(Math.round(maxCells * fraction)), left - 8, y + 3);
      ctx.textAlign = "left";
      ctx.fillText(Math.round(fraction * 100) + "%", right + 8, y + 3);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const t = firstTime + i * timeRange / 4;
      ctx.fillText(t.toFixed(1) + " h", px(t), bottom + 16);
    }
    plotLine(ctx, points.map(p => [px(p.time), py(p.alive / maxCells)]), "#087b70");
    plotLine(ctx, points.map(p => [px(p.time), p.nutrient === null ? null : py(p.nutrient)]), "#4c8ebd");
  }

  function renderTrace() {
    const target = canvasFrame(trace);
    if (!target) return;
    const { ctx, width, height } = target;
    const left = 29, right = width - 18, top = 9, bottom = height - 21;
    const start = Math.max(0, simulation.time - 24);
    const x = time => left + (time - start) / 24 * (right - left);
    const y = value => bottom - value * (bottom - top);
    ctx.font = "10px Consolas, monospace";
    ctx.fillStyle = "#a6c1c9";
    ctx.strokeStyle = "#244252";
    for (const level of [0, 0.5, 1]) {
      ctx.textAlign = "right";
      ctx.fillText(level.toFixed(1), left - 6, y(level) + 3);
      ctx.beginPath();
      ctx.moveTo(left, y(level));
      ctx.lineTo(right, y(level));
      ctx.stroke();
    }
    ctx.textAlign = "center";
    const spacing = width < 470 ? 6 : 4;
    for (let t = Math.ceil(start / spacing) * spacing; t <= start + 24; t += spacing) {
      ctx.fillText(t + "h", x(t), bottom + 15);
    }
    const points = simulation.history;
    for (const point of points) {
      if (!point.missed) continue;
      ctx.fillStyle = "#fe987b33";
      ctx.fillRect(x(point.time) - 3, top, 6, bottom - top);
      ctx.fillStyle = "#ffc5ad";
      ctx.fillText("漏拍", Math.min(right - 10, x(point.time)), top + 7);
    }
    for (const [name, color] of [["input", "#ffbb68"], ["expected", "#c4a7ff"], ["activity", "#63ebc3"]]) {
      ctx.setLineDash(name === "expected" ? [4, 3] : []);
      plotLine(ctx, points.map(p => [x(p.time), y(p[name])]), color);
    }
  }

  const percent = value => value > 0 && value < 0.005 ? "<0.5%" : Math.round(value * 100) + "%";
  const hours = ticks => (ticks * DT).toFixed(1) + " h";

  function syncPulseControls() {
    const source = rhythm.source;
    byId("pulse-amplitude").value = Math.round(source.amplitude * 100);
    byId("pulse-period").value = (source.period * DT).toFixed(1);
    byId("pulse-width").max = (Math.floor(source.period / 6) * DT).toFixed(1);
    byId("pulse-width").value = (source.sigma * DT).toFixed(1);
    byId("amplitude-value").textContent = percent(source.amplitude);
    byId("period-value").textContent = hours(source.period);
    byId("width-value").textContent = hours(source.sigma);
    byId("pulse-switch").textContent = source.enabled ? "停止刺激" : "恢复刺激";
  }

  function renderRhythm() {
    const { source, observer, expected, input } = rhythm;
    const activity = simulation.history.at(-1).activity;
    const alive = simulation.cells.length > 0;
    const learned = observer.period > 0 && alive;
    const pending = source.skip !== null && source.skip > simulation.tick;
    const lastMiss = observer.lastMiss;
    const recentMiss = lastMiss && simulation.tick - lastMiss.tick < 6;
    byId("input-value").textContent = percent(input);
    byId("expected-value").textContent = percent(expected);
    byId("activity-value").textContent = percent(activity);
    byId("scope-tag").textContent = layer === "activity" ? "平均兴奋度 " + percent(activity) : "二维组织";
    byId("learned-period").textContent = learned ? hours(observer.period) : "—";
    byId("memory-strength").textContent = percent(alive ? observer.strength : 0);
    byId("forecast-time").textContent = learned ? hours(observer.due) : "—";
    let status = input > 0 ? "高斯驱动 · 输入 " + percent(input) : "等待脉冲 · 细胞静止";
    if (recentMiss && !input) status = "漏拍 · 细胞静止";
    if (!source.enabled) status = "刺激已停 · 细胞静止";
    if (!alive) status = "无活细胞";
    byId("rhythm-status").textContent = status;
    byId("omit-pulse").disabled = !learned || !source.enabled || source.skip !== null;
    let instruction = "连续观察三个等间隔波峰后可跳拍。";
    if (learned) instruction = "跳过下一拍，检查预期波峰处的细胞响应是否为零。";
    if (source.skip !== null && !pending) instruction = "已跳拍，正在记录组织响应。";
    if (pending) instruction = "已安排在 " + hours(source.skip) + " 跳拍。";
    if (!source.enabled) instruction = "只有时钟与观察器继续运行。细胞状态冻结。";
    if (!alive) instruction = "重置仿真可重新生成组织。";
    const message = byId("omission");
    if (message.textContent !== instruction) message.textContent = instruction;
    const result = byId("miss-result");
    result.hidden = !lastMiss;
    if (lastMiss) {
      result.textContent = "最近漏拍 " + hours(lastMiss.tick) + " · 预期 " + percent(lastMiss.expected)
        + "，实收 " + percent(lastMiss.input) + "。半周期响应峰值 " + (100 * lastMiss.response).toFixed(1) + "%"
        + (simulation.tick - lastMiss.tick < lastMiss.window ? "（记录中）" : "");
    }
    renderTrace();
  }

  function renderStatistics() {
    const latest = simulation.history.at(-1);
    const difference = latest.alive - simulation.initialCount;
    byId("time").textContent = simulation.time.toFixed(1) + " h";
    byId("live-value").textContent = latest.alive;
    byId("live-detail").textContent = simulation.tick === 0
      ? "初始组织"
      : "较初始 " + (difference > 0 ? "+" : "") + difference;
    byId("nutrient-value").textContent = latest.nutrient === null ? "—" : Math.round(latest.nutrient * 100) + "%";
    byId("birth-value").textContent = simulation.births;
    byId("death-value").textContent = simulation.deaths;
    byId("live-aspect").textContent = latest.aspect?.toFixed(3) ?? "—";
    byId("live-area").textContent = latest.areaRatio?.toFixed(3) ?? "—";
    byId("energy-value").textContent = latest.energy === null ? "—" : latest.energy.toFixed(3);
    byId("spread-value").textContent = latest.dispersion.toFixed(4);
    byId("velocity-value").textContent = latest.speed.toFixed(3);
    byId("dose-time").textContent = simulation.activeTime.toFixed(3);
  }

  function renderEvents() {
    const newest = simulation.events.at(-1);
    if (newest === renderedEvent) return;
    renderedEvent = newest;
    const list = document.createDocumentFragment();
    for (const event of simulation.events.slice(-6).reverse()) {
      const item = document.createElement("li");
      const marker = document.createElement("i");
      marker.className = "metric-dot " + kindColors[event.type];
      const description = document.createElement("span");
      const kind = document.createElement("span");
      kind.className = "kind";
      kind.textContent = event.title;
      const detail = document.createElement("span");
      detail.className = "detail";
      detail.textContent = event.detail;
      description.append(kind, detail);
      const time = document.createElement("time");
      time.textContent = event.time.toFixed(1) + " h";
      item.append(marker, description, time);
      list.append(item);
    }
    byId("event-list").replaceChildren(list);
  }

  function renderSelection() {
    const cell = simulation.cells.find(item => item.id === selectedId);
    byId("cell-detail").hidden = !cell;
    const empty = byId("cell-empty");
    empty.hidden = Boolean(cell);
    byId("cell-prev").disabled = simulation.cells.length === 0;
    byId("cell-next").disabled = simulation.cells.length === 0;
    if (!cell) {
      if (!simulation.cells.length) empty.textContent = "当前组织没有活细胞。";
      else if (selectedId !== null) empty.textContent = formatCellId(selectedId) + " 已死亡。可浏览其他细胞。";
      else empty.textContent = "点击视野中的细胞，或用箭头浏览。";
      return;
    }
    const state = simulation.state(cell);
    const badge = byId("cell-state");
    badge.className = "cell-badge " + state;
    badge.textContent = rhythm.input ? stateLabels[state] : "静止";
    byId("cell-id").textContent = formatCellId(cell.id);
    byId("cell-food").textContent = Math.round(100 * simulation.localNutrient(cell.x, cell.y)) + "%";
    byId("cell-age").textContent = cell.age.toFixed(1) + " h";
    byId("cell-activity").textContent = percent(cell.activity);
    byId("cell-coords").textContent = Math.round(cell.x * MICRONS) + ", " + Math.round(cell.y * MICRONS) + " µm";
  }

  function defaultSelection() {
    selectedId = simulation.cells.reduce((nearest, cell) => {
      const distance = Math.hypot(cell.x - WIDTH * 0.54, cell.y - HEIGHT * 0.45);
      return distance < nearest.distance ? { distance, id: cell.id } : nearest;
    }, { distance: Infinity, id: null }).id;
  }

  function refresh() {
    renderRhythm();
    renderStatistics();
    renderTissue();
    renderChart();
    renderEvents();
    renderSelection();
  }

  function setRunState(next) {
    running = next;
    const state = byId("run-state");
    state.textContent = running ? "运行中" : "已暂停";
    byId("run-dot").classList.toggle("running", running);
    byId("play-label").textContent = running ? "暂停" : "运行";
    byId("play-icon").classList.toggle("pause", running);
    if (running) {
      lastFrame = performance.now();
      elapsed = 0;
      frame = requestAnimationFrame(loop);
    } else {
      cancelAnimationFrame(frame);
    }
  }

  function loop(now) {
    if (!running) return;
    elapsed += Math.min(260, now - lastFrame);
    lastFrame = now;
    const interval = 155 / speed;
    if (elapsed >= interval) {
      while (elapsed >= interval) {
        simulation.step();
        elapsed -= interval;
      }
      refresh();
    }
    frame = requestAnimationFrame(loop);
  }

  function syncConditions() {
    const supplyPercent = Math.round(simulation.supply * 100);
    const mobilityPercent = Math.round(simulation.mobility * 100);
    supply.value = supplyPercent;
    mobility.value = mobilityPercent;
    byId("supply-value").textContent = supplyPercent + "%";
    byId("mobility-value").textContent = mobilityPercent + "%";
    for (const btn of presets) btn.setAttribute("aria-pressed", String(Number(btn.dataset.supply) === supplyPercent));
  }

  function applySupply(value) {
    simulation.setSupply(Number(value));
    syncConditions();
    renderEvents();
  }

  function selectNeighbor(offset) {
    const cells = simulation.cells;
    if (!cells.length) return;
    const current = cells.findIndex(cell => cell.id === selectedId);
    const selected = current < 0
      ? (offset > 0 ? 0 : cells.length - 1)
      : (current + offset + cells.length) % cells.length;
    selectedId = cells[selected].id;
    if (layer === "nutrient") setLayer("overlay");
    renderSelection();
    renderTissue();
  }

  function setLayer(next) {
    layer = next;
    for (const btn of layerButtons) btn.setAttribute("aria-pressed", String(btn.dataset.layer === layer));
    byId("cell-legend").hidden = layer === "nutrient";
    byId("field-legend").hidden = layer === "cells";
    byId("tissue-legend").hidden = layer === "activity";
    tissue.style.cursor = layer === "nutrient" ? "default" : "crosshair";
    renderRhythm();
    renderTissue();
  }

  function setZoom(next) {
    zoom = clamp(next, 0.75, 2);
    byId("zoom-value").textContent = Math.round(zoom * 100) + "%";
    byId("zoom-out").disabled = zoom <= 0.75;
    byId("zoom-in").disabled = zoom >= 2;
    renderTissue();
  }

  byId("play").addEventListener("click", () => setRunState(!running));
  byId("step").addEventListener("click", () => {
    setRunState(false);
    simulation.step();
    refresh();
  });
  byId("reset").addEventListener("click", () => {
    setRunState(false);
    simulation.reset();
    heatTick = -1;
    speed = 1;
    byId("speed").value = "1";
    defaultSelection();
    syncConditions();
    syncPulseControls();
    refresh();
  });
  byId("pulse-switch").addEventListener("click", () => {
    const source = rhythm.source;
    source.enabled = !source.enabled;
    simulation.silence();
    source.restart(simulation.tick);
    simulation.record("info", source.enabled ? "恢复刺激" : "停止刺激", "高斯脉冲");
    syncPulseControls();
    refresh();
  });
  byId("omit-pulse").addEventListener("click", () => {
    rhythm.source.omitNext(simulation.tick);
    renderRhythm();
  });
  for (const control of ["pulse-amplitude", "pulse-period", "pulse-width"]) {
    byId(control).addEventListener("input", event => {
      const source = rhythm.source;
      const value = Number(event.target.value);
      if (control === "pulse-amplitude") source.amplitude = value / 100;
      if (source.amplitude === 0) simulation.silence();
      if (control === "pulse-width") source.sigma = Math.round(value / DT);
      if (control === "pulse-period") {
        simulation.silence();
        source.period = Math.round(value / DT);
        source.sigma = Math.min(source.sigma, Math.floor(source.period / 6));
        source.restart(simulation.tick);
      }
      syncPulseControls();
      refresh();
    });
  }
  for (const btn of presets) btn.addEventListener("click", () => applySupply(btn.dataset.supply));
  supply.addEventListener("input", () => {
    byId("supply-value").textContent = supply.value + "%";
  });
  supply.addEventListener("change", () => applySupply(supply.value));
  mobility.addEventListener("input", () => {
    simulation.mobility = clamp(Number(mobility.value) / 100, 0, 1.6);
    byId("mobility-value").textContent = mobility.value + "%";
  });
  byId("speed").addEventListener("change", event => {
    speed = Number(event.target.value);
  });
  for (const btn of layerButtons) btn.addEventListener("click", () => setLayer(btn.dataset.layer));
  byId("zoom-out").addEventListener("click", () => setZoom(zoom - 0.25));
  byId("zoom-in").addEventListener("click", () => setZoom(zoom + 0.25));
  byId("zoom-home").addEventListener("click", () => setZoom(1));
  byId("cell-prev").addEventListener("click", () => selectNeighbor(-1));
  byId("cell-next").addEventListener("click", () => selectNeighbor(1));
  tissue.addEventListener("click", event => {
    if (!view || layer === "nutrient") return;
    const { left, top, scale } = view;
    const rect = tissue.getBoundingClientRect();
    const x = (event.clientX - rect.left - left) / scale;
    const y = (event.clientY - rect.top - top) / scale;
    let cellId = null;
    let nearest = 1.65;
    for (const cell of simulation.cells) {
      const distance = Math.hypot(x - cell.x, y - cell.y);
      if (distance < nearest) {
        nearest = distance;
        cellId = cell.id;
      }
    }
    if (cellId !== null) {
      selectedId = cellId;
      renderSelection();
      renderTissue();
    }
  });
  document.querySelectorAll("[data-open-model]").forEach(btn => {
    btn.addEventListener("click", () => dialog.showModal());
  });
  dialog.addEventListener("click", event => {
    if (event.target === dialog) dialog.close();
  });
  function syncNavigation() {
    const active = ["#history","#spectrum","#benchmark"].includes(location.hash) ? location.hash.slice(1) : "workbench";
    for (const nav of document.querySelectorAll("[data-nav]")) {
      if (nav.dataset.nav === active) nav.setAttribute("aria-current", "location");
      else nav.removeAttribute("aria-current");
    }
  }
  window.addEventListener("hashchange", syncNavigation);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && running) setRunState(false);
  });

  defaultSelection();
  syncConditions();
  syncPulseControls();
  setLayer("activity");
  syncNavigation();
  refresh();
  setRunState(false);
  const resize = new ResizeObserver(() => {
    renderTissue();
    renderChart();
    renderTrace();
  });
  resize.observe(byId("scope"));
  resize.observe(chart);
  resize.observe(trace);
})();
