"use strict";

const LifeSimulation = (() => {
  const WIDTH = 96;
  const HEIGHT = 60;
  const MICRONS = 10;
  const DT = 0.2;
  const DIFFUSION = 0.95;
  const SUPPLY = 0.76;
  const MOBILITY = 1;
  const MAX_CELLS = 2400;
  const BUCKET_SIZE = 4;
  const TAU = 2 * Math.PI;

  const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));
  const index = (x, y) => y * WIDTH + x;

  function seededRandom(seed) {
    let state = seed >>> 0;
    return () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296;
    };
  }

  class Simulation {
    constructor(seed = 41386, rhythm = null) {
      this.seed = seed;
      this.rhythm = rhythm;
      this.reset();
    }

    reset() {
      this.random = seededRandom(this.seed);
      this.rhythm?.reset();
      this.tick = 0;
      this.births = 0;
      this.deaths = 0;
      this.meanSpeed = 0;
      this.activeTime = 0;
      this.bank = new PulseOperator.Bank();
      this.nextId = 1;
      this.supply = SUPPLY;
      this.mobility = MOBILITY;
      this.cells = [];
      this.events = [];
      this.history = [];
      this.field = new Float32Array(WIDTH * HEIGHT);
      this.fieldNext = new Float32Array(this.field.length);
      this.uptake = new Float32Array(this.field.length);

      const spacing = 2.33;
      for (let row = 0; row < 22; row++) {
        for (let column = 0; column < 36; column++) {
          const x = 7 + (column + (row % 2) * 0.5) * spacing + (this.random() - 0.5) * 0.95;
          const y = 8 + row * 2.03 + (this.random() - 0.5) * 1.05;
          const dx = (x - 49) / 33;
          const dy = (y - 30 + 0.16 * (x - 49)) / 17.3;
          const theta = Math.atan2(dy, dx);
          const outline = 1 + 0.12 * Math.sin(3 * theta + 0.6) + 0.09 * Math.cos(5 * theta - 0.9);
          if (Math.hypot(dx, dy) > outline || this.random() < 0.045) continue;
          this.cells.push(this.makeCell(x, y, this.random() * 2.7));
        }
      }
      this.initialCount = this.cells.length;

      for (let y = 0; y < HEIGHT; y++) {
        for (let x = 0; x < WIDTH; x++) {
          const core = Math.exp(-((x - 47) ** 2 / 360 + (y - 33) ** 2 / 190));
          const notch = Math.exp(-((x - 67) ** 2 / 370 + (y - 25) ** 2 / 220));
          this.field[index(x, y)] = this.boundary(x, y) * (0.87 - 0.52 * core - 0.13 * notch);
        }
      }
      this.updateField(1); // Construct the initial concentration map, before time zero.
      for (const cell of this.cells) {
        cell.energy = this.localNutrient(cell.x, cell.y);
      }
      this.record("info", "初始化", "合成组织");
      this.capture();
    }

    get time() {
      return this.tick * DT;
    }

    makeCell(x, y, age = 0, inheritedEnergy = 0.5) {
      return {
        id: this.nextId++,
        x, y, age,
        energy: inheritedEnergy,
        radius: 0.86 + this.random() * 0.31,
        angle: this.random() * TAU,
        style: this.random(),
        crowd: 0,
        activity: 0,
        strain: 0,
      };
    }

    state(cell) {
      if (cell.energy < 0.27) return "stressed";
      if (cell.energy > 0.51 && cell.age >= 0.75 && cell.style > 0.23) return "dividing";
      return "stable";
    }

    boundary(x, y) {
      const horizontal = x / (WIDTH - 1);
      const vertical = y / (HEIGHT - 1);
      return this.supply * (1 - 0.16 * horizontal - 0.16 * vertical);
    }

    localNutrient(x, y) {
      const left = clamp(Math.floor(x), 0, WIDTH - 2);
      const top = clamp(Math.floor(y), 0, HEIGHT - 2);
      const horizontal = clamp(x - left);
      const vertical = clamp(y - top);
      const a = index(left, top);
      return (this.field[a] * (1 - horizontal) + this.field[a + 1] * horizontal) * (1 - vertical)
        + (this.field[a + WIDTH] * (1 - horizontal) + this.field[a + WIDTH + 1] * horizontal) * vertical;
    }

    updateField(gain) {
      this.uptake.fill(0);
      for (const cell of this.cells) {
        const left = clamp(Math.floor(cell.x), 1, WIDTH - 3);
        const top = clamp(Math.floor(cell.y), 1, HEIGHT - 3);
        const xWeight = clamp(cell.x - left);
        const yWeight = clamp(cell.y - top);
        const a = index(left, top);
        const consumption = 0.56;
        this.uptake[a] += consumption * (1 - xWeight) * (1 - yWeight);
        this.uptake[a + 1] += consumption * xWeight * (1 - yWeight);
        this.uptake[a + WIDTH] += consumption * (1 - xWeight) * yWeight;
        this.uptake[a + WIDTH + 1] += consumption * xWeight * yWeight;
      }
      for (let y = 0; y < HEIGHT; y++) {
        for (let x = 0; x < WIDTH; x++) {
          const at = index(x, y);
          if (x === 0 || y === 0 || x === WIDTH - 1 || y === HEIGHT - 1) {
            this.fieldNext[at] = this.field[at] + gain * (this.boundary(x, y) - this.field[at]);
            continue;
          }
          const concentration = this.field[at];
          const laplacian = this.field[at - 1] + this.field[at + 1]
            + this.field[at - WIDTH] + this.field[at + WIDTH] - 4 * concentration;
          const supply = 0.16 * (this.boundary(x, y) - concentration);
          const consumption = this.uptake[at] * concentration;
          this.fieldNext[at] = clamp(concentration + gain * DT * (DIFFUSION * laplacian + supply - consumption));
        }
      }
      [this.field, this.fieldNext] = [this.fieldNext, this.field];
    }

    moveCells(gain) {
      const columns = Math.ceil(WIDTH / BUCKET_SIZE);
      const rows = Math.ceil(HEIGHT / BUCKET_SIZE);
      const buckets = Array.from({ length: columns * rows }, () => []);
      for (const cell of this.cells) {
        const x = Math.floor(cell.x / BUCKET_SIZE);
        const y = Math.floor(cell.y / BUCKET_SIZE);
        buckets[y * columns + x].push(cell);
      }

      // All velocities are calculated from the same positions.
      const moves = this.cells.map(cell => {
        const x = Math.floor(cell.x / BUCKET_SIZE);
        const y = Math.floor(cell.y / BUCKET_SIZE);
        let dx = 0;
        let dy = 0;
        let crowd = 0;
        for (let row = Math.max(0, y - 1); row <= Math.min(rows - 1, y + 1); row++) {
          for (let column = Math.max(0, x - 1); column <= Math.min(columns - 1, x + 1); column++) {
            for (const neighbor of buckets[row * columns + column]) {
              if (neighbor === cell) continue;
              const vx = cell.x - neighbor.x;
              const vy = cell.y - neighbor.y;
              const distance = Math.hypot(vx, vy);
              if (distance < 3.1) {
                crowd++;
              }
              const reach = cell.radius + neighbor.radius + 0.16;
              if (distance > 0.001 && distance < reach) {
                const force = (reach - distance) * 1.38 / distance;
                dx += vx * force;
                dy += vy * force;
              }
            }
          }
        }
        const c = this.localNutrient(cell.x, cell.y);
        cell.energy = clamp(cell.energy + 0.75 * gain * DT * (c - cell.energy));
        cell.angle += (this.random() - 0.5) * 0.8 * gain;
        cell.crowd = crowd;
        const {u,fast,slow}=this.bands;
        const a=PulseOperator.response(u,PulseOperator.q(cell.energy),PulseOperator.q(cell.style),fast,slow);
        const activity=a/1000;
        cell.strain=PulseOperator.deform(u,cell.strain,a);
        const mobility = this.mobility * (1 + 1.4 * activity);
        dx += mobility * (0.31 * Math.cos(cell.angle)
          + 3.1 * (this.localNutrient(cell.x + 1, cell.y) - this.localNutrient(cell.x - 1, cell.y)));
        dy += mobility * (0.31 * Math.sin(cell.angle)
          + 3.1 * (this.localNutrient(cell.x, cell.y + 1) - this.localNutrient(cell.x, cell.y - 1)));
        return { x: clamp(cell.x + gain * DT * dx, 1.4, WIDTH - 2.4), y: clamp(cell.y + gain * DT * dy, 1.4, HEIGHT - 2.4), activity };
      });

      let travel = 0;
      for (let i = 0; i < this.cells.length; i++) {
        travel += Math.hypot(moves[i].x - this.cells[i].x, moves[i].y - this.cells[i].y);
        this.cells[i].x = moves[i].x;
        this.cells[i].y = moves[i].y;
        this.cells[i].activity = moves[i].activity;
        this.cells[i].age += gain * DT;
      }
      this.meanSpeed = this.cells.length ? travel * MICRONS / (DT * this.cells.length) : 0;
    }

    eventRates(cell, allowBirth) {
      const maturity = cell.age > 0.66 ? 1 : 0;
      const crowdFactor = clamp(1 - 0.075 * cell.crowd, 0.15, 1);
      const birth = allowBirth
        ? 0.30 * clamp((cell.energy - 0.27) / 0.58) * maturity * crowdFactor
        : 0;
      const death = 0.009 + 0.54 * clamp((0.32 - cell.energy) / 0.28);
      return { birth, death };
    }

    silence() {
      this.bank.clear();
      if (this.rhythm) this.rhythm.input = 0;
      this.meanSpeed = 0;
      for (const c of this.cells) c.activity = 0;
      // A manual stop is synchronous, including when paused between two ticks.
      if (this.history.at(-1)?.input) this.capture(); // Keep the completed tick and its dose.
    }

    step() {
      this.rhythm?.advance(this.tick + 1, this.cells.length > 0);
      this.tick++;
      this.bands=this.bank.push(this.rhythm?.input||0);
      const gain=this.bands.u/1000;
      if (this.rhythm?.observer.lastMiss?.tick === this.tick) {
        this.record("info", "预期落空", "未收到预期波峰");
      }
      // No input means no field update, motion, ageing, stochastic draw or cell event.
      if (!gain) {
        for (const cell of this.cells) cell.activity = 0;
        this.meanSpeed = 0;
        this.capture();
        return;
      }
      this.activeTime += DT * gain;
      this.updateField(gain);
      this.moveCells(gain);
      const survivors = [];
      const daughters = [];
      for (const cell of this.cells) {
        const rates = this.eventRates(cell, this.cells.length + daughters.length < MAX_CELLS);
        const rate = rates.birth + rates.death;
        const occurs = this.random() < -Math.expm1(-rate * DT * gain);
        if (occurs && this.random() < rates.death / rate) {
          this.deaths++;
          this.record("death", "死亡", formatCellId(cell.id), cell.x, cell.y);
          continue;
        }
        if (occurs) {
          const direction = this.random() * TAU;
          const dx = Math.cos(direction) * 0.71;
          const dy = Math.sin(direction) * 0.71;
          const daughter = this.makeCell(clamp(cell.x + dx, 1.4, WIDTH - 2.4),
            clamp(cell.y + dy, 1.4, HEIGHT - 2.4), 0, cell.energy);
          daughter.activity = cell.activity;
          daughter.strain = cell.strain;
          cell.x = clamp(cell.x - dx, 1.4, WIDTH - 2.4);
          cell.y = clamp(cell.y - dy, 1.4, HEIGHT - 2.4);
          cell.age = 0;
          daughters.push(daughter);
          this.births++;
          this.record("birth", "分裂", formatCellId(cell.id) + " → " + formatCellId(daughter.id), daughter.x, daughter.y);
        }
        survivors.push(cell);
      }
      this.cells = survivors.concat(daughters);
      this.capture();
    }

    setSupply(percent) {
      const next = clamp(percent / 100);
      if (next === this.supply) return;
      this.supply = next;
      this.record("info", "调整供给", Math.round(next * 100) + "%");
    }

    record(type, title, detail, x, y) {
      this.events.push({ type, title, detail, time: this.time, x, y });
      if (this.events.length > 96) this.events.shift();
    }

    capture() {
      let sum = 0;
      let activity = 0;
      let energy = 0;
      let squares = 0;
      let aspect = 0, areaRatio = 0;
      for (const cell of this.cells) {
        sum += this.localNutrient(cell.x, cell.y);
        activity += cell.activity;
        energy += cell.energy;
        squares += cell.activity ** 2;
        const [a,b]=PulseOperator.axes(cell.strain);
        aspect+=a/b;
        areaRatio+=a*b;
      }
      const meanActivity = this.cells.length ? activity / this.cells.length : 0;
      const miss = this.rhythm?.observer.lastMiss;
      if (miss && this.tick - miss.tick <= miss.window) {
        miss.response = Math.max(miss.response, meanActivity);
      }
      this.history.push({
        time: this.time,
        alive: this.cells.length,
        nutrient: this.cells.length ? sum / this.cells.length : null,
        activity: meanActivity,
        energy: this.cells.length ? energy / this.cells.length : null,
        dispersion: this.cells.length ? Math.sqrt(Math.max(0, squares / this.cells.length - meanActivity ** 2)) : 0,
        speed: this.meanSpeed,
        aspect: this.cells.length ? aspect / this.cells.length : null,
        areaRatio: this.cells.length ? areaRatio / this.cells.length : null,
        input: this.rhythm?.input || 0,
        expected: this.rhythm?.expected || 0,
        missed: this.rhythm?.observer.lastMiss?.tick === this.tick,
      });
      if (this.history.length > 121) this.history.shift();
    }
  }

  function formatCellId(id) {
    return "CELL-" + String(id).padStart(3, "0");
  }

  return { Simulation, WIDTH, HEIGHT, MICRONS, DT, SUPPLY, MOBILITY, clamp, index, formatCellId };
})();
