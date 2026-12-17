"use strict";

// All times inside the stimulus generator and observer are integer simulation ticks.
const TissueRhythm = (() => {
  const bell = (distance, sigma) => Math.exp(-0.5 * (distance / sigma) ** 2);

  class PulseTrain {
    constructor(dt) {
      this.amplitude = 0.9;
      this.period = Math.round(4 / dt);
      this.sigma = Math.round(0.4 / dt);
      this.origin = Math.round(this.period / 2);
      this.enabled = true;
      this.skip = null;
    }

    restart(tick) {
      this.origin = tick + Math.round(this.period / 2);
      this.skip = null;
    }

    omitNext(tick) {
      // Leave an already rising pulse intact, so cutting its flank won't create a false peak.
      const order = Math.max(0, Math.ceil((tick + 4 * this.sigma + 1 - this.origin) / this.period));
      this.skip = this.origin + order * this.period;
    }

    value(tick) {
      if (!this.enabled) return 0;
      const nearest = Math.round((tick - this.origin) / this.period);
      if (this.origin + nearest * this.period === this.skip) return 0;
      let input = 0;
      for (let order = Math.max(0, nearest - 1); order <= nearest + 1; order++) {
        const center = this.origin + order * this.period;
        if (center !== this.skip && Math.abs(tick - center) <= 4 * this.sigma) {
          input += this.amplitude * bell(tick - center, this.sigma);
        }
      }
      if (this.skip !== null && tick > this.skip + 4 * this.sigma) this.skip = null;
      return input;
    }
  }

  // The observer has access only to past and current samples, never the stimulus settings.
  class Observer {
    constructor() {
      this.peaks = [];
      this.previous = 0;
      this.before = 0;
      this.period = 0;
      this.strength = 0;
      this.lastMiss = null;
      this.misses = 0;
    }

    learn(tick, height, flank) {
      this.peaks.push(tick);
      if (this.peaks.length > 3) this.peaks.shift();
      if (this.peaks.length < 3) return;
      const [first, second, third] = this.peaks;
      const interval = third - second;
      if (Math.abs(interval - (second - first)) <= 1) {
        if (Math.abs(interval - this.period) > 1) {
          this.strength = 0;
          this.firstPrediction = tick + interval;
        }
        this.period = interval;
      } else if (!this.period || tick !== this.due - this.period) {
        return;
      }
      this.height = height;
      this.sigma = Math.min(this.period / 5, 1 / Math.sqrt(-2 * Math.log(flank / height)));
      this.strength += (1 - this.strength) * 0.65;
      this.due = tick + this.period;
    }

    observe(tick, input) {
      let expected = 0;
      if (this.period) {
        const offset = tick - this.due;
        const phase = offset - Math.round(offset / this.period) * this.period;
        if (tick >= this.firstPrediction - this.period / 2) {
          expected = this.strength * this.height * bell(phase, this.sigma);
        }
        if (tick === this.due) {
          this.due += this.period;
          if (input < Math.min(0.05, 0.35 * expected)) {
            this.lastMiss = { tick, input, expected, window: Math.ceil(this.period / 2) - 1, response: 0 };
            this.misses++;
            this.strength *= 0.55;
            if (this.strength < 0.1) {
              this.period = 0;
              this.strength = 0;
              this.peaks = [];
            }
          }
        }
      }
      // Peaks are confirmed one sample late. Reject clipped flanks when the source is switched.
      if (this.previous >= 0.05 && this.previous > this.before && this.previous > input
          && Math.abs(this.before - input) < 0.08 * this.previous && this.before > 0) {
        this.learn(tick - 1, this.previous, this.before);
      }
      this.before = this.previous;
      this.previous = input;
      return expected;
    }
  }

  return class TissueRhythm {
    constructor(dt) {
      this.dt = dt;
      this.reset();
    }

    reset() {
      this.source = new PulseTrain(this.dt);
      this.observer = new Observer();
      this.input = 0;
      this.expected = 0;
    }

    advance(tick, alive) {
      this.input = this.source.enabled ? Math.min(1, Math.max(0, this.source.value(tick))) : 0;
      if (!alive) {
        this.observer = new Observer();
        this.expected = 0;
        return;
      }
      this.expected = this.observer.observe(tick, this.input);
      // Forecasts are read-only. The physical update can only read the current input.
    }
  };
})();
