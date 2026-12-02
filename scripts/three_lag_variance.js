// From the directory containing the README: node scripts/three_lag_variance.js
// Stationary continuous-time model. One frame spans three time units.
// A noisy frame independently replaces its label with a uniform label
// with probability epsilon. A repeated frame index denotes the SAME readout.
"use strict";

const states = 40;
const frames = 1001;
const windows = frames - 3;
const stationary = Array.from({length: states}, (_, i) => (i < 30 ? 1 : 57) / 600);
const labels = stationary.map((_, i) =>
  i < 30 ? Math.floor((i % 15) / 3) : (Math.floor((i - 30) / 2) + i % 2) % 5);
const cos = Array.from({length: 5}, (_, a) => Math.cos(2 * Math.PI * a / 5));
const sin = Array.from({length: 5}, (_, a) => Math.sin(2 * Math.PI * a / 5));
const weights = [0, 0.81, -1.8, 1];

function zeros() {
  return Array(states).fill(0);
}
function identity() {
  return stationary.map((_, i) => stationary.map((_, j) => Number(i === j)));
}
function multiply(a, b) {
  return a.map(row => {
    const out = zeros();
    for (let k = 0; k < states; k++) {
      for (let j = 0; j < states; j++) out[j] += row[k] * b[k][j];
    }
    return out;
  });
}
function apply(matrix, vector) {
  return matrix.map(row => row.reduce((s, a, i) => s + a * vector[i], 0));
}
function average(vector) {
  return vector.reduce((s, a, i) => s + stationary[i] * a, 0);
}
function times(left, right) {
  return left.map((a, i) => a * right[i]);
}
function uniformizedTransition() {
  // R=I+Q/6. Include resets to the current state in the stochastic diagonal.
  const r = stationary.map((_, i) => {
    const row = stationary.map(p => 0.05 * p / 6);
    if (i < 30) {
      const start = 15 * Math.floor(i / 15);
      row[start + (i % 15 + 1) % 15] += (i < 15 ? 2 : 0.01) / 6;
      row[start + (i % 15 + 14) % 15] += (i < 15 ? 0.01 : 2) / 6;
      row[(i + 15) % 30] += 0.0001 / 6;
    } else {
      row[30 + ((i - 30) ^ 1)] += 5 / 6;
    }
    row[i] += 1 - row.reduce((s, a) => s + a, 0);
    return row;
  });
  let power = identity();
  let weight = Math.exp(-18);
  const p = power.map(row => row.map(x => x * weight));
  for (let m = 1; m <= 100; m++) {
    weight *= 18 / m;
    power = multiply(power, r);
    for (let i = 0; i < states; i++)
      for (let j = 0; j < states; j++) p[i][j] += weight * power[i][j];
  }
  return p;
}

const p = uniformizedTransition();
const p2 = multiply(p, p);
const powers = [identity(), p, p2, multiply(p2, p)];
const reversePowers = powers.map(mat =>
  stationary.map((pi, i) => stationary.map((pj, j) => mat[j][i] * pj / pi)));

function conditionalProduct(factors, epsilon) {
  // Product on one observed label, then average conditionally on its microstate.
  const product = Array.from({length: 5}, (_, a) =>
    factors.reduce((value, factor) => value * factor[a], 1));
  const uniformMean = product.reduce((s, a) => s + a, 0) / 5;
  return labels.map(a => (1 - epsilon) * product[a] + epsilon * uniformMean);
}

function momentOfOverlappingPairs(left, right, shift, epsilon) {
  const groups = new Map();
  for (const [t, f] of [[0, left.f], [left.lag, left.f],
                         [shift, right.f], [shift + right.lag, right.f]]) {
    if (!groups.has(t)) groups.set(t, []);
    groups.get(t).push(f);
  }
  const timesSorted = [...groups.keys()].sort((a, b) => b - a);
  let v = conditionalProduct(groups.get(timesSorted[0]), epsilon);
  for (let j = 1; j < timesSorted.length; j++) {
    const dt = timesSorted[j-1] - timesSorted[j];
    v = times(conditionalProduct(groups.get(timesSorted[j]), epsilon), apply(powers[dt], v));
  }
  return average(v);
}

function summarize(modes, epsilon) {
  // The cyclic version averages two separate witnesses (cosine and sine).
  const terms = modes.flatMap(f => [1, 2, 3].map(lag => ({
    f, lag, weight: weights[lag] / modes.length
  })));
  const departure = zeros();
  const arrival = [null, zeros(), zeros(), zeros()];
  let mean = 0;
  for (const {f, lag, weight} of terms) {
    const score = conditionalProduct([f], epsilon);
    const next = times(score, apply(powers[lag], score));
    const previous = times(score, apply(reversePowers[lag], score));
    const moment = average(next);
    mean += weight * moment;
    for (let i = 0; i < states; i++) {
      departure[i] += weight * (next[i] - moment);
      arrival[lag][i] += weight * (previous[i] - moment);
    }
  }

  // Up to a shift of three the windows can share observations.
  const gamma = [];
  for (let k = 0; k <= 3; k++) {
    let secondMoment = 0;
    for (const a of terms)
      for (const b of terms)
        secondMoment += a.weight * b.weight * momentOfOverlappingPairs(a, b, k, epsilon);
    gamma.push(secondMoment - mean * mean);
  }
  // After the windows separate, condition on the end of the left pair
  // and start of the right pair. Centered vectors avoid subtracting nearly
  // equal quantities across large frame separations.
  const forward = [departure];
  for (let k = 1; k < windows; k++) forward.push(apply(p, forward[k-1]));
  for (let k = 4; k < windows; k++) {
    let covariance = 0;
    for (let lag = 1; lag <= 3; lag++)
      covariance += average(times(arrival[lag], forward[k - lag]));
    gamma.push(covariance);
  }
  let variance = windows * gamma[0];
  for (let k = 1; k < windows; k++) variance += 2 * (windows - k) * gamma[k];
  variance /= windows * windows;
  return {mean, variance, sd: Math.sqrt(variance),
          snr: -mean / Math.sqrt(variance), iidSd: Math.sqrt(gamma[0] / windows)};
}

for (const epsilon of [0, 0.05]) {
  for (const [name, modes] of [["cosine", [cos]], ["cyclic", [cos, sin]]]) {
    console.log(JSON.stringify({epsilon, name, ...summarize(modes, epsilon)}));
  }
}
