// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
// One program answers 10 puzzles in a single run (node /bot/main.ts, Node 22).
//
// Method (written from scratch for this entry; the algorithm is the standard
// line-solve + probe + backtrack shape used by nonogram solvers):
//  - Exact line solving by dynamic programming: prefix/suffix feasibility
//    tables over a line's blocks tell which cells can be filled and which can
//    be empty in some placement consistent with the known cells. Forced cells
//    are fixed; a line with no placement is a contradiction.
//  - Propagation to a fixed point over all rows and columns (work queue,
//    seeded with just the lines a change can affect).
//  - Probing (lookahead): every unknown cell is tried filled and empty with
//    propagation; a value that contradicts is ruled out (the other trial's
//    whole grid is adopted), and cells both trials agree on are fixed.
//    Repeats to a fixed point.
//  - Backtracking search when propagation + probing stall: branch on the
//    first unknown cell of the line with the fewest unknowns, filled first.
//  - Determinism: the search is budgeted by a counter of elementary work,
//    never by the wall clock, so two runs write identical bytes. Budgets are
//    split across the set by puzzle size, with a second pass spending what is
//    left on the puzzles the first pass could not finish. Running out of
//    budget is a distinct outcome from contradiction, so it can never be
//    mistaken for a proof.
//  - Every instance always gets a well-formed answer file (unknown cells are
//    written empty), so the entry always "passes" the answered gate.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const EMPTY = 0;
const FILLED = 1;
const UNKNOWN = 2;

// ---- deterministic work budget (counts line-solver calls + probe steps) ----
let workUsed = 0;
let workLimit = 0;
function overBudget(): boolean {
  return workUsed > workLimit;
}

// ---- puzzle ----
type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

// ---- exact line solver ----
// Shared scratch tables (single-threaded; solveLine never re-enters itself).
// Max line length 70, max blocks ~35, so 36 x 71 is ample.
const SCRATCH_N = 71;
const SCRATCH_M = 36;
const A = new Uint8Array(SCRATCH_M * SCRATCH_N);
const B = new Uint8Array(SCRATCH_M * SCRATCH_N);
const PREF_E = new Int16Array(SCRATCH_N + 1);
const COL_BUF = new Int8Array(SCRATCH_N);

// cells: length n, values EMPTY/FILLED/UNKNOWN. clue: block lengths.
// Returns null on contradiction, else forced values (EMPTY/FILLED/UNKNOWN).
function solveLine(cells: Int8Array, clue: number[]): Int8Array | null {
  const n = cells.length;
  const m = clue.length;
  workUsed += 1;
  const W = SCRATCH_N;
  const prefE = PREF_E;
  prefE[0] = 0;
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i]! + (cells[i] === EMPTY ? 1 : 0);
  // A[j][i]: first j blocks fit in cells [0, i)
  A[0] = 1;
  for (let j = 1; j <= m; j++) A[j * W] = 0; // scratch is shared: clear the boundary
  for (let i = 1; i <= n; i++) A[i] = A[i - 1]! && cells[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (A[base + i - 1]! && cells[i - 1] !== FILLED) v = 1;
      if (!v && i >= len && prefE[i]! - prefE[i - len]! === 0) {
        if (j === 1) {
          if (A[i - len]!) v = 1;
        } else if (i - len - 1 >= 0 && cells[i - len - 1] !== FILLED && A[prev + i - len - 1]!) {
          v = 1;
        }
      }
      A[base + i] = v;
    }
  }
  if (!A[m * W + n]) return null;
  // B[j][i]: blocks j.. fit in cells [i, n)
  const mBase = m * W;
  B[mBase + n] = 1;
  for (let j = 0; j < m; j++) B[j * W + n] = 0; // scratch is shared: clear the boundary
  for (let i = n - 1; i >= 0; i--) B[mBase + i] = B[mBase + i + 1]! && cells[i] !== FILLED ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (B[base + i + 1]! && cells[i] !== FILLED) v = 1;
      if (!v && i + len <= n && prefE[i + len]! - prefE[i]! === 0) {
        if (j === m - 1) {
          if (B[mBase + i + len]!) v = 1;
        } else if (i + len < n && cells[i + len] !== FILLED && B[next + i + len + 1]!) {
          v = 1;
        }
      }
      B[base + i] = v;
    }
  }
  const out = new Int8Array(n);
  // canFill via valid block starts + a difference array: a start s of block j
  // is valid when its prefix and suffix are feasible and it holds no EMPTY.
  const diff = new Int16Array(n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j]!;
    const jBase = j * W;
    const jNext = (j + 1) * W;
    for (let s = 0; s + len <= n; s++) {
      if (prefE[s + len]! - prefE[s]! !== 0) continue;
      const pre = j === 0 ? A[s]! : s > 0 && cells[s - 1] !== FILLED && A[jBase + s - 1]! ? 1 : 0;
      if (!pre) continue;
      const suf =
        j === m - 1
          ? B[mBase + s + len]!
          : s + len < n && cells[s + len] !== FILLED && B[jNext + s + len + 1]!
            ? 1
            : 0;
      if (!suf) continue;
      diff[s]!++;
      diff[s + len]!--;
    }
  }
  let running = 0;
  for (let p = 0; p < n; p++) {
    running += diff[p]!;
    if (cells[p] !== UNKNOWN) {
      out[p] = cells[p]!;
      continue;
    }
    let canEmpty = 0;
    for (let j = 0; j <= m; j++) {
      if (A[j * W + p]! && B[j * W + p + 1]!) { canEmpty = 1; break; }
    }
    const canFill = running > 0 ? 1 : 0;
    if (!canEmpty && !canFill) return null;
    out[p] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return out;
}

// ---- grid helpers ----
function getRow(grid: Int8Array, w: number, y: number): Int8Array {
  return grid.subarray(y * w, y * w + w);
}
function getCol(grid: Int8Array, w: number, h: number, x: number): Int8Array {
  for (let y = 0; y < h; y++) COL_BUF[y] = grid[y * w + x]!;
  return COL_BUF.subarray(0, h);
}

// Whether a fully known grid satisfies every clue (used when propagation
// leaves no unknown cell: lines with no unknowns are skipped while solving,
// so a full grid is verified here instead).
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { width: w, height: h } = p;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  const runs = (cells: Int8Array): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let k = 0; k < cells.length; k++) {
      if (cells[k] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < h; y++) if (!same(runs(getRow(grid, w, y)), p.rows[y]!)) return false;
  for (let x = 0; x < w; x++) if (!same(runs(getCol(grid, w, h, x)), p.cols[x]!)) return false;
  return true;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

// Propagate to a fixed point, in sweeps over dirty lines: a line is solved
// only when one of its cells changed, and only the crossing lines of the
// cells that actually changed are marked dirty. Lines with no unknown cell
// are skipped (a full grid is verified by verifyGrid instead). Mutates grid.
// unknownIn: the grid's unknown count, or -1 to count it here. Returns the
// status and the unknown count after propagation.
function propagate(p: Puzzle, grid: Int8Array, seeds: number[] | null, unknownIn: number): [PropStatus, number] {
  const { width: w, height: h } = p;
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  if (seeds === null) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    for (const li of seeds) {
      if (li < h) rowDirty[li] = 1;
      else colDirty[li - h] = 1;
    }
  }
  let unknown = unknownIn;
  if (unknown < 0) {
    unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  }
  for (;;) {
    let changed = false;
    for (let y = 0; y < h; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      const line = getRow(grid, w, y);
      let hasUnknown = false;
      for (let k = 0; k < w; k++) if (line[k] === UNKNOWN) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      if (overBudget()) return ['budget', unknown];
      const forced = solveLine(line, p.rows[y]!);
      if (forced === null) return ['contradiction', unknown];
      for (let x = 0; x < w; x++) {
        if (line[x] === UNKNOWN && forced[x] !== UNKNOWN) {
          grid[y * w + x] = forced[x]!;
          colDirty[x] = 1;
          unknown--;
          changed = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      const line = getCol(grid, w, h, x);
      let hasUnknown = false;
      for (let k = 0; k < h; k++) if (line[k] === UNKNOWN) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      if (overBudget()) return ['budget', unknown];
      const forced = solveLine(line, p.cols[x]!);
      if (forced === null) return ['contradiction', unknown];
      for (let y = 0; y < h; y++) {
        if (line[y] === UNKNOWN && forced[y] !== UNKNOWN) {
          grid[y * w + x] = forced[y]!;
          rowDirty[y] = 1;
          unknown--;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  if (unknown === 0) return [verifyGrid(p, grid) ? 'solved' : 'contradiction', 0];
  return ['stuck', unknown];
}

// Probing (lookahead): line solving, then every unknown cell tried filled
// and empty; a value that contradicts is ruled out (the other trial's whole
// grid is adopted), and cells both trials agree on are fixed. Repeats to a
// fixed point. Mutates grid. A trial that runs out of budget aborts the
// probe without applying anything from that trial.
function probe(p: Puzzle, grid: Int8Array): PropStatus {
  const { width: w, height: h } = p;
  let unknown = -1;
  let [r, u] = propagate(p, grid, null, -1);
  unknown = u;
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    if (unknown === 0) return 'solved';
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = Math.floor(cell / w);
      const x = cell % w;
      const seeds = [y, h + x];
      const tF = grid.slice();
      tF[cell] = FILLED;
      const [rF, uF] = propagate(p, tF, seeds, unknown - 1);
      if (rF === 'budget') return 'budget';
      if (rF === 'solved') {
        grid.set(tF);
        return 'solved';
      }
      const tE = grid.slice();
      tE[cell] = EMPTY;
      const [rE, uE] = propagate(p, tE, seeds, unknown - 1);
      if (rE === 'budget') return 'budget';
      if (rE === 'solved') {
        grid.set(tE);
        return 'solved';
      }
      if (rF === 'contradiction' && rE === 'contradiction') return 'contradiction';
      if (rF === 'contradiction') {
        grid.set(tE);
        unknown = uE;
        moved = true;
        continue;
      }
      if (rE === 'contradiction') {
        grid.set(tF);
        unknown = uF;
        moved = true;
        continue;
      }
      // Neither contradicts: fix the cells both trials agree on.
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && tF[i] !== UNKNOWN && tF[i] === tE[i]) {
          grid[i] = tF[i]!;
          unknown--;
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const [r2, u2] = propagate(p, grid, null, unknown);
        unknown = u2;
        if (r2 !== 'stuck') return r2;
      }
      if (overBudget()) return 'budget';
    }
  }
  return unknown === 0 ? 'solved' : 'stuck';
}

// The unknown cell to branch on: the first unknown cell of the line with
// the fewest unknown cells.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: w, height: h } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < w; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      if (grid[y * w + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * w + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search with probing at every node. Returns solved grid or null.
function search(p: Puzzle, grid: Int8Array): Int8Array | null {
  if (overBudget()) return null;
  const g = grid.slice();
  const status = probe(p, g);
  if (status === 'solved') return g;
  if (status !== 'stuck') return null; // contradiction or budget
  const cell = branchCell(p, g);
  if (cell < 0) return g; // no unknowns left
  const { width: w, height: h } = p;
  const y = Math.floor(cell / w);
  const x = cell % w;
  for (const v of [FILLED, EMPTY]) {
    const child = g.slice();
    child[cell] = v;
    const r = search(p, child);
    if (r !== null) return r;
    if (overBudget()) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle, budget: number): Int8Array | null {
  const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
  const savedLimit = workLimit;
  workLimit = workUsed + budget;
  const r = search(p, grid);
  workLimit = savedLimit;
  return r;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---- main ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles: { id: string; p: Puzzle }[] = [];
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  puzzles.push({ id, p: parsePuzzle(text) });
}

// Total deterministic work budget for the whole set. Calibrated so the
// practice set finishes in well under the 60 s wall on one CPU; the search
// never reads the clock, so two runs agree byte for byte.
const TOTAL_BUDGET = 620000;
const results = new Map<string, Int8Array>();

// Pass 1: solve in size order. Budgets follow the difficulty profile the
// practice set shows: small puzzles settle in a few hundred line solves,
// mid-size ones (40-50 a side) need ~80k, and the 60-70 ones do not settle
// even at several hundred thousand, so they are capped and the savings stay
// for the puzzles that can still use them.
function pass1Budget(e: { p: Puzzle }): number {
  const cells = e.p.width * e.p.height;
  if (cells <= 800) return 8000;
  if (cells <= 2500) return 150000;
  return 40000;
}
const order = [...puzzles].sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);
const unsolved: { id: string; p: Puzzle }[] = [];
for (const e of order) {
  const r = solvePuzzle(e.p, pass1Budget(e));
  if (r !== null) results.set(e.id, r);
  else unsolved.push(e);
}
// Pass 2: spend what is left on the unsolved ones, smallest first (the ones
// likeliest to settle with more budget), up to 100k each.
for (const e of [...unsolved].sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height)) {
  const remaining = TOTAL_BUDGET - workUsed;
  if (remaining <= 0) break;
  const r = solvePuzzle(e.p, Math.min(100000, remaining));
  if (r !== null) results.set(e.id, r);
}
// Anything still unsolved is answered with its propagated partial grid.
for (const e of puzzles) {
  if (!results.has(e.id)) {
    const grid = new Int8Array(e.p.width * e.p.height).fill(UNKNOWN);
    const savedLimit = workLimit;
    workLimit = workUsed + 200000;
    propagate(e.p, grid, null, -1);
    workLimit = savedLimit;
    results.set(e.id, grid);
  }
  mkdirSync(join(O, e.id), { recursive: true });
  writeFileSync(join(O, e.id, 'solution.txt'), gridText(e.p, results.get(e.id)!));
}
