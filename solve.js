// Fast line diff producing makefun-diff 1.0.0's exact patch format.
//
// Method: split both texts into lines (a line keeps its trailing "\n"; a final
// line without one is still a line), intern the lines to small integers, strip
// the common prefix and suffix, then run Myers's greedy search over the middle
// segment. The search keeps, per edit count d and diagonal k, the furthest old
// position reachable; a deletion wins ties against an insertion. Every level's
// frontier is recorded in one flat Int32Array so the winning path can be walked
// back with the same choice rule that built it. The patch text is then laid out
// from the resulting edit runs: change runs list deletions before insertions,
// hunks carry up to 3 kept lines of context, and runs at most 6 kept lines
// apart merge into one hunk.

const CONTEXT = 3;
const DEAD = -1073741824; // frontier sentinel: no path reaches this diagonal

// The frontier trace buffer, shared by every run() of the process: level d
// occupies buf[d*d .. d*d + 2d] (slot k + d). It grows by doubling and is
// never shrunk, so later cases reuse the warm pages of earlier ones.
let traceBuf = new Int32Array(0);
let traceCap = 0; // in levels

function ensureTrace(levels) {
  if (levels <= traceCap) return;
  let cap = traceCap > 0 ? traceCap : 2048;
  while (cap < levels) cap *= 2;
  const next = new Int32Array((cap + 1) * (cap + 1));
  next.set(traceBuf);
  traceBuf = next;
  traceCap = cap;
}

/**
 * Split a text into lines and intern them. A line's id is 2 * partId for a
 * line that ends in "\n" and 2 * partId + 1 for a final line without one,
 * where partId interns the line's text without the newline. Returns the ids.
 */
function scan(text, intern, parts) {
  const pieces = text.split('\n');
  const last = pieces.length - 1;
  const out = new Int32Array(pieces.length);
  let n = 0;
  for (let i = 0; i < last; i++) {
    const piece = pieces[i];
    let pid = intern.get(piece);
    if (pid === undefined) {
      pid = parts.length;
      intern.set(piece, pid);
      parts.push(piece);
    }
    out[n++] = pid * 2;
  }
  const tail = pieces[last];
  if (tail !== '') {
    let pid = intern.get(tail);
    if (pid === undefined) {
      pid = parts.length;
      intern.set(tail, pid);
      parts.push(tail);
    }
    out[n++] = pid * 2 + 1;
  }
  return out.subarray(0, n);
}

/**
 * Myers's greedy search over a[0..n) versus b[0..m) (line ids).
 * Returns the edit runs of the middle segment as parallel arrays
 * (kinds: 0 keep, 1 delete, 2 insert; counts), in forward order.
 *
 * The search runs inside a cone around the final diagonal K = n - m: at level
 * d only diagonals with |K - k| <= bound - d are expanded. A shortest path's
 * prefix at level d always satisfies that bound (it still needs |K - k| edits
 * just to change diagonal), and frontier values inside the cone depend only on
 * values inside the previous level's cone, so whenever the true edit distance
 * fits the bound the cone search returns exactly the unbounded search's path.
 * The bound starts from the segment size and doubles whenever a search comes
 * up short, so no input can make the cone change the answer — only the speed.
 */
function middleRuns(a, b, n, m) {
  ensureTrace(2048);
  let bound = Math.max(512, Math.abs(n - m), Math.ceil((n + m) / 11));
  for (;;) {
    const res = searchCone(a, b, n, m, bound);
    if (res !== null) return res;
    bound *= 2;
  }
}

/** One cone-bounded search; the segment's runs, or null when the bound was too small. */
function searchCone(a, b, n, m, bound) {
  let buf = traceBuf;
  // d = 0: the pure diagonal run.
  let x = 0;
  while (x < n && x < m && a[x] === b[x]) x++;
  buf[0] = x;
  if (x >= n && x >= m) return { kinds: x > 0 ? [0] : [], counts: x > 0 ? [x] : [] };

  // The endpoint sits on diagonal n - m, so a level is checked for it once,
  // after the level is complete, instead of once per candidate.
  const endDiag = n - m;
  let found = -1;
  for (let d = 1; d <= bound; d++) {
    if (d > traceCap) {
      ensureTrace(d);
      buf = traceBuf;
    }
    const prevBase = (d - 1) * (d - 1);
    const base = d * d;
    const slack = bound - d;
    let kLo = endDiag - slack;
    if (kLo < -d) kLo = -d;
    let kHi = endDiag + slack;
    if (kHi > d) kHi = d;
    if (((kLo - d) & 1) !== 0) kLo++; // diagonals share the level's parity
    let w = base + kLo + d; // slot of diagonal k in this level
    let rDel = prevBase + kLo + d - 2; // slot of diagonal k - 1 in the previous level
    let rIns = prevBase + kLo + d; // slot of diagonal k + 1 in the previous level
    for (let k = kLo; k <= kHi; k += 2) {
      let best = DEAD;
      if (k > -d) {
        const pd = buf[rDel];
        if (pd >= 0 && pd < n) best = pd + 1; // the deletion candidate
      }
      if (k < d) {
        const pi = buf[rIns];
        if (pi >= 0 && pi - k <= m && pi > best) best = pi; // insertion wins only when strictly further
      }
      if (best === DEAD) {
        buf[w] = DEAD;
      } else {
        let cx = best;
        let cy = cx - k;
        while (cx < n && cy < m && a[cx] === b[cy]) {
          cx++;
          cy++;
        }
        buf[w] = cx;
      }
      w += 2;
      rDel += 2;
      rIns += 2;
    }
    if (endDiag >= -d && endDiag <= d && ((d - endDiag) & 1) === 0 && buf[base + endDiag + d] === n) {
      found = d;
      break;
    }
  }
  if (found < 0) return null;

  // Walk the winning path back from (n, m) at level `found`, replaying the
  // forward choice rule on the recorded frontiers.
  const kinds = [];
  const counts = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const last = kinds.length - 1;
    if (last >= 0 && kinds[last] === kind) counts[last] += count;
    else {
      kinds.push(kind);
      counts.push(count);
    }
  };
  let diag = n - m;
  for (let d = found; d >= 1; d--) {
    const frontier = buf[d * d + diag + d];
    const prevBase = (d - 1) * (d - 1);
    let canDel = false;
    let delX = 0;
    if (diag > -d) {
      const px = buf[prevBase + (diag - 1) + (d - 1)];
      if (px !== DEAD && px < n) {
        canDel = true;
        delX = px + 1;
      }
    }
    let canIns = false;
    let insX = 0;
    if (diag < d) {
      const px = buf[prevBase + (diag + 1) + (d - 1)];
      if (px !== DEAD && px - diag <= m) {
        canIns = true;
        insX = px;
      }
    }
    const byDeletion = canDel && (!canIns || delX >= insX);
    const startX = byDeletion ? delX : insX;
    pushRun(0, frontier - startX); // the diagonal run that followed the edit
    if (byDeletion) {
      pushRun(1, 1);
      diag -= 1;
    } else {
      pushRun(2, 1);
      diag += 1;
    }
  }
  pushRun(0, buf[0]); // the d = 0 diagonal run
  kinds.reverse();
  counts.reverse();
  return { kinds, counts };
}

/** makefun-diff 1.0.0's patch of input.old into input.new. */
export function run(input) {
  const intern = new Map();
  const parts = [];
  const a = scan(input.old, intern, parts);
  const b = scan(input.new, intern, parts);
  const n = a.length;
  const m = b.length;

  // Common prefix, then common suffix of what is left.
  let prefix = 0;
  const lim = n < m ? n : m;
  while (prefix < lim && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  const mid = middleRuns(
    a.subarray(prefix, n - suffix),
    b.subarray(prefix, m - suffix),
    n - suffix - prefix,
    m - suffix - prefix,
  );

  // Assemble the full run list: prefix keep, middle runs, suffix keep.
  const kinds = [];
  const counts = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const last = kinds.length - 1;
    if (last >= 0 && kinds[last] === kind) counts[last] += count;
    else {
      kinds.push(kind);
      counts.push(count);
    }
  };
  pushRun(0, prefix);
  for (let i = 0; i < mid.kinds.length; i++) pushRun(mid.kinds[i], mid.counts[i]);
  pushRun(0, suffix);

  // Change runs: stretches of deletions/insertions between kept lines.
  const chO = [];
  const chP = [];
  const chD = [];
  const chI = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < kinds.length; i++) {
    const kind = kinds[i];
    const count = counts[i];
    if (kind === 0) {
      o += count;
      p += count;
      continue;
    }
    const last = chO.length - 1;
    if (last < 0 || chO[last] + chD[last] !== o || chP[last] + chI[last] !== p) {
      chO.push(o);
      chP.push(p);
      chD.push(0);
      chI.push(0);
    }
    if (kind === 1) {
      chD[chD.length - 1] += count;
      o += count;
      deleted += count;
    } else {
      chI[chI.length - 1] += count;
      p += count;
      inserted += count;
    }
  }

  // Group change runs into hunks: runs at most 2 * CONTEXT kept lines apart share one.
  const hunkFirst = [];
  const hunkLast = [];
  for (let i = 0; i < chO.length; i++) {
    const g = hunkFirst.length - 1;
    if (g >= 0) {
      const prev = hunkLast[g];
      if (chO[i] - (chO[prev] + chD[prev]) <= 2 * CONTEXT) {
        hunkLast[g] = i;
        continue;
      }
    }
    hunkFirst.push(i);
    hunkLast.push(i);
  }

  const out = [
    `makefun-diff/1 old=${n} new=${m} hunks=${hunkFirst.length} deleted=${deleted} inserted=${inserted}\n`,
  ];
  for (let g = 0; g < hunkFirst.length; g++) {
    const first = hunkFirst[g];
    const last = hunkLast[g];
    const oldStart = Math.max(0, chO[first] - CONTEXT);
    const newStart = chP[first] - (chO[first] - oldStart);
    const after = Math.min(CONTEXT, n - (chO[last] + chD[last]));
    const oldEnd = chO[last] + chD[last] + after;
    const newEnd = chP[last] + chI[last] + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let c = first; c <= last; c++) {
      for (; at < chO[c]; at++) pushLine(out, '=', a[at], parts);
      for (let i = 0; i < chD[c]; i++) pushLine(out, '-', a[chO[c] + i], parts);
      for (let i = 0; i < chI[c]; i++) pushLine(out, '+', b[chP[c] + i], parts);
      at = chO[c] + chD[c];
    }
    for (; at < oldEnd; at++) pushLine(out, '=', a[at], parts);
  }
  return out.join('');
}

/** One patch line: its op and the line's text; a "%" line follows a line that had no newline. */
function pushLine(out, op, id, parts) {
  const piece = parts[id >> 1];
  if ((id & 1) === 0) out.push(op, piece, '\n');
  else out.push(op, piece, '\n%\n');
}
