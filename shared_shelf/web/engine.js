// 테스트 화면의 인식 계산과 판정. 브라우저 기능을 쓰지 않는 순수 계산이다.
//
// shared_shelf의 judge.py, assign.py, recognition.py, shape.py를 그대로 옮긴 것이다.
// 그쪽을 고치면 여기도 같이 고친다. tests/test_web.py가 두 구현의 결과를 비교한다.
// 시각은 호출하는 쪽이 넘긴다(영상 속 시간, 초).

const EPSILON = 1e-6;
export const EVENT = { RENTED: "대여", RETURNED: "반납", MOVED: "이동", REGISTERED: "최초 확인" };
export const STATUS = { UNKNOWN: "미확인", STORED: "보관", RENTED: "대여" };
export const BASES = ["auto", "shelf", "frame"];  // 자동, 선반 모서리 마커 기준, 화면 전체
const NO_PLACE = [1, 1];  // 화면 전체 기준에서는 모든 물품을 같은 자리로 보고 수량만 센다
// 모서리 마커 사각형보다 넓게 자르는 비율. 맨 위층 물품은 사각형 위에 서 있다.
const SIDE = 0.08, TOP = 0.45, BOTTOM = 0.05;

const same = (a, b) => !!a && !!b && a[0] === b[0] && a[1] === b[1];
const round = (value, digits) => { const k = 10 ** digits; return Math.round(value * k) / k; };

// ---------- 판정 (judge.py) ----------

const item = (status = STATUS.UNKNOWN, position = null) => ({
  status, position, missing: null, appeared: null, lastSeen: 0, candidate: null, candidateMark: null });

export class Judge {
  constructor(timing, ids) {
    this.timing = timing;
    this.items = new Map(ids.map(id => [id, item()]));
    this.observed = 0;  // 판정할 수 있었던 시간의 합
    this.lastValid = null;
    this.previousValid = false;
  }

  /** positions(번호 → [층, 칸])가 null이면 판정할 수 없는 프레임이다. 대기 시간도 흐르지 않는다. */
  update(now, positions) {
    if (positions === null) { this.previousValid = false; return []; }
    const gap = this.lastValid === null ? null : now - this.lastValid;
    const continuous = gap !== null && gap >= 0 && gap <= this.timing.max_frame_gap_seconds;
    if (continuous && this.previousValid) this.observed += gap;
    this.lastValid = now;
    this.previousValid = true;

    const mark = { at: now, observed: this.observed, estimated: !continuous };
    const events = [];
    for (const [id, it] of [...this.items]) {
      const seen = positions.get(id) || null;
      const event = it.status === STATUS.STORED ? this._stored(id, it, seen, mark) : this._absent(id, it, seen, mark);
      if (event) events.push(event);
    }
    return events;
  }

  tracks() {
    return new Map([...this.items].map(([id, it]) =>
      [id, { status: it.status, position: it.position, waiting: !!(it.appeared || it.candidateMark) }]));
  }

  /** 판정 대기 중인 물품: 번호 → [판정될 내용, 지난 시간, 기준 시간]. 화면 표시용이다. */
  pending() {
    const timing = this.timing, result = new Map();
    for (const [id, it] of this.items) {
      let kind, mark, needed;
      if (it.missing) [kind, mark, needed] = [EVENT.RENTED, it.missing, timing.rent_seconds];
      else if (it.appeared) [kind, mark, needed] = [
        it.status === STATUS.RENTED ? EVENT.RETURNED : EVENT.REGISTERED, it.appeared, timing.return_seconds];
      else if (it.candidateMark) [kind, mark, needed] = [EVENT.MOVED, it.candidateMark, timing.move_confirm_seconds];
      else continue;
      result.set(id, [kind, this.observed - mark.observed, needed]);
    }
    return result;
  }

  _elapsed(since, seconds) { return this.observed - since.observed >= seconds - EPSILON; }

  _stored(id, it, seen, mark) {
    if (!seen) {
      it.candidate = it.candidateMark = null;
      it.missing = it.missing || mark;
      return this._elapsed(it.missing, this.timing.rent_seconds) ? this._rent(id, it) : null;
    }
    it.missing = null;
    if (same(seen, it.position)) { it.candidate = it.candidateMark = null; return null; }
    if (!same(seen, it.candidate)) { it.candidate = seen; it.candidateMark = mark; }
    if (this._elapsed(it.candidateMark, this.timing.move_confirm_seconds)) {
      const started = it.candidateMark;
      it.position = seen;
      it.candidate = it.candidateMark = null;
      return { type: EVENT.MOVED, id, at: started.at, position: seen, estimated: started.estimated };
    }
    return null;
  }

  /** 대여 중이거나 아직 상태를 모르는 물품. */
  _absent(id, it, seen, mark) {
    if (!seen) {
      if (it.appeared && this.observed - it.lastSeen > this.timing.return_miss_tolerance_seconds + EPSILON) it.appeared = null;
      if (it.status === STATUS.UNKNOWN) {
        it.missing = it.missing || mark;
        if (this._elapsed(it.missing, this.timing.rent_seconds)) return this._rent(id, it);
      }
      return null;
    }
    it.missing = null;
    it.lastSeen = this.observed;
    it.appeared = it.appeared || mark;
    if (!this._elapsed(it.appeared, this.timing.return_seconds)) return null;
    const started = it.appeared, known = it.status === STATUS.RENTED;
    this.items.set(id, item(STATUS.STORED, seen));
    return { type: known ? EVENT.RETURNED : EVENT.REGISTERED, id, at: started.at, position: seen, estimated: started.estimated };
  }

  _rent(id, it) {
    const started = it.missing;
    // 상태를 모르던 물품은 언제 나갔는지 알 수 없다.
    const estimated = started.estimated || it.status === STATUS.UNKNOWN;
    this.items.set(id, item(STATUS.RENTED));
    return { type: EVENT.RENTED, id, at: started.at, position: null, estimated };
  }
}

// ---------- 번호 배정 (assign.py) ----------
// 형태로는 같은 종류끼리 구분할 수 없으므로, 번호는 개체가 아니라 수량을 세는 자리다.

export class KindAssigner {
  /** kinds: [[종류 이름, [번호...]], ...] */
  constructor(kinds) {
    this.kinds = kinds;
    this.rented = [];  // 대여 중인 번호. 먼저 나간 순서
    this.last = new Map();  // 번호마다 마지막으로 배정한 위치
  }

  /** [번호 → sightings의 순번, 보유 수량보다 많아 배정하지 못한 순번]을 돌려준다. */
  assign(sightings, tracks) {
    const result = new Map(), extra = [];
    for (const [kind, ids] of this.kinds) {
      const seen = sightings.map((s, i) => i).filter(i => sightings[i].kind === kind)
        .sort((a, b) => sightings[a].position[0] - sightings[b].position[0]
          || sightings[a].position[1] - sightings[b].position[1] || a - b);
      const [matched, left] = this._kind(ids, new Map(seen.map(i => [i, sightings[i].position])), tracks);
      for (const [id, index] of matched) result.set(id, index);
      extra.push(...left);
    }
    for (const [id, index] of result) this.last.set(id, sightings[index].position);
    return [result, extra];
  }

  /** 대여와 반납의 순서를 기억한다. */
  record(events) {
    for (const event of events) {
      const at = this.rented.indexOf(event.id);
      if (at >= 0) this.rented.splice(at, 1);
      if (event.type === EVENT.RENTED) this.rented.push(event.id);
    }
  }

  _kind(ids, seen, tracks) {
    const result = new Map();
    const take = (id, index) => { result.set(id, index); seen.delete(index); };
    const exact = places => {
      for (const [id, place] of places) {
        const found = [...seen].find(([, p]) => same(p, place));
        if (!result.has(id) && found) take(id, found[0]);
      }
    };
    const nearest = places => {
      const pairs = [];
      for (const [id, place] of places) {
        if (result.has(id)) continue;
        for (const [i, p] of seen) pairs.push([Math.abs(place[0] - p[0]), Math.abs(place[1] - p[1]), id, i]);
      }
      pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2] || a[3] - b[3]);
      for (const [, , id, index] of pairs) if (!result.has(id) && seen.has(index)) take(id, index);
    };
    const stored = ids.filter(m => tracks.get(m).status === STATUS.STORED).map(m => [m, tracks.get(m).position]);
    const waiting = ids.filter(m => tracks.get(m).waiting && this.last.has(m)).map(m => [m, this.last.get(m)]);
    // 1. 제자리에 그대로 있는 것  2. 이동·반납을 확인하는 중인 것(중간에 번호가 바뀌면 안 된다)
    exact(stored);
    exact(waiting);
    nearest(waiting);
    // 3. 있던 자리에서 사라진 것이 옮겨졌다고 본다. 어느 쪽이든 수량은 같다.
    nearest(stored);
    // 4. 아직 확인하지 못한 것  5. 먼저 나간 것부터 돌아왔다고 본다.
    const rest = ids.filter(m => tracks.get(m).status === STATUS.UNKNOWN)
      .concat(this.rented.filter(m => ids.includes(m) && tracks.get(m).status === STATUS.RENTED));
    for (const id of rest) if (seen.size && !result.has(id)) take(id, seen.keys().next().value);
    return [result, [...seen.keys()]];
  }
}

// ---------- 선반 좌표 (recognition.py, shape.py) ----------

/** 네 점(source)을 네 점(target)으로 보내는 3×3 투영 행렬. 행 순서로 9개 값. */
export function perspective(source, target) {
  const rows = [];
  source.forEach(([x, y], i) => {
    const [u, v] = target[i];
    rows.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  });
  for (let c = 0; c < 8; c++) {  // 가우스 소거
    let best = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(rows[r][c]) > Math.abs(rows[best][c])) best = r;
    [rows[c], rows[best]] = [rows[best], rows[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const k = rows[r][c] / rows[c][c];
      for (let j = c; j < 9; j++) rows[r][j] -= k * rows[c][j];
    }
  }
  return [...rows.map((row, i) => row[8] / row[i]), 1];
}
export function project(m, x, y) {
  const w = m[6] * x + m[7] * y + m[8];
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w];
}
export function inverse(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const out = [e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f,
    d * h - e * g, b * g - a * h, a * e - b * d];
  const det = a * out[0] + b * out[3] + c * out[6];
  return out.map(v => v / det);
}
const center = outline => [outline.reduce((s, p) => s + p[0], 0) / outline.length,
  outline.reduce((s, p) => s + p[1], 0) / outline.length];

/** 모서리 마커 사각형을 (0,0)~(1,1)로 편 좌표를 [층, 칸]으로 바꾼다. 선반 밖이면 null.
 *  v=0은 맨 위 판, v=1은 맨 아래 판이다. 맨 위층 물품은 v가 0보다 작다. */
export function locate(shelf, u, v) {
  const { floors, slots, edge_tolerance: tolerance } = shelf;
  if (!(u >= -tolerance && u <= 1 + tolerance) || v > 1 + tolerance) return null;
  const slot = Math.min(Math.max(Math.floor(u * slots) + 1, 1), slots);
  if (v < 0 || floors === 1) return [floors, slot];
  return [Math.max(floors - 1 - Math.floor(v * (floors - 1)), 1), slot];
}

/** 선반과 맨 위층 물품이 들어오는 화면 영역 [왼쪽, 위, 오른쪽, 아래]. */
export function shelfRegion(toShelf, width, height) {
  const back = inverse(toShelf);
  const points = [[-SIDE, -TOP], [1 + SIDE, -TOP], [-SIDE, 1 + BOTTOM], [1 + SIDE, 1 + BOTTOM]].map(([u, v]) => project(back, u, v));
  const xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  return [Math.max(Math.floor(Math.min(...xs)), 0), Math.max(Math.floor(Math.min(...ys)), 0),
    Math.min(Math.ceil(Math.max(...xs)), width), Math.min(Math.ceil(Math.max(...ys)), height)];
}

// ---------- 모델 출력 (shape.py의 OnnxDetector) ----------

/** 모델에 넣을 때의 축소 비율과 여백. 긴 변을 size에 맞추고 가운데에 둔다. */
export function letterbox(width, height, size) {
  const scale = size / Math.max(width, height);
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
  return { scale, width: w, height: h, left: Math.floor((size - w) / 2), top: Math.floor((size - h) / 2) };
}

/** YOLO(v8 이후) 출력 (1, 4 + 클래스 수, 후보 수)을 원래 화면 좌표의 상자로 바꾼다. NMS도 여기서 한다. */
export function decode(data, dims, labels, confidence, overlap, box, region) {
  if (dims.length !== 3 || dims[1] !== 4 + labels.length) {
    throw new Error(`모델 출력 (${dims.join(", ")})이 클래스 ${labels.length}개와 맞지 않습니다. 설정의 [shape] labels를 확인하세요`);
  }
  const count = dims[2], found = [];
  for (let i = 0; i < count; i++) {
    let best = 0, score = -Infinity;
    for (let c = 0; c < labels.length; c++) {
      const value = data[(4 + c) * count + i];
      if (value > score) { score = value; best = c; }
    }
    if (score < confidence) continue;
    const w = data[2 * count + i], h = data[3 * count + i];
    found.push({ label: labels[best], score, x: data[i] - w / 2, y: data[count + i] - h / 2, w, h });
  }
  // 물품 하나가 두 종류로 잡히지 않도록 종류와 상관없이 겹침을 없앤다.
  found.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const one of found) {
    const clash = kept.some(other => {
      const iw = Math.min(one.x + one.w, other.x + other.w) - Math.max(one.x, other.x);
      const ih = Math.min(one.y + one.h, other.y + other.h) - Math.max(one.y, other.y);
      const inter = Math.max(iw, 0) * Math.max(ih, 0);
      return inter / (one.w * one.h + other.w * other.h - inter) > overlap;
    });
    if (!clash) kept.push(one);
  }
  const ox = region[0] - box.left / box.scale, oy = region[1] - box.top / box.scale;
  return kept.map(k => ({ label: k.label, score: k.score,
    box: [k.x / box.scale + ox, k.y / box.scale + oy, (k.x + k.w) / box.scale + ox, (k.y + k.h) / box.scale + oy] }));
}

// ---------- 분석 (올린 사진과 영상을 프레임마다 인식하고 판정한다) ----------

/** 종류별 총 수량을 바꾼 종류 목록. 설정을 읽을 때와 같은 방법으로 수량을 세는 번호를 채운다. */
export function withCounts(settings, counts) {
  return settings.kinds.map(kind => {
    const count = counts[kind.label] ?? kind.marker_ids.length;
    const first = 1000 + 100 * settings.labels.indexOf(kind.label);
    const ids = kind.marker_ids.slice(0, count);
    for (let id = first; ids.length < count; id++) ids.push(id);
    return { ...kind, marker_ids: ids, count };
  });
}

export class Analyzer {
  /** options: { confidence, seconds, basis, counts }. judging이 false면(사진) 판정하지 않는다. */
  constructor(settings, options, judging) {
    this.settings = settings;
    this.kinds = withCounts(settings, options.counts || {});
    this.names = new Map(this.kinds.map(k => [k.label, k.name]));
    this.kindOf = new Map(this.kinds.flatMap(k => k.marker_ids.map(m => [m, k.name])));
    this.judging = judging;
    this.judge = new Judge({ ...settings.timing, rent_seconds: options.seconds, return_seconds: options.seconds },
      this.kinds.flatMap(k => k.marker_ids));
    this.assigner = new KindAssigner(this.kinds.map(k => [k.name, k.marker_ids]));
    this.basis = options.basis === "auto" ? null : options.basis;
  }

  /** markers: Map(마커 번호 → 네 꼭짓점). detect(region)은 그 영역의 탐지 [{label, score, box}]를 돌려준다. */
  async step(width, height, markers, detect, time) {
    const corners = this.settings.corners;
    const missing = corners.filter(c => !markers.has(c));
    // 첫 프레임에 모서리 마커가 모두 보이면 선반 기준으로 정한다.
    if (this.basis === null) this.basis = missing.length ? "frame" : "shelf";
    let toShelf = null, region = [0, 0, width, height];
    const usable = !(this.basis === "shelf" && missing.length);
    if (this.basis === "shelf" && usable) {
      toShelf = perspective(corners.map(c => center(markers.get(c))), [[0, 0], [1, 0], [0, 1], [1, 1]]);
      region = shelfRegion(toShelf, width, height);
    }

    const items = [], sightings = [], places = [];
    const detections = [...await detect(region)].sort((a, b) =>
      a.box[0] - b.box[0] || a.box[1] - b.box[1] || a.box[2] - b.box[2] || a.box[3] - b.box[3]);
    for (const found of detections) {
      const name = this.names.get(found.label);
      let position = null;
      if (usable && name) {
        const [x0, y0, x1, y1] = found.box;
        position = toShelf ? locate(this.settings.shelf, ...project(toShelf, (x0 + x1) / 2, (y0 + y1) / 2)) : NO_PLACE;
      }
      if (position) { sightings.push({ kind: name, position }); places.push(items.length); }
      items.push({
        label: found.label, name: name || found.label, score: round(found.score, 3),
        box: found.box.map((v, i) => round(Math.min(Math.max(v / (i % 2 ? height : width), 0), 1), 5)),
        position: position && toShelf ? position : null,
        state: position ? "seen" : "outside",
      });
    }

    let events = [];
    if (this.judging) {
      let positions = null;
      if (usable) {
        const [matched, extra] = this.assigner.assign(sightings, this.judge.tracks());
        positions = new Map([...matched].map(([id, index]) => [id, sightings[index].position]));
        // 보유 수량보다 많이 보인 물품은 판정에 쓰지 않는다
        for (const index of extra) items[places[index]].state = "extra";
      }
      const unknown = new Set([...this.judge.tracks()].filter(([, t]) => t.status === STATUS.UNKNOWN).map(([id]) => id));
      const fresh = this.judge.update(time, positions);
      this.assigner.record(fresh);
      events = fresh.map(e => ({
        type: e.type, name: this.kindOf.get(e.id), time: round(e.at, 3), decided: round(time, 3), estimated: e.estimated,
        // 한 번도 확인하지 못한 물품을 대여 중으로 본 것. 영상 속에서 일어난 대여가 아니다.
        initial: e.type === EVENT.RENTED && unknown.has(e.id),
        position: e.position && toShelf ? e.position : null,
      }));
    }

    const counts = {};
    for (const one of items) if (one.state !== "outside") counts[one.name] = (counts[one.name] || 0) + 1;
    const record = { time: round(time, 3), usable, basis: this.basis,
      missing_corners: this.basis === "shelf" ? missing : [], items, counts, events };
    if (toShelf) record.region = [region[0] / width, region[1] / height, region[2] / width, region[3] / height];
    if (this.judging) {
      record.stock = this.stock();
      record.pending = [...this.judge.pending()].sort((a, b) => a[0] - b[0]).map(([id, [type, elapsed, needed]]) =>
        ({ name: this.kindOf.get(id), type, elapsed: round(elapsed, 2), needed }));
    }
    return record;
  }

  /** 종류마다 보관, 대여, 미확인 수량. */
  stock() {
    const result = {};
    for (const name of this.names.values()) result[name] = { [STATUS.UNKNOWN]: 0, [STATUS.STORED]: 0, [STATUS.RENTED]: 0 };
    for (const [id, track] of this.judge.tracks()) result[this.kindOf.get(id)][track.status] += 1;
    return result;
  }
}

/** 인식이 얼마나 안정적인지 종류마다 정리한다. 정답과 비교한 정확도가 아니다. */
export function summarize(records, names) {
  const usable = records.filter(r => r.usable), kinds = {};
  for (const name of names) {
    const counts = new Map();
    for (const r of usable) { const n = r.counts[name] || 0; counts.set(n, (counts.get(n) || 0) + 1); }
    const scores = usable.flatMap(r => r.items.filter(i => i.name === name && i.state !== "outside").map(i => i.score));
    let usual = 0, frames = 0;
    for (const [n, times] of counts) if (times > frames) [usual, frames] = [n, times];
    kinds[name] = {
      usual,  // 가장 자주 나온 수량
      steady: usable.length ? round(frames / usable.length, 3) : null,  // 그 수량이 나온 프레임의 비율
      least: counts.size ? Math.min(...counts.keys()) : 0, most: counts.size ? Math.max(...counts.keys()) : 0,
      score: scores.length ? round(scores.reduce((a, b) => a + b, 0) / scores.length, 3) : null,
    };
  }
  return { frames: records.length, usable: usable.length, kinds };
}

/** 테스터가 적은 실제 수량과 프레임마다 센 수량을 비교한다.
 *  영상 내내 수량이 같다고 보므로, 물품을 넣고 빼는 영상에서는 낮게 나온다.
 *  올린 파일 하나에서의 값이고, 실제 선반의 정확도(N1-01)가 아니다. */
export function score(records, expected) {
  const usable = records.filter(r => r.usable), wanted = Object.entries(expected);
  if (!usable.length || !wanted.length) return null;
  const kinds = {};
  for (const [name, count] of wanted) {
    const found = usable.map(r => r.counts[name] || 0);
    const mean = pick => found.reduce((sum, n) => sum + pick(n), 0) / found.length;
    kinds[name] = {
      expected: count,
      match: round(mean(n => n === count ? 1 : 0), 3),  // 수량이 같은 프레임의 비율
      missed: round(mean(n => Math.max(count - n, 0)), 2),  // 프레임당 놓친 개수
      extra: round(mean(n => Math.max(n - count, 0)), 2),  // 프레임당 더 센 개수
    };
  }
  const whole = usable.filter(r => wanted.every(([name, count]) => (r.counts[name] || 0) === count)).length;
  return { frames: usable.length, all: round(whole / usable.length, 3), kinds };
}
