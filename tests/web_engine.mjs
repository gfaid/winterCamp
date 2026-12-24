// tests/test_web.py가 부른다. 표준 입력의 문제를 engine.js로 풀어 표준 출력에 답을 쓴다.
import { readFileSync } from "node:fs";
import { Judge, KindAssigner, decode, letterbox, locate, perspective, project, shelfRegion } from "../shared_shelf/web/engine.js";

const task = JSON.parse(readFileSync(0, "utf-8"));
const answer = {};

answer.scenarios = task.scenarios.map(({ timing, kinds, frames }) => {
  const judge = new Judge(timing, kinds.flatMap(([, ids]) => ids)), assigner = new KindAssigner(kinds);
  return frames.map(({ time, sightings }) => {
    let positions = null, extra = [];
    if (sightings) {
      const seen = sightings.map(([kind, position]) => ({ kind, position }));
      const [matched, left] = assigner.assign(seen, judge.tracks());
      positions = new Map([...matched].map(([id, index]) => [id, seen[index].position]));
      extra = left;
    }
    const events = judge.update(time, positions);
    assigner.record(events);
    return {
      events: events.map(e => [e.type, e.id, e.at, e.position, e.estimated]), extra,
      tracks: [...judge.tracks()].map(([id, t]) => [id, t.status, t.position, t.waiting]),
      pending: [...judge.pending()].map(([id, [type, elapsed, needed]]) => [id, type, elapsed, needed]),
    };
  });
});

answer.shelves = task.shelves.map(({ shelf, corners, points, size }) => {
  const toShelf = perspective(corners, [[0, 0], [1, 0], [0, 1], [1, 1]]);
  return { places: points.map(([x, y]) => locate(shelf, ...project(toShelf, x, y))), region: shelfRegion(toShelf, ...size) };
});

answer.decoded = task.outputs.map(({ data, dims, labels, confidence, overlap, region, size }) =>
  decode(data, dims, labels, confidence, overlap, letterbox(region[2] - region[0], region[3] - region[1], size), region)
    .map(d => [d.label, d.score, d.box]));

process.stdout.write(JSON.stringify(answer));
