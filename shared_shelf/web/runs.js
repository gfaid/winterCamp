// 테스트 화면의 실행 부분: 올린 파일을 브라우저 안에서 읽고, 모델을 돌리고, 결과를 기억한다.
//
// 서버로 보내는 것이 없다. 올린 파일과 결과는 이 탭의 메모리에만 있고 화면을 닫으면 사라진다.
// 계산과 판정은 engine.js에 있다.

import * as ort from "./vendor/ort.wasm.min.mjs";
import { Analyzer, BASES, decode, letterbox, score, summarize, withCounts } from "./engine.js";

export const IMAGES = [".jpg", ".jpeg", ".png", ".bmp", ".webp"];
export const VIDEOS = [".mp4", ".m4v", ".mov", ".webm"];
export const VERDICTS = ["맞음", "일부 틀림", "틀림"];
export const MAX_VIDEO_SECONDS = 600;  // 이보다 긴 영상은 앞부분만 분석한다
export const KEEP = 20;  // 기억해 둘 올린 파일 수. 넘으면 오래된 것부터 잊는다
const VIEW_SIDE = 1280;  // 화면에 그리는 사진의 긴 변
const MARKER_SIDE = 1920;  // 마커를 찾을 때의 긴 변

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
// 여러 스레드는 서버가 격리 헤더를 보낼 때만 쓸 수 있다. 내 컴퓨터의 서버는 보내고, GitHub Pages는 보내지 않는다.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let settings = null, detector = null;
const runs = [];  // 새 것이 앞
const models = new Map();  // 파일 이름 → { session, sha256 }
let queue = Promise.resolve();

const pad = n => String(n).padStart(2, "0");
const stamp = (d = new Date()) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
const once = (target, type) => new Promise((done, fail) => {
  target.addEventListener(type, done, { once: true });
  target.addEventListener("error", () => fail(new Error("파일을 읽을 수 없습니다.")), { once: true });
});
const find = id => { const run = runs.find(r => r.meta.id === id); if (!run) throw new Error("없는 기록입니다."); return run; };
function canvas(width, height) {
  const node = document.createElement("canvas");
  node.width = width; node.height = height;
  return node;
}

// ---------- 시작 ----------

export async function info() {
  if (!settings) {
    const response = await fetch(new URL("./settings.json", import.meta.url));
    if (!response.ok) throw new Error(`settings.json을 읽지 못했습니다(${response.status})`);
    settings = await response.json();
  }
  return {
    models: settings.models, labels: settings.labels, formats: [...IMAGES, ...VIDEOS], verdicts: VERDICTS,
    kinds: settings.kinds.map(k => ({ name: k.name, label: k.label, count: k.marker_ids.length })),
    defaults: { model: settings.model, confidence: settings.confidence, seconds: settings.timing.rent_seconds,
      basis: "auto", rate: settings.rate },
    shelf: settings.shelf, max_video_seconds: MAX_VIDEO_SECONDS, keep: KEEP,
  };
}

/** 화면에서 고른 값을 확인한다. 고르지 않은 값은 설정을 따른다. */
function options(chosen) {
  const number = (value, base) => value === undefined || value === "" ? base : Number(value);
  const result = {
    model: chosen.model || settings.model,
    confidence: number(chosen.confidence, settings.confidence),
    seconds: number(chosen.seconds, settings.timing.rent_seconds),
    basis: chosen.basis || "auto",
    rate: number(chosen.rate, settings.rate),
    counts: Object.fromEntries(settings.kinds.map(k => [k.label, number(chosen["count_" + k.label], k.marker_ids.length)])),
  };
  const counts = Object.values(result.counts);
  if ([result.confidence, result.seconds, result.rate, ...counts].some(v => !Number.isFinite(v))) throw new Error("숫자가 아닌 값이 있습니다.");
  if (!settings.models.includes(result.model)) throw new Error(`없는 모델입니다: ${result.model}`);
  if (!(result.confidence >= 0.05 && result.confidence <= 0.95 && result.seconds >= 1 && result.seconds <= 60
      && result.rate >= 0.5 && result.rate <= 15 && BASES.includes(result.basis)
      && counts.every(c => Number.isInteger(c) && c >= 0 && c <= 100))) throw new Error("고른 값이 허용 범위를 벗어났습니다.");
  return result;
}

// ---------- 모델과 마커 ----------

async function model(name, report) {
  if (!models.has(name)) {
    const response = await fetch(new URL("./model/" + name, import.meta.url));
    if (!response.ok) throw new Error(`모델을 내려받지 못했습니다: ${name} (${response.status})`);
    const total = Number(response.headers.get("Content-Length")) || 0, parts = [];
    let loaded = 0;
    for (const reader = response.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); loaded += value.length;
      report(total ? `모델을 내려받는 중 ${Math.round(100 * loaded / total)}%` : "모델을 내려받는 중");
    }
    const bytes = new Uint8Array(await new Blob(parts).arrayBuffer());
    report("모델을 준비하는 중");
    // 어느 모델로 낸 결과인지 남긴다. 다시 학습하면 파일 이름이 같아도 값이 달라진다.
    let sha256 = "";
    if (crypto.subtle) sha256 = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map(b => b.toString(16).padStart(2, "0")).join("");
    const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
    models.set(name, { session, sha256 });
  }
  return models.get(name);
}

/** 마커 번호 → 네 꼭짓점. 같은 번호가 여러 번 보이면 가장 크게 보이는 것을 쓴다. */
function readMarkers(source) {
  if (!detector) {
    const match = /^DICT_4X4_(\d+)$/.exec(settings.dictionary);
    if (!match) throw new Error(`테스트 화면은 4X4 마커 사전만 읽을 수 있습니다: ${settings.dictionary}`);
    const all = AR.DICTIONARIES.ARUCO_4X4_1000;  // OpenCV의 DICT_4X4_n은 이 목록의 앞 n개다
    AR.DICTIONARIES.SHELF = { nBits: all.nBits, tau: null, codeList: all.codeList.slice(0, Number(match[1])) };
    detector = new AR.Detector({ dictionaryName: "SHELF" });
  }
  const scale = Math.min(1, MARKER_SIDE / Math.max(source.width, source.height));
  let small = source;
  if (scale < 1) {
    small = canvas(Math.round(source.width * scale), Math.round(source.height * scale));
    small.getContext("2d").drawImage(source, 0, 0, small.width, small.height);
  }
  const pixels = small.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, small.width, small.height);
  const area = o => Math.abs(o.reduce((sum, p, i) => { const q = o[(i + 1) % o.length]; return sum + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
  const found = new Map();
  for (const marker of detector.detect(pixels)) {
    const outline = marker.corners.map(c => [c.x / scale, c.y / scale]);
    if (!found.has(marker.id) || area(outline) > area(found.get(marker.id))) found.set(marker.id, outline);
  }
  return found;
}

/** region 안을 모델에 넣어 원래 화면 좌표의 탐지를 돌려준다. */
async function detect(session, source, region, confidence) {
  const [x0, y0, x1, y1] = region, size = settings.input_size;
  if (x1 <= x0 || y1 <= y0) return [];
  const box = letterbox(x1 - x0, y1 - y0, size);
  const sheet = detect.sheet || (detect.sheet = canvas(size, size)), g = sheet.getContext("2d", { willReadFrequently: true });
  if (sheet.width !== size) sheet.width = sheet.height = size;
  g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, size, size);
  g.drawImage(source, x0, y0, x1 - x0, y1 - y0, box.left, box.top, box.width, box.height);
  const pixels = g.getImageData(0, 0, size, size).data, plane = size * size, input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    input[i] = pixels[4 * i] / 255; input[plane + i] = pixels[4 * i + 1] / 255; input[2 * plane + i] = pixels[4 * i + 2] / 255;
  }
  const output = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, size, size]) });
  const result = output[session.outputNames[0]];
  return decode(result.data, result.dims, settings.labels, confidence, settings.overlap, box, region);
}

// ---------- 올리기 ----------

export function create(file, chosen) {
  const dot = file.name.lastIndexOf("."), suffix = dot < 0 ? "" : file.name.slice(dot).toLowerCase();
  if (![...IMAGES, ...VIDEOS].includes(suffix)) throw new Error(`받을 수 없는 형식입니다: ${suffix || "확장자 없음"}`);
  if (!file.size) throw new Error("파일이 비었습니다.");
  const chosenOptions = options(chosen);
  const run = {
    file, url: URL.createObjectURL(file), records: [], latest: null, cancelled: false, viewing: Promise.resolve(), wanted: -1,
    meta: {
      id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`, name: file.name.slice(0, 120),
      kind: IMAGES.includes(suffix) ? "image" : "video", bytes: file.size, uploaded: stamp(),
      options: chosenOptions, labels: settings.labels,
      kinds: withCounts(settings, chosenOptions.counts).map(k => ({ name: k.name, label: k.label, count: k.count })),
      status: "queued", frames: 0, events: [],
    },
  };
  runs.unshift(run);
  // 끝난 것 중 오래된 것부터 잊는다.
  const old = runs.filter(r => ["done", "failed"].includes(r.meta.status));
  for (const dropped of old.slice(KEEP)) { URL.revokeObjectURL(dropped.url); runs.splice(runs.indexOf(dropped), 1); }
  queue = queue.then(() => work(run));
  return { id: run.meta.id };
}

async function work(run) {
  const started = performance.now(), meta = run.meta;
  try {
    meta.status = "running";
    await analyze(run);
    meta.status = "done";
  } catch (error) {  // 한 파일의 실패로 다음 파일까지 멈추지 않게 한다
    console.error(error);
    meta.status = "failed"; meta.error = error.message || String(error);
  }
  delete meta.loading;
  meta.took = Math.round((performance.now() - started) / 10) / 100;
}

async function analyze(run) {
  const meta = run.meta, chosen = meta.options, video = meta.kind === "video";
  const { session, sha256 } = await model(chosen.model, text => { meta.loading = text; });
  delete meta.loading;
  meta.model = { file: chosen.model, sha256 };
  const analyzer = new Analyzer(settings, chosen, video);
  for await (const [time, picture] of (video ? frames(run) : still(run))) {
    meta.size = meta.size || [picture.width, picture.height];
    const record = { n: run.records.length, ...await analyzer.step(picture.width, picture.height, readMarkers(picture),
      region => detect(session, picture, region, chosen.confidence), time) };
    run.latest = { n: record.n, picture: shrink(picture) };
    run.records.push(record);
    meta.frames = run.records.length;
    meta.events.push(...record.events);
    if (run.cancelled) { meta.stopped = "테스터가 분석을 멈췄습니다."; break; }
    await new Promise(next => setTimeout(next));  // 화면이 그릴 틈을 준다
  }
  if (!run.records.length) throw new Error("읽을 수 있는 프레임이 없습니다. 다른 형식으로 저장해 올려 주세요.");
  meta.basis = analyzer.basis;
  meta.summary = summarize(run.records, meta.kinds.map(k => k.name));
  if (video) meta.stock = analyzer.stock();
}

async function* still(run) {
  let bitmap;
  try { bitmap = await createImageBitmap(run.file); } catch (error) { throw new Error("사진을 읽을 수 없습니다."); }
  const picture = canvas(bitmap.width, bitmap.height);
  picture.getContext("2d", { willReadFrequently: true }).drawImage(bitmap, 0, 0);
  yield [0, picture];
}

async function player(run) {
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.preload = "auto"; video.src = run.url;
  try { if (video.readyState < 2) await once(video, "loadeddata"); }
  catch (error) { throw new Error("영상을 열 수 없습니다. mp4(H.264)로 저장해 올려 주세요."); }
  return video;
}
async function seek(video, time) {
  if (Math.abs(video.currentTime - time) < 1e-4) return;
  const done = once(video, "seeked");
  video.currentTime = time;
  await done;
}

/** 영상 속 시간과 그때의 화면을 1초에 rate장씩 내놓는다. */
async function* frames(run) {
  const video = await player(run), meta = run.meta, rate = meta.options.rate;
  if (!Number.isFinite(video.duration) || !video.videoWidth) throw new Error("영상의 길이나 크기를 알 수 없습니다. mp4(H.264)로 저장해 올려 주세요.");
  const end = Math.min(video.duration, MAX_VIDEO_SECONDS);
  if (video.duration > MAX_VIDEO_SECONDS) meta.stopped = `앞의 ${MAX_VIDEO_SECONDS / 60}분만 분석했습니다.`;
  meta.expected_frames = Math.max(1, Math.ceil(end * rate));
  const picture = canvas(video.videoWidth, video.videoHeight), g = picture.getContext("2d", { willReadFrequently: true });
  try {
    for (let n = 0; n / rate < end - 1e-3; n++) {
      await seek(video, n / rate);
      g.drawImage(video, 0, 0);
      yield [n / rate, picture];
    }
  } finally { video.removeAttribute("src"); video.load(); }
}

function shrink(source) {
  const scale = Math.min(1, VIEW_SIDE / Math.max(source.width, source.height));
  const picture = canvas(Math.round(source.width * scale), Math.round(source.height * scale));
  picture.getContext("2d").drawImage(source, 0, 0, picture.width, picture.height);
  return picture;
}

// ---------- 보기 ----------

export function list() {
  return runs.map(({ meta }) => ({ id: meta.id, name: meta.name, kind: meta.kind, uploaded: meta.uploaded, status: meta.status,
    frames: meta.frames, feedback: meta.feedback, events: meta.events.filter(e => !e.initial).length }));
}

/** 진행 상태. 수량 기록은 화면이 이미 받은 since번째 뒤부터만 준다. */
export function state(id, since = 0) {
  const run = find(id);
  return { ...run.meta, events: [...run.meta.events], latest: run.records[run.records.length - 1] || null,
    series: run.records.slice(since).map(r => ({ n: r.n, time: r.time, usable: r.usable, counts: r.counts })) };
}

export function frame(id, number) {
  const record = find(id).records[number];
  if (!record) throw new Error("없는 프레임입니다.");
  return record;
}

/** number번째로 분석한 프레임의 사진(canvas). 그 사이에 다른 프레임을 요청했으면 null. */
export function picture(id, number) {
  const run = find(id);
  if (run.latest && run.latest.n === number) return Promise.resolve(run.latest.picture);
  if (!run.records[number]) return Promise.reject(new Error("없는 프레임입니다."));
  run.wanted = number;
  // 영상 하나를 한 번에 한 곳으로만 옮길 수 있으므로 차례로 처리하고, 밀린 요청은 건너뛴다.
  const result = run.viewing.then(async () => {
    if (run.wanted !== number) return null;
    if (!run.viewer) run.viewer = await player(run);
    await seek(run.viewer, run.records[number].time);
    return shrink(run.viewer.videoWidth ? sized(run.viewer) : run.viewer);
  });
  run.viewing = result.catch(() => null);
  return result;
}
// drawImage가 영상의 원래 크기를 쓰도록 크기를 알려 준다.
function sized(video) { video.width = video.videoWidth; video.height = video.videoHeight; return video; }

export function cancel(id) { find(id).cancelled = true; }

/** 테스터가 본 결과. 이 탭에만 남는다. */
export function feedback(id, body) {
  const run = find(id), meta = run.meta;
  if (meta.status !== "done") throw new Error("분석이 끝난 뒤에 남길 수 있습니다.");
  if (body.verdict != null && !VERDICTS.includes(body.verdict)) throw new Error("결과가 맞았는지 다시 골라 주세요.");
  const names = new Set(meta.kinds.map(k => k.name)), expected = {};
  for (const [name, value] of Object.entries(body.expected || {})) {
    if (names.has(name) && Number.isInteger(value) && value >= 0 && value <= 100) expected[name] = value;
  }
  if (!Object.keys(expected).length && !body.verdict) throw new Error("결과가 맞았는지 고르거나 실제 수량을 적어 주세요.");
  meta.feedback = { verdict: body.verdict || null, expected, accuracy: score(run.records, expected),
    memo: String(body.memo || "").slice(0, 1000), saved: stamp() };
  return meta.feedback;
}

/** 결과를 파일로 내려받을 수 있게 묶는다. 올린 원본은 들어가지 않는다. */
export function exported(id) {
  const run = find(id);
  return new Blob([JSON.stringify({ run: run.meta, frames: run.records }, null, 1)], { type: "application/json" });
}
