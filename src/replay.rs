//! 把 AI 的一局导出成自包含 HTML 回放（双击即可在浏览器里看）。
use crate::engine::{cell, Board};
use std::fmt::Write as _;

/// frames: 扁平存每一帧的 16 个 rank；scores 与 frames 一一对应。
pub fn write_html(
    path: &str,
    frames: &[u8],
    scores: &[u32],
    depth: u8,
    seed: u64,
    final_tile: u32,
) -> std::io::Result<()> {
    let mut data = String::with_capacity(frames.len() * 3 + 64);
    data.push('[');
    for i in 0..frames.len() {
        if i % 16 == 0 {
            if i > 0 {
                data.push(',');
            }
            data.push('[');
        } else {
            data.push(',');
        }
        let _ = write!(data, "{}", frames[i]);
        if i % 16 == 15 {
            data.push(']');
        }
    }
    data.push(']');

    let mut score_arr = String::with_capacity(scores.len() * 6 + 32);
    score_arr.push('[');
    for (i, s) in scores.iter().enumerate() {
        if i > 0 {
            score_arr.push(',');
        }
        let _ = write!(score_arr, "{}", s);
    }
    score_arr.push(']');

    let html = format!(
        r#"<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>2048 AI 回放 · depth {depth}</title>
<style>
  :root {{
    --bg: #faf8ef; --board: #bbada0; --cell: #cdc1b4; --text: #776e65;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; min-height: 100vh; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 18px; padding: 24px;
  }}
  h1 {{ font-size: 22px; margin: 0; letter-spacing: .04em; }}
  .info {{ display: flex; gap: 28px; font-variant-numeric: tabular-nums; font-size: 15px; }}
  .info b {{ font-size: 18px; }}
  #board {{
    background: var(--board); border-radius: 10px; padding: 10px;
    display: grid; grid-template-columns: repeat(4, 92px); grid-auto-rows: 92px; gap: 10px;
    box-shadow: 0 10px 30px rgba(0,0,0,.12);
  }}
  .cell {{
    border-radius: 6px; background: var(--cell); display: flex; align-items: center;
    justify-content: center; font-weight: 800; font-size: 34px; color: #776e65;
    transition: background .08s linear, color .08s linear, font-size .08s linear;
    will-change: transform;
  }}
  .cell span {{ display: block; }}
  .pop {{ animation: pop .16s ease-out; }}
  @keyframes pop {{ from {{ transform: scale(.55); }} to {{ transform: scale(1); }} }}
  .merge {{ animation: merge .18s ease-out; }}
  @keyframes merge {{ 0% {{ transform: scale(1); }} 45% {{ transform: scale(1.14); }} 100% {{ transform: scale(1); }} }}
  .bar {{ display: flex; gap: 10px; }}
  button {{
    border: 0; border-radius: 8px; padding: 9px 16px; font-size: 14px; cursor: pointer;
    background: #8f7a66; color: #f9f6f2; font-weight: 600;
  }}
  button.ghost {{ background: #e6ded3; color: #776e65; }}
  .hint {{ font-size: 12px; opacity: .6; }}
</style>
</head>
<body>
  <h1>2048 AI 回放</h1>
  <div class="info">
    <div>步数 <b id="step">0</b></div>
    <div>得分 <b id="score">0</b></div>
    <div>最大块 <b id="maxtile">0</b></div>
  </div>
  <div id="board"></div>
  <div class="bar">
    <button id="play">暂停</button>
    <button id="slow" class="ghost">慢一点</button>
    <button id="fast" class="ghost">快一点</button>
    <button id="restart" class="ghost">重播</button>
  </div>
  <div class="hint">AI 搜索深度 {depth} · 随机种子 {seed} · 最终最大块 {final_tile}</div>
<script>
const FRAMES = {data};
const SCORES = {score_arr};
const TOTAL = FRAMES.length;
const boardEl = document.getElementById('board');
const cells = [];
for (let i = 0; i < 16; i++) {{
  const d = document.createElement('div');
  d.className = 'cell';
  d.innerHTML = '<span></span>';
  boardEl.appendChild(d);
  cells.push(d);
}}
const styleFor = (v) => {{
  if (v === 0) return ['#cdc1b4', '#776e65', '34px'];
  const colors = {{
    2: ['#eee4da', '#776e65'], 4: ['#ede0c8', '#776e65'],
    8: ['#f2b179', '#f9f6f2'], 16: ['#f59563', '#f9f6f2'],
    32: ['#f67c5f', '#f9f6f2'], 64: ['#f65e3b', '#f9f6f2'],
    128: ['#edcf72', '#f9f6f2'], 256: ['#edcc61', '#f9f6f2'],
    512: ['#edc850', '#f9f6f2'], 1024: ['#edc53f', '#f9f6f2'],
    2048: ['#edc22e', '#f9f6f2'], 4096: ['#3c3a32', '#f9f6f2'],
    8192: ['#2f2d26', '#f9f6f2'], 16384: ['#24221c', '#f9f6f2']
  }};
  const c = colors[v] || ['#1b1916', '#f9f6f2'];
  const len = String(v).length;
  const size = len <= 2 ? '34px' : len === 3 ? '30px' : len === 4 ? '26px' : '22px';
  return [c[0], c[1], size];
}};
const values = (i, frame) => {{
  const r = frame[3 + i * 4], rank = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15].includes(r) ? r : 0;
  return r;
}};
let prev = new Array(16).fill(0);
function render(frame) {{
  for (let i = 0; i < 16; i++) {{
    const v = frame[i];
    const el = cells[i];
    const span = el.firstChild;
    const val = v === 0 ? 0 : Math.pow(2, v);
    const [bg, fg, size] = styleFor(val);
    el.style.background = bg;
    el.style.color = fg;
    el.style.fontSize = size;
    span.textContent = val === 0 ? '' : val;
    if (v !== 0 && prev[i] === 0) {{
      el.classList.remove('pop'); void el.offsetWidth; el.classList.add('pop');
    }} else if (v !== 0 && prev[i] !== 0 && v > prev[i]) {{
      el.classList.remove('merge'); void el.offsetWidth; el.classList.add('merge');
    }} else {{
      el.classList.remove('pop', 'merge');
    }}
  }}
  prev = frame.slice();
}}
let idx = 0, playing = true, last = 0, delay = 90;
const stepEl = document.getElementById('step');
const scoreEl = document.getElementById('score');
const maxEl = document.getElementById('maxtile');
function tick(t) {{
  if (playing && t - last >= delay) {{
    last = t;
    if (idx >= TOTAL) {{ playing = false; document.getElementById('play').textContent = '已结束'; }}
    else {{
      const frame = FRAMES[idx];
      render(frame);
      stepEl.textContent = idx;
      scoreEl.textContent = SCORES[idx];
      let mx = 0;
      for (const r of frame) mx = Math.max(mx, r === 0 ? 0 : Math.pow(2, r));
      maxEl.textContent = mx;
      idx++;
    }}
  }}
  requestAnimationFrame(tick);
}}
document.getElementById('play').onclick = (e) => {{
  if (idx >= TOTAL) {{ idx = 0; prev.fill(0); }}
  playing = !playing;
  e.target.textContent = playing ? '暂停' : '继续';
}};
document.getElementById('slow').onclick = () => {{ delay = Math.min(400, delay + 40); }};
document.getElementById('fast').onclick = () => {{ delay = Math.max(16, delay - 30); }};
document.getElementById('restart').onclick = () => {{
  idx = 0; prev.fill(0); playing = true;
  document.getElementById('play').textContent = '暂停';
}};
render(FRAMES[0]);
requestAnimationFrame(tick);
</script>
</body>
</html>
"#,
        depth = depth,
        seed = seed,
        final_tile = final_tile,
        data = data,
        score_arr = score_arr,
    );

    std::fs::write(path, html)
}

/// 打一局并记录每一步的棋盘。
pub fn record_and_write(
    path: &str,
    mut search: crate::ai::Search,
    depth: u8,
    seed: u64,
    max_frames: usize,
) -> std::io::Result<(u32, u32)> {
    use crate::engine::Rng;

    let mut rng = Rng::new(seed);
    let mut board = Board::new_game(&mut rng);
    let mut frames: Vec<u8> = Vec::new();
    let mut scores: Vec<u32> = Vec::new();
    let mut score = 0u32;

    loop {
        for i in 0..16 {
            frames.push(cell(board.bits, i));
        }
        scores.push(score);
        if scores.len() >= max_frames {
            break;
        }
        let mv = match search.best_move(board.bits, depth) {
            Some((d, _)) => d,
            None => break,
        };
        let (sc, ok) = board.step(mv, &mut rng);
        if !ok {
            break;
        }
        score += sc;
    }
    for i in 0..16 {
        frames.push(cell(board.bits, i));
    }
    scores.push(score);

    write_html(path, &frames, &scores, depth, seed, board.max_tile())?;
    Ok((score, board.max_tile()))
}
