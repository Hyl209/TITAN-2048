//! AI：启发式评估 + expectimax 搜索。
//!
//! 评估函数是一组手工定义、可训练的特征向量的线性组合：
//!
//!   eval(board) = sum( w[i] * feature[i](board) )
//!
//! 权重 w 由训练器（train.rs，交叉熵方法 / CEM）搜索得到。
//! 搜索层是标准的 expectimax：我方是 max 节点，新块生成是 chance 节点（0.9 / 0.1）。

use crate::engine::{apply_move, set_cell, Dir, DIRS};

// ---------------------------------------------------------------------------
// 特征
// ---------------------------------------------------------------------------

pub const NFEAT: usize = 12;

/// 特征向量的名字，训练报告里用。
pub const FEAT_NAMES: [&str; NFEAT] = [
    "empty",     // 空格数 / 16
    "empty_log", // log2(空格数 + 1) / 4（空格少时惩罚陡增）
    "sum",       // 棋盘总质量 sum(rank) / 64
    "max",       // 最大块 rank / 15
    "mono_lr",   // 左右轴的单调性（两方向取最好） / 48
    "mono_ud",   // 上下轴的单调性（两方向取最好） / 48
    "smooth",    // 平滑度 / 48
    "merge",     // 相邻可合并对数 / 16
    "corner",    // 最大块是否在角上
    "snake",     // 蛇形位置加权 / 150
    "holes",     // 被围住的空洞（取负）/ 16
    "dist",      // 最大块到最近角的曼哈顿距离（取负）/ 3
];

/// 蛇形位置权重：从左上角出发沿 S 形路径单调递减。
const SNAKE_W: [f64; 16] = build_snake();

const fn build_snake() -> [f64; 16] {
    const ORDER: [usize; 16] = [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12];
    let mut w = [0.0f64; 16];
    let mut j = 0usize;
    while j < 16 {
        w[ORDER[j]] = 1.0 - 0.05 * (j as f64); // 1.00 -> 0.25
        j += 1;
    }
    w
}

/// 蛇形特征的理论最大值（全部格子都是 rank 15 时）：15 * sum(w) = 15 * 10
const SNAKE_NORM: f64 = 150.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weights {
    pub w: [f64; NFEAT],
}

impl Weights {
    pub const fn from_array(w: [f64; NFEAT]) -> Self {
        Weights { w }
    }

    /// 一个讲道理的手工起点，训练从这附近出发。
    pub fn handcrafted() -> Self {
        Weights {
            w: [
                1.20, // empty
                0.00, // empty_log
                0.55, // sum
                0.70, // max
                0.425, // mono_lr
                0.425, // mono_ud
                0.80, // smooth
                0.60, // merge
                1.10, // corner
                1.60, // snake
                0.50, // holes
                0.45, // dist
            ],
        }
    }

    #[inline]
    pub fn dot(&self, f: &[f64; NFEAT]) -> f64 {
        let mut s = 0.0;
        for i in 0..NFEAT {
            s += self.w[i] * f[i];
        }
        s
    }

    pub fn to_line(&self) -> String {
        self.w
            .iter()
            .map(|x| format!("{:.6}", x))
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn from_line(line: &str) -> Option<Self> {
        let vals: Vec<f64> = line
            .split_whitespace()
            .filter_map(|t| t.parse::<f64>().ok())
            .collect();
        if vals.len() != NFEAT {
            return None;
        }
        let mut w = [0.0; NFEAT];
        for i in 0..NFEAT {
            w[i] = vals[i];
        }
        Some(Weights { w })
    }
}

/// 计算特征向量（归一化到大致 [-1, 1]，让各维权重同量纲）。
#[inline]
pub fn features(b: u64) -> [f64; NFEAT] {
    let mut cells = [0u8; 16];
    let mut i = 0usize;
    while i < 16 {
        cells[i] = ((b >> (i as u32 * 4)) & 0xF) as u8;
        i += 1;
    }

    let mut empty = 0.0f64;
    let mut sum = 0.0f64;
    let mut maxr = 0u8;
    let mut maxpos = 0usize;
    for j in 0..16 {
        let c = cells[j];
        if c == 0 {
            empty += 1.0;
        } else {
            sum += c as f64;
            if c > maxr {
                maxr = c;
                maxpos = j;
            }
        }
    }

    // 平滑度 / 可合并对数
    let mut smooth = 0.0f64;
    let mut merges = 0.0f64;
    for r in 0..4usize {
        for c in 0..4usize {
            let a = cells[r * 4 + c];
            if a == 0 {
                continue;
            }
            if c < 3 {
                let nb = cells[r * 4 + c + 1];
                if nb != 0 {
                    smooth -= (a as f64 - nb as f64).abs();
                    if a == nb {
                        merges += 1.0;
                    }
                }
            }
            if r < 3 {
                let nb = cells[(r + 1) * 4 + c];
                if nb != 0 {
                    smooth -= (a as f64 - nb as f64).abs();
                    if a == nb {
                        merges += 1.0;
                    }
                }
            }
        }
    }

    // 单调性：四个方向各算一次，取最好的
    // 单调性：两个轴各自取最好的方向，再分别作为特征（比"全局取最大"约束更紧）
    let mut mono_lr = [0.0f64; 2]; // 左、右
    let mut mono_ud = [0.0f64; 2]; // 上、下
    for r in 0..4usize {
        for c in 0..3usize {
            let d = cells[r * 4 + c] as f64 - cells[r * 4 + c + 1] as f64;
            mono_lr[0] += d;
            mono_lr[1] -= d;
        }
    }
    for c in 0..4usize {
        for r in 0..3usize {
            let d = cells[r * 4 + c] as f64 - cells[(r + 1) * 4 + c] as f64;
            mono_ud[0] += d;
            mono_ud[1] -= d;
        }
    }
    let mono_lr_best = mono_lr[0].max(mono_lr[1]);
    let mono_ud_best = mono_ud[0].max(mono_ud[1]);

    // 空洞：空格被上下夹住或左右夹住（棋盘边界视为墙）
    let mut holes = 0.0f64;
    for r in 0..4usize {
        for c in 0..4usize {
            if cells[r * 4 + c] != 0 {
                continue;
            }
            let up = r == 0 || cells[(r - 1) * 4 + c] != 0;
            let down = r == 3 || cells[(r + 1) * 4 + c] != 0;
            let left = c == 0 || cells[r * 4 + c - 1] != 0;
            let right = c == 3 || cells[r * 4 + c + 1] != 0;
            if (up && down) || (left && right) {
                holes += 1.0;
            }
        }
    }

    // 蛇形加权
    let mut snake = 0.0f64;
    for j in 0..16 {
        snake += cells[j] as f64 * SNAKE_W[j];
    }

    let mr = maxpos / 4;
    let mc = maxpos % 4;
    let dist = (mr.min(3 - mr) + mc.min(3 - mc)) as f64;
    let corner = if maxpos == 0 || maxpos == 3 || maxpos == 12 || maxpos == 15 {
        1.0
    } else {
        0.0
    };

    let empty_log = if empty <= 0.0 {
        0.0
    } else {
        (empty + 1.0).log2() / 4.0
    };

    [
        empty / 16.0,
        empty_log,
        sum / 64.0,
        maxr as f64 / 15.0,
        mono_lr_best / 48.0,
        mono_ud_best / 48.0,
        smooth / 48.0,
        merges / 16.0,
        corner,
        snake / SNAKE_NORM,
        -holes / 16.0,
        -dist / 3.0,
    ]
}

/// 评估棋盘（分数越大越好）。
#[inline]
pub fn evaluate(b: u64, w: &Weights) -> f64 {
    w.dot(&features(b))
}

// ---------------------------------------------------------------------------
// 置换表
// ---------------------------------------------------------------------------

pub struct TT {
    mask: usize,
    keys: Vec<u64>,
    vals: Vec<f64>,
    depth: Vec<u8>,
    pub hits: u64,
}

impl TT {
    pub fn new(bits: u32) -> Self {
        let size = 1usize << bits;
        TT {
            mask: size - 1,
            keys: vec![0u64; size],
            vals: vec![0.0f64; size],
            depth: vec![0u8; size],
            hits: 0,
        }
    }

    #[inline(always)]
    fn slot(&self, b: u64) -> usize {
        let h = b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((h >> 33) as usize) & self.mask
    }

    /// 空盘面（b == 0）在搜索里不会出现，keys 全 0 天然表示无缓存。
    #[inline(always)]
    pub fn get(&self, b: u64, d: u8) -> Option<f64> {
        let i = self.slot(b);
        if self.keys[i] == b && self.depth[i] >= d {
            Some(self.vals[i])
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn put(&mut self, b: u64, d: u8, v: f64) {
        let i = self.slot(b);
        self.keys[i] = b;
        self.vals[i] = v;
        self.depth[i] = d;
    }

    pub fn clear(&mut self) {
        self.keys.iter_mut().for_each(|k| *k = 0);
        self.hits = 0;
    }
}

// ---------------------------------------------------------------------------
// expectimax
// ---------------------------------------------------------------------------

pub const LOSS: f64 = -1.0e9;

/// chance 节点概率截断阈值。
const PROB_CUTOFF: f64 = 1.0 / 4096.0;

/// 评估器：线性特征权重，或训练出来的 n-tuple 网络。
pub enum Eval {
    Linear(Weights),
    Net(crate::learn::NTuple),
    Ensemble(Vec<crate::learn::NTuple>),
}

impl Eval {
    #[inline]
    pub fn of(&self, b: u64) -> f64 {
        match self {
            Eval::Linear(w) => evaluate(b, w),
            Eval::Net(n) => n.value(b) as f64,
            Eval::Ensemble(v) => {
                let mut s = 0.0;
                for n in v {
                    s += n.value(b) as f64;
                }
                s / v.len() as f64
            }
        }
    }

    /// 这个评估器是否定义在 afterstate 上（n-tuple 系列）。
    pub fn is_afterstate(&self) -> bool {
        !matches!(self, Eval::Linear(_))
    }
}

pub struct Search {
    pub ev: Eval,
    pub tt: TT,
    pub nodes: u64,
    pub cutoff: bool,
    /// 自适应深度：空位很少（棋盘快满）时多看一层，代价可控、收益最大
    pub adaptive: bool,
    /// chance 节点最多采样多少个空位（0 = 精确展开全部空位）
    pub mc_samples: usize,
    rng: crate::engine::Rng,
}

impl Search {
    pub fn new(w: Weights, tt_bits: u32) -> Self {
        Search {
            ev: Eval::Linear(w),
            tt: TT::new(tt_bits),
            nodes: 0,
            cutoff: true,
            adaptive: false,
            mc_samples: 0,
            rng: crate::engine::Rng::new(0x9E37),
        }
    }

    pub fn new_net(net: crate::learn::NTuple, tt_bits: u32) -> Self {
        Search {
            ev: Eval::Net(net),
            tt: TT::new(tt_bits),
            nodes: 0,
            cutoff: true,
            adaptive: false,
            mc_samples: 0,
            rng: crate::engine::Rng::new(0x9E37),
        }
    }

    pub fn new_ensemble(nets: Vec<crate::learn::NTuple>, tt_bits: u32) -> Self {
        Search {
            ev: Eval::Ensemble(nets),
            tt: TT::new(tt_bits),
            nodes: 0,
            cutoff: true,
            adaptive: false,
            mc_samples: 0,
            rng: crate::engine::Rng::new(0x9E37),
        }
    }

    /// 换成另一组权重（训练器用同一个搜索对象批量评测不同个体）。
    /// 权重变了，旧缓存全部失效，必须清掉。
    pub fn set_weights(&mut self, w: Weights) {
        self.ev = Eval::Linear(w);
        self.tt.clear();
        self.nodes = 0;
    }

    /// 静态评估"走子后"的棋盘：对每个空位的 2/4 求期望（depth = 1 的全部内容）。
    pub fn move_expectation(&self, b: u64) -> f64 {
        let mut empties: u16 = 0;
        let mut i = 0u32;
        while i < 16 {
            if (b >> (i * 4)) & 0xF == 0 {
                empties |= 1 << i;
            }
            i += 1;
        }
        if empties == 0 {
            return self.ev.of(b);
        }
        let n = empties.count_ones() as f64;
        let mut total = 0.0;
        let mut e = empties;
        while e != 0 {
            let idx = e.trailing_zeros() as i32;
            e &= e - 1;
            let b2 = set_cell(b, idx, 1);
            let b4 = set_cell(b, idx, 2);
            total += 0.9 * self.ev.of(b2) + 0.1 * self.ev.of(b4);
        }
        total / n
    }

    fn chance_node(&mut self, b: u64, depth: u8) -> f64 {
        let mut empties: u16 = 0;
        let mut i = 0u32;
        while i < 16 {
            if (b >> (i * 4)) & 0xF == 0 {
                empties |= 1 << i;
            }
            i += 1;
        }
        if empties == 0 {
            return self.max_node(b, depth);
        }
        let n = empties.count_ones() as f64;
        if self.cutoff && 0.9 / n < PROB_CUTOFF {
            return self.ev.of(b);
        }
        let d = if depth == 0 { 0 } else { depth - 1 };

        // Monte-Carlo chance：只采样 mc_samples 个空位，按 n/cnt 加权还原期望。
        // 把省下的算力换成更深的搜索（depth 4 + 采样，常常比 depth 3 精确展开更强）。
        let sample_n = if self.mc_samples > 0 && (n as usize) > self.mc_samples {
            self.mc_samples
        } else {
            n as usize
        };

        let mut total = 0.0;
        let mut taken = 0usize;
        let mut e = empties;
        while e != 0 {
            let idx = e.trailing_zeros() as i32;
            e &= e - 1;
            if taken < sample_n && (sample_n == n as usize || self.rng.below(n as u64) < sample_n as u64) {
                taken += 1;
                let b2 = set_cell(b, idx, 1);
                let b4 = set_cell(b, idx, 2);
                total += 0.9 * self.max_node(b2, d) + 0.1 * self.max_node(b4, d);
            }
        }
        if taken == 0 {
            return self.ev.of(b);
        }
        total / taken as f64
    }

    fn max_node(&mut self, b: u64, depth: u8) -> f64 {
        if depth == 0 {
            self.nodes += 1;
            // 线性特征定义在任意盘面上，直接读；
            // n-tuple 的 V 只定义在 afterstate 上，所以对 state 要做一步展开：
            //   V(state) = max_d [ gain(d) + V(after(d)) ]
            if !self.ev.is_afterstate() {
                return self.ev.of(b);
            }
            let mut best = LOSS;
            for &d in DIRS.iter() {
                let (nb, sc) = apply_move(b, d);
                if nb != b {
                    let v = sc as f64 + self.ev.of(nb);
                    if v > best {
                        best = v;
                    }
                }
            }
            return if best == LOSS { 0.0 } else { best };
        }
        if let Some(v) = self.tt.get(b, depth) {
            self.tt.hits += 1;
            return v;
        }
        let mut best = LOSS;
        for &d in DIRS.iter() {
            let (nb, _sc) = apply_move(b, d);
            if nb == b {
                continue;
            }
            let v = self.chance_node(nb, depth);
            if v > best {
                best = v;
            }
        }
        self.tt.put(b, depth, best);
        best
    }

    /// 选最好的一步。depth = 1 表示"一步 + 新块期望"，depth = 2 表示两层。
    pub fn best_move(&mut self, b: u64, depth: u8) -> Option<(Dir, f64)> {
        const ORDER: [Dir; 4] = [Dir::Down, Dir::Left, Dir::Right, Dir::Up];
        let mut best: Option<(Dir, f64)> = None;
        let mut best_v = LOSS;
        for &d in ORDER.iter() {
            let (nb, _sc) = apply_move(b, d);
            if nb == b {
                continue;
            }
            let v = self.chance_node(nb, depth);
            if v > best_v {
                best_v = v;
                best = Some((d, v));
            }
        }
        best
    }

    /// 每一步所有方向的价值（调试 / watch 用）。
    pub fn rank_moves(&mut self, b: u64, depth: u8) -> Vec<(Dir, f64)> {
        let mut out = Vec::new();
        for &d in DIRS.iter() {
            let (nb, _sc) = apply_move(b, d);
            if nb == b {
                continue;
            }
            out.push((d, self.chance_node(nb, depth)));
        }
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }
}

// ---------------------------------------------------------------------------
// 用 AI 打整局（训练 / 评测共用）
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct GameOutcome {
    pub score: u32,
    pub max_tile: u32,
    pub steps: u32,
    pub final_board: u64,
}

impl GameOutcome {
    /// 训练适应度：主看最大块，得分做平滑 tie-break。
    pub fn fitness(&self) -> f64 {
        let rank = self.max_tile.max(2).trailing_zeros() as f64;
        rank * 1000.0 + self.score as f64 / 100.0
    }
}

/// 用 search 当前的权重和给定深度打一局。search 会被复用（TT 跨步缓存仍然正确，键是盘面本身）。
pub fn play_game_with(depth: u8, seed: u64, search: &mut Search) -> GameOutcome {
    use crate::engine::{spawn_two, Board, Rng};

    let mut rng = Rng::new(seed);
    let mut board = Board::new();
    spawn_two(&mut board.bits, &mut rng);
    let mut score = 0u32;
    let mut steps = 0u32;

    loop {
        // 自适应：棋盘快满时多看一层（分支数已经很少，代价可控）
        let mut d_now = depth;
        if search.adaptive {
            let e = crate::engine::empty_count(board.bits);
            let mr = crate::engine::max_rank(board.bits);
            // 空位极少时总是加层；已经堆到 2048 之后、空位 <= 3 时也加层
            // （高块阶段一步走错就再也救不回来，值得多花算力）
            let _ = mr;
            if e <= 2 {
                d_now = depth.saturating_add(1);
            }
        }
        let mv = match search.best_move(board.bits, d_now) {
            Some((d, _)) => d,
            None => break,
        };
        let (sc, ok) = board.step(mv, &mut rng);
        if !ok {
            break;
        }
        score += sc;
        steps += 1;
        if steps > 200_000 {
            break;
        }
    }

    GameOutcome {
        score,
        max_tile: board.max_tile(),
        steps,
        final_board: board.bits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Board;

    #[test]
    fn features_are_sane() {
        let b = Board::from_values([
            [2, 4, 8, 16],
            [32, 64, 128, 256],
            [512, 1024, 2048, 0],
            [0, 0, 0, 0],
        ]);
        let f = features(b.bits);
        assert!(f[0] > 0.0 && f[0] <= 1.0, "empty={}", f[0]);
        assert!(f[1] > 0.0, "empty_log={}", f[1]);
        assert!(f[2] > 0.0, "sum={}", f[2]);
        assert!((f[3] - 11.0 / 15.0).abs() < 1e-9, "max={}", f[3]);
        assert!(f[4].abs() <= 1.0, "mono_lr={}", f[4]);
        assert!(f[5].abs() <= 1.0, "mono_ud={}", f[5]);
        assert!(f[7] >= 0.0, "merge={}", f[7]);
        assert_eq!(f[8], 0.0); // 2048 在 (2,2)，不是角
        assert!(f[10] <= 0.0, "holes={}", f[10]);
    }

    #[test]
    fn eval_prefers_open_board() {
        // 同一形状，一个只剩 2 个空格、一个还剩 4 个空格
        let tight = Board::from_values([
            [1024, 512, 256, 128],
            [8, 16, 32, 64],
            [4, 8, 16, 32],
            [2, 4, 8, 16],
        ]);
        let roomy = Board::from_values([
            [1024, 512, 256, 128],
            [8, 16, 32, 64],
            [4, 8, 16, 32],
            [2, 4, 0, 0],
        ]);
        let trained = Weights::from_array([
            0.7753, 0.2360, -0.5652, 1.1250, 0.5816, 1.5149, 0.8113, 1.9264, 1.4007, 0.8626,
            0.3293, 0.0996,
        ]);
        for w in [Weights::handcrafted(), trained] {
            assert!(
                evaluate(roomy.bits, &w) > evaluate(tight.bits, &w),
                "roomy={} tight={}",
                evaluate(roomy.bits, &w),
                evaluate(tight.bits, &w)
            );
        }
    }

    #[test]
    fn weights_roundtrip() {
        let w = Weights::handcrafted();
        let s = w.to_line();
        let w2 = Weights::from_line(&s).unwrap();
        assert_eq!(w, w2);
    }

    #[test]
    fn tt_works() {
        let mut tt = TT::new(10);
        let b = 0x1234_5678_9abc_def0u64;
        assert!(tt.get(b, 3).is_none());
        tt.put(b, 3, 42.0);
        assert_eq!(tt.get(b, 3), Some(42.0));
        assert_eq!(tt.get(b, 2), Some(42.0));
        assert!(tt.get(b, 4).is_none());
    }
}
