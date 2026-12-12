//! n-tuple 网络 + TD(0) 学习（afterstate 形式）。
//!
//! 这是 2048 上最成熟的学习方案之一（Szubert & Jaskowski 2014 那一类做法）：
//!
//!   网络 = 8 个 4-tuple 查表：4 行 + 4 列，每个表 16^4 = 65536 项
//!   V(board) = sum_k W_k[index_k(board)]
//!
//! 每个 tuple 只看一条线（一行或一列），但 8 条线叠起来就能表达
//! "这一行长什么样"这种非线性模式，比手工线性特征强得多。
//!
//! 训练用 afterstate：V 估计的是"移动完、还没生成新块"那一刻的未来得分，
//! 这样动作评估里没有随机性，TD 目标就是下一层的 (得分 + V)。

use crate::engine::{apply_move, max_rank, max_tile, spawn_random, spawn_two, transpose, Board, Dir, Rng, DIRS};

pub const TABLE: usize = 65536;

/// 6-tuple：每张表 16^6 = 16777216 项（67MB），看的是 3x2 的块。
/// 4 张表分别覆盖左上 / 右上 / 左下 / 右下，是 4-tuple 看不到的"跨界结构"。
pub const N6: usize = 4;
pub const TABLE6: usize = 1 << 24;

/// 7-tuple：16^7 = 268,435,456 项/表，单表 1 GB。
/// 覆盖"两行蛇形"的 7 格路径——4-tuple 和 6-tuple 都看不到这种跨行转折结构。
pub const N7: usize = 2;
pub const TABLE7: usize = 1 << 28;
pub const SEVEN: [[usize; 7]; N7] = [
    [0, 1, 2, 3, 7, 6, 5],
    [15, 14, 13, 12, 8, 9, 10],
];

#[inline(always)]
fn idx7(b: u64, p: [usize; 7]) -> usize {
    let mut v = 0usize;
    let mut k = 0usize;
    while k < 7 {
        v |= (((b >> (p[k] * 4)) & 0xF) as usize) << (k * 4);
        k += 1;
    }
    v
}
pub const SIX: [[usize; 6]; N6] = [
    [0, 1, 4, 5, 8, 9],
    [2, 3, 6, 7, 10, 11],
    [4, 5, 8, 9, 12, 13],
    [6, 7, 10, 11, 14, 15],
];

#[inline(always)]
fn idx6(b: u64, p: [usize; 6]) -> usize {
    (((b >> (p[0] * 4)) & 0xF)
        | (((b >> (p[1] * 4)) & 0xF) << 4)
        | (((b >> (p[2] * 4)) & 0xF) << 8)
        | (((b >> (p[3] * 4)) & 0xF) << 12)
        | (((b >> (p[4] * 4)) & 0xF) << 16)
        | (((b >> (p[5] * 4)) & 0xF) << 20)) as usize
}
/// 4 条行 + 4 条列 + 9 个 2x2 方块 + 8 个对角/L 形 = 25 个 tuple。
/// 行/列管"线"，2x2 管局部二维，对角与 L 形补上斜向和拐角的结构。
pub const NTUP: usize = 25;
pub const NBLK: usize = 9;
pub const NEXTRA: usize = 8;

/// 对角 / L 形 / 交错的 4 格模式
pub const EXTRA: [[usize; 4]; NEXTRA] = [
    [0, 5, 10, 15],  // 主对角线
    [3, 6, 9, 12],   // 副对角线
    [0, 1, 4, 8],    // L 形
    [3, 2, 7, 11],
    [12, 13, 8, 4],
    [15, 14, 11, 7],
    [0, 2, 5, 7],    // 交错
    [8, 10, 13, 15],
];

/// 从任意 4 个格子位置拼出 16 位查表索引
#[inline(always)]
fn idx4(b: u64, p: [usize; 4]) -> usize {
    (((b >> (p[0] * 4)) & 0xF)
        | (((b >> (p[1] * 4)) & 0xF) << 4)
        | (((b >> (p[2] * 4)) & 0xF) << 8)
        | (((b >> (p[3] * 4)) & 0xF) << 12)) as usize
}

/// 2x2 方块覆盖的格子（行优先索引 0..15）
pub const BLOCKS: [[usize; 4]; NBLK] = [
    [0, 1, 4, 5],
    [1, 2, 5, 6],
    [2, 3, 6, 7],
    [4, 5, 8, 9],
    [5, 6, 9, 10],
    [6, 7, 10, 11],
    [8, 9, 12, 13],
    [9, 10, 13, 14],
    [10, 11, 14, 15],
];

#[derive(Clone)]
pub struct NTuple {
    /// 4-tuple 查表，扁平存放：第 k 个 tuple 在 w[k*TABLE .. (k+1)*TABLE]
    pub w: Vec<f32>,
    /// 6-tuple 查表：第 k 个在 w6[k*TABLE6 .. (k+1)*TABLE6]
    pub w6: Vec<f32>,
    /// 7-tuple 查表（1 GB/表）。默认在内存宽裕时才启用。
    pub w7: Vec<f32>,
    pub updates: u64,
}

impl NTuple {
    pub fn zeros() -> Self {
        NTuple {
            w: vec![0.0f32; NTUP * TABLE],
            w6: vec![0.0f32; N6 * TABLE6],
            w7: Vec::new(),
            updates: 0,
        }
    }

    /// 带微小随机扰动，打破"全 0 时所有动作等价"的对称。
    pub fn seeded(rng: &mut Rng) -> Self {
        let mut w = vec![0.0f32; NTUP * TABLE];
        for x in w.iter_mut() {
            *x = (rng.unit() as f32 - 0.5) * 1e-3;
        }
        let mut w6 = vec![0.0f32; N6 * TABLE6];
        for x in w6.iter_mut() {
            *x = (rng.unit() as f32 - 0.5) * 1e-3;
        }
        NTuple {
            w,
            w6,
            w7: Vec::new(),
            updates: 0,
        }
    }

    /// V(board)：所有 tuple 查表值之和（热路径，索引由位宽保证在界内）。
    #[inline(always)]
    pub fn value(&self, b: u64) -> f32 {
        self.value_raw(b)
    }

    #[inline(always)]
    fn value_raw(&self, b: u64) -> f32 {
        let t = transpose(b);
        let mut s = 0.0f32;
        unsafe {
            let wp = self.w.as_ptr();
            let mut i = 0usize;
            while i < 4 {
                let ri = ((b >> (i * 16)) & 0xFFFF) as usize;
                let ci = ((t >> (i * 16)) & 0xFFFF) as usize;
                s += *wp.add(i * TABLE + ri);
                s += *wp.add((4 + i) * TABLE + ci);
                i += 1;
            }
            let mut k = 0usize;
            while k < NBLK {
                s += *wp.add((8 + k) * TABLE + idx4(b, BLOCKS[k]));
                k += 1;
            }
            while k < NBLK + NEXTRA {
                s += *wp.add((8 + k) * TABLE + idx4(b, EXTRA[k - NBLK]));
                k += 1;
            }
            let wp6 = self.w6.as_ptr();
            let mut k6 = 0usize;
            while k6 < N6 {
                s += *wp6.add(k6 * TABLE6 + idx6(b, SIX[k6]));
                k6 += 1;
            }
            if !self.w7.is_empty() {
                let wp7 = self.w7.as_ptr();
                let mut k7 = 0usize;
                while k7 < N7 {
                    s += *wp7.add(k7 * TABLE7 + idx7(b, SEVEN[k7]));
                    k7 += 1;
                }
            }
        }
        s
    }

    /// TD 更新：把 V(b) 朝 target 推一步。
    #[inline]
    pub fn update(&mut self, b: u64, target: f32, alpha: f32) {
        let cur = self.value(b);
        self.update_with(b, target, alpha, cur);
    }

    /// 已知 V(b) 时可以直接传进来，省一次 29 表求和的读。
    #[inline(always)]
    pub fn update_with(&mut self, b: u64, target: f32, alpha: f32, cur: f32) {
        self.update_with_mode(b, target, alpha, cur, true)
    }

    /// update_base=false 时冻结 4/6-tuple，只用 7-tuple 表拟合残差——
    /// 这样新加的大表是"在已收敛的 V 上做增量"，不会把旧价值冲掉。
    #[inline(always)]
    pub fn update_with_mode(&mut self, b: u64, target: f32, alpha: f32, cur: f32, update_base: bool) {
        let active = if self.w7.is_empty() { 0 } else { N7 };
        let ntab = if update_base {
            NTUP + N6 + active
        } else {
            active.max(1)
        };
        let delta = alpha * (target - cur) / ntab as f32;
        let t = transpose(b);
        if !update_base {
            // 只更新 7-tuple
            if !self.w7.is_empty() {
                unsafe {
                    let wp7 = self.w7.as_mut_ptr();
                    let mut k7 = 0usize;
                    while k7 < N7 {
                        *wp7.add(k7 * TABLE7 + idx7(b, SEVEN[k7])) += delta;
                        k7 += 1;
                    }
                }
            }
            self.updates += 1;
            return;
        }
        unsafe {
            let wp = self.w.as_mut_ptr();
            let mut i = 0usize;
            while i < 4 {
                let ri = ((b >> (i * 16)) & 0xFFFF) as usize;
                let ci = ((t >> (i * 16)) & 0xFFFF) as usize;
                *wp.add(i * TABLE + ri) += delta;
                *wp.add((4 + i) * TABLE + ci) += delta;
                i += 1;
            }
            let mut k = 0usize;
            while k < NBLK {
                *wp.add((8 + k) * TABLE + idx4(b, BLOCKS[k])) += delta;
                k += 1;
            }
            while k < NBLK + NEXTRA {
                *wp.add((8 + k) * TABLE + idx4(b, EXTRA[k - NBLK])) += delta;
                k += 1;
            }
            let wp6 = self.w6.as_mut_ptr();
            let mut k6 = 0usize;
            while k6 < N6 {
                *wp6.add(k6 * TABLE6 + idx6(b, SIX[k6])) += delta;
                k6 += 1;
            }
            if !self.w7.is_empty() {
                let wp7 = self.w7.as_mut_ptr();
                let mut k7 = 0usize;
                while k7 < N7 {
                    *wp7.add(k7 * TABLE7 + idx7(b, SEVEN[k7])) += delta;
                    k7 += 1;
                }
            }
        }
        self.updates += 1;
    }

    /// 逐元素平均（多线程训练期间的同步步骤）。
    pub fn assign_mean(&mut self, donors: &[NTuple]) {
        let n = donors.len() as f32;
        for i in 0..self.w.len() {
            let mut s = 0.0f32;
            for d in donors {
                s += d.w[i];
            }
            self.w[i] = s / n;
        }
        for i in 0..self.w6.len() {
            let mut s = 0.0f32;
            for d in donors {
                s += d.w6[i];
            }
            self.w6[i] = s / n;
        }
        if !self.w7.is_empty() {
            for i in 0..self.w7.len() {
                let mut s = 0.0f32;
                for d in donors {
                    s += d.w7[i];
                }
                self.w7[i] = s / n;
            }
        }
    }

    /// 把另一张网络的权重整体拷过来（分块同步时用，避免重新分配 270MB）
    pub fn copy_from(&mut self, other: &NTuple) {
        self.w.copy_from_slice(&other.w);
        self.w6.copy_from_slice(&other.w6);
        if other.w7.is_empty() {
            self.w7.clear();
        } else {
            if self.w7.len() != other.w7.len() {
                self.w7 = vec![0.0f32; other.w7.len()];
            }
            self.w7.copy_from_slice(&other.w7);
        }
        self.updates = other.updates;
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity((self.w.len() + self.w6.len()) * 4 + 32);
        buf.extend_from_slice(if self.w7.is_empty() { b"NTP4" } else { b"NTP5" });
        buf.extend_from_slice(&(NTUP as u32).to_le_bytes());
        buf.extend_from_slice(&(N6 as u32).to_le_bytes());
        buf.extend_from_slice(&self.updates.to_le_bytes());
        for x in &self.w {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.w6 {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.w7 {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(path, buf)
    }

    /// 用旧版本网络热启动：把旧文件里的前 N 个表原样搬过来，新增的表保持 0，
    /// 于是初始的 V 与旧网络完全一致。支持 8 / 17 / 25 个 tuple 的文件。
    pub fn init_from_file(&mut self, path: &str) -> bool {
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(_) => return false,
        };
        if data.len() < 20 {
            return false;
        }
        let old_ntup = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let body = &data[20..];
        let old_n6 = if &data[0..4] == b"NTP4" {
            u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize
        } else {
            0
        };
        let need4 = old_ntup * TABLE * 4;
        if old_ntup == 0 || body.len() < need4 {
            return false;
        }
        let n = old_ntup.min(NTUP);
        for k in 0..n {
            for i in 0..TABLE {
                let off = (k * TABLE + i) * 4;
                self.w[k * TABLE + i] =
                    f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
            }
        }
        if old_n6 > 0 && body.len() == need4 + old_n6.min(N6) * TABLE6 * 4 {
            let m = old_n6.min(N6);
            for k in 0..m {
                for i in 0..TABLE6 {
                    let off = need4 + (k * TABLE6 + i) * 4;
                    self.w6[k * TABLE6 + i] =
                        f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
                }
            }
        }
        // 故意不继承 updates：新增的表还是 0，需要一段较高学习率把它们喂起来
        true
    }

    pub fn load(path: &str) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 20 {
            return None;
        }
        let magic = &data[0..4];
        let ntup = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let mut updates = 0u64;
        for i in 0..8 {
            updates |= (data[12 + i] as u64) << (8 * i);
        }

        let mut net = NTuple::zeros();
        net.updates = updates;

        if magic == b"NTP5" {
            let n6 = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let body = &data[20..];
            let base = ntup * TABLE * 4 + n6 * TABLE6 * 4;
            if ntup > NTUP || n6 > N6 || body.len() != base + N7 * TABLE7 * 4 {
                return None;
            }
            for i in 0..ntup * TABLE {
                let off = i * 4;
                net.w[i] = f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
            }
            for i in 0..n6 * TABLE6 {
                let off = ntup * TABLE * 4 + i * 4;
                net.w6[i] = f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
            }
            net.w7 = vec![0.0f32; N7 * TABLE7];
            for i in 0..N7 * TABLE7 {
                let off = base + i * 4;
                net.w7[i] = f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
            }
            return Some(net);
        }

        if magic == b"NTP4" {
            let n6 = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let body = &data[20..];
            if ntup > NTUP || n6 > N6 || body.len() != ntup * TABLE * 4 + n6 * TABLE6 * 4 {
                return None;
            }
            for i in 0..ntup * TABLE {
                let off = i * 4;
                net.w[i] = f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
            }
            let base = ntup * TABLE * 4;
            for i in 0..n6 * TABLE6 {
                let off = base + i * 4;
                net.w6[i] =
                    f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
            }
            return Some(net);
        }

        // 旧格式：NTP1 = 8 表, NTP2 = 17 表, NTP3 = 25 表（都只有 4-tuple）
        if magic != b"NTP1" && magic != b"NTP2" && magic != b"NTP3" {
            return None;
        }
        let table = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        if ntup > NTUP || table != TABLE {
            return None;
        }
        let body = &data[20..];
        if body.len() != ntup * TABLE * 4 {
            return None;
        }
        for i in 0..ntup * TABLE {
            let off = i * 4;
            net.w[i] = f32::from_le_bytes([body[off], body[off + 1], body[off + 2], body[off + 3]]);
        }
        Some(net)
    }
}

// ---------------------------------------------------------------------------
// 走子与训练
// ---------------------------------------------------------------------------

#[inline]
fn best_afterstate(b: u64, net: &NTuple) -> Option<(Dir, u64, u32, f32)> {
    let mut best: Option<(Dir, u64, u32, f32)> = None;
    let mut best_v = f32::NEG_INFINITY;
    for &d in DIRS.iter() {
        let (nb, sc) = apply_move(b, d);
        if nb == b {
            continue;
        }
        let v = net.value(nb);
        if v > best_v {
            best_v = v;
            best = Some((d, nb, sc, v));
        }
    }
    best
}

/// 随机挑一个合法移动结果（ε 探索用）。
#[inline]
fn random_after(b: u64, rng: &mut Rng) -> Option<u64> {
    let mut n = 0u64;
    let mut chosen = None;
    for &d in DIRS.iter() {
        let (nb, _sc) = apply_move(b, d);
        if nb != b {
            n += 1;
            if rng.below(n) == 0 {
                chosen = Some(nb);
            }
        }
    }
    chosen
}

// ---------------------------------------------------------------------------
// 课程学习：从中高局面起步的样本池
// ---------------------------------------------------------------------------

/// 一批"已经堆到大块"的盘面。训练时按概率从这些盘面开始，
/// 让高块状态在训练样本里的密度大幅上升（否则要打到 4096 才能见到一次）。
#[derive(Clone, Default)]
pub struct StartPool {
    pub boards: Vec<u64>,
}

impl StartPool {
    pub fn is_empty(&self) -> bool {
        self.boards.is_empty()
    }

    #[inline]
    pub fn sample(&self, rng: &mut Rng) -> u64 {
        self.boards[rng.below(self.boards.len() as u64) as usize]
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(self.boards.len() * 8 + 16);
        buf.extend_from_slice(b"POOL");
        buf.extend_from_slice(&(self.boards.len() as u32).to_le_bytes());
        for x in &self.boards {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        std::fs::write(path, buf)
    }

    pub fn load(path: &str) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        if data.len() < 8 || &data[0..4] != b"POOL" {
            return None;
        }
        let n = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        if data.len() != 8 + n * 8 {
            return None;
        }
        let mut boards = Vec::with_capacity(n);
        for i in 0..n {
            let off = 8 + i * 8;
            let mut v = [0u8; 8];
            v.copy_from_slice(&data[off..off + 8]);
            boards.push(u64::from_le_bytes(v));
        }
        Some(StartPool { boards })
    }
}

/// 一步期望搜索：对每个方向，把"新块落在任意空位的 0.9/0.1 期望"算进去。
/// 比纯贪心强，用来生成课程池能更稳定地堆到 4096+。
#[inline]
fn expect1(prev: f32, b: u64, net: &NTuple) -> Option<((Dir, u64, u32), f32)> {
    let _ = prev;
    let mut best: Option<((Dir, u64, u32), f32)> = None;
    let mut best_v = f32::NEG_INFINITY;
    for &d in DIRS.iter() {
        let (nb, sc) = apply_move(b, d);
        if nb == b {
            continue;
        }
        let mut empties = [0i32; 16];
        let mut n = 0usize;
        for i in 0..16 {
            if (nb >> (i * 4)) & 0xF == 0 {
                empties[n] = i as i32;
                n += 1;
            }
        }
        let ev = if n == 0 {
            net.value(nb)
        } else {
            let mut total = 0.0f32;
            for k in 0..n {
                let idx = empties[k];
                total += 0.9 * net.value(crate::engine::set_cell(nb, idx, 1))
                    + 0.1 * net.value(crate::engine::set_cell(nb, idx, 2));
            }
            total / n as f32
        };
        let v = sc as f32 + ev;
        if v > best_v {
            best_v = v;
            best = Some(((d, nb, sc), v));
        }
    }
    best
}

/// 用当前网络跑若干局（可选用一步期望搜索），收集最大块 >= min_tile 时的盘面。
pub fn build_pool(
    net: &NTuple,
    games: usize,
    rng: &mut Rng,
    min_tile: u32,
    stride: u32,
    deep: bool,
) -> StartPool {
    let mut boards = Vec::new();
    for _ in 0..games {
        let mut board = Board::new();
        spawn_two(&mut board.bits, rng);
        let mut state = board.bits;
        let mut steps = 0u32;
        loop {
            let after = if deep {
                match expect1(0.0, state, net) {
                    Some(((_, nb, _), _)) => nb,
                    None => break,
                }
            } else {
                match best_afterstate(state, net) {
                    Some((_d, nb, _g, _v)) => nb,
                    None => break,
                }
            };
            steps += 1;
            let mut nxt = after;
            if !spawn_random(&mut nxt, rng) {
                break;
            }
            state = nxt;
            if max_tile(state) >= min_tile && steps % stride.max(1) == 0 {
                boards.push(state);
            }
        }
    }
    StartPool { boards }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GameStats {
    pub score: u32,
    pub max_tile: u32,
    pub steps: u32,
}

/// 用 depth 搜索打若干局，返回平均分——这是"检查点选择"真正应该看的指标。
pub fn eval_by_search(net: &NTuple, games: usize, depth: u8, seed: u64) -> f64 {
    let mut search = crate::ai::Search::new_net(net.clone(), 18);
    let mut total = 0u64;
    for g in 0..games {
        let r = crate::ai::play_game_with(depth, seed ^ ((g as u64 + 1).wrapping_mul(7919)), &mut search);
        total += r.score as u64;
    }
    total as f64 / games as f64
}

/// 用当前网络贪心打一局（不学习），用于评估。
pub fn play_greedy(net: &NTuple, rng: &mut Rng) -> GameStats {
    let mut board = Board::new();
    spawn_two(&mut board.bits, rng);
    let mut score = 0u32;
    let mut steps = 0u32;
    let mut state = board.bits;
    while let Some((_d, after, gain, _v)) = best_afterstate(state, net) {
        score += gain;
        steps += 1;
        let mut nxt = after;
        if !spawn_random(&mut nxt, rng) {
            state = after;
            break;
        }
        state = nxt;
    }
    GameStats {
        score,
        max_tile: max_tile(state),
        steps,
    }
}

/// 训练若干局（带 ε 探索的 TD(0)）。
/// 返回 (总得分, 最大块, 总步数)。
pub fn train_games(
    net: &mut NTuple,
    target_net: &NTuple,
    games: u64,
    rng: &mut Rng,
    alpha0: f32,
    epsilon: f32,
    pool: &StartPool,
    start_prob: f32,
    deep_policy: bool,
    search_target: bool,
    freeze_base: bool,
    nstep: usize,
) -> (u64, u32, u64) {
    let mut total_score = 0u64;
    let mut best_tile = 0u32;
    let mut total_steps = 0u64;

    for _g in 0..games {
        // 课程学习：有一定概率不从空棋盘开始，而是从"已经堆到 1024+ 的盘面"开始
        #[allow(unused_assignments)]
        let mut state = 0u64;
        let mut tries = 0;
        loop {
            if !pool.is_empty() && rng.unit() < start_prob as f64 {
                state = pool.sample(rng);
            } else {
                let mut b = Board::new();
                spawn_two(&mut b.bits, rng);
                state = b.bits;
            }
            tries += 1;
            if tries >= 4 || best_afterstate(state, net).is_some() {
                break;
            }
        }
        let mut score = 0u32;
        let mut steps = 0u32;
        // n-step 的滑动窗口：(afterstate, 产生它的得分, 它的 V)
        let mut trail: std::collections::VecDeque<(u64, f32, f32)> =
            std::collections::VecDeque::with_capacity(8);

        // 关键局面（快满或少空格 / 已经堆到 2048）改用一步期望搜索选动作：
        // 让"训练时看到的策略"和"推理时的搜索策略"更一致
        let mut cur = if deep_policy {
            let e = crate::engine::empty_count(state);
            let mr = max_rank(state);
            if e <= 4 || mr >= 11 {
                match expect1(0.0, state, net) {
                    Some(((d, nb, sc), v)) => Some((d, nb, sc, v)),
                    None => None,
                }
            } else {
                best_afterstate(state, net)
            }
        } else {
            best_afterstate(state, net)
        };

        loop {
            let (after, gain, v_after) = match cur {
                Some((_d, a, g, v)) => (a, g, v),
                None => break,
            };
            score += gain;
            steps += 1;

            // ε 探索时换了一条动作；deep 路径给的 v_after 是"搜索值"而不是 V(after)，
            // 两种情况下都不能复用，必须重算 V(a1)。
            let (real_after, known_v) = if deep_policy || (epsilon > 0.0 && rng.unit() < epsilon as f64) {
                let ra = if epsilon > 0.0 && rng.unit() < epsilon as f64 {
                    random_after(state, rng).unwrap_or(after)
                } else {
                    after
                };
                (ra, None)
            } else {
                (after, Some(v_after))
            };

            let alpha = alpha0 / (1.0 + net.updates as f32 / 1.0e8);

            let mut nxt = real_after;
            if !spawn_random(&mut nxt, rng) {
                match known_v {
                    Some(c) => net.update_with(real_after, 0.0, alpha, c),
                    None => net.update(real_after, 0.0, alpha),
                }
                state = nxt;
                break;
            }

            // target：默认用贪心 bootstrap（r2 + V(a2)）；
            // search_target 模式改为用"一步期望搜索"的值，这就是 expert iteration，
            // 让 V 去拟合"搜索策略的价值"，而不是"贪心策略的价值"。
            // 动作由当前网络选，目标值由冻结的 target 网络估（Double-DQN 式去偏）
            let nb = best_afterstate(nxt, net);
            let target = if search_target {
                match expect1(0.0, nxt, target_net) {
                    Some((_, v)) => v,
                    None => 0.0,
                }
            } else {
                match nb {
                    Some((_, a2, r2, _)) => r2 as f32 + target_net.value(a2),
                    None => 0.0,
                }
            };
            match known_v {
                Some(c) => net.update_with_mode(real_after, target, alpha, c, !freeze_base),
                None => net.update(real_after, target, alpha),
            }

            // n-step：把这一步的 (after, 得分, V) 推入窗口，窗口满了就更新最老的那个。
            // 好处是 target 混合了多步真实回报，减轻 1-step 自举的偏差。
            if nstep > 1 {
                let cur_v = match known_v {
                    Some(v) => v,
                    None => net.value(real_after),
                };
                trail.push_back((real_after, gain as f32, cur_v));
                if trail.len() > nstep {
                    let (a_old, _, v_old) = trail.pop_front().unwrap();
                    let mut ret = 0.0f32;
                    for (_, g, _) in trail.iter() {
                        ret += *g;
                    }
                    let v_next = trail.back().unwrap().2;
                    net.update_with_mode(a_old, ret + v_next, alpha, v_old, !freeze_base);
                }
            }

            state = nxt;
            if nb.is_none() {
                if nstep > 1 {
                    trail.clear();
                }
                break;
            }

            // 下一步的动作选择（关键局面用搜索）
            cur = if deep_policy {
                let e = crate::engine::empty_count(state);
                let mr = max_rank(state);
                if e <= 4 || mr >= 11 {
                    match expect1(0.0, state, net) {
                        Some(((d, nb2, sc2), v2)) => Some((d, nb2, sc2, v2)),
                        None => None,
                    }
                } else {
                    best_afterstate(state, net)
                }
            } else {
                best_afterstate(state, net)
            };
        }

        total_score += score as u64;
        total_steps += steps as u64;
        best_tile = best_tile.max(max_tile(state));
    }

    (total_score, best_tile, total_steps)
}

// ---------------------------------------------------------------------------
// 多线程训练
// ---------------------------------------------------------------------------

pub struct LearnCfg {
    pub threads: usize,
    pub rounds: u32,
    pub games_per_round: u64,
    pub alpha0: f32,
    pub epsilon: f32,
    pub seed: u64,
    pub out: String,
    pub net_path: Option<String>,
    pub init_from: Option<String>,
    pub eval_games: usize,
    // 课程学习
    pub start_prob: f32,
    pub pool_games: usize,
    pub pool_min_tile: u32,
    pub pool_path: Option<String>,
    /// 关键局面用一步期望搜索选动作（让训练策略贴近搜索策略）
    pub deep_policy: bool,
    /// TD target 用一步期望搜索的值（真 expert iteration）
    pub search_target: bool,
    /// 是否启用 7-tuple（每表 1 GB，需要大内存）
    pub use_n7: bool,
    /// 冻结 4/6-tuple，只用 7-tuple 学残差
    pub freeze_base: bool,
    /// n-step TD 的步数（1 = 原始 TD(0)）
    pub nstep: usize,
}

impl LearnCfg {
    pub fn new() -> Self {
        LearnCfg {
            threads: 16,
            rounds: 100,
            games_per_round: 2000,
            alpha0: 0.1,
            epsilon: 0.001,
            seed: 2048,
            out: "ntuple.bin".to_string(),
            net_path: None,
            init_from: None,
            eval_games: 32,
            start_prob: 0.35,
            pool_games: 120,
            pool_min_tile: 1024,
            pool_path: None,
            deep_policy: false,
            search_target: false,
            use_n7: false,
            freeze_base: false,
            nstep: 1,
        }
    }
}

pub fn learn(cfg: &LearnCfg) -> NTuple {
    if cfg.use_n7 {
        println!("启用 7-tuple：+{} 张表，每张 {} MB", N7, TABLE7 * 4 / (1024 * 1024));
    }
    let mut main_net = match cfg.net_path.as_ref().and_then(|p| NTuple::load(p)) {
        Some(n) => {
            println!("从 {} 继续训练（已更新 {} 次）", cfg.net_path.clone().unwrap(), n.updates);
            n
        }
        None => {
            let mut r = Rng::new(cfg.seed);
            let mut n = NTuple::seeded(&mut r);
            if let Some(path) = cfg.init_from.as_ref() {
                if n.init_from_file(path) {
                    println!("用旧 8-tuple 网络 {} 初始化（前 8 个表搬运，新表从 0 起）", path);
                } else {
                    println!("（无法从 {} 初始化，改用随机起点）", path);
                }
            }
            n
        }
    };

    if cfg.use_n7 && main_net.w7.is_empty() {
        main_net.w7 = vec![0.0f32; N7 * TABLE7];
    }

    println!("== n-tuple TD 训练 ==");
    println!(
        "线程 {} | 轮数 {} | 每轮每线程 {} 局 | alpha0 {} | epsilon {} | 参数量 {}",
        cfg.threads,
        cfg.rounds,
        cfg.games_per_round,
        cfg.alpha0,
        cfg.epsilon,
        NTUP * TABLE + N6 * TABLE6
    );
    println!(
        "结构：{} 个 4-tuple（{} 表）+ {} 个 6-tuple（{} 表），每网络 {:.0} MB",
        NTUP,
        TABLE,
        N6,
        TABLE6,
        ((NTUP * TABLE + N6 * TABLE6) * 4) as f64 / 1e6
    );

    let t_start = std::time::Instant::now();
    let mut csv = String::from("round,games_total,avg_score,max_tile,updates,eval_score,eval_tile,secs\n");

    // 课程学习池：先攒一批"已经堆到大块"的盘面
    let mut pool = match cfg.pool_path.as_ref().and_then(|p| StartPool::load(p)) {
        Some(p) => {
            println!("加载课程池：{} 个盘面", p.boards.len());
            p
        }
        None => StartPool::default(),
    };
    if pool.is_empty() && cfg.pool_games > 0 && cfg.start_prob > 0.0 {
        let mut rng = Rng::new(cfg.seed ^ 0x9E37_2048);
        pool = build_pool(&main_net, cfg.pool_games, &mut rng, cfg.pool_min_tile, 7, true);
        println!(
            "课程学习池：{} 个盘面（最大块 >= {}），按 {:.0}% 概率作为训练起点",
            pool.boards.len(),
            cfg.pool_min_tile,
            cfg.start_prob * 100.0
        );
        if let Some(p) = cfg.pool_path.as_ref() {
            let _ = pool.save(p);
        }
    }

    // 6-tuple 表 272MB/网络，不可能每轮 clone。改成持久 worker + 分块同步：
    // 一块跑 block 轮，然后合并一次权重。
    let block: u32 = 10;
    let blocks = cfg.rounds.div_ceil(block);
    let mut workers: Vec<NTuple> = (0..cfg.threads).map(|_| main_net.clone()).collect();
    // 冻结的 target 网络（Double-DQN 式去偏），每 5 块同步一次
    let mut target_net = main_net.clone();

    // 验证集选检查点：续训时权重可能退化，用贪心评估挑历史最好的那一份
    let mut best_net = main_net.clone();
    let mut best_eval = f64::NEG_INFINITY;

    for round in 0..blocks {
        let t0 = std::time::Instant::now();
        let games = cfg.games_per_round * block as u64;
        std::thread::scope(|scope| {
            for (t, w) in workers.iter_mut().enumerate() {
                let seed = cfg.seed ^ ((round as u64 + 1) << 32) ^ ((t as u64) << 8);
                let alpha0 = cfg.alpha0;
                let epsilon = cfg.epsilon;
                let start_prob = cfg.start_prob;
                let deep_policy = cfg.deep_policy;
                let search_target = cfg.search_target;
                let pool = &pool;
                let tnet: &NTuple = &target_net;
                let freeze_base = cfg.freeze_base;
                let nstep = cfg.nstep;
                scope.spawn(move || {
                    let mut rng = Rng::new(seed);
                    let _ = train_games(w, tnet, games, &mut rng, alpha0, epsilon, pool, start_prob, deep_policy, search_target, freeze_base, nstep);
                });
            }
        });

        main_net.assign_mean(&workers);
        main_net.updates = workers.iter().map(|n| n.updates).max().unwrap_or(main_net.updates);
        for w in workers.iter_mut() {
            w.copy_from(&main_net);
        }
        if (round + 1) % 5 == 0 {
            target_net.copy_from(&main_net);
        }

        let secs = t0.elapsed().as_secs_f64();
        let games_total = (round as u64 + 1) * games * cfg.threads as u64;

        // 定期做一次贪心评估
        let mut eval_score = 0f64;
        let mut eval_tile = 0u32;
        if round == 0 || (round + 1) % 2 == 0 || round + 1 == blocks {
            let mut rng = Rng::new(cfg.seed ^ 0xABCD);
            for _ in 0..cfg.eval_games {
                let g = play_greedy(&main_net, &mut rng);
                eval_score += g.score as f64;
                eval_tile = eval_tile.max(g.max_tile);
            }
            eval_score /= cfg.eval_games as f64;

            // 检查点用 depth-2 搜索打分（贪心分数和搜索表现并不同步）
            let search_score = eval_by_search(&main_net, 4, 2, cfg.seed ^ 0xBEEF);
            if search_score > best_eval {
                best_eval = search_score;
                best_net.copy_from(&main_net);
                let _ = best_net.save(&format!("{}.best", cfg.out));
                println!("        ↑ 新最佳检查点（depth-2 平均 {:.0} 分）", search_score);
            }
            println!(
                "round {:>3} | 局数 {:>10} | 更新 {:>9} | 贪心评估 平均 {:>8.0} 最大块 {:>6} | {:.1}s",
                round,
                games_total,
                main_net.updates,
                eval_score,
                eval_tile,
                secs
            );
        } else {
            println!(
                "round {:>3} | 局数 {:>10} | 更新 {:>9} | {:.1}s",
                round, games_total, main_net.updates, secs
            );
        }

        csv.push_str(&format!(
            "{},{},{:.0},{},{},{:.0},{},{:.1}\n",
            round, games_total, 0, 0, main_net.updates, eval_score, eval_tile, secs
        ));
        let _ = std::fs::write("learn_log.csv", &csv);
        // 272MB 一次写盘，别太频繁
        if round == 0 || (round + 1) % 10 == 0 || round + 1 == blocks {
            let _ = main_net.save(&cfg.out);
        }
        // 网络变强了，刷新课程池让它跟上当前水平
        if cfg.pool_games > 0 && cfg.start_prob > 0.0 && (round + 1) % 5 == 0 {
            let mut rng = Rng::new(cfg.seed ^ ((round as u64 + 1) << 7));
            let fresh = build_pool(&main_net, cfg.pool_games / 2, &mut rng, cfg.pool_min_tile, 7, true);
            if !fresh.is_empty() {
                pool = fresh;
            }
        }
    }

    println!("训练完成，用时 {:.1}s", t_start.elapsed().as_secs_f64());
    let _ = main_net.save(&cfg.out);
    if best_eval > f64::NEG_INFINITY {
        let _ = best_net.save(&format!("{}.best", cfg.out));
        println!(
            "验证集最佳（depth-2 搜索平均 {:.0} 分）已写入 {}.best；最终权重写入 {}",
            best_eval, cfg.out, cfg.out
        );
    } else {
        println!("网络已写入 {}", cfg.out);
    }
    main_net
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Board;

    #[test]
    fn value_matches_manual() {
        let mut rng = Rng::new(1);
        let net = NTuple::seeded(&mut rng);
        let b = Board::from_values([[2, 4, 0, 0], [0, 8, 0, 16], [0, 0, 0, 0], [32, 0, 0, 2]]);
        // 手工累加 8 个 tuple
        let t = crate::engine::transpose(b.bits);
        let mut expect = 0.0f32;
        for i in 0..4 {
            let ri = ((b.bits >> (i * 16)) & 0xFFFF) as usize;
            let ci = ((t >> (i * 16)) & 0xFFFF) as usize;
            expect += net.w[i * TABLE + ri];
            expect += net.w[(4 + i) * TABLE + ci];
        }
        for k in 0..NBLK {
            let p = BLOCKS[k];
            let idx = (((b.bits >> (p[0] * 4)) & 0xF)
                | (((b.bits >> (p[1] * 4)) & 0xF) << 4)
                | (((b.bits >> (p[2] * 4)) & 0xF) << 8)
                | (((b.bits >> (p[3] * 4)) & 0xF) << 12)) as usize;
            expect += net.w[(8 + k) * TABLE + idx];
        }
        for k in 0..NEXTRA {
            expect += net.w[(8 + NBLK + k) * TABLE + idx4(b.bits, EXTRA[k])];
        }
        for k in 0..N6 {
            expect += net.w6[k * TABLE6 + idx6(b.bits, SIX[k])];
        }
        let got = net.value(b.bits);
        assert!(
            (got - expect).abs() < 1e-6,
            "value={} expect={} diff={}",
            got,
            expect,
            got - expect
        );
    }

    #[test]
    fn save_load_roundtrip() {
        let mut rng = Rng::new(7);
        let mut net = NTuple::seeded(&mut rng);
        net.update(0x1234_5678_9abc_def0, 1.5, 0.1);
        let path = "test_ntuple_tmp.bin";
        net.save(path).unwrap();
        let back = NTuple::load(path).unwrap();
        assert_eq!(back.w.len(), net.w.len());
        assert!((back.value(0x1234_5678_9abc_def0) - net.value(0x1234_5678_9abc_def0)).abs() < 1e-6);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn short_training_runs() {
        let mut rng = Rng::new(3);
        let mut net = NTuple::seeded(&mut rng);
        let pool = StartPool::default();
        let tnet = net.clone();
        let (score, tile, steps) = train_games(&mut net, &tnet, 20, &mut rng, 0.1, 0.01, &pool, 0.0, false, false, false, 1);
        assert!(steps > 0);
        assert!(score > 0);
        assert!(tile >= 4);
    }
}
