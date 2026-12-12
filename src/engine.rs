//! 2048 位板引擎。
//!
//! 棋盘用 64 位整数表示：16 个格子 × 4 bit。
//! nibble 存的是 log2 指数（tile rank）：0 表示空格，1 表示 2，2 表示 4，……，15 表示 32768。
//! nibble 索引 i = row * 4 + col，低位是 (0,0)（左上角），高位是 (3,3)（右下角）。
//!
//! 行移动的结果（新行 + 得分）编译期打表，单次移动就是 4 次查表 + 位运算。

use std::fmt;

pub const N: i32 = 4;
pub const CELLS: usize = 16;
/// nibble 的最大值，对应 32768。两个 32768 合并会封顶到 15（不会溢出位板）。
pub const MAX_RANK: u8 = 15;

// ---------------------------------------------------------------------------
// 行查找表（编译期生成）
// ---------------------------------------------------------------------------

/// 16 位行索引 -> ((结果行 << 16) | 得分)
pub const ROW_LEFT: [u32; 65536] = build_row_table();

const fn build_row_table() -> [u32; 65536] {
    let mut table = [0u32; 65536];
    let mut row = 0usize;
    while row < 65536 {
        let mut cells = [0u8; 4];
        let mut i = 0usize;
        while i < 4 {
            cells[i] = ((row >> (i * 4)) & 0xF) as u8;
            i += 1;
        }
        // 压缩：去掉空格，保留顺序
        let mut line = [0u8; 4];
        let mut n = 0usize;
        i = 0;
        while i < 4 {
            if cells[i] != 0 {
                line[n] = cells[i];
                n += 1;
            }
            i += 1;
        }
        // 合并：相邻且相同则升级，只合并一次
        let mut out = [0u8; 4];
        let mut score = 0u32;
        let mut oi = 0usize;
        let mut k = 0usize;
        while k < n {
            if k + 1 < n && line[k] == line[k + 1] {
                let mut r = line[k] + 1;
                if r > MAX_RANK {
                    r = MAX_RANK;
                }
                out[oi] = r;
                score += 1u32 << r;
                oi += 1;
                k += 2;
            } else {
                out[oi] = line[k];
                oi += 1;
                k += 1;
            }
        }
        let mut res = 0u32;
        let mut j = 0usize;
        while j < 4 {
            res |= (out[j] as u32) << (j * 4);
            j += 1;
        }
        table[row] = (res << 16) | (score & 0xFFFF);
        row += 1;
    }
    table
}

#[inline(always)]
pub const fn reverse_row(row: u16) -> u16 {
    ((row & 0x000F) << 12)
        | ((row & 0x00F0) << 4)
        | ((row & 0x0F00) >> 4)
        | ((row & 0xF000) >> 12)
}

/// 4×4 nibble 矩阵转置（行列互换）。
#[inline(always)]
pub const fn transpose(x: u64) -> u64 {
    let a1 = x & 0xF0F0_0F0F_F0F0_0F0F;
    let a2 = x & 0x0000_F0F0_0000_F0F0;
    let a3 = x & 0x0F0F_0000_0F0F_0000;
    let a = a1 | (a2 << 12) | (a3 >> 12);
    let b1 = a & 0xFF00_FF00_00FF_00FF;
    let b2 = a & 0x00FF_00FF_0000_0000;
    let b3 = a & 0x0000_0000_FF00_FF00;
    b1 | (b2 >> 24) | (b3 << 24)
}

// ---------------------------------------------------------------------------
// 方向
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dir {
    Up = 0,
    Down = 1,
    Left = 2,
    Right = 3,
}

pub const DIRS: [Dir; 4] = [Dir::Up, Dir::Down, Dir::Left, Dir::Right];

impl Dir {
    pub fn from_char(c: char) -> Option<Dir> {
        match c {
            'w' | 'W' | 'k' | 'K' => Some(Dir::Up),
            's' | 'S' | 'j' | 'J' => Some(Dir::Down),
            'a' | 'A' | 'h' | 'H' => Some(Dir::Left),
            'd' | 'D' | 'l' | 'L' => Some(Dir::Right),
            _ => None,
        }
    }

    pub const fn bit(self) -> u64 {
        256u64 << self as u32
    }

    pub const fn name(self) -> &'static str {
        match self {
            Dir::Up => "Up",
            Dir::Down => "Down",
            Dir::Left => "Left",
            Dir::Right => "Right",
        }
    }
}

// ---------------------------------------------------------------------------
// 移动
// ---------------------------------------------------------------------------

/// 向左移动，返回 (新棋盘, 得分)。
#[inline]
pub fn move_left(b: u64) -> (u64, u32) {
    let mut nb = 0u64;
    let mut sc = 0u32;
    let mut i = 0u32;
    while i < 4 {
        let row = ((b >> (i * 16)) & 0xFFFF) as u16;
        let e = ROW_LEFT[row as usize];
        nb |= (((e >> 16) as u64) & 0xFFFF) << (i * 16);
        sc += e & 0xFFFF;
        i += 1;
    }
    (nb, sc)
}

/// 向右移动。
#[inline]
pub fn move_right(b: u64) -> (u64, u32) {
    let mut nb = 0u64;
    let mut sc = 0u32;
    let mut i = 0u32;
    while i < 4 {
        let row = reverse_row(((b >> (i * 16)) & 0xFFFF) as u16);
        let e = ROW_LEFT[row as usize];
        let moved = reverse_row(((e >> 16) as u16) & 0xFFFF);
        nb |= (moved as u64) << (i * 16);
        sc += e & 0xFFFF;
        i += 1;
    }
    (nb, sc)
}

#[inline]
pub fn move_up(b: u64) -> (u64, u32) {
    let (nb, sc) = move_left(transpose(b));
    (transpose(nb), sc)
}

#[inline]
pub fn move_down(b: u64) -> (u64, u32) {
    let (nb, sc) = move_right(transpose(b));
    (transpose(nb), sc)
}

#[inline]
pub fn apply_move(b: u64, dir: Dir) -> (u64, u32) {
    match dir {
        Dir::Left => move_left(b),
        Dir::Right => move_right(b),
        Dir::Up => move_up(b),
        Dir::Down => move_down(b),
    }
}

/// 该方向是否有效（会改变棋盘）。
#[inline]
pub fn can_move(b: u64, dir: Dir) -> bool {
    apply_move(b, dir).0 != b
}

#[inline]
pub fn any_move(b: u64) -> bool {
    DIRS.iter().any(|&d| can_move(b, d))
}

// ---------------------------------------------------------------------------
// 格子访问
// ---------------------------------------------------------------------------

#[inline(always)]
pub const fn cell(b: u64, i: i32) -> u8 {
    ((b >> (i * 4)) & 0xF) as u8
}

#[inline(always)]
pub const fn set_cell(b: u64, i: i32, r: u8) -> u64 {
    let shift = i * 4;
    (b & !(0xFu64 << shift)) | ((r as u64) << shift)
}

/// rank -> 真实数值。
#[inline(always)]
pub const fn tile_value(rank: u8) -> u32 {
    if rank == 0 {
        0
    } else {
        1u32 << rank
    }
}

#[inline]
pub fn empty_count(b: u64) -> u32 {
    let mut n = 0;
    let mut i = 0;
    while i < CELLS {
        if (b >> (i * 4)) & 0xF == 0 {
            n += 1;
        }
        i += 1;
    }
    n
}

#[inline]
pub fn max_rank(b: u64) -> u8 {
    let mut m = 0u8;
    let mut i = 0;
    while i < CELLS {
        let r = ((b >> (i * 4)) & 0xF) as u8;
        if r > m {
            m = r;
        }
        i += 1;
    }
    m
}

#[inline]
pub fn max_tile(b: u64) -> u32 {
    tile_value(max_rank(b))
}

/// 棋盘上所有块的值之和（游戏里的"总分上限"参考，非计分）。
#[inline]
pub fn tile_sum(b: u64) -> u64 {
    let mut s = 0u64;
    let mut i = 0;
    while i < CELLS {
        let r = ((b >> (i * 4)) & 0xF) as u32;
        if r > 0 {
            s += 1u64 << r;
        }
        i += 1;
    }
    s
}

// ---------------------------------------------------------------------------
// 随机 / 生成
// ---------------------------------------------------------------------------

/// xorshift64* 伪随机数发生器（够快，可复现）。
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    #[inline]
    pub fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    /// 90% 出 2（rank 1），10% 出 4（rank 2）。
    #[inline]
    pub fn next_tile(&mut self) -> u8 {
        if self.unit() < 0.9 {
            1
        } else {
            2
        }
    }
}

/// 收集所有空格位置。
#[inline]
pub fn empty_cells(b: u64) -> Vec<i32> {
    let mut v = Vec::with_capacity(4);
    let mut i = 0;
    while i < CELLS as i32 {
        if cell(b, i) == 0 {
            v.push(i);
        }
        i += 1;
    }
    v
}

/// 在随机空格放下一个 2/4，返回是否成功（棋盘已满则失败）。
#[inline]
pub fn spawn_random(b: &mut u64, rng: &mut Rng) -> bool {
    let empties = empty_cells(*b);
    if empties.is_empty() {
        return false;
    }
    let idx = empties[rng.below(empties.len() as u64) as usize];
    *b = set_cell(*b, idx, rng.next_tile());
    true
}

pub fn spawn_two(b: &mut u64, rng: &mut Rng) {
    spawn_random(b, rng);
    spawn_random(b, rng);
}

// ---------------------------------------------------------------------------
// 展示
// ---------------------------------------------------------------------------

pub fn tile_string(rank: u8) -> String {
    if rank == 0 {
        ".".to_string()
    } else {
        tile_value(rank).to_string()
    }
}

impl fmt::Display for Board {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = String::new();
        s.push_str("+------+------+------+------+\n");
        for r in 0..4 {
            s.push('|');
            for c in 0..4 {
                let t = tile_string(cell(self.bits, r * 4 + c));
                s.push_str(&format!("{:^6}|", t));
            }
            s.push('\n');
            s.push_str("+------+------+------+------+\n");
        }
        write!(f, "{}", s)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Board {
    pub bits: u64,
}

impl Board {
    pub fn new() -> Self {
        Board { bits: 0 }
    }

    pub fn from_rows(rows: [[u8; 4]; 4]) -> Self {
        let mut b = 0u64;
        for r in 0..4 {
            for c in 0..4 {
                b = set_cell(b, (r * 4 + c) as i32, rows[r][c]);
            }
        }
        Board { bits: b }
    }

    /// 用真实数值建棋盘（值必须是 2 的幂，否则按 log2 向下取整处理）。
    pub fn from_values(vals: [[u32; 4]; 4]) -> Self {
        let mut b = 0u64;
        for r in 0..4 {
            for c in 0..4 {
                let v = vals[r][c];
                let rank = if v == 0 { 0 } else { (31 - v.leading_zeros()) as u8 };
                b = set_cell(b, (r * 4 + c) as i32, rank);
            }
        }
        Board { bits: b }
    }

    pub fn new_game(rng: &mut Rng) -> Self {
        let mut b = 0u64;
        spawn_two(&mut b, rng);
        Board { bits: b }
    }

    pub fn cell(&self, i: i32) -> u8 {
        cell(self.bits, i)
    }

    pub fn empty_count(&self) -> u32 {
        empty_count(self.bits)
    }

    pub fn max_rank(&self) -> u8 {
        max_rank(self.bits)
    }

    pub fn max_tile(&self) -> u32 {
        max_tile(self.bits)
    }

    pub fn can_move(&self, dir: Dir) -> bool {
        can_move(self.bits, dir)
    }

    pub fn any_move(&self) -> bool {
        any_move(self.bits)
    }

    pub fn mv(&self, dir: Dir) -> (Board, u32) {
        let (nb, sc) = apply_move(self.bits, dir);
        (Board { bits: nb }, sc)
    }

    pub fn spawn_random(&mut self, rng: &mut Rng) -> bool {
        spawn_random(&mut self.bits, rng)
    }

    /// 走一步并生成新块。返回 (得分, 是否有效)。
    pub fn step(&mut self, dir: Dir, rng: &mut Rng) -> (u32, bool) {
        let (nb, sc) = apply_move(self.bits, dir);
        if nb == self.bits {
            return (0, false);
        }
        self.bits = nb;
        spawn_random(&mut self.bits, rng);
        (sc, true)
    }
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn row_val(b: u64, r: i32) -> [u8; 4] {
        let mut out = [0u8; 4];
        for c in 0..4 {
            out[c as usize] = cell(b, r * 4 + c);
        }
        out
    }

    fn board_of(rows: [[u8; 4]; 4]) -> u64 {
        Board::from_rows(rows).bits
    }

    #[test]
    fn left_merge_basic() {
        let b = board_of([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        let (nb, sc) = move_left(b);
        assert_eq!(row_val(nb, 0), [2, 0, 0, 0]);
        assert_eq!(sc, 4);
    }

    #[test]
    fn left_merge_triple() {
        let b = board_of([[1, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        let (nb, sc) = move_left(b);
        assert_eq!(row_val(nb, 0), [2, 1, 0, 0]);
        assert_eq!(sc, 4);
    }

    #[test]
    fn left_merge_quad() {
        let b = board_of([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        let (nb, sc) = move_left(b);
        assert_eq!(row_val(nb, 0), [2, 2, 0, 0]);
        assert_eq!(sc, 8);
    }

    #[test]
    fn left_no_double_merge() {
        // 4 2 2 0 -> 4 4 0 0（不能连锁合并成 8）
        let b = board_of([[2, 1, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        let (nb, sc) = move_left(b);
        assert_eq!(row_val(nb, 0), [2, 2, 0, 0]);
        assert_eq!(sc, 4);
    }

    #[test]
    fn right_merge() {
        let b = board_of([[0, 0, 1, 1], [1, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        let (nb, sc) = move_right(b);
        assert_eq!(row_val(nb, 0), [0, 0, 0, 2]);
        assert_eq!(row_val(nb, 1), [0, 0, 1, 2]);
        assert_eq!(sc, 4);
    }

    #[test]
    fn up_and_down() {
        let b = board_of([[1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]]);
        let (up, sc) = move_up(b);
        assert_eq!(cell(up, 0), 2);
        assert_eq!(cell(up, 4), 2);
        assert_eq!(sc, 4);

        // 列 0 = [2,2,4,0] 向下压：底行两个 4（rank2），得分 4
        let b2 = board_of([[1, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]]);
        let (dn, sc2) = move_down(b2);
        assert_eq!(cell(dn, 12), 2);
        assert_eq!(cell(dn, 8), 2);
        assert_eq!(cell(dn, 4), 0);
        assert_eq!(sc2, 4);
    }

    #[test]
    fn transpose_involution() {
        for seed in 0..200u64 {
            let mut rng = Rng::new(seed);
            let mut b = 0u64;
            for i in 0..16 {
                b = set_cell(b, i, (rng.below(6) as u8));
            }
            assert_eq!(transpose(transpose(b)), b);
            // 转置后 cell(r,c) == 原 cell(c,r)
            for r in 0..4 {
                for c in 0..4 {
                    assert_eq!(cell(transpose(b), r * 4 + c), cell(b, c * 4 + r));
                }
            }
        }
    }

    #[test]
    fn reverse_row_involution() {
        for v in 0..65536u32 {
            assert_eq!(reverse_row(reverse_row(v as u16)), v as u16);
        }
    }

    #[test]
    fn score_matches_rule() {
        // 两个 2 合并得 4，加 4 分
        let b = board_of([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        assert_eq!(move_left(b).1, 4);
        // 4 4 -> 8, 得 8 分
        let b = board_of([[2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]);
        assert_eq!(move_left(b).1, 8);
    }

    #[test]
    fn random_games_terminate() {
        for seed in 0..64u64 {
            let mut rng = Rng::new(seed);
            let mut b = Board::new_game(&mut rng);
            let mut steps = 0;
            while b.any_move() && steps < 100000 {
                let dir = DIRS[(rng.below(4)) as usize];
                b.step(dir, &mut rng);
                steps += 1;
            }
            assert!(steps < 100000, "game did not terminate");
            assert!(empty_count(b.bits) == 0 || !any_move(b.bits));
        }
    }

    #[test]
    fn spawn_keeps_population() {
        let mut rng = Rng::new(7);
        let mut b = Board::new_game(&mut rng);
        assert_eq!(b.empty_count(), 14);
        assert_eq!(tile_sum(b.bits), 4);
    }
}
