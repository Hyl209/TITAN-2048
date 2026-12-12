//! 训练器：用交叉熵方法（CEM / 进化策略）优化评估函数的线性权重。
//!
//! 思路：
//!   1. 把权重当成一个多维参数向量，维护高斯分布 N(mu, sigma^2)。
//!   2. 每代采样 pop 组权重，每组跑 games 局 2048，拿平均适应度。
//!   3. 取最好的 elite 组，用它们的均值/方差更新分布。
//!   4. 不断收窄，直到 sigma 触底或达到代数上限。
//!
//! 适应度 = 最大块 rank * 1000 + 得分 / 100（主看能不能冲到更高块，得分做平滑）。

use crate::ai::{play_game_with, GameOutcome, Search, Weights, NFEAT, FEAT_NAMES};
use crate::engine::Rng;
use std::io::Write;

pub struct TrainCfg {
    pub gens: u32,
    pub pop: usize,
    pub elite: usize,
    pub games: usize,
    pub depth: u8,
    pub seed: u64,
    pub threads: usize,
    pub tt_bits: u32,
    pub init: Weights,
    pub init_std: f64,
    pub min_std: f64,
    pub val_games: usize,
    pub val_depth: u8,
    pub log_path: Option<String>,
    pub out_path: String,
}

impl TrainCfg {
    pub fn new(init: Weights) -> Self {
        TrainCfg {
            gens: 30,
            pop: 32,
            elite: 8,
            games: 4,
            depth: 2,
            seed: 2024,
            threads: 8,
            tt_bits: 17,
            init,
            init_std: 0.6,
            min_std: 0.05,
            val_games: 8,
            val_depth: 2,
            log_path: Some("training_log.csv".to_string()),
            out_path: "weights.txt".to_string(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrainReport {
    pub gens_run: u32,
    pub best_fitness: f64,
    pub best_weights: Option<Weights>,
    pub history: Vec<GenStat>,
}

#[derive(Clone, Debug, Default)]
pub struct GenStat {
    pub gen: u32,
    pub best_fit: f64,
    pub mean_fit: f64,
    pub elite_fit: f64,
    pub val_score: f64,
    pub val_max_tile: u32,
    pub sigma_mean: f64,
    pub secs: f64,
}

fn gauss(rng: &mut Rng) -> f64 {
    let u1 = rng.unit().max(1e-12);
    let u2 = rng.unit();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn mix_seed(base: u64, gen: u32, who: u32, game: u32) -> u64 {
    let mut x = base
        ^ ((gen as u64) << 40)
        ^ ((who as u64) << 20)
        ^ (game as u64);
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

fn eval_single(w: Weights, games: usize, depth: u8, base_seed: u64, tt_bits: u32) -> (f64, f64, u32) {
    let mut search = Search::new(w, tt_bits);
    let mut score_sum = 0f64;
    let mut fit_sum = 0f64;
    let mut max_tile = 0u32;
    for g in 0..games {
        let res: GameOutcome = play_game_with(depth, mix_seed(base_seed, 0xFFFF, 0, g as u32), &mut search);
        score_sum += res.score as f64;
        fit_sum += res.fitness();
        max_tile = max_tile.max(res.max_tile);
    }
    (
        fit_sum / games as f64,
        score_sum / games as f64,
        max_tile,
    )
}

/// 并行评估整个种群。
fn eval_population(pop: &[Weights], cfg: &TrainCfg, gen: u32) -> Vec<f64> {
    let n = pop.len();
    let threads = cfg.threads.max(1).min(n);
    let chunk = n.div_ceil(threads);
    let mut fits = vec![0.0f64; n];

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (ci, part) in pop.chunks(chunk).enumerate() {
            let start = ci * chunk;
            let _ = start;
            let cfg_ref = cfg;
            handles.push(scope.spawn(move || {
                let mut search = Search::new(part[0], cfg_ref.tt_bits);
                let mut out: Vec<f64> = Vec::with_capacity(part.len());
                for w in part.iter() {
                    search.set_weights(*w);
                    let mut total = 0.0;
                    for g in 0..cfg_ref.games {
                        // 同代所有个体共用同一批种子：评估差异只来自策略本身，
                        // 而不是"谁的初始棋盘运气好"，这是标准的公共随机数方差缩减。
                        let seed = mix_seed(cfg_ref.seed, gen, 0, g as u32);
                        let res = play_game_with(cfg_ref.depth, seed, &mut search);
                        total += res.fitness();
                    }
                    out.push(total / cfg_ref.games as f64);
                }
                (start, out)
            }));
        }
        for h in handles {
            let (start, out) = h.join().expect("训练线程 panic");
            for (k, v) in out.into_iter().enumerate() {
                fits[start + k] = v;
            }
        }
    });

    fits
}

pub fn train(cfg: &TrainCfg) -> TrainReport {
    let mut rng = Rng::new(cfg.seed ^ 0x5EED_2048);
    let mut mu = cfg.init.w;
    let mut sigma = [cfg.init_std; NFEAT];
    let mut report = TrainReport::default();

    let mut log: Option<std::fs::File> = cfg.log_path.as_ref().and_then(|p| std::fs::File::create(p).ok());
    if let Some(f) = log.as_mut() {
        let _ = writeln!(
            f,
            "gen,best_fit,mean_fit,elite_fit,val_score,val_max_tile,sigma_mean,secs"
        );
    }

    println!("== CEM 训练开始 ==");
    println!(
        "代数 {} | 种群 {} | 精英 {} | 每个体 {} 局 | 搜索深度 {} | 线程 {}",
        cfg.gens, cfg.pop, cfg.elite, cfg.games, cfg.depth, cfg.threads
    );
    let w0 = Weights::from_array(mu);
    println!("初始权重: {}", w0.to_line());

    for gen in 0..cfg.gens {
        let t0 = std::time::Instant::now();

        // 1) 从当前分布采样一代
        let mut pop: Vec<Weights> = Vec::with_capacity(cfg.pop);
        for _ in 0..cfg.pop {
            let mut w = [0.0f64; NFEAT];
            for i in 0..NFEAT {
                w[i] = mu[i] + sigma[i] * gauss(&mut rng);
            }
            pop.push(Weights::from_array(w));
        }

        // 2) 评估
        let fits = eval_population(&pop, cfg, gen);

        // 3) 排序
        let mut order: Vec<usize> = (0..cfg.pop).collect();
        order.sort_by(|&a, &b| {
            fits[b]
                .partial_cmp(&fits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let elite_n = cfg.elite.clamp(1, cfg.pop);

        if fits[order[0]] > report.best_fitness {
            report.best_fitness = fits[order[0]];
            report.best_weights = Some(pop[order[0]]);
        }

        let mean_fit = fits.iter().sum::<f64>() / fits.len() as f64;
        let elite_fit = order[..elite_n].iter().map(|&k| fits[k]).sum::<f64>() / elite_n as f64;

        // 4) 更新分布（带一点惯性，避免过早塌缩）
        let mut new_mu = [0.0f64; NFEAT];
        let mut new_sigma = [0.0f64; NFEAT];
        for i in 0..NFEAT {
            let m = order[..elite_n].iter().map(|&k| pop[k].w[i]).sum::<f64>() / elite_n as f64;
            let v = order[..elite_n]
                .iter()
                .map(|&k| (pop[k].w[i] - m).powi(2))
                .sum::<f64>()
                / elite_n as f64;
            new_mu[i] = m;
            new_sigma[i] = v.sqrt().max(cfg.min_std);
        }
        for i in 0..NFEAT {
            mu[i] = 0.75 * new_mu[i] + 0.25 * mu[i];
            sigma[i] = (0.75 * new_sigma[i] + 0.25 * sigma[i]).max(cfg.min_std);
        }

        // 5) 用当前均值验一把
        let cur = Weights::from_array(mu);
        let (_vf, vs, vt) = eval_single(
            cur,
            cfg.val_games,
            cfg.val_depth,
            cfg.seed ^ (gen as u64),
            cfg.tt_bits,
        );
        let _ = &vs;

        let sigma_mean = sigma.iter().sum::<f64>() / NFEAT as f64;
        let secs = t0.elapsed().as_secs_f64();

        let stat = GenStat {
            gen,
            best_fit: fits[order[0]],
            mean_fit,
            elite_fit,
            val_score: vs,
            val_max_tile: vt,
            sigma_mean,
            secs,
        };
        println!(
            "gen {:>3} | 最优 {:>10.1} | 均值 {:>10.1} | 精英 {:>10.1} | 验证 分 {:>8.0} 块 {:>6} | sigma {:.3} | {:>5.1}s",
            gen, stat.best_fit, mean_fit, elite_fit, vs, vt, sigma_mean, secs
        );
        println!("        当前均值权重: {}", cur.to_line());
        if let Some(f) = log.as_mut() {
            let _ = writeln!(
                f,
                "{},{:.3},{:.3},{:.3},{:.0},{},{:.4},{:.2}",
                gen, stat.best_fit, mean_fit, elite_fit, vs, vt, sigma_mean, secs
            );
            let _ = f.flush();
        }
        report.history.push(stat);
        report.gens_run = gen + 1;

        // 每代把当前最优写盘，训练中断也不至于全丢
        if let Some(bw) = report.best_weights {
            let _ = save_weights(&cfg.out_path, &bw);
        }
    }

    if report.best_weights.is_none() {
        report.best_weights = Some(Weights::from_array(mu));
    }
    let bw = report.best_weights.unwrap();
    let _ = save_weights(&cfg.out_path, &bw);
    println!();
    println!("训练完成，最优适应度 {:.1}", report.best_fitness);
    println!("最优权重: {}", bw.to_line());
    print_weights_table(&bw);
    println!("权重已写入 {}", cfg.out_path);
    report
}

pub fn print_weights_table(w: &Weights) {
    println!("{:<10} {:>10}", "特征", "权重");
    for i in 0..NFEAT {
        println!("{:<10} {:>10.4}", FEAT_NAMES[i], w.w[i]);
    }
}

pub fn save_weights(path: &str, w: &Weights) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "# game2048 expectimax weights ({} 维特征)", NFEAT)?;
    writeln!(f, "# {}", FEAT_NAMES.join(" "))?;
    writeln!(f, "{}", w.to_line())?;
    Ok(())
}

pub fn load_weights(path: &str) -> Option<Weights> {
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if let Some(w) = Weights::from_line(l) {
            return Some(w);
        }
    }
    None
}
