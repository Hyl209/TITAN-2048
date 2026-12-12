//! 命令行入口：play / watch / bench / train。
use crate::ai::{play_game_with, Search, Weights};
use crate::engine::{Board, Dir, Rng};
use crate::render;
use crate::train::{load_weights, print_weights_table, train, TrainCfg};

pub struct Args {
    pub cmd: String,
    pub rest: Vec<String>,
}

pub fn parse_args() -> Args {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() {
        return Args {
            cmd: "help".into(),
            rest: vec![],
        };
    }
    Args {
        cmd: argv[0].clone(),
        rest: argv[1..].to_vec(),
    }
}

pub fn opt_f64(rest: &[String], name: &str, default: f64) -> f64 {
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        if a == name {
            if i + 1 < rest.len() {
                if let Ok(x) = rest[i + 1].parse::<f64>() {
                    return x;
                }
            }
        }
        if let Some(v) = a.strip_prefix(&format!("{}=", name)) {
            if let Ok(x) = v.parse::<f64>() {
                return x;
            }
        }
        i += 1;
    }
    default
}

pub fn opt_u64(rest: &[String], name: &str, default: u64) -> u64 {
    opt_f64(rest, name, default as f64) as u64
}

pub fn opt_str(rest: &[String], name: &str, default: &str) -> String {
    let mut i = 0;
    while i < rest.len() {
        let a = &rest[i];
        if a == name && i + 1 < rest.len() {
            return rest[i + 1].clone();
        }
        if let Some(v) = a.strip_prefix(&format!("{}=", name)) {
            return v.to_string();
        }
        i += 1;
    }
    default.to_string()
}

fn load_or_handcrafted(rest: &[String]) -> (Weights, String) {
    let path = opt_str(rest, "--weights", "weights.txt");
    if let Some(w) = load_weights(&path) {
        (w, path)
    } else {
        (Weights::handcrafted(), "（内置手工权重）".to_string())
    }
}

/// 可以喂给搜索的评估器工厂：线性权重，或训练好的 n-tuple 网络。
#[derive(Clone)]
pub enum EvalSrc {
    Linear(Weights),
    Net(crate::learn::NTuple),
    Ensemble(Vec<crate::learn::NTuple>),
}

impl EvalSrc {
    fn make(&self, tt_bits: u32) -> Search {
        match self {
            EvalSrc::Linear(w) => Search::new(*w, tt_bits),
            EvalSrc::Net(n) => Search::new_net(n.clone(), tt_bits),
            EvalSrc::Ensemble(v) => Search::new_ensemble(v.clone(), tt_bits),
        }
    }
}

fn load_eval(rest: &[String]) -> (EvalSrc, String) {
    let nets = opt_str(rest, "--nets", "");
    if !nets.is_empty() {
        let mut loaded = Vec::new();
        for p in nets.split(',') {
            let p = p.trim();
            if let Some(n) = crate::learn::NTuple::load(p) {
                loaded.push(n);
            } else {
                println!("（无法加载 {}）", p);
            }
        }
        if !loaded.is_empty() {
            return (EvalSrc::Ensemble(loaded), format!("网络集成 {}", nets));
        }
    }
    let net_path = opt_str(rest, "--net", "");
    if !net_path.is_empty() {
        if let Some(net) = crate::learn::NTuple::load(&net_path) {
            return (EvalSrc::Net(net), format!("n-tuple 网络 {}", net_path));
        }
        println!("（无法加载 {}，退回线性权重）", net_path);
    }
    let (w, src) = load_or_handcrafted(rest);
    (EvalSrc::Linear(w), src)
}

pub fn run() {
    let args = parse_args();
    match args.cmd.as_str() {
        "play" => play(),
        "watch" => watch(&args.rest),
        "bench" => bench(&args.rest),
        "train" => train_cmd(&args.rest),
        "weights" => show_weights(&args.rest),
        "replay" => replay_cmd(&args.rest),
        "learn" => learn_cmd(&args.rest),
        "help" | "--help" | "-h" => help(),
        other => {
            println!("未知命令: {}", other);
            help();
        }
    }
}

fn help() {
    println!("game2048 —— Rust 写的 2048 + 训练出来的 expectimax AI");
    println!();
    println!("命令:");
    println!("  play                     人类游玩（输入 w/a/s/d，回车确认，q 退出）");
    println!("  watch                    看 AI 打一局，逐步演示");
    println!("    --depth 3              搜索深度（默认 3）");
    println!("    --delay 40             每步间隔毫秒（默认 40，0 = 不等待）");
    println!("    --max-steps 0          最多演示多少步（0 = 打到输为止）");
    println!("    --weights weights.txt  权重文件");
    println!("  bench                    批量评测 AI 表现");
    println!("    --games 20 --depth 3 --threads 16 --weights weights.txt");
    println!("  train                    训练权重（CEM）");
    println!("    --gens 30 --pop 32 --elite 8 --games 4 --depth 2");
    println!("    --threads 16 --seed 2024 --std 0.6 --out weights.txt");
    println!("  weights                  打印当前权重表");
    println!("  replay                   导出一局 AI 回放（自包含 HTML，双击可看）");
    println!("    --depth 2 --seed 11 --out replay.html --max-frames 3000");
    println!("  learn                    训练 n-tuple 网络（TD 学习，冲 8192 用这个）");
    println!("    --threads 16 --rounds 100 --games 2000 --alpha 0.1 --out ntuple.bin");
    println!("    --net ntuple.bin       从此前的网络继续训练");
}

// ---------------------------------------------------------------------------

fn play() {
    let mut rng = Rng::new(42);
    let mut board = Board::new_game(&mut rng);
    let mut score: u32 = 0;
    println!("{}", render::board_text(&board));
    loop {
        println!("得分 {}  (w/a/s/d 移动, q 退出)", score);
        let line = match render::read_line() {
            Ok(l) => l,
            Err(_) => break,
        };
        if line == "q" || line == "quit" {
            break;
        }
        let mut moved = false;
        for ch in line.chars() {
            if let Some(dir) = Dir::from_char(ch) {
                let (sc, ok) = board.step(dir, &mut rng);
                if ok {
                    score += sc;
                    moved = true;
                    render::clear_screen();
                    println!("{}", render::board_text(&board));
                    break;
                }
            }
        }
        if !moved && !line.is_empty() {
            println!("（这一步没动：棋盘没有变化）");
        }
    }
    println!("终点得分: {}  最大块: {}", score, board.max_tile());
}

fn watch(rest: &[String]) {
    let (ev, src) = load_eval(rest);
    let depth = opt_u64(rest, "--depth", 3) as u8;
    let delay = opt_u64(rest, "--delay", 40);
    let seed = opt_u64(rest, "--seed", 7);
    let max_steps = opt_u64(rest, "--max-steps", 0);

    let mut search = ev.make(19);
    let mut rng = Rng::new(seed);
    let mut board = Board::new_game(&mut rng);
    let mut score: u32 = 0;

    render::clear_screen();
    println!(
        "权重: {}   搜索深度: {}   (Ctrl+C 退出)",
        src, depth
    );
    println!("{}", render::board_text(&board));

    let mut step = 0u32;
    loop {
        let mv = match search.best_move(board.bits, depth) {
            Some((d, v)) => (d, v),
            None => break,
        };
        let _ = mv.1;
        let (sc, ok) = board.step(mv.0, &mut rng);
        if !ok {
            break;
        }
        score += sc;
        step += 1;

        render::clear_screen();
        println!(
            "权重: {}   深度: {}   步数: {}   得分: {}   最大块: {}   方向: {}",
            src,
            depth,
            step,
            score,
            board.max_tile(),
            mv.0.name()
        );
        println!("{}", render::board_text(&board));
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
        if max_steps > 0 && step >= max_steps as u32 {
            println!("（到达 --max-steps 上限，提前结束）");
            break;
        }
    }

    println!("结束：得分 {}  最大块 {}  步数 {}", score, board.max_tile(), step);
}

fn bench(rest: &[String]) {
    let (ev, src) = load_eval(rest);
    let games = opt_u64(rest, "--games", 20).max(1) as usize;
    let depth = opt_u64(rest, "--depth", 3) as u8;
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(4);
    let threads = opt_u64(rest, "--threads", default_threads).max(1) as usize;
    let seed = opt_u64(rest, "--seed", 1);
    let tt_bits = opt_u64(rest, "--tt-bits", 20).clamp(12, 24) as u32;
    let adaptive = rest.iter().any(|a| a == "--adaptive");
    let mc_samples = opt_u64(rest, "--mc-samples", 0) as usize;

    println!("== AI 评测 ==");
    println!(
        "权重: {} | 深度 {}{} | MC 采样 {} | {} 局 | {} 线程 | 种子 {} | TT 2^{}",
        src,
        depth,
        if adaptive { "（空位<=2 时 +1）" } else { "" },
        if mc_samples > 0 { mc_samples as i64 } else { -1 },
        games,
        threads,
        seed,
        tt_bits
    );

    let t0 = std::time::Instant::now();
    let counter = std::sync::atomic::AtomicUsize::new(0);

    let (results, nodes) = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let counter = &counter;
            let ev = ev.clone();
            handles.push(scope.spawn(move || {
                let mut search = ev.make(tt_bits);
                search.adaptive = adaptive;
                search.mc_samples = mc_samples;
                let mut local = Vec::new();
                let mut i = t;
                let mut nodes = 0u64;
                while i < games {
                    let s = seed.wrapping_add((i as u64).wrapping_mul(7919));
                    let res = play_game_with(depth, s, &mut search);
                    nodes += search.nodes;
                    let n = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    println!(
                        "[{:>3}/{}] 分数 {:>8}  最大块 {:>6}  步数 {:>5}",
                        n, games, res.score, res.max_tile, res.steps
                    );
                    local.push(res);
                    i += threads;
                }
                (local, nodes)
            }));
        }
        let mut all = Vec::new();
        let mut nodes_total = 0u64;
        for h in handles {
            let (local, n) = h.join().expect("评测线程 panic");
            nodes_total += n;
            all.extend(local);
        }
        (all, nodes_total)
    });

    let n = results.len() as f64;
    let total: u64 = results.iter().map(|r| r.score as u64).sum();
    let best_score = results.iter().map(|r| r.score).max().unwrap_or(0);
    let avg = total as f64 / n;
    let avg_steps = results.iter().map(|r| r.steps as f64).sum::<f64>() / n;
    let avg_tile = results.iter().map(|r| r.max_tile as f64).sum::<f64>() / n;

    let mut dist: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for r in &results {
        *dist.entry(r.max_tile).or_insert(0) += 1;
    }
    let ge = |t: u32| results.iter().filter(|r| r.max_tile >= t).count() as f64 / n * 100.0;

    let secs = t0.elapsed().as_secs_f64();
    println!();
    println!("平均得分: {:.0}   最高分: {}   平均最大块: {:.0}", avg, best_score, avg_tile);
    println!("平均步数: {:.0}   总耗时 {:.1}s   搜索节点 {:.1}M  ({:.2}M/s)", avg_steps, secs, nodes as f64 / 1e6, nodes as f64 / secs / 1e6);
    println!("达到 1024: {:.0}%  2048: {:.0}%  4096: {:.0}%  8192: {:.0}%  16384: {:.0}%",
        ge(1024), ge(2048), ge(4096), ge(8192), ge(16384));
    let mut dist_line = String::new();
    for (k, v) in dist.iter() {
        dist_line.push_str(&format!("{}×{} ", k, v));
    }
    println!("最大块分布: {}", dist_line.trim_end());
}

fn train_cmd(rest: &[String]) {
    let start = load_weights("weights.txt").unwrap_or_else(Weights::handcrafted);
    let mut cfg = TrainCfg::new(start);
    cfg.gens = opt_u64(rest, "--gens", cfg.gens as u64) as u32;
    cfg.pop = opt_u64(rest, "--pop", cfg.pop as u64) as usize;
    cfg.elite = opt_u64(rest, "--elite", cfg.elite as u64) as usize;
    cfg.games = opt_u64(rest, "--games", cfg.games as u64) as usize;
    cfg.depth = opt_u64(rest, "--depth", cfg.depth as u64) as u8;
    cfg.val_depth = cfg.depth;
    cfg.val_games = opt_u64(rest, "--val-games", cfg.val_games as u64) as usize;
    cfg.seed = opt_u64(rest, "--seed", cfg.seed);
    let default_threads = std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(4);
    cfg.threads = opt_u64(rest, "--threads", default_threads) as usize;
    cfg.init_std = opt_f64(rest, "--std", cfg.init_std);
    cfg.min_std = opt_f64(rest, "--min-std", cfg.min_std);
    cfg.out_path = opt_str(rest, "--out", &cfg.out_path);
    let log = opt_str(rest, "--log", "training_log.csv");
    cfg.log_path = if log == "none" { None } else { Some(log) };
    if rest.iter().any(|a| a == "--reset") {
        cfg.init = Weights::handcrafted();
    }

    let report = train(&cfg);
    let mut md = String::new();
    md.push_str("# 2048 训练记录\n\n");
    md.push_str(&format!(
        "CEM | 代数 {} | 种群 {} | 精英 {} | 每代每体 {} 局 | 搜索深度 {} | 线程 {}\n\n",
        cfg.gens, cfg.pop, cfg.elite, cfg.games, cfg.depth, cfg.threads
    ));
    md.push_str("| gen | 最优适应度 | 种群均值 | 精英均值 | 验证得分 | 验证最大块 | sigma | 耗时(s) |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for g in &report.history {
        md.push_str(&format!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.0} | {} | {:.3} | {:.1} |\n",
            g.gen, g.best_fit, g.mean_fit, g.elite_fit, g.val_score, g.val_max_tile, g.sigma_mean, g.secs
        ));
    }
    if let Some(w) = report.best_weights {
        md.push_str("\n## 最优权重\n\n");
        md.push_str("| 特征 | 权重 |\n|---|---:|\n");
        for i in 0..crate::ai::NFEAT {
            md.push_str(&format!("| {} | {:.4} |\n", crate::ai::FEAT_NAMES[i], w.w[i]));
        }
    }
    let _ = std::fs::write("training_report.md", md);
    if let Some(w) = report.best_weights {
        print_weights_table(&w);
    }
    println!("训练记录已写入 training_report.md");
}

fn replay_cmd(rest: &[String]) {
    let (ev, src) = load_eval(rest);
    let depth = opt_u64(rest, "--depth", 2) as u8;
    let seed = opt_u64(rest, "--seed", 11);
    let out = opt_str(rest, "--out", "replay.html");
    let max_frames = opt_u64(rest, "--max-frames", 4000) as usize;
    println!("录制中…… 权重 {} 深度 {}", src, depth);
    let search = ev.make(19);
    match crate::replay::record_and_write(&out, search, depth, seed, max_frames) {
        Ok((score, tile)) => println!(
            "已写入 {}：得分 {}，最大块 {}。浏览器打开即可播放。",
            out, score, tile
        ),
        Err(e) => println!("写文件失败: {}", e),
    }
}

fn learn_cmd(rest: &[String]) {
    let mut cfg = crate::learn::LearnCfg::new();
    cfg.threads = opt_u64(rest, "--threads", cfg.threads as u64) as usize;
    cfg.rounds = opt_u64(rest, "--rounds", cfg.rounds as u64) as u32;
    cfg.games_per_round = opt_u64(rest, "--games", cfg.games_per_round);
    cfg.alpha0 = opt_f64(rest, "--alpha", cfg.alpha0 as f64) as f32;
    cfg.epsilon = opt_f64(rest, "--epsilon", cfg.epsilon as f64) as f32;
    cfg.seed = opt_u64(rest, "--seed", cfg.seed);
    cfg.out = opt_str(rest, "--out", &cfg.out);
    cfg.eval_games = opt_u64(rest, "--eval-games", cfg.eval_games as u64) as usize;
    let net_in = opt_str(rest, "--net", "");
    if !net_in.is_empty() {
        cfg.net_path = Some(net_in);
    }
    let init_from = opt_str(rest, "--init-from", "");
    if !init_from.is_empty() {
        cfg.init_from = Some(init_from);
    }
    cfg.start_prob = opt_f64(rest, "--start-prob", cfg.start_prob as f64) as f32;
    cfg.deep_policy = rest.iter().any(|a| a == "--deep-policy");
    cfg.search_target = rest.iter().any(|a| a == "--search-target");
    cfg.use_n7 = rest.iter().any(|a| a == "--n7");
    cfg.freeze_base = rest.iter().any(|a| a == "--freeze-base");
    cfg.nstep = opt_u64(rest, "--nstep", 1).max(1) as usize;
    cfg.pool_games = opt_u64(rest, "--pool-games", cfg.pool_games as u64) as usize;
    cfg.pool_min_tile = opt_u64(rest, "--pool-min-tile", cfg.pool_min_tile as u64) as u32;
    let pool_in = opt_str(rest, "--pool", "");
    if !pool_in.is_empty() {
        cfg.pool_path = Some(pool_in);
    }

    let net = crate::learn::learn(&cfg);

    // 训练完顺手用搜索评估一下（网络 + expectimax 才是最终形态）
    let games = opt_u64(rest, "--post-eval", 8).max(1) as usize;
    let depth = opt_u64(rest, "--post-depth", 2) as u8;
    println!();
    println!("== 训练后评估：网络 + expectimax(depth {}) ==", depth);
    let mut search = Search::new_net(net, 19);
    let mut total = 0u64;
    let mut best_score = 0u32;
    let mut best_tile = 0u32;
    let mut tiles: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for i in 0..games {
        let res = play_game_with(depth, cfg.seed ^ (i as u64 * 7919), &mut search);
        total += res.score as u64;
        best_score = best_score.max(res.score);
        best_tile = best_tile.max(res.max_tile);
        *tiles.entry(res.max_tile).or_insert(0) += 1;
        println!(
            "[{:>2}/{}] 分数 {:>8} 最大块 {:>6} 步数 {:>5}",
            i + 1,
            games,
            res.score,
            res.max_tile,
            res.steps
        );
    }
    println!(
        "平均 {:.0} 分，最高 {} 分，最大块 {}",
        total as f64 / games as f64,
        best_score,
        best_tile
    );
    let mut line = String::new();
    for (k, v) in tiles.iter() {
        line.push_str(&format!("{}x{} ", k, v));
    }
    println!("最大块分布: {}", line.trim_end());
}

fn show_weights(rest: &[String]) {
    let path = opt_str(rest, "--weights", "weights.txt");
    match load_weights(&path) {
        Some(w) => {
            println!("权重文件: {}", path);
            print_weights_table(&w);
            println!("原始行: {}", w.to_line());
        }
        None => {
            println!("没找到可用的权重文件: {}（先用 train 训练）", path);
            print_weights_table(&Weights::handcrafted());
        }
    }
}
