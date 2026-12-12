//! 终端渲染与输入。
use crate::engine::{cell, tile_string, Board};
use std::io::{self, BufRead, Write};

pub fn board_text(b: &Board) -> String {
    let mut s = String::new();
    s.push_str("+------+------+------+------+\n");
    for r in 0..4 {
        s.push('|');
        for c in 0..4 {
            let t = tile_string(cell(b.bits, r * 4 + c));
            s.push_str(&format!("{:^6}|", t));
        }
        s.push('\n');
        if r != 3 {
            s.push_str("+------+------+------+------+\n");
        }
    }
    s.push_str("+------+------+------+------+\n");
    s
}

pub fn clear_screen() {
    print!("\x1b[2J\x1b[H");
    let _ = io::stdout().flush();
}

pub fn read_line() -> io::Result<String> {
    let stdin = io::stdin();
    let mut line = String::new();
    stdin.lock().read_line(&mut line)?;
    Ok(line.trim().to_string())
}
