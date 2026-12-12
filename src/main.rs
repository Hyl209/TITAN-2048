// 引擎与搜索保留完整公开 API（测试、bench、外部调用都会用到其中一部分），
// 未被二进制当前入口点使用的接口不算死代码。
#![allow(dead_code)]

mod ai;
mod cli;
mod engine;
mod learn;
mod render;
mod replay;
mod train;

fn main() {
    cli::run();
}
