//! soko map [--max-states N] [--threads T] <levels.txt>...
//!   Maps every level (one level per thread) and prints one JSON line per level: state-space
//!   size and exact label counts, in finishing order. Peak memory is about 55 bytes per state,
//!   so threads x max-states x 55 B must fit in RAM.
//!
//! soko gen --boxes N [--steps S] --seeds A..B [--threads T]
//!   Generates one level per seed in A..B (B excluded) with gym-sokoban's reverse-play procedure
//!   and prints them in Boxoban text format, in seed order, with "; <seed>" headers. Seeds that
//!   fail are reported on stderr. --steps (room random-walk length) defaults to the old study's
//!   value for 4-8 boxes.
//!
//! soko build --out DIR [--train N] [--train-boxes B,B,..] [--limit N] [--max-states N] [--mem-gb G] [--threads T]
//!   Builds the train/val/test level splits (see src/splits.rs) into DIR/<split>/boxes<N>.txt
//!   plus DIR/manifest.csv. --train sets the number of training levels per training box count
//!   (default 2000) and --train-boxes those box counts (default 4); test and val come out the
//!   same either way. --limit caps every row's level count, for a quick pilot. A level is
//!   kept only if its full map fits in --max-states (default 150M, about 8 GB); --mem-gb
//!   (default 9) bounds the mapper's total memory across threads.
//!
//! soko prove --data DIR [--mem-gb G] [--threads T]
//!   Runs the proof-based checks (ladder, search cost; see src/prove.rs) on every val and test
//!   position of a sampled build and writes DIR/<split>/proofs.csv, row for row with positions.csv.
//!
//! soko cost --data DIR --out DIR [--split S]
//!   Times the proof checks on every position of split S (default test) on one thread, for clean
//!   numbers on an idle machine; writes OUT/<S>_proof_costs.csv and OUT/<S>_ladder_tables.csv.
//!
//! soko big --size N --boxes B --seeds A..B --out DIR [--ladder K] [--budget N] [--threads T]
//!   Generates one big N x N level per seed in A..B, labels positions on it by certificates (no map
//!   fits; see src/big.rs) and writes DIR/levels.txt, levels.csv and positions.csv. --ladder caps the
//!   ladder's group size (default 2), --budget the real searches' expanded states (default 100000, 0 = no searches).
//!
//! soko sample --data DIR [--mem-gb G] [--threads T]
//!   Re-maps every kept level of a build and writes labeled positions to DIR/<split>/positions.csv
//!   (groups and columns: see src/sample.rs). Boxes are a hex bitmask over cells r*10+c.

use std::collections::HashMap;
use std::io::Write;
use std::process::exit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const USAGE: &str = "usage: soko map [--max-states N] [--threads T] <levels.txt>...\n       \
                     soko gen --boxes N [--steps S] --seeds A..B [--threads T]\n       \
                     soko build --out DIR [--train N] [--train-boxes B,B,..] [--limit N] [--max-states N] [--mem-gb G] [--threads T]\n       \
                     soko big --size N --boxes B --seeds A..B --out DIR [--ladder K] [--budget N] [--threads T]\n       \
                     soko sample --data DIR [--mem-gb G] [--threads T]\n       \
                     soko prove --data DIR [--mem-gb G] [--threads T]\n       \
                     soko cost --data DIR --out DIR [--split S]";

fn die(msg: String) -> ! {
    eprintln!("{msg}");
    exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (cmd, allowed): (&str, &[&str]) = match args.first().map(String::as_str) {
        Some("map") => ("map", &["max-states", "threads"]),
        Some("gen") => ("gen", &["boxes", "steps", "seeds", "threads"]),
        Some("build") => ("build", &["out", "train", "train-boxes", "limit", "max-states", "mem-gb", "threads"]),
        Some("big") => ("big", &["size", "boxes", "seeds", "out", "ladder", "budget", "threads"]),
        Some("sample") => ("sample", &["data", "mem-gb", "threads"]),
        Some("prove") => ("prove", &["data", "mem-gb", "threads"]),
        Some("cost") => ("cost", &["data", "out", "split"]),
        _ => die(USAGE.into()),
    };
    let (mut flags, mut files) = (HashMap::new(), Vec::new());
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        match a.strip_prefix("--") {
            Some(f) if allowed.contains(&f) => {
                flags.insert(f, it.next().unwrap_or_else(|| die(format!("--{f} needs a value"))).as_str());
            }
            Some(f) => die(format!("unknown flag --{f}\n{USAGE}")),
            None => files.push(a.as_str()),
        }
    }
    let num = |f: &str, default: Option<usize>| -> usize {
        match flags.get(f) {
            Some(v) => v.parse().unwrap_or_else(|_| die(format!("--{f} needs a number"))),
            None => default.unwrap_or_else(|| die(format!("--{f} is required\n{USAGE}"))),
        }
    };
    let threads = num("threads", Some(std::thread::available_parallelism().map_or(1, |n| n.get()))).max(1);
    if cmd == "map" {
        map(&files, num("max-states", Some(20_000_000)), threads);
    } else if cmd == "build" {
        let out = flags.get("out").unwrap_or_else(|| die(format!("--out is required\n{USAGE}")));
        let limit = flags.contains_key("limit").then(|| num("limit", None));
        let train = flags.contains_key("train").then(|| num("train", None));
        let train_boxes: Vec<usize> = flags.get("train-boxes").copied().unwrap_or("4").split(',').map(|b| match b.parse() {
            Ok(n) if soko::generator::default_steps(n).is_some() => n,
            _ => die(format!("--train-boxes takes box counts with a default room walk, comma-separated; got {b:?}")),
        }).collect();
        let built = soko::splits::build(out.as_ref(), limit, train, &train_boxes, num("max-states", Some(150_000_000)), num("mem-gb", Some(9)), threads);
        built.unwrap_or_else(|e| die(format!("build failed: {e}")));
    } else if cmd == "big" {
        let out = flags.get("out").unwrap_or_else(|| die(format!("--out is required\n{USAGE}")));
        let seeds = flags.get("seeds").and_then(|s| s.split_once("..")).and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
        let Some((a, b)) = seeds.filter(|(a, b): &(u64, u64)| a < b) else { die(format!("--seeds A..B with A < B\n{USAGE}")) };
        let seeds: Vec<u64> = (a..b).collect();
        let made = soko::big::run(out.as_ref(), num("size", None), num("boxes", None), &seeds, num("ladder", Some(2)), num("budget", Some(100_000)) as u64, threads);
        made.unwrap_or_else(|e| die(format!("big failed: {e}")));
    } else if cmd == "sample" {
        let data = flags.get("data").unwrap_or_else(|| die(format!("--data is required\n{USAGE}")));
        let sampled = soko::sample::run(data.as_ref(), num("mem-gb", Some(9)), threads);
        sampled.unwrap_or_else(|e| die(format!("sample failed: {e}")));
    } else if cmd == "prove" {
        let data = flags.get("data").unwrap_or_else(|| die(format!("--data is required\n{USAGE}")));
        let proved = soko::prove::run(data.as_ref(), num("mem-gb", Some(9)), threads);
        proved.unwrap_or_else(|e| die(format!("prove failed: {e}")));
    } else if cmd == "cost" {
        let (data, out) = (flags.get("data"), flags.get("out"));
        let (Some(data), Some(out)) = (data, out) else { die(format!("--data and --out are required\n{USAGE}")) };
        let costed = soko::prove::cost(data.as_ref(), flags.get("split").copied().unwrap_or("test"), out.as_ref());
        costed.unwrap_or_else(|e| die(format!("cost failed: {e}")));
    } else {
        let boxes = num("boxes", None);
        if !(1..=soko::generator::MAX_BOXES).contains(&boxes) {
            die(format!("--boxes must be 1 to {}", soko::generator::MAX_BOXES));
        }
        let steps = num("steps", soko::generator::default_steps(boxes));
        let seeds = flags.get("seeds").and_then(|s| s.split_once("..")).and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
        let Some((a, b)) = seeds.filter(|(a, b): &(u64, u64)| a < b) else { die(format!("--seeds A..B with A < B\n{USAGE}")) };
        generate(boxes, steps, a..b, threads);
    }
}

fn map(files: &[&str], max_states: usize, threads: usize) {
    let mut jobs = Vec::new();
    for f in files {
        let text = std::fs::read_to_string(f).unwrap_or_else(|e| die(format!("{f}: {e}")));
        let base = std::path::Path::new(f).file_name().unwrap().to_string_lossy().into_owned();
        for (name, rows) in soko::parse_levels(&text) {
            let lv = soko::Level::new(&rows).unwrap_or_else(|e| die(format!("{f} level {name}: {e}")));
            jobs.push((base.clone(), name, lv));
        }
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|sc| {
        for _ in 0..threads.min(jobs.len()) {
            sc.spawn(|| {
                while let Some((file, name, lv)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let t0 = Instant::now();
                    let m = soko::map(lv, max_states);
                    let secs = t0.elapsed().as_secs_f64();
                    let head = format!(
                        r#"{{"file":{file:?},"level":{name:?},"boxes":{},"floor":{},"seconds":{secs:.3}"#,
                        lv.boxes0.count_ones(),
                        lv.floor.count_ones()
                    );
                    match m {
                        None => println!(r#"{head},"over_budget":true}}"#),
                        Some(m) => {
                            let n = m.keys.len();
                            let count = |v: &[bool]| v.iter().filter(|&&x| x).count();
                            let solv = m.to_win.iter().filter(|&&d| d != u16::MAX).count();
                            println!(
                                r#"{head},"over_budget":false,"states":{n},"edges":{},"rule_dead":{},"solvable":{solv},"deadlocked":{},"just_lost":{}}}"#,
                                m.tgt.len(),
                                count(&m.rule_dead),
                                n - solv,
                                count(&m.just_lost())
                            );
                        }
                    }
                }
            });
        }
    });
}

fn generate(boxes: usize, steps: usize, seeds: std::ops::Range<u64>, threads: usize) {
    let seed_list: Vec<u64> = seeds.clone().collect();
    let results = soko::par_map(&seed_list, threads, |&s| soko::generator::generate(s, boxes, steps));
    let mut out = std::io::stdout().lock();
    let mut made = 0;
    for (seed, level) in seed_list.into_iter().zip(results) {
        match level {
            Ok(rows) => {
                writeln!(out, "; {seed}\n{}\n", rows.join("\n")).unwrap();
                made += 1;
            }
            Err(e) => eprintln!("seed {seed}: skipped ({e})"),
        }
    }
    eprintln!("{made} levels from {} seeds ({boxes} boxes, {steps} steps)", seeds.end - seeds.start);
}
