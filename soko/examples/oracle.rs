//! How far certified sampling is from uniform (10x10 only): from each `pulled` row of a big positions.csv
//! that the level's start reaches, 1 to 100 random pushes that its exact map says stay winnable (never to a win).
//! Scored with scoring/tune_big10.py, these show how many forward pushes it takes to look like a uniform winnable position.
//! usage: cargo run --release --example oracle <big split dir> > <big split dir>/../../oracle.csv
use soko::{Level, map, parse_levels};
const CELLS: u128 = (1 << 100) - 1;
use std::collections::HashMap;
fn main() {
    let d = std::env::args().nth(1).unwrap();
    let text = std::fs::read_to_string(format!("{d}/levels.txt")).unwrap();
    let levels: HashMap<String, Level> = parse_levels(&text).into_iter().map(|(id, rows)| (id.to_string(), Level::new(&rows).unwrap())).collect();
    let csv = std::fs::read_to_string(format!("{d}/positions.csv")).unwrap();
    let mut by_level: HashMap<&str, Vec<Vec<&str>>> = HashMap::new();
    for line in csv.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f[1] == "pulled" { by_level.entry(f[0]).or_default().push(f); }
    }
    let mut x: u64 = 12345;
    let mut rnd = |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % n as u64) as usize };
    println!("level,group,boxes,player");
    for (id, rows) in by_level {
        let lv = &levels[id];
        let m = map(lv, 50_000_000).unwrap();
        let index: HashMap<u128, usize> = m.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        for f in rows {
            let boxes = u128::from_str_radix(f[3], 16).unwrap();
            let reg = lv.region(f[4].parse().unwrap(), boxes);
            let Some(&s0) = index.get(&(boxes | (reg.trailing_zeros() as u128) << 100)) else { continue };
            for steps in [1usize, 5, 20, 50, 100] {
                let mut s = s0;
                for _ in 0..steps {
                    let ok: Vec<usize> = m.children(s).iter().map(|&c| c as usize).filter(|&c| m.solvable(c) && !lv.win(m.keys[c] & CELLS)).collect();
                    if ok.is_empty() { break; }
                    s = ok[rnd(ok.len())];
                }
                println!("{id},oracle{steps},{:x},{}", m.keys[s] & CELLS, (m.keys[s] >> 100) as u32);
            }
        }
    }
}
