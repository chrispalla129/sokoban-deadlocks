//! The Rust res64 against JAX: scores every position of data/v2/test/positions.csv and compares with the
//! res64 column of results/v2-gpu/test/nets.csv (probabilities). Also a small game check.

use soko::{Level, par_map, parse_levels};
use std::collections::HashMap;
use std::fs;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/..");

#[test]
fn res64_matches_jax() {
    let mut levels = HashMap::new();
    for b in 4..=8 {
        let text = fs::read_to_string(format!("{ROOT}/data/v2/test/boxes{b}.txt")).unwrap();
        for (name, rows) in parse_levels(&text) {
            levels.insert(name, Level::new(&rows).unwrap());
        }
    }
    let pos = fs::read_to_string(format!("{ROOT}/data/v2/test/positions.csv")).unwrap();
    let nets = fs::read_to_string(format!("{ROOT}/results/v2-gpu/test/nets.csv")).unwrap();
    let col = nets.lines().next().unwrap().split(',').position(|h| h == "res64").unwrap();
    let rows: Vec<(&str, u128, i32, f32)> = pos
        .lines()
        .skip(1)
        .zip(nets.lines().skip(1))
        .map(|(p, n)| {
            let p: Vec<&str> = p.split(',').collect(); // level,group,pair,boxes,player,...
            (p[0], u128::from_str_radix(p[3], 16).unwrap(), p[4].parse().unwrap(), n.split(',').nth(col).unwrap().parse().unwrap())
        })
        .collect();
    assert_eq!(rows.len(), pos.lines().count() - 1);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let diffs = par_map(&rows, threads, |&(lid, boxes, player, want)| {
        let lv = &levels[lid];
        let got = 1.0 / (1.0 + (-web::res64::logit(&web::planes(lv, boxes, player))).exp());
        ((got - want).abs(), got)
    });
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| diffs[b].0.total_cmp(&diffs[a].0));
    let over = order.iter().take_while(|&&i| diffs[i].0 > 1e-4).count();
    let cut = 0.161902; // results/eval-v2-seedmean/evaluation.csv, res64, fixed, 4 boxes
    let flips = (0..rows.len()).filter(|&i| (diffs[i].1 > cut) != (rows[i].3 > cut)).count();
    eprintln!(
        "{} positions: max |p_rust - p_jax| {:.2e} (row {}), {over} over 1e-4, {flips} alarms differ at the cutoff",
        rows.len(),
        diffs[order[0]].0,
        order[0]
    );
    // nets.csv was scored on the GPU, whose f32 convs run at reduced precision: near p = 0.5 they move p by up
    // to ~7e-3 (3.8% of rows over 1e-4, 2 alarms flip). Scored instead by JAX on the CPU with
    // jax_default_matmul_precision="highest", all rows agree with this port within 4.9e-6 and no alarm flips.
    assert!(over * 20 < rows.len() && diffs[order[0]].0 < 1e-2 && flips * 1000 < rows.len());
}

#[test]
fn push_undo_restart_and_detectors() {
    let level = "##########\n#    #####\n# $  #####\n#  $ #####\n# .. #####\n#@   #####\n##########";
    let mut g = web::Game::new(level).unwrap();
    assert_eq!(g.step(2), 0); // wall
    assert_eq!([g.step(0), g.step(0), g.step(3)], [1, 1, 1]);
    assert_eq!(g.step(0), 2); // pushes the box at row 2 against the top wall: lost
    assert!(g.lv.rules_dead(g.boxes));
    assert_eq!(g.ladder(), 1);
    assert_eq!(g.search(u64::MAX), Some(true));
    g.undo();
    assert!(!g.lv.rules_dead(g.boxes));
    assert_eq!(g.ladder(), 0);
    assert_eq!(g.search(u64::MAX), Some(false));
    g.restart();
    assert_eq!((g.boxes, g.player), (g.lv.boxes0, g.lv.player0));
}
