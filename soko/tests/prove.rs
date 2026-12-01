//! The Rust ladder and search cost must reproduce the old Python study's answers on every position it
//! sampled (scaling_study/results/scale_all.jsonl: 63 levels, 4-8 boxes, ~27.5K positions), and the
//! search run from scratch must expand exactly the states the map-based count says (checked where
//! that is at most 20K states, to keep the test quick).

use soko::prove::{Ladder, expansions, search};
use soko::{Level, map, parse_levels};
use std::collections::HashMap;
use std::fs;

/// Value of `"name": value` in one of Python's json.dumps lines (", " and ": " separators).
fn field<'a>(s: &'a str, name: &str) -> &'a str {
    let rest = &s[s.find(&format!("\"{name}\": ")).unwrap_or_else(|| panic!("no {name}")) + name.len() + 4..];
    match rest.strip_prefix('"') {
        Some(q) => &q[..q.find('"').unwrap()],
        None => &rest[..rest.find([',', '}']).unwrap_or(rest.len())],
    }
}

#[test]
fn matches_python_ladder_and_search_cost() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../scaling_study");
    let text = fs::read_to_string(format!("{root}/results/scale_all.jsonl")).unwrap();
    let (mut levels, mut rows, mut costs, mut searches) = (0, 0, 0, 0);
    for line in text.lines().filter(|l| l.contains("\"rows\": [")) {
        let (file, name) = (field(line, "file"), field(line, "level"));
        let lv_text = fs::read_to_string(format!("{root}/levels/{file}")).unwrap();
        let lv = Level::new(&parse_levels(&lv_text).into_iter().find(|(n, _)| n == name).unwrap().1).unwrap();
        let ladder = Ladder::new(&lv);
        let m = map(&lv, 5_000_000).unwrap();
        let ids: HashMap<u128, usize> = m.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let (mut seen, mut queue) = (vec![0u64; m.keys.len() / 64 + 1], Vec::new());
        let seg = &line[line.find("\"rows\": [").unwrap() + 9..];
        for row in seg[..seg.find(']').unwrap()].split("}, {") {
            let (bx, rg): (u128, u128) = (field(row, "bx").parse().unwrap(), field(row, "rg").parse().unwrap());
            let player = rg.trailing_zeros() as i32;
            let at = format!("{file} level {name}, boxes {bx:x}");
            assert_eq!(lv.rules_dead(bx), field(row, "rule") == "true", "rules: {at}");
            assert_eq!(ladder.smallest_dead_group(&lv, bx, player), field(row, "ladder").parse::<usize>().unwrap(), "ladder: {at}");
            rows += 1;
            if let Ok(old) = field(row, "exhaust").parse::<u64>() {
                let s = ids[&(bx | (player as u128) << 100)];
                assert_eq!(expansions(&m, s, &mut seen, &mut queue), old, "search cost: {at}");
                costs += 1;
                if (1..=20_000).contains(&old) {
                    assert_eq!(search(&lv, bx, player, 2_000_000), (old, Some(true)), "search run: {at}");
                    searches += 1;
                }
            }
        }
        levels += 1;
    }
    assert_eq!(levels, 63);
    println!("{levels} levels, {rows} ladder answers, {costs} search costs, {searches} searches run");
}

/// On every state of a small level the ladder never flags a solvable state; on every 10th, the search
/// finds a solution from a solvable state and proves a deadlocked one lost.
#[test]
fn ladder_sound_and_search_exact_on_every_state() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../scaling_study");
    let lv_text = fs::read_to_string(format!("{root}/levels/levels_a.txt")).unwrap();
    let lv = Level::new(&parse_levels(&lv_text)[0].1).unwrap();
    let (ladder, m) = (Ladder::new(&lv), map(&lv, 5_000_000).unwrap());
    let mut flagged = 0;
    for (s, &k) in m.keys.iter().enumerate() {
        let (boxes, player) = (k & ((1 << 100) - 1), (k >> 100) as i32);
        let dead = ladder.smallest_dead_group(&lv, boxes, player) > 0;
        assert!(!dead || !m.solvable(s), "ladder flagged solvable state {s}");
        flagged += dead as usize;
        if s % 10 == 0 {
            assert_eq!(search(&lv, boxes, player, u64::MAX).1, Some(!m.solvable(s)), "search wrong on state {s}");
        }
    }
    assert!(flagged > 0);
}
