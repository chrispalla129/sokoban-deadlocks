//! big.rs on 10x10 boards, where exact maps exist: every certified label must agree with the map,
//! and its rules, ladder and search must give what lib.rs and prove.rs give.
use soko::big::level;
use soko::prove::{Ladder, search};
use soko::{Level, map};
use std::collections::HashMap;

/// The level's board with these boxes and this player, as a level of its own.
fn level_at(text: &[String], boxes: u128, player: i32) -> Level {
    let rows: Vec<String> = text
        .iter()
        .enumerate()
        .map(|(r, row)| {
            row.chars()
                .enumerate()
                .map(|(c, ch)| {
                    let i = r as i32 * 10 + c as i32;
                    match (ch == '#', boxes >> i & 1 == 1, i == player, matches!(ch, '.' | '*' | '+')) {
                        (true, ..) => '#',
                        (_, true, _, true) => '*',
                        (_, true, _, false) => '$',
                        (_, _, true, true) => '+',
                        (_, _, true, false) => '@',
                        (_, _, _, true) => '.',
                        _ => ' ',
                    }
                })
                .collect()
        })
        .collect();
    Level::new(&rows.iter().map(String::as_str).collect::<Vec<_>>()).unwrap()
}

#[test]
fn labels_agree_with_exact_maps() {
    let (mut levels, mut rows_checked, mut unreached, mut unknown, mut unknown_dead, mut searched) = (0, 0, 0, 0, 0, 0);
    for seed in 0..40 {
        let Some(out) = level(seed, 10, 4, 3, 100_000) else { continue };
        levels += 1;
        let text: Vec<&str> = out.text.iter().map(String::as_str).collect();
        let lv = Level::new(&text).unwrap();
        let m = map(&lv, 20_000_000).expect("a 10x10 level maps");
        let index: HashMap<u128, usize> = m.keys.iter().enumerate().map(|(i, &k)| (k, i)).collect();
        let ladder = Ladder::new(&lv);
        for r in &out.rows {
            let boxes = r.boxes.iter().fold(0u128, |a, &c| a | 1 << c);
            let player = r.player as i32;
            let reg = lv.region(player, boxes);
            // positions from reverse walks can be winnable without the level's start reaching them: map those on their own
            let solvable = match index.get(&(boxes | (reg.trailing_zeros() as u128) << 100)) {
                Some(&s) => m.solvable(s),
                None => {
                    unreached += 1;
                    map(&level_at(&out.text, boxes, player), 20_000_000).expect("maps").solvable(0)
                }
            };
            let what = format!("{} {} row {rows_checked}", out.id, r.group);
            match r.deadlocked {
                Some(d) => assert_eq!(d, !solvable, "{what}: label"),
                None => {
                    unknown += 1;
                    unknown_dead += !solvable as usize;
                }
            }
            assert_eq!(r.rules, lv.rules_dead(boxes), "{what}: rules");
            if matches!(r.group, "just_lost" | "rules_miss" | "unknown") {
                assert_eq!(r.ladder, ladder.smallest_dead_group(&lv, boxes, player), "{what}: ladder");
            }
            if let Some(exp) = r.search {
                let (n, res) = search(&lv, boxes, player, 100_000);
                assert_eq!((exp, res.is_some()), (if res.is_some() { n as i64 } else { -1 }, exp >= 0), "{what}: search");
                searched += 1;
            }
            rows_checked += 1;
        }
    }
    eprintln!("{levels} levels, {rows_checked} rows ({unreached} not reachable from the start); {unknown} unknown, {unknown_dead} of them deadlocked; {searched} searched");
    assert!(levels >= 35 && rows_checked > 3000 && searched > 0);
}
