use soko::sample::{Position, sample_level};
use soko::{Level, generator, map};
use std::collections::HashSet;

/// Fewest pushes to a win from scratch: plain breadth-first search over push states, no
/// deadlock rules and no code shared with the mapper beyond the player flood fill.
/// None = no win reachable (deadlocked).
fn independent_to_win(lv: &Level, boxes: u128, player: i32) -> Option<u16> {
    let reg = lv.region(player, boxes);
    let mut seen = HashSet::from([(boxes, reg.trailing_zeros())]);
    let (mut frontier, mut d) = (vec![(boxes, reg)], 0);
    while !frontier.is_empty() {
        if frontier.iter().any(|&(b, _)| b & !lv.goals == 0) {
            return Some(d);
        }
        let mut next = Vec::new();
        for (bx, reg) in frontier {
            for b in (0..100).filter(|&b| bx >> b & 1 == 1) {
                for dd in [-10, 10, -1, 1] {
                    let (from, to) = (b - dd, b + dd);
                    if reg >> from & 1 == 1 && lv.floor >> to & 1 == 1 && bx >> to & 1 == 0 {
                        let nb = bx & !(1 << b) | 1 << to;
                        let nreg = lv.region(b, nb);
                        if seen.insert((nb, nreg.trailing_zeros())) {
                            next.push((nb, nreg));
                        }
                    }
                }
            }
        }
        frontier = next;
        d += 1;
    }
    None
}

fn check(lv: &Level, ps: &[Position], train: bool) {
    let groups: HashSet<&str> = ps.iter().map(|p| p.group).collect();
    assert_eq!(groups.contains("as_played"), !train);
    assert!(!groups.contains("rules_catch") || train);
    for p in ps {
        let msg = format!("{p:?}");
        assert_eq!(p.boxes & lv.floor, p.boxes, "{msg}");
        assert!(lv.floor >> p.player & 1 == 1 && p.boxes >> p.player & 1 == 0, "player off floor or on a box: {msg}");
        assert!(lv.region(p.player, p.boxes) >> p.player & 1 == 1);
        assert!(p.boxes & !lv.goals != 0, "solved positions are never sampled: {msg}");
        assert_eq!(p.rules, lv.rules_dead(p.boxes), "{msg}");
        assert!(p.pushes >= p.losing, "{msg}");
        if p.deadlocked {
            assert_eq!((p.losing, p.to_win), (p.pushes, None), "{msg}");
        } else {
            assert!(p.losing < p.pushes && p.to_win.unwrap() >= 1, "{msg}");
        }
        match p.group {
            "winnable" | "last_winnable" => assert!(!p.deadlocked, "{msg}"),
            "just_lost" => assert!(p.deadlocked, "{msg}"),
            "rules_miss" => assert!(p.deadlocked && !p.rules, "{msg}"),
            "rules_catch" => assert!(p.deadlocked && p.rules, "{msg}"),
            "as_played" => {}
            g => panic!("unknown group {g}"),
        }
    }
    // each pair is one losing push: box b -> t, player behind b before and on b after
    let pairs = |g: &str| ps.iter().filter(|p| p.group == g).map(|p| (p.pair.unwrap(), p)).collect::<Vec<_>>();
    let (lw, jl) = (pairs("last_winnable"), pairs("just_lost"));
    assert_eq!(lw.len(), jl.len());
    for ((i, a), (j, b)) in lw.iter().zip(&jl) {
        assert_eq!(i, j);
        let (from, to) = ((a.boxes & !b.boxes).trailing_zeros() as i32, (b.boxes & !a.boxes).trailing_zeros() as i32);
        assert_eq!((a.boxes ^ b.boxes).count_ones(), 2, "{a:?} {b:?}");
        assert_eq!((b.player, a.player), (from, 2 * from - to), "{a:?} {b:?}");
        assert!([1, 10].contains(&(to - from).abs()));
    }
}

#[test]
fn positions_match_their_definitions_and_an_independent_search() {
    let mut searched = 0;
    for (boxes, seeds) in [(4, 0..12u64), (6, 0..3)] {
        for seed in seeds {
            let Ok(rows) = generator::generate(seed, boxes, generator::default_steps(boxes).unwrap()) else { continue };
            let lv = Level::new(&rows.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
            let m = map(&lv, usize::MAX).unwrap();
            for train in [true, false] {
                let ps = sample_level(&lv, &m, seed, train);
                assert_eq!(ps, sample_level(&lv, &m, seed, train), "seed {seed}: not deterministic");
                check(&lv, &ps, train);
                if boxes == 4 {
                    for p in ps.iter().step_by(5) {
                        assert_eq!(independent_to_win(&lv, p.boxes, p.player), p.to_win, "seed {seed}: {p:?}");
                        searched += 1;
                    }
                }
            }
        }
    }
    assert!(searched > 500, "only {searched} positions searched");
}
