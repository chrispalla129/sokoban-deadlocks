//! Generated levels must be well formed, deterministic per seed, and solvable. Reverse play
//! guarantees solvability; the mapper checks it independently.

#[test]
fn levels_are_valid_and_solvable() {
    for (boxes, seeds) in [(4, 0..100u64), (6, 0..20)] {
        let steps = soko::generator::default_steps(boxes).unwrap();
        let mut made = 0;
        for seed in seeds {
            let Ok(rows) = soko::generator::generate(seed, boxes, steps) else { continue };
            assert_eq!(Ok(&rows), soko::generator::generate(seed, boxes, steps).as_ref(), "seed {seed}: not deterministic");
            let rows: Vec<&str> = rows.iter().map(String::as_str).collect();
            let lv = soko::Level::new(&rows).unwrap();
            assert_eq!((lv.boxes0.count_ones(), lv.goals.count_ones()), (boxes as u32, boxes as u32), "seed {seed}");
            assert_eq!(lv.boxes0 & lv.goals, 0, "seed {seed}: a box starts on a goal");
            assert_eq!((lv.goals >> lv.player0) & 1, 0, "seed {seed}: player starts on a goal");
            assert!(soko::map(&lv, 50_000_000).unwrap().solvable(0), "seed {seed}: not solvable");
            made += 1;
        }
        assert!(made >= 10, "{boxes} boxes: only {made} levels");
    }
}
