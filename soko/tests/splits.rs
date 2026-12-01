use soko::splits::{PLAN, build, canonical};
use soko::{Level, generator, parse_levels};
use std::collections::HashSet;
use std::fs;

fn level(rows: &[String]) -> Level {
    Level::new(&rows.iter().map(String::as_str).collect::<Vec<_>>()).unwrap()
}

/// The 8 rotations and mirrors of a 10x10 text grid.
fn symmetric_copies(rows: &[String]) -> Vec<Vec<String>> {
    let g: Vec<Vec<char>> = rows.iter().map(|r| r.chars().collect()).collect();
    (0..8)
        .map(|t| {
            (0..10)
                .map(|r| {
                    (0..10)
                        .map(|c| {
                            let (mut r, mut c) = (if t & 1 != 0 { 9 - r } else { r }, if t & 2 != 0 { 9 - c } else { c });
                            if t & 4 != 0 {
                                (r, c) = (c, r);
                            }
                            g[r][c]
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn symmetric_copies_share_a_key() {
    let rows = generator::generate(1, 4, 34).unwrap();
    let key = canonical(&level(&rows));
    for copy in symmetric_copies(&rows) {
        assert_eq!(canonical(&level(&copy)), key, "{copy:#?}");
    }
    assert_ne!(canonical(&level(&generator::generate(2, 4, 34).unwrap())), key);
}

#[test]
fn build_is_complete_and_independent_of_threads() {
    let base = std::env::temp_dir().join(format!("soko-splits-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    // 3M cap in 1 GB: with 8 threads the parallel pass caps at 2.27M and retries the rest one at
    // a time, with 1 thread it maps everything in one pass; both must give the same manifest
    for t in [1, 8] {
        build(&base.join(t.to_string()), Some(1), None, &[4], 3_000_000, 1, t).unwrap();
    }
    let manifest = fs::read_to_string(base.join("1/manifest.csv")).unwrap();
    assert_eq!(manifest, fs::read_to_string(base.join("8/manifest.csv")).unwrap());
    assert!(build(&base.join("1"), Some(1), None, &[4], 3_000_000, 1, 1).is_err(), "must refuse to overwrite");

    let mut keys = HashSet::new();
    for (split, rows) in PLAN {
        for &(boxes, _) in rows {
            let text = fs::read_to_string(base.join(format!("1/{split}/boxes{boxes}.txt"))).unwrap();
            let levels = parse_levels(&text);
            assert_eq!(levels.len(), 1, "{split} {boxes} boxes");
            for (id, rows) in &levels {
                let lv = Level::new(rows).unwrap();
                assert_eq!(lv.boxes0.count_ones() as usize, boxes);
                assert!(keys.insert(canonical(&lv)), "{id} appears twice across splits");
                let line = manifest.lines().find(|l| l.starts_with(&format!("{id},"))).unwrap();
                assert!(line.contains(&format!(",{split},{boxes},")) && line.contains(",kept,"), "{line}");
            }
        }
    }
    let kept = manifest.lines().filter(|l| l.contains(",kept,")).count();
    assert_eq!(kept, keys.len());

    // more training box counts: test, val and the 4-box training levels come out the same
    build(&base.join("b45"), Some(1), None, &[4, 5], 3_000_000, 1, 8).unwrap();
    let read = |p: String| fs::read_to_string(base.join(p)).unwrap();
    for (split, rows) in PLAN {
        for &(boxes, _) in rows {
            assert_eq!(read(format!("1/{split}/boxes{boxes}.txt")), read(format!("b45/{split}/boxes{boxes}.txt")), "{split} {boxes} boxes");
        }
    }
    let text = read("b45/train/boxes5.txt".into());
    let five = parse_levels(&text);
    assert_eq!(five.len(), 1);
    assert_eq!(Level::new(&five[0].1).unwrap().boxes0.count_ones(), 5);
    fs::remove_dir_all(&base).unwrap();
}
