//! The Rust mapper must reproduce the Python study's exact counts on every level that fit
//! under its 4M-state budget (scaling_study/results/per_level.csv, 63 levels, 4-8 boxes).

use std::fs;

#[test]
fn matches_python_counts() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../scaling_study");
    let csv = fs::read_to_string(format!("{root}/results/per_level.csv")).unwrap();
    let mut lines = csv.lines();
    let head: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name).unwrap();
    let want_cols = ["floor_cells", "map_states", "solvable_states", "deadlocked_states", "just_lost_states"].map(col);
    let mut checked = 0;
    for line in lines {
        let r: Vec<&str> = line.split(',').collect();
        if r[col("map_states")].is_empty() {
            continue; // over the old budget: no reference counts
        }
        let (file, name) = (r[col("file")], r[col("level")]);
        let text = fs::read_to_string(format!("{root}/levels/{file}")).unwrap();
        let levels = soko::parse_levels(&text);
        let (_, rows) = levels.iter().find(|(n, _)| n == name).unwrap();
        let lv = soko::Level::new(rows).unwrap();
        let m = soko::map(&lv, usize::MAX).unwrap();
        let solv = (0..m.keys.len()).filter(|&s| m.solvable(s)).count();
        let jl = m.just_lost().iter().filter(|&&s| s).count();
        let got = [lv.floor.count_ones() as usize, m.keys.len(), solv, m.keys.len() - solv, jl];
        let want = want_cols.map(|c| r[c].parse::<usize>().unwrap());
        assert_eq!(got, want, "{file} level {name}: [floor, states, solvable, deadlocked, just_lost]");
        checked += 1;
    }
    assert_eq!(checked, 63);
}
