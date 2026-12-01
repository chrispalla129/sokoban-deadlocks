//! Proof-based deadlock checks, ported from the old study (scaling_study/code/scale_run.py).
//!
//! - ladder: the smallest k <= min(4, boxes - 1) such that some k of the boxes can't be solved on
//!   their own; 0 if there's none. Per level and k, a table holds every solvable k-box state, found
//!   backward (pulls) from all placements of k boxes on goals. Sound: removing boxes from a solvable
//!   position leaves it solvable, so an unsolvable group proves the whole position lost.
//! - search: the states a rule-pruned breadth-first search must expand to prove a deadlocked position
//!   lost, i.e. every state reachable from it that the quick rules don't catch (0 if they catch the
//!   position itself). Counted on the full map; `search` runs that search for real, to time it.
//!
//! `run` writes <split>/proofs.csv for val and test, row for row with positions.csv:
//!   ladder      smallest unsolvable group (0 = none found)
//!   ladder_ns   time for that answer, tables already built
//!   rules_ns    time for the quick rules on the board
//!   expansions  search cost to prove the position lost (deadlocked rows only)
//!   search_ns   time for that search, run for real (the first SEARCH_TIMED rows per level with
//!               200 < expansions < 300,000, as in the old study's calibration)

use crate::sample::{Kept, kept_levels};
use crate::splits::BYTES_PER_STATE;
use crate::{CELLS, DIRS, Ids, Level, Map, bit, bits, key, map, par_map};
use std::collections::HashMap;
use std::fs;
use std::io::{Error, Result};
use std::path::Path;
use std::time::Instant;

pub const SEARCH_TIMED: usize = 3;

fn subset(cells: &[i32], mask: u32) -> u128 {
    cells.iter().enumerate().filter(|(i, _)| mask >> i & 1 == 1).fold(0, |m, (_, &c)| m | 1u128 << c)
}

fn insert(keys: &mut Vec<u128>, ids: &mut Ids, k: u128) {
    let next = keys.len() as u32;
    if ids.get_or_insert(keys, k, next) == next {
        keys.push(k);
    }
}

/// Every solvable state of the level with exactly k boxes, keyed like the map's states.
fn solvable_table(lv: &Level, k: usize) -> (Vec<u128>, Ids) {
    let goals: Vec<i32> = bits(lv.goals).collect();
    let (mut keys, mut ids) = (Vec::new(), Ids { slots: Vec::new(), len: 0 });
    for mask in (0u32..1 << goals.len()).filter(|m| m.count_ones() as usize == k) {
        let b = subset(&goals, mask);
        let mut rest = lv.floor & !b;
        while rest != 0 {
            let reg = lv.region(rest.trailing_zeros() as i32, b); // solved, player in any open area
            rest &= !reg;
            insert(&mut keys, &mut ids, key(b, reg));
        }
    }
    let mut head = 0;
    while let Some(&kk) = keys.get(head) {
        head += 1;
        let after = kk & CELLS;
        let reg = lv.region((kk >> 100) as i32, after);
        for pp in bits(after) {
            for d in DIRS {
                // undo a push of the box at p onto pp: the player stood at q, behind p
                let (p, q) = (pp - d, pp - 2 * d);
                if bit(reg, p) && bit(lv.floor, q) && !bit(after, q) {
                    let before = (after & !(1u128 << pp)) | 1u128 << p;
                    insert(&mut keys, &mut ids, key(before, lv.region(q, before)));
                }
            }
        }
    }
    (keys, ids)
}

pub struct Ladder {
    /// tables[k - 1]: the solvable k-box states
    tables: Vec<(Vec<u128>, Ids)>,
}

impl Ladder {
    /// Tables for groups of 1 to min(4, boxes - 1) boxes, as in the old study.
    pub fn new(lv: &Level) -> Ladder {
        let kmax = 4.min((lv.boxes0.count_ones() as usize).saturating_sub(1));
        Ladder { tables: (1..=kmax).map(|k| solvable_table(lv, k)).collect() }
    }

    pub fn entries(&self) -> usize {
        self.tables.iter().map(|t| t.0.len()).sum()
    }

    /// Smallest k such that some k of the boxes can't be solved on their own; 0 if none.
    pub fn smallest_dead_group(&self, lv: &Level, boxes: u128, player: i32) -> usize {
        let cell = lv.region(player, boxes).trailing_zeros() as i32;
        let bl: Vec<i32> = bits(boxes).collect();
        for (i, (keys, ids)) in self.tables.iter().enumerate() {
            for mask in (0u32..1 << bl.len()).filter(|m| m.count_ones() as usize == i + 1) {
                let s = subset(&bl, mask);
                if ids.get(keys, key(s, lv.region(cell, s))).is_none() {
                    return i + 1;
                }
            }
        }
        0
    }
}

/// Map-based search cost of deadlocked state s: s and every state reachable from it, minus the
/// rule-dead ones (generated, never expanded). `seen` must be all zero; it is left that way.
pub fn expansions(m: &Map, s: usize, seen: &mut [u64], queue: &mut Vec<u32>) -> u64 {
    if m.rule_dead[s] {
        return 0;
    }
    queue.clear();
    queue.push(s as u32);
    seen[s / 64] |= 1 << (s % 64);
    let (mut head, mut n) = (0, 0);
    while let Some(&v) = queue.get(head) {
        head += 1;
        n += !m.rule_dead[v as usize] as u64;
        for &c in m.children(v as usize) {
            let c = c as usize;
            if seen[c / 64] >> (c % 64) & 1 == 0 {
                seen[c / 64] |= 1 << (c % 64);
                queue.push(c as u32);
            }
        }
    }
    for &v in queue.iter() {
        seen[v as usize / 64] &= !(1 << (v % 64));
    }
    n
}

/// The rule-pruned breadth-first search itself, from scratch. Returns (states expanded,
/// Some(true) if it proved the position lost, Some(false) if it found a solution, None if it
/// expanded `budget` states first).
pub fn search(lv: &Level, boxes: u128, player: i32, budget: u64) -> (u64, Option<bool>) {
    if lv.win(boxes) {
        return (0, Some(false));
    }
    if lv.rules_dead(boxes) {
        return (0, Some(true));
    }
    let k0 = key(boxes, lv.region(player, boxes));
    let (mut keys, mut ids) = (vec![k0], Ids { slots: Vec::new(), len: 0 });
    ids.get_or_insert(&keys, k0, 0);
    let (mut queue, mut head, mut n) = (vec![k0], 0, 0);
    while let Some(&k) = queue.get(head) {
        if n == budget {
            return (n, None);
        }
        head += 1;
        n += 1;
        let bx = k & CELLS;
        for (b, t) in lv.pushes(bx, lv.region((k >> 100) as i32, bx)) {
            let nb = (bx & !(1u128 << b)) | 1u128 << t;
            if lv.win(nb) {
                return (n, Some(false));
            }
            let nk = key(nb, lv.region(b, nb));
            let next = keys.len() as u32;
            if ids.get_or_insert(&keys, nk, next) == next {
                keys.push(nk);
                if !lv.cheap_dead(nb, t) {
                    queue.push(nk);
                }
            }
        }
    }
    (n, Some(true))
}

pub struct Row {
    pub boxes: u128,
    pub player: i32,
    pub deadlocked: bool,
    pub rules: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Proof {
    pub ladder: usize,
    pub ladder_ns: u64,
    pub rules_ns: u64,
    pub expansions: Option<u64>,
    pub search_ns: Option<u64>,
}

fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

/// Proofs for the positions of one level, `threads` positions at a time. Checks every answer
/// against the exact labels and the map; an error names what disagreed.
pub fn prove_level(lv: &Level, states: usize, rows: &[Row], threads: usize) -> std::result::Result<Vec<Proof>, String> {
    let m = map(lv, usize::MAX).ok_or("map failed")?;
    if m.keys.len() != states {
        return Err(format!("map has {} states, manifest says {states}", m.keys.len()));
    }
    let ladder = Ladder::new(lv);
    let mut ids: HashMap<u128, u32> = rows.iter().map(|r| (key(r.boxes, lv.region(r.player, r.boxes)), u32::MAX)).collect();
    for (s, k) in m.keys.iter().enumerate() {
        if let Some(id) = ids.get_mut(k) {
            *id = s as u32;
        }
    }
    let chunk = rows.len().div_ceil(threads.max(1)).max(1);
    let ranges: Vec<std::ops::Range<usize>> = (0..rows.len()).step_by(chunk).map(|a| a..(a + chunk).min(rows.len())).collect();
    let parts = par_map(&ranges, threads, |range| {
        let (mut seen, mut queue) = (vec![0u64; m.keys.len() / 64 + 1], Vec::new());
        let mut out = Vec::with_capacity(range.len());
        for r in &rows[range.clone()] {
            let t = Instant::now();
            let rules = lv.rules_dead(r.boxes);
            let rules_ns = ns(t);
            let t = Instant::now();
            let k = ladder.smallest_dead_group(lv, r.boxes, r.player);
            let ladder_ns = ns(t);
            let s = ids[&key(r.boxes, lv.region(r.player, r.boxes))];
            if s == u32::MAX {
                return Err(format!("position {:x} @ {} not in the map", r.boxes, r.player));
            }
            let s = s as usize;
            if rules != r.rules || m.solvable(s) == r.deadlocked {
                return Err(format!("position {:x} @ {}: labels disagree with positions.csv", r.boxes, r.player));
            }
            if (k > 0 || rules) && !r.deadlocked {
                return Err(format!("position {:x} @ {}: a proof flagged a solvable position", r.boxes, r.player));
            }
            if r.deadlocked && s != 0 && m.rule_dead[s] != rules {
                return Err(format!("position {:x} @ {}: rule-dead on the map but not on the board, or back", r.boxes, r.player));
            }
            let expansions = r.deadlocked.then(|| if rules { 0 } else { expansions(&m, s, &mut seen, &mut queue) });
            out.push(Proof { ladder: k, ladder_ns, rules_ns, expansions, search_ns: None });
        }
        Ok(out)
    });
    let mut proofs = Vec::with_capacity(rows.len());
    for p in parts {
        proofs.extend(p?);
    }
    drop(m);
    let timed: Vec<usize> = (0..rows.len()).filter(|&i| proofs[i].expansions.is_some_and(|e| 200 < e && e < 300_000)).take(SEARCH_TIMED).collect();
    for i in timed {
        let t = Instant::now();
        let (n, proved) = search(lv, rows[i].boxes, rows[i].player, u64::MAX);
        proofs[i].search_ns = Some(ns(t));
        if proved != Some(true) || Some(n) != proofs[i].expansions {
            return Err(format!("search from {:x} @ {}: {n} expansions, {proved:?}; map says {:?}", rows[i].boxes, rows[i].player, proofs[i].expansions));
        }
    }
    Ok(proofs)
}

/// positions.csv of a split as (level id, its rows), levels in file order; each level's rows must
/// be contiguous.
fn read_positions(data: &Path, split: &str) -> Result<Vec<(String, Vec<Row>)>> {
    let text = fs::read_to_string(data.join(split).join("positions.csv"))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or_default().split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name).ok_or_else(|| Error::other(format!("positions.csv has no {name} column")));
    let (c_level, c_boxes, c_player, c_dead, c_rules) = (col("level")?, col("boxes")?, col("player")?, col("deadlocked")?, col("rules")?);
    let mut levels: Vec<(String, Vec<Row>)> = Vec::new();
    for line in lines {
        let r: Vec<&str> = line.split(',').collect();
        let bad = || Error::other(format!("{split}/positions.csv: bad row {line}"));
        let row = Row {
            boxes: u128::from_str_radix(r[c_boxes], 16).map_err(|_| bad())?,
            player: r[c_player].parse().map_err(|_| bad())?,
            deadlocked: r[c_dead] == "1",
            rules: r[c_rules] == "1",
        };
        match levels.last_mut() {
            Some((id, rows)) if id == r[c_level] => rows.push(row),
            _ => {
                if levels.iter().any(|(id, _)| id == r[c_level]) {
                    return Err(Error::other(format!("{split}/positions.csv: rows of {} are not together", r[c_level])));
                }
                levels.push((r[c_level].to_string(), vec![row]));
            }
        }
    }
    Ok(levels)
}

/// Pairs each level of `levels` with its kept level of the build.
fn with_levels<'a>(levels: &'a [(String, Vec<Row>)], kept: &'a [Kept], split: &str) -> Result<Vec<(&'a str, &'a Vec<Row>, &'a Kept)>> {
    levels
        .iter()
        .map(|(id, rows)| kept.iter().find(|k| k.0 == split && k.1 == *id).map(|k| (id.as_str(), rows, k)).ok_or_else(|| Error::other(format!("{id} is not a kept {split} level"))))
        .collect()
}

/// Writes <split>/proofs.csv for val and test. Levels go `threads` at a time while their maps fit
/// `mem_gb`, bigger ones one at a time with their positions spread over the threads.
pub fn run(data: &Path, mem_gb: usize, threads: usize) -> Result<()> {
    const SPLITS: [&str; 2] = ["val", "test"];
    for split in SPLITS {
        if data.join(split).join("proofs.csv").exists() {
            return Err(Error::other(format!("{split}/proofs.csv already exists; delete it to redo")));
        }
    }
    let kept = kept_levels(data)?;
    let small = mem_gb * 1_000_000_000 / BYTES_PER_STATE / threads;
    for split in SPLITS {
        let t0 = Instant::now();
        let levels = read_positions(data, split)?;
        let jobs = with_levels(&levels, &kept, split)?;
        let work = |&(id, rows, k): &(&str, &Vec<Row>, &Kept), threads| prove_level(&k.4, k.3, rows, threads).map_err(|e| Error::other(format!("{id}: {e}")));
        let mut done = par_map(&jobs, threads, |j| (j.2.3 <= small).then(|| work(j, 1)));
        for (j, d) in jobs.iter().zip(done.iter_mut()) {
            if d.is_none() {
                *d = Some(work(j, threads));
            }
        }
        let mut csv = String::from("ladder,ladder_ns,rules_ns,expansions,search_ns\n");
        let (mut rows, mut flagged, mut dead, mut timed) = (0, 0, 0, 0);
        for d in done {
            for p in d.unwrap()? {
                let opt = |x: Option<u64>| x.map_or(String::new(), |v| v.to_string());
                csv += &format!("{},{},{},{},{}\n", p.ladder, p.ladder_ns, p.rules_ns, opt(p.expansions), opt(p.search_ns));
                rows += 1;
                flagged += (p.ladder > 0) as usize;
                dead += p.expansions.is_some() as usize;
                timed += p.search_ns.is_some() as usize;
            }
        }
        fs::write(data.join(split).join("proofs.csv"), csv)?;
        eprintln!(
            "{split:5} {} levels, {rows} positions: {dead} deadlocked, ladder flags {flagged}, {timed} searches timed ({:.1} s)",
            jobs.len(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// Mean time of one call of f, over `reps` back-to-back calls.
fn per_call<T>(reps: u32, mut f: impl FnMut() -> T) -> u64 {
    let t = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(f());
    }
    ns(t) / reps as u64
}

/// Times the proof checks on every position of `split`, on one thread, for clean numbers on an idle
/// machine. Writes to `out`:
///   <split>_proof_costs.csv   row for row with positions.csv: rules_ns and ladder_ns (means over
///                             repeated calls), and for deadlocked rows search_ns and expansions
///                             (the search run once, to the end)
///   <split>_ladder_tables.csv per level: boxes, table entries, ns to build the ladder's tables
/// Expansions are checked against <split>/proofs.csv.
pub fn cost(data: &Path, split: &str, out: &Path) -> Result<()> {
    let (pos_path, tab_path) = (out.join(format!("{split}_proof_costs.csv")), out.join(format!("{split}_ladder_tables.csv")));
    if pos_path.exists() || tab_path.exists() {
        return Err(Error::other(format!("{} already exists; delete it to redo", pos_path.display())));
    }
    let kept = kept_levels(data)?;
    let levels = read_positions(data, split)?;
    let proofs = fs::read_to_string(data.join(split).join("proofs.csv"))?;
    let mut expected = proofs.lines().skip(1).map(|l| l.split(',').nth(3).unwrap_or_default().parse::<u64>().ok());
    let (mut pos_csv, mut tab_csv) = (String::from("rules_ns,ladder_ns,search_ns,expansions\n"), String::from("level,boxes,table_entries,table_ns\n"));
    let t0 = Instant::now();
    for (id, rows, k) in with_levels(&levels, &kept, split)? {
        let lv = &k.4;
        let t = Instant::now();
        let ladder = Ladder::new(lv);
        tab_csv += &format!("{id},{},{},{}\n", lv.boxes0.count_ones(), ladder.entries(), ns(t));
        for r in rows {
            let rules_ns = per_call(64, || lv.rules_dead(std::hint::black_box(r.boxes)));
            let ladder_ns = per_call(8, || ladder.smallest_dead_group(lv, std::hint::black_box(r.boxes), r.player));
            let mut search_cols = String::from(",");
            let want = expected.next().ok_or_else(|| Error::other("proofs.csv is shorter than positions.csv"))?;
            if r.deadlocked {
                let t = Instant::now();
                let (n, proved) = search(lv, r.boxes, r.player, u64::MAX);
                let search_ns = ns(t);
                if proved != Some(true) || Some(n) != want {
                    return Err(Error::other(format!("{id}: search from {:x} @ {} gave {n}, {proved:?}; proofs.csv says {want:?}", r.boxes, r.player)));
                }
                search_cols = format!("{search_ns},{n}");
            }
            pos_csv += &format!("{rules_ns},{ladder_ns},{search_cols}\n");
        }
        eprintln!("{id} ({} boxes, {} positions) done at {:.0} s", lv.boxes0.count_ones(), rows.len(), t0.elapsed().as_secs_f64());
    }
    fs::create_dir_all(out)?;
    fs::write(pos_path, pos_csv)?;
    fs::write(tab_path, tab_csv)?;
    Ok(())
}
