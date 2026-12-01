//! Labeled positions for the kept levels of a build, drawn from each level's full map.
//!
//! Groups (per level; train gets 20 of each, val and test up to 150):
//!   winnable       uniform over winnable positions (solved ones excluded)
//!   just_lost      uniform over deadlocked positions one push from a winnable one
//!   last_winnable  a random winnable parent of each just_lost position, the player behind the
//!                  box it is about to push; `pair` links the two rows
//!   rules_miss     uniform over deadlocked positions the quick rules don't flag on the board
//!   rules_catch    uniform over positions the rules flag at the losing push (train only)
//!   as_played      distinct positions from PLAYTHROUGHS runs from the start, each push optimal
//!                  except a random one with probability DETOUR; a run ends at a win or its first
//!                  deadlock (val and test only)
//!
//! Every row has the pushes available, how many of them lose, whether the board rules flag it,
//! and pushes-to-win when winnable. The player stands where a push left it (pairs, as_played)
//! or on a random cell of its walkable region (other groups).

use crate::generator::{Rng, nth_bit};
use crate::splits::BYTES_PER_STATE;
use crate::{CELLS, Level, Map, map, par_map, parse_levels};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Error, Result};
use std::path::Path;
use std::time::Instant;

pub const DETOUR: f64 = 0.1;
pub const PLAYTHROUGHS: usize = 20;
const MAX_PUSHES: usize = 1000;

#[derive(Debug, PartialEq)]
pub struct Position {
    pub group: &'static str,
    pub pair: Option<usize>,
    pub boxes: u128,
    pub player: i32,
    pub deadlocked: bool,
    pub rules: bool,
    pub pushes: usize,
    pub losing: usize,
    pub to_win: Option<u16>,
}

/// Up to k of `items`, a uniform random subset in random order (reservoir sampling).
fn reservoir<T>(items: impl Iterator<Item = T>, k: usize, rng: &mut Rng) -> Vec<T> {
    let mut out = Vec::with_capacity(k);
    for (i, x) in items.enumerate() {
        if i < k {
            out.push(x);
        } else {
            let j = rng.below(i as u64 + 1) as usize;
            if j < k {
                out[j] = x;
            }
        }
    }
    for i in (1..out.len()).rev() {
        out.swap(i, rng.below(i as u64 + 1) as usize);
    }
    out
}

/// The push from parent boxes to child boxes: (box cell before, cell after).
fn push_between(parent: u128, child: u128) -> (i32, i32) {
    ((parent & !child).trailing_zeros() as i32, (child & !parent).trailing_zeros() as i32)
}

fn position(lv: &Level, m: &Map, s: usize, player: i32, group: &'static str, pair: Option<usize>) -> Position {
    let boxes = m.keys[s] & CELLS;
    let deadlocked = !m.solvable(s);
    let (pushes, losing) = if m.rule_dead[s] {
        // never expanded by the mapper; every push from a deadlocked position loses
        let n = lv.pushes(boxes, lv.region((m.keys[s] >> 100) as i32, boxes)).count();
        (n, n)
    } else {
        let c = m.children(s);
        (c.len(), c.iter().filter(|&&c| !m.solvable(c as usize)).count())
    };
    let to_win = (!deadlocked).then(|| m.to_win[s]);
    Position { group, pair, boxes, player, deadlocked, rules: lv.rules_dead(boxes), pushes, losing, to_win }
}

/// All groups for one level. `train` picks the training quotas; `seed` makes it deterministic.
pub fn sample_level(lv: &Level, m: &Map, seed: u64, train: bool) -> Vec<Position> {
    let mut rng = Rng(seed ^ 0x5341_4D50_4C45); // its own stream, apart from the generator's
    let (n, k) = (m.keys.len(), if train { 20 } else { 150 });
    let boxes = |s: usize| m.keys[s] & CELLS;
    let win = |s: usize| lv.win(boxes(s));
    let random_cell = |s: usize, rng: &mut Rng| {
        let reg = lv.region((m.keys[s] >> 100) as i32, boxes(s));
        nth_bit(reg, rng.below(reg.count_ones() as u64))
    };
    let mut out = Vec::new();

    for s in reservoir((0..n).filter(|&s| m.solvable(s) && !win(s)), k, &mut rng) {
        let p = random_cell(s, &mut rng);
        out.push(position(lv, m, s, p, "winnable", None));
    }

    let jl = m.just_lost();
    let lost = reservoir((0..n).filter(|&s| jl[s]), k, &mut rng);
    drop(jl);
    let index: HashMap<u32, usize> = lost.iter().enumerate().map(|(i, &c)| (c as u32, i)).collect();
    let (mut parent, mut seen) = (vec![0; lost.len()], vec![0u64; lost.len()]);
    for s in (0..n).filter(|&s| m.solvable(s)) {
        for c in m.children(s) {
            if let Some(&i) = index.get(c) {
                seen[i] += 1;
                if rng.below(seen[i]) == 0 {
                    parent[i] = s; // one-item reservoir: a uniform winnable parent
                }
            }
        }
    }
    for (i, &c) in lost.iter().enumerate() {
        let (b, t) = push_between(boxes(parent[i]), boxes(c));
        out.push(position(lv, m, parent[i], 2 * b - t, "last_winnable", Some(i)));
        out.push(position(lv, m, c, b, "just_lost", Some(i)));
    }

    // the map flags rules only at the losing push; drop the few the board rules still catch
    let cand = reservoir((0..n).filter(|&s| !m.solvable(s) && !m.rule_dead[s]), 2 * k, &mut rng);
    for s in cand.into_iter().filter(|&s| !lv.rules_dead(boxes(s))).take(k) {
        let p = random_cell(s, &mut rng);
        out.push(position(lv, m, s, p, "rules_miss", None));
    }

    if train {
        for s in reservoir((0..n).filter(|&s| m.rule_dead[s]), k, &mut rng) {
            let p = random_cell(s, &mut rng);
            out.push(position(lv, m, s, p, "rules_catch", None));
        }
        return out;
    }

    let (mut visited, mut order) = (HashSet::new(), Vec::new());
    for _ in 0..PLAYTHROUGHS {
        let (mut s, mut player) = (0, lv.player0);
        for _ in 0..MAX_PUSHES {
            if win(s) {
                break;
            }
            if visited.insert(s) {
                order.push((s, player));
            }
            if !m.solvable(s) {
                break;
            }
            let kids = m.children(s);
            let next = if rng.unit() < DETOUR {
                kids[rng.below(kids.len() as u64) as usize]
            } else {
                let best: Vec<u32> = kids.iter().copied().filter(|&c| m.to_win[c as usize] == m.to_win[s] - 1).collect();
                best[rng.below(best.len() as u64) as usize]
            } as usize;
            player = push_between(boxes(s), boxes(next)).0;
            s = next;
        }
    }
    for (s, player) in reservoir(order.into_iter(), k, &mut rng) {
        out.push(position(lv, m, s, player, "as_played", None));
    }
    out
}

/// A kept level of a build: (split, id, seed, map states, level).
pub(crate) type Kept = (String, String, u64, usize, Level);

/// Every kept level in `data/manifest.csv`, in manifest order, parsed from `<split>/boxes<N>.txt`.
pub(crate) fn kept_levels(data: &Path) -> Result<Vec<Kept>> {
    let manifest = fs::read_to_string(data.join("manifest.csv"))?;
    let mut lines = manifest.lines();
    let head: Vec<&str> = lines.next().unwrap_or_default().split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name).ok_or_else(|| Error::other(format!("manifest has no {name} column")));
    let (c_id, c_split, c_boxes, c_seed, c_status, c_states) = (col("id")?, col("split")?, col("boxes")?, col("seed")?, col("status")?, col("states")?);

    let (mut files, mut kept) = (HashMap::new(), Vec::new());
    for line in lines {
        let r: Vec<&str> = line.split(',').collect();
        if r[c_status] != "kept" {
            continue;
        }
        let (split, boxes) = (r[c_split], r[c_boxes]);
        if !files.contains_key(&(split, boxes)) {
            // each level file parsed once, by id: the train file holds thousands of levels
            let text = fs::read_to_string(data.join(split).join(format!("boxes{boxes}.txt")))?;
            let by_id: HashMap<String, Vec<String>> = parse_levels(&text).into_iter().map(|(id, rows)| (id, rows.into_iter().map(String::from).collect())).collect();
            files.insert((split, boxes), by_id);
        }
        let rows = files[&(split, boxes)].get(r[c_id]).ok_or_else(|| Error::other(format!("{} missing from its level file", r[c_id])))?;
        let lv = Level::new(&rows.iter().map(String::as_str).collect::<Vec<_>>()).map_err(Error::other)?;
        let num = |c: usize| r[c].parse::<usize>().map_err(|_| Error::other(format!("{}: bad {}", r[c_id], head[c])));
        kept.push((split.to_string(), r[c_id].to_string(), num(c_seed)? as u64, num(c_states)?, lv));
    }
    Ok(kept)
}

/// Samples every kept level of the build in `data` into `<split>/positions.csv`.
/// Levels go `threads` at a time while their maps fit `mem_gb`, bigger ones one at a time.
pub fn run(data: &Path, mem_gb: usize, threads: usize) -> Result<()> {
    let jobs = kept_levels(data)?;
    let mut splits: Vec<&str> = Vec::new();
    for split in jobs.iter().map(|j| j.0.as_str()) {
        if !splits.contains(&split) {
            if data.join(split).join("positions.csv").exists() {
                return Err(Error::other(format!("{split}/positions.csv already exists; delete it to resample")));
            }
            splits.push(split);
        }
    }

    let t0 = Instant::now();
    let small = mem_gb * 1_000_000_000 / BYTES_PER_STATE / threads;
    let work = |(split, id, seed, states, lv): &Kept| {
        let m = map(lv, usize::MAX).unwrap();
        if m.keys.len() != *states {
            return Err(Error::other(format!("{id}: map has {} states, manifest says {states}", m.keys.len())));
        }
        Ok(sample_level(lv, &m, *seed, *split == "train"))
    };
    let mut done = par_map(&jobs, threads, |j| (j.3 <= small).then(|| work(j)));
    for (j, d) in jobs.iter().zip(done.iter_mut()) {
        if d.is_none() {
            *d = Some(work(j));
        }
    }

    for split in splits {
        let mut csv = String::from("level,group,pair,boxes,player,deadlocked,rules,pushes,losing,to_win\n");
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for (j, d) in jobs.iter().zip(&done) {
            if j.0 != split {
                continue;
            }
            for p in d.as_ref().unwrap().as_ref().map_err(|e| Error::other(e.to_string()))? {
                let opt = |x: Option<String>| x.unwrap_or_default();
                csv += &format!(
                    "{},{},{},{:x},{},{},{},{},{},{}\n",
                    j.1,
                    p.group,
                    opt(p.pair.map(|x| x.to_string())),
                    p.boxes,
                    p.player,
                    p.deadlocked as u8,
                    p.rules as u8,
                    p.pushes,
                    p.losing,
                    opt(p.to_win.map(|x| x.to_string()))
                );
                match counts.iter_mut().find(|c| c.0 == p.group) {
                    Some(c) => c.1 += 1,
                    None => counts.push((p.group, 1)),
                }
            }
        }
        fs::write(data.join(split).join("positions.csv"), csv)?;
        let levels = jobs.iter().filter(|j| j.0 == split).count();
        let counts: Vec<String> = counts.iter().map(|(g, n)| format!("{g} {n}")).collect();
        eprintln!("{split:5} {levels} levels: {}", counts.join(", "));
    }
    eprintln!("{:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}
