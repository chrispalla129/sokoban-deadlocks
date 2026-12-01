//! Train / val / test level splits.
//!
//! - Split by level, never by position. Each (split, box count) draws from its own seed range.
//! - Duplicates, counting rotated and mirrored copies, are removed across all splits, filling
//!   test first, so the test set never depends on the other splits.
//! - A row keeps the first N unique levels, in seed order, whose full map fits under
//!   `max_states`. Every candidate before the cut is in the manifest as kept, over_cap or
//!   duplicate, so the levels left out by the cap can be counted.
//!
//! Output: `<split>/boxes<N>.txt` (kept levels, `; <id>` headers) and `manifest.csv`.

use crate::{Level, W, bits, generator, map, par_map};
use std::collections::HashMap;
use std::fs;
use std::io::{Error, Result, Write};
use std::path::Path;
use std::time::Instant;

/// (split, [(boxes, levels)]), filled in this order. `build` can swap the train row's box counts.
pub const PLAN: [(&str, &[(usize, usize)]); 3] = [
    ("test", &[(4, 40), (5, 40), (6, 40), (7, 40), (8, 40)]),
    ("val", &[(4, 200), (5, 40), (6, 40), (7, 40), (8, 40)]),
    ("train", &[(4, 2000)]),
];

const SEEDS_PER_ROW: u64 = 1_000_000;
/// Peak mapper memory per state, measured on 3.7M-115M-state levels.
pub const BYTES_PER_STATE: usize = 55;

/// test draws seeds 3BB_000_000.., val 2BB_.., train 1BB_.. (BB = box count), so an id
/// like gen-308000017 reads as test, 8 boxes, candidate 17.
fn seed_start(split_no: usize, boxes: usize) -> u64 {
    (3 - split_no as u64) * 100 * SEEDS_PER_ROW + boxes as u64 * SEEDS_PER_ROW
}

/// Same key for the same puzzle under the 8 board symmetries: walls, goals, boxes and the
/// player's walkable region (any start inside it gives the same push-space).
pub fn canonical(lv: &Level) -> [u128; 4] {
    let region = lv.region(lv.player0, lv.boxes0);
    (0..8).map(|t| [lv.floor, lv.goals, lv.boxes0, region].map(|m| transform(m, t))).min().unwrap()
}

fn transform(m: u128, t: u8) -> u128 {
    bits(m).fold(0, |acc, i| {
        let (mut r, mut c) = (i / W, i % W);
        if t & 4 != 0 {
            (r, c) = (c, r);
        }
        if t & 1 != 0 {
            r = W - 1 - r;
        }
        if t & 2 != 0 {
            c = W - 1 - c;
        }
        acc | 1 << (r * W + c)
    })
}

/// Builds every split of `PLAN` into `out`. `train` replaces the training row's level count and
/// `train_boxes` its box counts (`train` levels each, filled in the order given); since train is
/// filled last and in seed order, test and val don't change and the first levels of a bigger
/// train row are those of a smaller one. `limit` caps each row's level count (for a pilot).
/// Mapping runs `threads` levels at a time under a per-thread cap that fits `mem_gb`, then
/// retries bigger levels one at a time at `max_states`; results don't depend on `threads`.
pub fn build(out: &Path, limit: Option<usize>, train: Option<usize>, train_boxes: &[usize], max_states: usize, mem_gb: usize, threads: usize) -> Result<()> {
    let mem = mem_gb * 1_000_000_000;
    if max_states * BYTES_PER_STATE > mem {
        let need = (max_states * BYTES_PER_STATE).div_ceil(1_000_000_000);
        return Err(Error::other(format!("mapping {max_states} states needs about {need} GB; raise --mem-gb")));
    }
    let small = (mem / BYTES_PER_STATE / threads).min(max_states);
    let manifest_path = out.join("manifest.csv");
    if manifest_path.exists() {
        return Err(Error::other(format!("{} already exists; delete it to rebuild", manifest_path.display())));
    }
    fs::create_dir_all(out)?;
    let mut manifest = fs::File::create(&manifest_path)?;
    writeln!(manifest, "id,source,split,boxes,seed,steps,status,duplicate_of,floor,states,max_states")?;
    let mut seen: HashMap<[u128; 4], String> = HashMap::new();

    for (split_no, (split, rows)) in PLAN.iter().enumerate() {
        fs::create_dir_all(out.join(split))?;
        let rows: Vec<(usize, usize)> = match *split {
            "train" => train_boxes.iter().map(|&b| (b, train.unwrap_or(rows[0].1))).collect(),
            _ => rows.to_vec(),
        };
        for &(boxes, count) in &rows {
            let t0 = Instant::now();
            let count = limit.map_or(count, |l| count.min(l));
            let steps = generator::default_steps(boxes).unwrap();
            let start = seed_start(split_no, boxes);
            let (mut next_seed, mut last_seed, mut text) = (start, start, String::new());
            let (mut kept, mut over, mut dups, mut failed) = (0, 0, 0, 0);
            while kept < count {
                let need = count - kept;
                let seeds: Vec<u64> = (next_seed..next_seed + (need + need / 4 + threads) as u64).collect();
                next_seed += seeds.len() as u64;
                if next_seed > start + SEEDS_PER_ROW {
                    return Err(Error::other(format!("{split} {boxes} boxes ran out of seeds")));
                }
                let cands = par_map(&seeds, threads, |&s| {
                    let rows = generator::generate(s, boxes, steps).ok()?;
                    let lv = Level::new(&rows.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
                    let states = map(&lv, small).map(|m| m.keys.len());
                    Some((rows, lv, states))
                });
                for (&s, cand) in seeds.iter().zip(&cands) {
                    if kept == count {
                        break; // past the cut: not recorded
                    }
                    last_seed = s;
                    let Some((rows, lv, states)) = cand else {
                        failed += 1;
                        continue;
                    };
                    let id = format!("gen-{s}");
                    let key = canonical(lv);
                    let (status, dup_of, states) = match seen.get(&key) {
                        Some(orig) => {
                            dups += 1;
                            ("duplicate", orig.as_str(), None)
                        }
                        None => {
                            seen.insert(key, id.clone());
                            let states = states.or_else(|| (small < max_states).then(|| map(lv, max_states)).flatten().map(|m| m.keys.len()));
                            if states.is_some() {
                                kept += 1;
                                text += &format!("; {id}\n{}\n\n", rows.join("\n"));
                            } else {
                                over += 1;
                            }
                            (if states.is_some() { "kept" } else { "over_cap" }, "", states)
                        }
                    };
                    let states = states.map_or(String::new(), |n| n.to_string());
                    writeln!(manifest, "{id},generated,{split},{boxes},{s},{steps},{status},{dup_of},{},{states},{max_states}", lv.floor.count_ones())?;
                }
            }
            fs::write(out.join(split).join(format!("boxes{boxes}.txt")), text)?;
            eprintln!(
                "{split:5} {boxes} boxes: {kept} kept, {over} over the cap, {dups} duplicates, {failed} seeds failed to generate (seeds {start}..={last_seed}, {:.1} s)",
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
