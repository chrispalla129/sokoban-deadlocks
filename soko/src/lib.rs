//! Exact push-space map of a 10x10 Sokoban level: every reachable state, pruned by the quick
//! deadlock rules, with exact solvable labels. A port of scaling_study/code/pilot.py and the
//! capped_map in scale_run.py: same rules, so it gives the same state counts.
//!
//! Cells are numbered r*10+c. Box sets and player regions are u128 bitmasks over the 100 cells.

pub mod big;
pub mod generator;
pub mod prove;
pub mod sample;
pub mod splits;

pub const W: i32 = 10;
const CELLS: u128 = (1 << 100) - 1;
const DIRS: [i32; 4] = [-W, W, -1, 1]; // U D L R

/// `f` over every item on `threads` workers; results in item order.
pub fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|sc| {
        let workers: Vec<_> = (0..threads.clamp(1, items.len().max(1)))
            .map(|_| {
                sc.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= items.len() {
                            return done;
                        }
                        done.push((i, f(&items[i])));
                    }
                })
            })
            .collect();
        workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
    });
    out.sort_by_key(|p| p.0);
    out.into_iter().map(|p| p.1).collect()
}

#[inline]
fn bit(x: u128, i: i32) -> bool {
    (x >> i) & 1 == 1
}

#[inline]
fn bits(mut x: u128) -> impl Iterator<Item = i32> {
    std::iter::from_fn(move || {
        (x != 0).then(|| {
            let i = x.trailing_zeros() as i32;
            x &= x - 1;
            i
        })
    })
}

/// Boxoban text format: a `; name` line, then rows that start with `#`.
pub fn parse_levels(text: &str) -> Vec<(String, Vec<&str>)> {
    let mut out: Vec<(String, Vec<&str>)> = Vec::new();
    for line in text.lines() {
        if let Some(name) = line.strip_prefix(';') {
            out.push((name.trim().to_string(), Vec::new()));
        } else if line.starts_with('#') {
            match out.last_mut() {
                Some(level) => level.1.push(line),
                None => out.push((String::new(), vec![line])),
            }
        }
    }
    out.retain(|level| !level.1.is_empty());
    out
}

pub struct Level {
    pub floor: u128,
    pub goals: u128,
    pub boxes0: u128,
    pub player0: i32,
    walls: u128,
    /// squares from which a lone box can reach no goal
    dead: u128,
    /// goals a lone box on each square can be pushed to (player assumed able to get behind it)
    reach: [u128; 100],
}

impl Level {
    pub fn new(rows: &[&str]) -> Result<Level, String> {
        if rows.len() > W as usize {
            return Err(format!("more than {W} rows"));
        }
        let (mut floor, mut goals, mut boxes, mut player) = (0u128, 0u128, 0u128, None);
        for (r, row) in rows.iter().enumerate() {
            let row: Vec<char> = row.chars().collect();
            if row.len() > W as usize {
                return Err(format!("row longer than {W}"));
            }
            for c in 0..W as usize {
                let ch = row.get(c).copied().unwrap_or(' '); // short rows pad with floor, like Python's ljust
                let i = r * W as usize + c;
                if ch != '#' {
                    floor |= 1 << i;
                }
                if ".*+".contains(ch) {
                    goals |= 1 << i;
                }
                if "$*".contains(ch) {
                    boxes |= 1 << i;
                }
                if "@+".contains(ch) {
                    player = Some(i as i32);
                }
            }
        }
        let border = (0..100)
            .filter(|i| [0, 9].contains(&(i / 10)) || [0, 9].contains(&(i % 10)))
            .fold(0u128, |m, i| m | 1 << i);
        if floor & border != 0 {
            return Err("level must be enclosed by walls".into());
        }
        let player0 = player.ok_or("no player")?;
        let mut reach = [0u128; 100];
        for x in bits(floor) {
            let (mut seen, mut stack) = (1u128 << x, vec![x]);
            while let Some(y) = stack.pop() {
                for d in DIRS {
                    if bit(floor, y - d) && bit(floor, y + d) && !bit(seen, y + d) {
                        seen |= 1 << (y + d);
                        stack.push(y + d);
                    }
                }
            }
            reach[x as usize] = seen & goals;
        }
        let dead = bits(floor).filter(|&x| reach[x as usize] == 0).fold(0u128, |m, x| m | 1 << x);
        Ok(Level { floor, goals, boxes0: boxes, player0, walls: CELLS & !floor, dead, reach })
    }

    /// Cells the player can walk to from `start` without pushing.
    pub fn region(&self, start: i32, boxes: u128) -> u128 {
        let free = self.floor & !boxes;
        let mut reg = 1u128 << start;
        loop {
            let nxt = reg | (((reg << 1) | (reg >> 1) | (reg << W) | (reg >> W)) & free);
            if nxt == reg {
                return reg;
            }
            reg = nxt;
        }
    }

    pub fn win(&self, boxes: u128) -> bool {
        boxes & !self.goals == 0
    }

    /// 2x2 rule: a window containing dst that is all walls/boxes and holds a box off its goal.
    fn freeze_at(&self, boxes: u128, dst: i32) -> bool {
        let blocked = self.walls | boxes;
        [dst, dst - 1, dst - W, dst - W - 1].into_iter().any(|a| {
            let cells = [a, a + 1, a + W, a + W + 1];
            cells.iter().all(|&c| bit(blocked, c)) && cells.iter().any(|&c| bit(boxes, c) && !bit(self.goals, c))
        })
    }

    /// No way to give every box its own reachable goal (bipartite matching, Kuhn's algorithm).
    fn matching_fails(&self, boxes: u128) -> bool {
        let (mut bl, mut n) = ([0i32; 64], 0);
        for b in bits(boxes) {
            bl[n] = b;
            n += 1;
        }
        let mut owner = [u8::MAX; 100];
        (0..n).any(|i| !self.augment(i, &bl, &mut owner, &mut 0))
    }

    fn augment(&self, i: usize, bl: &[i32; 64], owner: &mut [u8; 100], seen: &mut u128) -> bool {
        for g in bits(self.reach[bl[i] as usize]) {
            if bit(*seen, g) {
                continue;
            }
            *seen |= 1 << g;
            let o = owner[g as usize];
            if o == u8::MAX || self.augment(o as usize, bl, owner, seen) {
                owner[g as usize] = i as u8;
                return true;
            }
        }
        false
    }

    /// Quick rules, checked right after the push that moved a box onto dst.
    fn cheap_dead(&self, boxes: u128, dst: i32) -> bool {
        bit(self.dead, dst) || self.freeze_at(boxes, dst) || self.matching_fails(boxes)
    }

    /// The quick rules on a whole board, as a runtime check sees it: a box on a dead square, a
    /// frozen 2x2 block with a box off its goal, or no box-to-goal matching.
    pub fn rules_dead(&self, boxes: u128) -> bool {
        boxes & self.dead != 0 || bits(boxes).any(|b| self.freeze_at(boxes, b)) || self.matching_fails(boxes)
    }

    /// Legal pushes as (box cell, cell it moves to), for a player who can reach any cell of `reg`.
    pub fn pushes(&self, boxes: u128, reg: u128) -> impl Iterator<Item = (i32, i32)> + '_ {
        bits(boxes).flat_map(move |b| {
            DIRS.into_iter()
                .filter(move |&d| bit(reg, b - d) && bit(self.floor, b + d) && !bit(boxes, b + d))
                .map(move |d| (b, b + d))
        })
    }
}

/// State key: box set | player's canonical (lowest reachable) cell << 100.
fn key(boxes: u128, reg: u128) -> u128 {
    boxes | (reg.trailing_zeros() as u128) << 100
}

/// splitmix64 finalizer over the folded key: well mixed low bits for the slot index.
fn hash(x: u128) -> usize {
    let mut z = (x as u64) ^ ((x >> 64) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as usize
}

const EMPTY: u32 = u32::MAX;

/// Hash set of state ids with linear probing. Keys are stored once, in `keys`, so a slot is
/// a 4-byte id instead of a 32-byte HashMap<u128, u32> entry.
struct Ids {
    slots: Vec<u32>,
    len: usize,
}

impl Ids {
    /// Id already holding key k, or `next` after inserting it. keys[..len] must hold every inserted key.
    fn get_or_insert(&mut self, keys: &[u128], k: u128, next: u32) -> u32 {
        if (self.len + 1) * 4 > self.slots.len() * 3 {
            self.slots = vec![EMPTY; (self.slots.len() * 2).max(1 << 16)];
            for id in 0..self.len {
                self.place(keys[id], id as u32);
            }
        }
        let mask = self.slots.len() - 1;
        let mut i = hash(k) & mask;
        loop {
            match self.slots[i] {
                EMPTY => {
                    self.slots[i] = next;
                    self.len += 1;
                    return next;
                }
                id if keys[id as usize] == k => return id,
                _ => i = (i + 1) & mask,
            }
        }
    }

    /// Id holding key k, if it was inserted.
    fn get(&self, keys: &[u128], k: u128) -> Option<u32> {
        let mask = self.slots.len().checked_sub(1)?;
        let mut i = hash(k) & mask;
        loop {
            match self.slots[i] {
                EMPTY => return None,
                id if keys[id as usize] == k => return Some(id),
                _ => i = (i + 1) & mask,
            }
        }
    }

    fn place(&mut self, k: u128, id: u32) {
        let mask = self.slots.len() - 1;
        let mut i = hash(k) & mask;
        while self.slots[i] != EMPTY {
            i = (i + 1) & mask;
        }
        self.slots[i] = id;
    }
}

pub struct Map {
    /// state id -> key (see `key`); 0 is the start, ids are in BFS order
    pub keys: Vec<u128>,
    /// caught by the quick rules: generated but never expanded (all are deadlocked)
    pub rule_dead: Vec<bool>,
    /// pushes out of state s lead to tgt[off[s]..off[s+1]]; empty for wins and rule-dead states
    pub off: Vec<u32>,
    pub tgt: Vec<u32>,
    /// fewest pushes to a solved state; u16::MAX for deadlocked states
    pub to_win: Vec<u16>,
}

impl Map {
    pub fn children(&self, s: usize) -> &[u32] {
        &self.tgt[self.off[s] as usize..self.off[s + 1] as usize]
    }

    pub fn solvable(&self, s: usize) -> bool {
        self.to_win[s] != u16::MAX
    }

    /// Deadlocked states one push away from a solvable state.
    pub fn just_lost(&self) -> Vec<bool> {
        let mut jl = vec![false; self.keys.len()];
        for s in (0..self.keys.len()).filter(|&s| self.solvable(s)) {
            for &c in self.children(s) {
                jl[c as usize] |= !self.solvable(c as usize);
            }
        }
        jl
    }
}

/// Full deadlock-pruned BFS over push states, then exact labels.
/// None if the map grows past `max_states` (or past 2^32 pushes, far beyond any RAM here).
pub fn map(lv: &Level, max_states: usize) -> Option<Map> {
    let max_states = max_states.min(EMPTY as usize - 1);
    let k0 = key(lv.boxes0, lv.region(lv.player0, lv.boxes0));
    let mut ids = Ids { slots: Vec::new(), len: 0 };
    ids.get_or_insert(&[], k0, 0);
    let (mut keys, mut rule_dead, mut off, mut tgt) = (vec![k0], vec![false], vec![0u32], Vec::new());
    let mut sid = 0;
    while sid < keys.len() {
        // FIFO order == id order, so no explicit queue
        if keys.len() > max_states {
            return None;
        }
        let boxes = keys[sid] & CELLS;
        if !(rule_dead[sid] || lv.win(boxes)) {
            let reg = lv.region((keys[sid] >> 100) as i32, boxes);
            for (b, t) in lv.pushes(boxes, reg) {
                let nb = (boxes & !(1u128 << b)) | (1u128 << t);
                let nk = key(nb, lv.region(b, nb));
                let next = keys.len() as u32;
                let nid = ids.get_or_insert(&keys, nk, next);
                if nid == next {
                    keys.push(nk);
                    rule_dead.push(!lv.win(nb) && lv.cheap_dead(nb, t));
                }
                tgt.push(nid);
            }
        }
        off.push(u32::try_from(tgt.len()).ok()?);
        sid += 1;
    }
    drop(ids);
    let n = keys.len();

    // reverse graph (CSR): parents of t are rsrc[roff[t]..roff[t+1]]. Rule-dead states can never
    // be solvable, so the backward flood never visits them and their in-edges are left out.
    let mut roff = vec![0u32; n + 1];
    for &t in &tgt {
        roff[t as usize] += !rule_dead[t as usize] as u32;
    }
    let mut acc = 0;
    for x in roff.iter_mut() {
        acc += *x;
        *x = acc;
    }
    let mut rsrc = vec![0u32; acc as usize];
    for s in (0..n).rev() {
        for &t in &tgt[off[s] as usize..off[s + 1] as usize] {
            if !rule_dead[t as usize] {
                roff[t as usize] -= 1;
                rsrc[roff[t as usize] as usize] = s as u32;
            }
        }
    }

    // pushes to win: breadth-first backwards from every win; never reached = deadlocked
    let mut to_win = vec![u16::MAX; n];
    let mut queue: Vec<u32> = (0..n as u32).filter(|&s| lv.win(keys[s as usize] & CELLS)).collect();
    for &s in &queue {
        to_win[s as usize] = 0;
    }
    let mut head = 0;
    while let Some(&v) = queue.get(head) {
        head += 1;
        let d = to_win[v as usize] + 1;
        assert!(d < u16::MAX, "a solution longer than 65534 pushes");
        for &u in &rsrc[roff[v as usize] as usize..roff[v as usize + 1] as usize] {
            if to_win[u as usize] == u16::MAX {
                to_win[u as usize] = d;
                queue.push(u);
            }
        }
    }
    Some(Map { keys, rule_dead, off, tgt, to_win })
}
