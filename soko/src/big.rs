//! Big random levels: N x N boards (N up to 64), far past what a full map or a search can handle,
//! so every label comes from a certificate instead of a map.
//!
//! Generator (gym-sokoban's idea, scaled up): a random walk (turning back at the walls) stamps small floor masks until the room
//! has FLOOR_PER_BOX floor cells per box; goals go on random floor cells, each with a box on it;
//! then up to PULLS_PER_BOX reverse moves per box: walk anywhere, pull a box one cell (the same box keeps
//! going the same way with probability MOMENTUM; when the player traps itself, the last 1 to BACKUP
//! pulls are undone). The start is the state passed with the most pulls x total distance of the boxes
//! from their own goals (gym-sokoban's choice); the pulls up to it, read backwards, are a solution.
//! A level is kept once at least MIN_OFF of its boxes start off their goals. FLOOR_PER_BOX and the start
//! rule were tuned so 10x10 levels match the old study's (median 6,465 positions per level against 4,405).
//!
//! Labels:
//!   winnable    pulled: the end of a reverse walk of random length from the solved boxes, the player
//!               starting on a random free cell (the walk read backwards solves it); or a push from a
//!               winnable position that is reversible (the player can push the box straight back and
//!               then stands in the same region as before), lands on a known winnable position, or
//!               returns: the pushed box, moved alone, can get back into a known winnable position
//!   deadlocked  a push from a pulled position, proved lost by the quick rules (the same rules as
//!               lib.rs) or the ladder: some group of up to k boxes holding the pushed one can't be
//!               solved on its own (the parent is winnable, so every group without it is solvable)
//!   unknown     a push from a pulled position that neither certifies
//! Pulled positions need not be reachable from the level's start; they are winnable on its board.
//!
//! positions.csv groups, per level, up to SAMPLE rows each:
//!   winnable       a push from a pulled position certified only by its box returning (not simply
//!                  reversible), so the hardest certified positions: a pulled position never has a box
//!                  pressed against a wall or box in the direction it last moved, a push can
//!   pulled         a pulled position (solved excluded)
//!   walk           the end of 1 to WALK certified pushes from a pulled position
//!   just_lost      a deadlocked push from a pulled position; `pair` links it to ...
//!   last_winnable  ... the pulled position it was pushed from
//!   rules_miss     a deadlocked push from a pulled position that only the ladder proves
//!   unknown        an unlabeled push from a pulled position (deadlocked left empty)
//! Columns: level, group, pair, boxes (hex bitmask over cells r*N+c), player, deadlocked, rules,
//! ladder (smallest dead group holding the pushed box; 0 = none, or not checked), ladder_ns,
//! search (states prove::search's rule-pruned search expands to prove it lost; -1 = the budget ran
//! out first; run on the first SEARCHED rules_miss rows per level), search_ns.

use crate::generator::Rng;
use crate::par_map;
use std::collections::{HashSet, VecDeque};
use std::fmt::Write as _;
use std::fs;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::{Error, Result};
use std::path::Path;
use std::time::Instant;

pub const FLOOR_PER_BOX: usize = 7;
pub const PULLS_PER_BOX: usize = 30;
const MOMENTUM: f64 = 0.8;
const MIN_OFF: f64 = 0.75;
const ATTEMPTS: usize = 20;
/// most pulls undone when the reverse play traps the player
const BACKUP: u64 = 20;
const P_CHANGE: f64 = 0.35;
pub const SAMPLE: usize = 40;
const WALK: u64 = 20;
const PARENTS: usize = 200;
pub const SEARCHED: usize = 3;
/// Most solvable states a ladder table may hold; groups that size and up aren't checked past it.
const LADDER_CAP: usize = 30_000_000;

type Cells = Vec<usize>;

/// 128-bit fingerprint of a position key.
// shortcut: a collision would wrongly match a state (odds ~ states^2 / 2^129); exact keys if it ever matters.
fn fp(k: &[u16]) -> u128 {
    let (mut a, mut b) = (DefaultHasher::new(), DefaultHasher::new());
    k.hash(&mut a);
    (k, 1u8).hash(&mut b);
    (a.finish() as u128) << 64 | b.finish() as u128
}

fn at(c: usize, d: isize) -> usize {
    c.wrapping_add_signed(d)
}

pub struct Board {
    pub n: usize,
    pub floor: Vec<bool>,
    pub goals: Vec<bool>,
    dirs: [isize; 4],
    /// squares from which a lone box can reach no goal
    dead: Vec<bool>,
    /// goal numbers a lone box on each square can be pushed to (player assumed able to get behind it)
    reach: Vec<Vec<u16>>,
    ngoals: usize,
}

/// Flood-fill buffers: `mark[c] == stamp` for the cells of the last flood, also listed in `cells`.
pub struct Scratch {
    mark: Vec<u32>,
    stamp: u32,
    stack: Vec<usize>,
    cells: Vec<usize>,
}

fn reached(sc: &Scratch, c: usize) -> bool {
    sc.mark[c] == sc.stamp
}

#[derive(Clone)]
struct Pos {
    boxes: Vec<bool>,
    list: Cells,
    player: usize,
}

impl Pos {
    fn new(cells: usize, list: &[usize], player: usize) -> Pos {
        let mut boxes = vec![false; cells];
        list.iter().for_each(|&b| boxes[b] = true);
        Pos { boxes, list: list.to_vec(), player }
    }

    fn push(&self, b: usize, t: usize) -> Pos {
        let mut p = self.clone();
        (p.boxes[b], p.boxes[t], p.player) = (false, true, b);
        *p.list.iter_mut().find(|c| **c == b).unwrap() = t;
        p
    }
}

/// All k-element index sets of 0..m, in lexicographic order.
fn combinations(m: usize, k: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut c: Vec<usize> = (0..k).collect();
    if k > m {
        return out;
    }
    loop {
        out.push(c.clone());
        let Some(i) = (0..k).rev().find(|&i| c[i] < m - k + i) else { return out };
        c[i] += 1;
        for j in i + 1..k {
            c[j] = c[j - 1] + 1;
        }
    }
}

fn shuffle<T>(rng: &mut Rng, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i as u64 + 1) as usize);
    }
}

fn pack(cells: &[usize], low: usize) -> u64 {
    cells.iter().fold(low as u64, |k, &c| k << 12 | c as u64)
}

fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

impl Board {
    pub fn new(n: usize, floor: Vec<bool>, goals: Vec<bool>) -> Board {
        let dirs = [-(n as isize), n as isize, -1, 1];
        let mut num = vec![0u16; n * n];
        let mut ngoals = 0;
        for c in 0..n * n {
            num[c] = ngoals as u16;
            ngoals += goals[c] as usize;
        }
        let (mut reach, mut seen) = (vec![Vec::new(); n * n], vec![usize::MAX; n * n]);
        for x in (0..n * n).filter(|&x| floor[x]) {
            let mut stack = vec![x];
            seen[x] = x;
            while let Some(y) = stack.pop() {
                if goals[y] {
                    reach[x].push(num[y]);
                }
                for d in dirs {
                    let to = at(y, d);
                    if floor[at(y, -d)] && floor[to] && seen[to] != x {
                        seen[to] = x;
                        stack.push(to);
                    }
                }
            }
            reach[x].sort_unstable();
        }
        let dead = (0..n * n).map(|x| floor[x] && reach[x].is_empty()).collect();
        Board { n, floor, goals, dirs, dead, reach, ngoals }
    }

    pub fn scratch(&self) -> Scratch {
        Scratch { mark: vec![0; self.n * self.n], stamp: 0, stack: Vec::new(), cells: Vec::new() }
    }

    /// Floods the player's walkable cells from `start` into `sc`; returns the lowest one.
    fn flood(&self, sc: &mut Scratch, start: usize, is_box: impl Fn(usize) -> bool) -> usize {
        sc.stamp += 1;
        let s = sc.stamp;
        sc.mark[start] = s;
        sc.stack.clear();
        sc.cells.clear();
        sc.stack.push(start);
        let mut low = start;
        while let Some(c) = sc.stack.pop() {
            sc.cells.push(c);
            low = low.min(c);
            for d in self.dirs {
                let x = at(c, d);
                if self.floor[x] && !is_box(x) && sc.mark[x] != s {
                    sc.mark[x] = s;
                    sc.stack.push(x);
                }
            }
        }
        low
    }

    fn win(&self, list: &[usize]) -> bool {
        list.iter().all(|&b| self.goals[b])
    }

    /// 2x2 rule: a window containing dst that is all walls/boxes and holds a box off its goal.
    fn freeze_at(&self, boxes: &[bool], dst: usize) -> bool {
        let n = self.n;
        [dst, dst - 1, dst - n, dst - n - 1].into_iter().any(|a| {
            let cells = [a, a + 1, a + n, a + n + 1];
            cells.iter().all(|&c| !self.floor[c] || boxes[c]) && cells.iter().any(|&c| boxes[c] && !self.goals[c])
        })
    }

    /// No way to give every box its own reachable goal (greedy start, then Kuhn's augmenting paths).
    fn matching_fails(&self, list: &[usize]) -> bool {
        let mut owner = vec![usize::MAX; self.ngoals];
        let mut todo = Vec::new();
        for (i, &b) in list.iter().enumerate() {
            match self.reach[b].iter().find(|&&g| owner[g as usize] == usize::MAX) {
                Some(&g) => owner[g as usize] = i,
                None => todo.push(i),
            }
        }
        let mut seen = vec![0u32; self.ngoals];
        todo.into_iter().enumerate().any(|(s, i)| !self.augment(i, list, &mut owner, &mut seen, s as u32 + 1))
    }

    fn augment(&self, i: usize, list: &[usize], owner: &mut [usize], seen: &mut [u32], stamp: u32) -> bool {
        for &g in &self.reach[list[i]] {
            let g = g as usize;
            if seen[g] == stamp {
                continue;
            }
            seen[g] = stamp;
            if owner[g] == usize::MAX || self.augment(owner[g], list, owner, seen, stamp) {
                owner[g] = i;
                return true;
            }
        }
        false
    }

    /// The quick rules on a whole board, as Level::rules_dead.
    fn rules_dead(&self, p: &Pos) -> bool {
        p.list.iter().any(|&b| self.dead[b] || self.freeze_at(&p.boxes, b)) || self.matching_fails(&p.list)
    }

    /// The quick rules right after the push that moved a box onto dst, as Level::cheap_dead.
    fn cheap_dead(&self, boxes: &[bool], list: &[usize], dst: usize) -> bool {
        self.dead[dst] || self.freeze_at(boxes, dst) || self.matching_fails(list)
    }

    /// Legal pushes (box cell, cell it moves to, is that cell in the player's region now) for the
    /// player region last flooded into `sc`.
    fn pushes(&self, sc: &Scratch, p: &Pos) -> Vec<(usize, usize, bool)> {
        let mut out = Vec::new();
        for &b in &p.list {
            for d in self.dirs {
                let t = at(b, d);
                if reached(sc, at(b, -d)) && self.floor[t] && !p.boxes[t] {
                    out.push((b, t, reached(sc, t)));
                }
            }
        }
        out
    }

    /// Can `child` (just pushed b -> t) push the box straight back and land in its parent's state?
    /// The player must reach the cell beyond t, and t must have been in the parent's region.
    fn reversible(&self, sc: &mut Scratch, child: &Pos, b: usize, t: usize, t_in_parent: bool) -> bool {
        let beyond = at(t, t as isize - b as isize);
        t_in_parent && self.floor[beyond] && !child.boxes[beyond] && {
            self.flood(sc, child.player, |c| child.boxes[c]);
            reached(sc, beyond)
        }
    }

    fn key(&self, sc: &mut Scratch, p: &Pos) -> Vec<u16> {
        let low = self.flood(sc, p.player, |c| p.boxes[c]);
        let mut k: Vec<u16> = p.list.iter().map(|&c| c as u16).collect();
        k.sort_unstable();
        k.push(low as u16);
        k
    }

    /// Every solvable state with exactly k boxes, keyed by pack(sorted cells, lowest player cell),
    /// found backward (pulls) from every placement of k boxes on goals; None past `cap` states.
    fn ladder_table(&self, k: usize, cap: usize, sc: &mut Scratch) -> Option<HashSet<u64>> {
        let goals: Cells = (0..self.n * self.n).filter(|&c| self.goals[c]).collect();
        let (mut seen, mut queue) = (HashSet::new(), VecDeque::new());
        let (mut open, mut stamp) = (vec![0u32; self.n * self.n], 0);
        for combo in combinations(goals.len(), k) {
            let cells: Cells = combo.iter().map(|&i| goals[i]).collect();
            stamp += 1;
            for c in (0..self.n * self.n).filter(|&c| self.floor[c] && !cells.contains(&c)) {
                if open[c] != stamp {
                    let low = self.flood(sc, c, |x| cells.contains(&x)); // solved, player in any open area
                    sc.cells.iter().for_each(|&x| open[x] = stamp);
                    if seen.insert(pack(&cells, low)) {
                        queue.push_back((cells.clone(), low));
                    }
                }
            }
        }
        while let Some((after, low)) = queue.pop_front() {
            if seen.len() > cap {
                return None;
            }
            self.flood(sc, low, |x| after.contains(&x));
            let mut undo = Vec::new();
            for (i, &pp) in after.iter().enumerate() {
                for d in self.dirs {
                    // undo a push of the box at p onto pp: the player stood at q, behind p
                    let (p, q) = (at(pp, -d), at(pp, -2 * d));
                    if reached(sc, p) && self.floor[q] && !after.contains(&q) {
                        undo.push((i, p, q));
                    }
                }
            }
            for (i, p, q) in undo {
                let mut before = after.clone();
                before[i] = p;
                before.sort_unstable();
                let low = self.flood(sc, q, |x| before.contains(&x));
                if seen.insert(pack(&before, low)) {
                    queue.push_back((before, low));
                }
            }
        }
        Some(seen)
    }

    /// Smallest k such that some k of the boxes, the one on t among them, can't be solved alone; 0 if none.
    fn ladder(&self, tables: &[HashSet<u64>], p: &Pos, t: usize, sc: &mut Scratch) -> usize {
        let others: Cells = p.list.iter().copied().filter(|&c| c != t).collect();
        for (i, table) in tables.iter().enumerate() {
            for combo in combinations(others.len(), i) {
                let mut cells: Cells = combo.iter().map(|&j| others[j]).collect();
                cells.push(t);
                cells.sort_unstable();
                let low = self.flood(sc, p.player, |x| cells.contains(&x));
                if !table.contains(&pack(&cells, low)) {
                    return i + 1;
                }
            }
        }
        0
    }

    /// prove::search on a big board: (states expanded, Some(true) if proved lost, Some(false) if
    /// it found a solution, None if it expanded `budget` states first).
    fn search(&self, start: &Pos, budget: u64, sc: &mut Scratch) -> (u64, Option<bool>) {
        if self.win(&start.list) {
            return (0, Some(false));
        }
        if self.rules_dead(start) {
            return (0, Some(true));
        }
        // Memory: a big board generates ~100 states per expansion, so `seen` keeps fingerprints.
        // The queue stops at budget + 1 states: FIFO never expands past the first `budget` anyway.
        let k0 = self.key(sc, start);
        let mut seen = HashSet::from([fp(&k0)]);
        let (mut queue, mut queued, mut n) = (VecDeque::from([k0]), 1, 0);
        let mut p = Pos::new(self.n * self.n, &[], 0); // reused: boxes set per expansion, pushes made and undone in place
        while let Some(k) = queue.pop_front() {
            if n == budget {
                return (n, None);
            }
            n += 1;
            p.list = k[..k.len() - 1].iter().map(|&c| c as usize).collect();
            p.player = k[k.len() - 1] as usize;
            p.list.iter().for_each(|&c| p.boxes[c] = true);
            self.flood(sc, p.player, |c| p.boxes[c]);
            let from = p.player;
            for (b, t, _) in self.pushes(sc, &p) {
                let i = p.list.iter().position(|&c| c == b).unwrap();
                (p.boxes[b], p.boxes[t], p.list[i], p.player) = (false, true, t, b);
                if self.win(&p.list) {
                    return (n, Some(false));
                }
                let ck = self.key(sc, &p);
                if seen.insert(fp(&ck)) && !self.cheap_dead(&p.boxes, &p.list, t) && queued <= budget {
                    queued += 1;
                    queue.push_back(ck);
                }
                (p.boxes[t], p.boxes[b], p.list[i], p.player) = (false, true, b, from);
            }
            p.list.iter().for_each(|&c| p.boxes[c] = false);
        }
        (n, Some(true))
    }

    /// Whether the box just pushed onto `t` can get back, moved alone (every other box stays put),
    /// into a position in `known` (fingerprints of winnable positions): a search over its cell and the player's region.
    fn returns_alone(&self, c: &Pos, t: usize, known: &HashSet<u128>, sc: &mut Scratch) -> bool {
        let mut p = c.clone();
        let i = p.list.iter().position(|&x| x == t).unwrap();
        let (mut seen, mut queue) = (HashSet::new(), VecDeque::from([(t, p.player)]));
        while let Some((cell, player)) = queue.pop_front() {
            (p.boxes[p.list[i]], p.list[i], p.player) = (false, cell, player);
            p.boxes[cell] = true;
            let low = self.flood(sc, player, |x| p.boxes[x]);
            if !seen.insert((cell, low)) {
                continue;
            }
            let mut k: Vec<u16> = p.list.iter().map(|&x| x as u16).collect();
            k.sort_unstable();
            k.push(low as u16);
            if known.contains(&fp(&k)) {
                return true;
            }
            for &d in &self.dirs {
                let to = at(cell, d);
                if reached(sc, at(cell, -d)) && self.floor[to] && !p.boxes[to] && !self.dead[to] {
                    queue.push_back((to, cell));
                }
            }
        }
        false
    }

    fn render(&self, p: &Pos) -> Vec<String> {
        (0..self.n)
            .map(|r| {
                (0..self.n)
                    .map(|c| {
                        let i = r * self.n + c;
                        match (self.floor[i], self.goals[i], p.boxes[i], p.player == i) {
                            (false, ..) => '#',
                            (_, true, true, _) => '*',
                            (_, false, true, _) => '$',
                            (_, true, _, true) => '+',
                            (_, false, _, true) => '@',
                            (_, true, ..) => '.',
                            _ => ' ',
                        }
                    })
                    .collect()
            })
            .collect()
    }
}

fn carve(rng: &mut Rng, n: usize, target: usize) -> Vec<bool> {
    const MASKS: [[[bool; 3]; 3]; 5] = {
        const O: bool = false;
        const X: bool = true;
        [
            [[O, O, O], [X, X, X], [O, O, O]],
            [[O, X, O], [O, X, O], [O, X, O]],
            [[O, O, O], [X, X, O], [O, X, O]],
            [[O, O, O], [X, X, O], [X, X, O]],
            [[O, O, O], [O, X, X], [O, X, O]],
        ]
    };
    const DIRS: [(i64, i64); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    let hi = n as i64 - 2;
    let (mut floor, mut count) = (vec![false; n * n], 0);
    let mut dir = DIRS[rng.below(4) as usize];
    let (mut r, mut c) = (1 + rng.below(hi as u64) as i64, 1 + rng.below(hi as u64) as i64);
    while count < target {
        if rng.unit() < P_CHANGE {
            dir = DIRS[rng.below(4) as usize];
        }
        if !(1..=hi).contains(&(r + dir.0)) || !(1..=hi).contains(&(c + dir.1)) {
            dir = (-dir.0, -dir.1); // turn back at the wall (clamping, as on 10x10, hugs it)
        }
        (r, c) = (r + dir.0, c + dir.1);
        let mask = &MASKS[rng.below(5) as usize];
        for (i, row) in mask.iter().enumerate() {
            for (j, &on) in row.iter().enumerate() {
                let (rr, cc) = (r - 1 + i as i64, c - 1 + j as i64);
                if on && (1..=hi).contains(&rr) && (1..=hi).contains(&cc) {
                    let x = (rr * n as i64 + cc) as usize;
                    count += !floor[x] as usize;
                    floor[x] = true;
                }
            }
        }
    }
    floor
}

/// Reverse play from (list, player): up to `pulls` pulls, the same box keeping its direction with
/// probability MOMENTUM; when the player traps itself, the last 1 to BACKUP pulls are undone.
/// Every state passed, path[0] the start; list[i] is box i throughout. Each is winnable if the start is.
fn reverse_walk(board: &Board, sc: &mut Scratch, rng: &mut Rng, mut list: Cells, mut player: usize, pulls: usize, momentum: f64) -> Vec<(Cells, usize)> {
    let mut grid = vec![false; board.n * board.n];
    list.iter().for_each(|&b| grid[b] = true);
    let mut path = vec![(list.clone(), player)];
    let mut last: Option<(usize, isize)> = None;
    for _ in 0..4 * pulls {
        if path.len() > pulls {
            break;
        }
        board.flood(sc, player, |c| grid[c]);
        // pull box i one cell along e: the player stands at b + e and steps back to b + 2e
        let legal = |i: usize, e: isize| {
            let p = at(list[i], e);
            reached(sc, p) && board.floor[at(p, e)] && !grid[at(p, e)]
        };
        let pick = match last {
            Some((i, e)) if rng.unit() < momentum && legal(i, e) => Some((i, e)),
            _ => {
                let movable: Cells = (0..list.len()).filter(|&i| board.dirs.iter().any(|&e| legal(i, e))).collect();
                (!movable.is_empty()).then(|| {
                    let i = movable[rng.below(movable.len() as u64) as usize];
                    let es: Vec<isize> = board.dirs.iter().copied().filter(|&e| legal(i, e)).collect();
                    (i, es[rng.below(es.len() as u64) as usize])
                })
            }
        };
        let Some((i, e)) = pick else {
            // the player pulled itself into a dead end: back up 1 to BACKUP pulls and try other moves
            if path.len() == 1 {
                break;
            }
            path.truncate(path.len() - 1 - rng.below(BACKUP.min(path.len() as u64 - 1)) as usize);
            (list, player) = path.last().unwrap().clone();
            grid.fill(false);
            list.iter().for_each(|&b| grid[b] = true);
            last = None;
            continue;
        };
        let p = at(list[i], e);
        (grid[list[i]], grid[p], list[i], player) = (false, true, p, at(p, e));
        path.push((list.clone(), player));
        last = Some((i, e));
    }
    path
}

/// A level and its solution: path[0] is the start, path.last() is solved, one push apart each.
/// None if no attempt left enough boxes off their goals.
pub fn generate(seed: u64, n: usize, boxes: usize) -> Option<(Board, Vec<(Cells, usize)>, usize)> {
    let mut rng = Rng(seed);
    for attempt in 1..=ATTEMPTS {
        let floor = carve(&mut rng, n, FLOOR_PER_BOX * boxes);
        let mut pool: Cells = (0..n * n).filter(|&c| floor[c]).collect();
        for i in 0..=boxes {
            let j = i + rng.below((pool.len() - i) as u64) as usize;
            pool.swap(i, j);
        }
        let (goal_of, player) = (pool[..boxes].to_vec(), pool[boxes]);
        let mut goals = vec![false; n * n];
        goal_of.iter().for_each(|&g| goals[g] = true);
        let board = Board::new(n, floor, goals);
        let mut sc = board.scratch();
        let mut path = reverse_walk(&board, &mut sc, &mut rng, goal_of.clone(), player, PULLS_PER_BOX * boxes, MOMENTUM);
        // start where the study's generator would: most pulls x total distance of each box from its own goal
        let dist = |l: &Cells| l.iter().zip(&goal_of).map(|(&b, &g)| (b / n).abs_diff(g / n) + (b % n).abs_diff(g % n)).sum::<usize>();
        let best = (0..path.len()).max_by_key(|&j| j * dist(&path[j].0)).unwrap();
        path.truncate(best + 1);
        if path[best].0.iter().filter(|&&b| !board.goals[b]).count() as f64 >= MIN_OFF * boxes as f64 {
            path.reverse();
            return Some((board, path, attempt));
        }
    }
    None
}

pub struct Row {
    pub group: &'static str,
    pub pair: Option<usize>,
    /// box cells, ascending
    pub boxes: Cells,
    pub player: usize,
    pub deadlocked: Option<bool>,
    pub rules: bool,
    pub ladder: usize,
    pub ladder_ns: u64,
    /// states expanded to prove it lost, -1 if the budget ran out; None = not searched
    pub search: Option<i64>,
    pub search_ns: u64,
}

pub struct Out {
    pub id: String,
    pub text: Vec<String>,
    pub rows: Vec<Row>,
    /// the levels.csv fields after id and seed
    pub stats: String,
}

fn row(group: &'static str, board: &Board, p: &Pos, deadlocked: Option<bool>) -> Row {
    let mut boxes = p.list.clone();
    boxes.sort_unstable();
    Row { group, pair: None, boxes, player: p.player, deadlocked, rules: board.rules_dead(p), ladder: 0, ladder_ns: 0, search: None, search_ns: 0 }
}

/// One level of a big split: generated, labeled and sampled; None if generation failed.
/// `k` caps the ladder's group size (also below the box count), `budget` the searches (0 = none).
pub fn level(seed: u64, n: usize, boxes: usize, k: usize, budget: u64) -> Option<Out> {
    let t0 = Instant::now();
    let (board, path, attempts) = generate(seed, n, boxes)?;
    let mut rng = Rng(seed ^ 0x4249_475F_5341_4D50); // its own stream, apart from the generator's
    let mut sc = board.scratch();
    let tl = Instant::now();
    let mut tables = Vec::new();
    for j in 1..=k.min(boxes - 1) {
        match board.ladder_table(j, LADDER_CAP, &mut sc) {
            Some(t) => tables.push(t),
            None => break,
        }
    }
    let ladder_ms = tl.elapsed().as_secs_f64() * 1e3;
    let cells = n * n;
    let pos = |i: usize| Pos::new(cells, &path[i].0, path[i].1);
    let mut known: HashSet<u128> = (0..path.len()).map(|i| fp(&board.key(&mut sc, &pos(i)))).collect();
    // winnable positions to sample and push from: the ends of PARENTS reverse walks of random length
    // from the solved boxes, the player on a random free cell (each walk read backwards solves its end).
    // The game ends at a win, so solved states are never sampled or pushed from.
    let free: Cells = (0..cells).filter(|&c| board.floor[c] && !board.goals[c]).collect();
    let solved = &path.last().unwrap().0;
    let mut open: Vec<Pos> = Vec::new();
    for _ in 0..PARENTS {
        let pulls = 1 + rng.below((PULLS_PER_BOX * boxes) as u64) as usize;
        let player = free[rng.below(free.len() as u64) as usize];
        let walk = reverse_walk(&board, &mut sc, &mut rng, solved.clone(), player, pulls, MOMENTUM);
        for (l, p) in &walk {
            known.insert(fp(&board.key(&mut sc, &Pos::new(cells, l, *p))));
        }
        let (l, p) = walk.last().unwrap();
        if !board.win(l) {
            open.push(Pos::new(cells, l, *p));
        }
    }
    let mut rows = Vec::new();
    let mut keys = HashSet::new();
    for p in &open {
        if keys.len() < SAMPLE && keys.insert(board.key(&mut sc, p)) {
            rows.push(row("pulled", &board, p, Some(false)));
        }
    }

    for _ in 0..SAMPLE {
        let mut p = open[rng.below(open.len() as u64) as usize].clone();
        for _ in 0..1 + rng.below(WALK) {
            if board.win(&p.list) {
                break;
            }
            board.flood(&mut sc, p.player, |c| p.boxes[c]);
            let mut ok: Vec<Pos> = Vec::new();
            for (b, t, tin) in board.pushes(&sc, &p) {
                let c = p.push(b, t);
                if board.reversible(&mut sc, &c, b, t, tin) || known.contains(&fp(&board.key(&mut sc, &c))) || board.returns_alone(&c, t, &known, &mut sc) {
                    ok.push(c);
                }
            }
            if ok.is_empty() {
                break;
            }
            let i = rng.below(ok.len() as u64) as usize;
            p = ok.swap_remove(i);
        }
        if !board.win(&p.list) {
            rows.push(row("walk", &board, &p, Some(false)));
        }
    }

    // pushes from those winnable positions: certified winnable, proved lost, or unknown
    let (mut lost, mut unknown, mut pushed, mut counts) = (Vec::new(), Vec::new(), Vec::new(), [0usize; 4]);
    for (pi, p) in open.iter().enumerate() {
        board.flood(&mut sc, p.player, |c| p.boxes[c]);
        for (b, t, tin) in board.pushes(&sc, p) {
            let c = p.push(b, t);
            if board.win(&c.list) || board.reversible(&mut sc, &c, b, t, tin) || known.contains(&fp(&board.key(&mut sc, &c))) {
                counts[0] += 1;
                continue;
            }
            let rules = board.rules_dead(&c);
            let tl = Instant::now();
            let lad = board.ladder(&tables, &c, t, &mut sc);
            let lns = ns(tl);
            // neither proved lost nor certified yet: winnable if the pushed box can get back alone into a known position
            if !rules && lad == 0 && board.returns_alone(&c, t, &known, &mut sc) {
                counts[0] += 1;
                pushed.push(c);
                continue;
            }
            counts[if rules { 1 } else if lad > 0 { 2 } else { 3 }] += 1;
            (if rules || lad > 0 { &mut lost } else { &mut unknown }).push((pi, c, rules, lad, lns));
        }
    }
    shuffle(&mut rng, &mut pushed);
    let mut keys = HashSet::new();
    for c in &pushed {
        if keys.len() < SAMPLE && keys.insert(board.key(&mut sc, c)) {
            rows.push(row("winnable", &board, c, Some(false)));
        }
    }
    let mut missed: Vec<_> = lost.iter().filter(|x| !x.2).cloned().collect();
    shuffle(&mut rng, &mut lost);
    shuffle(&mut rng, &mut missed);
    shuffle(&mut rng, &mut unknown);
    for (pair, (pi, c, _, lad, lns)) in lost.into_iter().take(SAMPLE).enumerate() {
        let mut parent = row("last_winnable", &board, &open[pi], Some(false));
        parent.pair = Some(pair);
        rows.push(parent);
        let mut r = row("just_lost", &board, &c, Some(true));
        (r.pair, r.ladder, r.ladder_ns) = (Some(pair), lad, lns);
        rows.push(r);
    }
    for (i, (_, c, _, lad, lns)) in missed.into_iter().take(SAMPLE).enumerate() {
        let mut r = row("rules_miss", &board, &c, Some(true));
        (r.ladder, r.ladder_ns) = (lad, lns);
        if i < SEARCHED && budget > 0 {
            let ts = Instant::now();
            let (exp, res) = board.search(&c, budget, &mut sc);
            assert_ne!(res, Some(false), "search solved a position proved lost (seed {seed})");
            (r.search, r.search_ns) = (Some(if res.is_some() { exp as i64 } else { -1 }), ns(ts));
        }
        rows.push(r);
    }
    for (_, c, _, lad, lns) in unknown.into_iter().take(SAMPLE) {
        let mut r = row("unknown", &board, &c, None);
        (r.ladder, r.ladder_ns) = (lad, lns);
        rows.push(r);
    }
    assert!(rows.iter().all(|r| r.deadlocked != Some(false) || !r.rules), "rules flag a winnable position (seed {seed})");

    let off = path[0].0.iter().filter(|&&b| !board.goals[b]).count();
    let states: usize = tables.iter().map(HashSet::len).sum();
    let stats = format!(
        "{n},{boxes},{},{attempts},{},{off},{},{states},{ladder_ms:.1},{},{},{},{},{},{:.0}",
        board.floor.iter().filter(|&&f| f).count(),
        path.len() - 1,
        tables.len(),
        open.len(),
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        t0.elapsed().as_secs_f64() * 1e3
    );
    Some(Out { id: format!("big{n}-{seed}"), text: board.render(&pos(0)), rows, stats })
}

fn hex(cells: usize, boxes: &[usize]) -> String {
    let mut nib = vec![0u8; cells.div_ceil(4)];
    boxes.iter().for_each(|&c| nib[c / 4] |= 1 << (c % 4));
    nib.iter().rev().map(|&v| char::from_digit(v as u32, 16).unwrap()).collect()
}

/// Generates, labels and samples one level per seed into `out`: levels.txt, levels.csv, positions.csv.
pub fn run(out: &Path, n: usize, boxes: usize, seeds: &[u64], k: usize, budget: u64, threads: usize) -> Result<()> {
    if !(5..=64).contains(&n) || boxes < 2 || FLOOR_PER_BOX * boxes + 1 > (n - 2) * (n - 2) {
        return Err(Error::other(format!("{boxes} boxes need {} floor cells; a {n}x{n} board has {}", FLOOR_PER_BOX * boxes + 1, (n - 2) * (n - 2))));
    }
    if out.join("positions.csv").exists() {
        return Err(Error::other(format!("{} already exists; delete it to rebuild", out.join("positions.csv").display())));
    }
    fs::create_dir_all(out)?;
    let t0 = Instant::now();
    let made = par_map(seeds, threads, |&s| level(s, n, boxes, k, budget));
    let (mut text, mut lv, mut pos) = (String::new(), String::new(), String::new());
    lv += "id,seed,size,boxes,floor,attempts,solution_pushes,start_off_goal,ladder_k,ladder_states,ladder_ms,parents,succ_winnable,succ_rules,succ_ladder,succ_unknown,ms\n";
    pos += "level,group,pair,boxes,player,deadlocked,rules,ladder,ladder_ns,search,search_ns\n";
    let mut failed = 0;
    for (seed, o) in seeds.iter().zip(&made) {
        let Some(o) = o else {
            failed += 1;
            continue;
        };
        writeln!(text, "; {}\n{}\n", o.id, o.text.join("\n")).unwrap();
        writeln!(lv, "{},{seed},{}", o.id, o.stats).unwrap();
        for r in &o.rows {
            let opt = |x: Option<String>| x.unwrap_or_default();
            writeln!(
                pos,
                "{},{},{},{},{},{},{},{},{},{},{}",
                o.id,
                r.group,
                opt(r.pair.map(|p| p.to_string())),
                hex(n * n, &r.boxes),
                r.player,
                opt(r.deadlocked.map(|d| (d as u8).to_string())),
                r.rules as u8,
                r.ladder,
                r.ladder_ns,
                opt(r.search.map(|s| s.to_string())),
                r.search_ns
            )
            .unwrap();
        }
    }
    fs::write(out.join("levels.txt"), text)?;
    fs::write(out.join("levels.csv"), lv)?;
    fs::write(out.join("positions.csv"), pos)?;
    let rows: usize = made.iter().flatten().map(|o| o.rows.len()).sum();
    eprintln!("{n}x{n}, {boxes} boxes: {} levels, {failed} failed to generate, {rows} positions ({:.1} s)", seeds.len() - failed, t0.elapsed().as_secs_f64());
    Ok(())
}
