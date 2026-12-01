//! Level generator: a port of gym-sokoban's room_utils.generate_room (MIT,
//! github.com/mpSchrader/gym-sokoban), the reverse-play procedure behind Boxoban's unfiltered
//! levels and the old study's levels. Same steps, constants and search order; a different RNG,
//! so a seed does not give the same level it gave in Python.
//!
//! 1. Carve a 10x10 room with a random walk that stamps small floor masks.
//! 2. Put the player and the boxes on random floor; each box starts on its own goal.
//! 3. Depth-first search over reverse moves (walk, or walk while pulling a box) from that solved
//!    state, and keep the state with the best score = pulls x total box distance from its goal.
//!    Every state is reached by pulling from a solved one, so the level is solvable.

use crate::{Ids, W, bit, bits, hash};

const DIM: i32 = 10;
const P_CHANGE: f64 = 0.35;
const TRIES: usize = 4;
const TTL: i32 = 300;
const MAX_EXPLORED: usize = 300_000;
pub const MAX_BOXES: usize = 16;

/// The old study's random-walk lengths: more boxes get bigger rooms.
pub fn default_steps(boxes: usize) -> Option<usize> {
    Some(match boxes {
        4 => 34,
        5 => 40,
        6 => 45,
        7 => 48,
        8 => 50,
        _ => return None,
    })
}

/// splitmix64
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        hash(self.0 as u128) as u64 // the splitmix64 finalizer, since the high half is 0
    }

    /// Uniform in 0..n, unbiased (Lemire).
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        loop {
            let m = self.next() as u128 * n as u128;
            if m as u64 >= n.wrapping_neg() % n {
                return (m >> 64) as u64;
            }
        }
    }

    pub(crate) fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn topology(rng: &mut Rng, steps: usize) -> u128 {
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
    const DIRS: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)]; // (row, col)
    let mut dir = DIRS[rng.below(4) as usize];
    let mut r = 1 + rng.below(DIM as u64 - 1) as i32; // randint(1, dim-1), inclusive
    let mut c = 1 + rng.below(DIM as u64 - 1) as i32;
    let mut floor = 0u128;
    for _ in 0..steps {
        if rng.unit() < P_CHANGE {
            dir = DIRS[rng.below(4) as usize];
        }
        r = (r + dir.0).clamp(1, DIM - 2);
        c = (c + dir.1).clamp(1, DIM - 2);
        let mask = &MASKS[rng.below(5) as usize];
        for (i, row) in mask.iter().enumerate() {
            for (j, &on) in row.iter().enumerate() {
                if on {
                    floor |= 1 << ((r - 1 + i as i32) * W + c - 1 + j as i32);
                }
            }
        }
    }
    let border = (0..100).filter(|i| [0, 9].contains(&(i / 10)) || [0, 9].contains(&(i % 10)));
    floor & !border.fold(0u128, |m, i| m | 1 << i)
}

pub(crate) fn nth_bit(x: u128, k: u64) -> i32 {
    bits(x).nth(k as usize).unwrap()
}

#[derive(Clone, Copy)]
struct State {
    player: i32,
    boxes: u128,
    /// at[k]: where the box that started on goal k is now
    at: [i32; MAX_BOXES],
    /// bit k: box k has been pulled at least once
    pulled: u32,
    /// pulls on the search path. gym-sokoban's "box swaps" passes the parent's last_pull down
    /// instead of the child's, so it counts every pull; kept as-is because it shapes the levels.
    pulls: u64,
}

struct Search<'a> {
    floor: u128,
    goals: u128,
    goal_cells: &'a [i32],
    ids: Ids,
    keys: Vec<u128>,
    best_score: i64,
    best: State,
}

impl Search<'_> {
    /// gym-sokoban keys visited states on the whole grid, which tells pulled boxes (3) from
    /// never-pulled ones (4) but not which box is which. Same here: box cells (interior-packed to
    /// 64 bits) | never-pulled flags << 64 | player << 96.
    fn key(&self, s: &State) -> u128 {
        let packed = bits(s.boxes).fold(0u64, |m, i| m | 1 << ((i / W - 1) * 8 + i % W - 1));
        let never = !s.pulled & ((1u32 << self.goal_cells.len()) - 1);
        packed as u128 | (never as u128) << 64 | (s.player as u128) << 96
    }

    fn dfs(&mut self, s: &State, ttl: i32) {
        let ttl = ttl - 1;
        if ttl <= 0 || self.keys.len() >= MAX_EXPLORED {
            return;
        }
        let k = self.key(s);
        let next = self.keys.len() as u32;
        if self.ids.get_or_insert(&self.keys, k, next) != next {
            return;
        }
        self.keys.push(k);
        // scores only once every goal is uncovered (no box or player on one)
        let score = if (s.boxes | 1 << s.player) & self.goals != 0 {
            0
        } else {
            let dist = |k: usize| {
                let (a, g) = (s.at[k], self.goal_cells[k]);
                ((a / W - g / W).abs() + (a % W - g % W).abs()) as u64
            };
            s.pulls * (0..self.goal_cells.len()).map(dist).sum::<u64>()
        } as i64;
        if score > self.best_score {
            self.best_score = score;
            self.best = *s;
        }
        // actions 0-3 walk and pull U D L R, 4-7 just walk; an illegal walk leaves the state
        // unchanged, which gym-sokoban recurses into and drops as visited, so it is skipped here
        for a in 0..8 {
            let d = [-W, W, -1, 1][a % 4];
            let to = s.player + d;
            if !bit(self.floor, to) || bit(s.boxes, to) {
                continue;
            }
            let mut c = *s;
            c.player = to;
            let behind = s.player - d;
            if a < 4 && bit(s.boxes, behind) {
                let b = (0..self.goal_cells.len()).find(|&b| s.at[b] == behind).unwrap();
                c.at[b] = s.player;
                c.boxes = (s.boxes & !(1 << behind)) | 1 << s.player;
                c.pulled |= 1 << b;
                c.pulls += 1;
            }
            self.dfs(&c, ttl);
        }
    }
}

/// One level as Boxoban text rows, or why the seed fails (gym-sokoban raises an error for
/// these, and the old study skipped the seed).
pub fn generate(seed: u64, boxes: usize, steps: usize) -> Result<Vec<String>, &'static str> {
    assert!((1..=MAX_BOXES).contains(&boxes), "1 to {MAX_BOXES} boxes");
    let mut rng = Rng(seed);
    for _ in 0..TRIES {
        let floor = topology(&mut rng, steps);
        let n = floor.count_ones() as u64;
        if n <= boxes as u64 + 1 {
            return Err("not enough floor for the player and boxes");
        }
        let player = nth_bit(floor, rng.below(n));
        let (mut free, mut goals) = (floor & !(1 << player), 0u128);
        for _ in 0..boxes {
            let g = nth_bit(free, rng.below(free.count_ones() as u64));
            goals |= 1 << g;
            free &= !(1 << g);
        }
        let goal_cells: Vec<i32> = bits(goals).collect();
        let mut at = [0; MAX_BOXES];
        at[..boxes].copy_from_slice(&goal_cells);
        let start = State { player, boxes: goals, at, pulled: 0, pulls: 0 };
        let ids = Ids { slots: Vec::new(), len: 0 };
        let mut s = Search { floor, goals, goal_cells: &goal_cells, ids, keys: Vec::new(), best_score: -1, best: start };
        s.dfs(&start, TTL);
        if s.best_score > 0 {
            let b = s.best;
            let cell = |i: i32| match (bit(floor, i), i == b.player, bit(b.boxes, i), bit(goals, i)) {
                (false, ..) => '#',
                (_, true, _, g) => if g { '+' } else { '@' },
                (_, _, true, g) => if g { '*' } else { '$' },
                (_, _, _, true) => '.',
                _ => ' ',
            };
            return Ok((0..DIM).map(|r| (0..DIM).map(|c| cell(r * W + c)).collect()).collect());
        }
    }
    Err("reverse play scored 0 in every try")
}
