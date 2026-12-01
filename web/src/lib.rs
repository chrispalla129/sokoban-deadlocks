//! Browser Sokoban with live deadlock warnings: the soko crate compiled to WebAssembly.
//!
//! Plain C exports, no wasm-bindgen: everything that crosses to JS is a number, except the level
//! text, which JS writes into the buffer `alloc` hands out. Each wasm instance (the page and each
//! Web Worker) holds one game. The page plays; a worker gets the page's position with `set_pos` and
//! runs one detector on it. Only soko's pure functions are called (no threads, clocks or files).

use soko::Level;
use soko::prove::{Ladder, search};
use std::cell::RefCell;

pub mod res64;

const W: i32 = 10;
const CELLS: u128 = (1 << 100) - 1;
const DIRS: [i32; 4] = [-W, W, -1, 1]; // up down left right, as in soko

fn on(m: u128, i: i32) -> bool {
    m >> i & 1 == 1
}

pub struct Game {
    pub lv: Level,
    pub boxes: u128,
    pub player: i32,
    history: Vec<(u128, i32)>,
    ladder: Option<Ladder>,
    searched: u64,
}

impl Game {
    /// The first level of Boxoban text (the `; name` line is optional).
    pub fn new(text: &str) -> Result<Game, String> {
        let rows = soko::parse_levels(text).into_iter().next().ok_or("no level")?.1;
        let lv = Level::new(&rows)?;
        Ok(Game { boxes: lv.boxes0, player: lv.player0, lv, history: Vec::new(), ladder: None, searched: 0 })
    }

    /// One step (0 up, 1 down, 2 left, 3 right): 0 blocked, 1 walked, 2 pushed a box.
    pub fn step(&mut self, dir: usize) -> u32 {
        let d = DIRS[dir];
        let (t, t2) = (self.player + d, self.player + 2 * d); // in range: the border is all wall
        if !on(self.lv.floor, t) {
            return 0;
        }
        let mut boxes = self.boxes;
        if on(boxes, t) {
            if !on(self.lv.floor, t2) || on(boxes, t2) {
                return 0;
            }
            boxes = boxes & !(1 << t) | 1 << t2;
        }
        self.history.push((self.boxes, self.player));
        let pushed = boxes != self.boxes;
        (self.boxes, self.player) = (boxes, t);
        1 + pushed as u32
    }

    pub fn undo(&mut self) {
        if let Some(prev) = self.history.pop() {
            (self.boxes, self.player) = prev;
        }
    }

    pub fn restart(&mut self) {
        self.history.clear();
        (self.boxes, self.player) = (self.lv.boxes0, self.lv.player0);
    }

    /// Smallest group of boxes that can't be solved on its own (0 = none); tables built on first call.
    pub fn ladder(&mut self) -> usize {
        let Game { lv, ladder, boxes, player, .. } = self;
        ladder.get_or_insert_with(|| Ladder::new(lv)).smallest_dead_group(lv, *boxes, *player)
    }

    /// Full rule-pruned search: Some(true) lost, Some(false) solvable, None if `budget` states ran out.
    pub fn search(&mut self, budget: u64) -> Option<bool> {
        let (n, lost) = search(&self.lv, self.boxes, self.player, budget);
        self.searched = n;
        lost
    }
}

/// res64's input for one position: wall, goal, box, player-reachable planes, cell-major (HWC),
/// as scoring/positions.py builds them.
pub fn planes(lv: &Level, boxes: u128, player: i32) -> [f32; 400] {
    let mut x = [0.0; 400];
    for (ch, m) in [CELLS & !lv.floor, lv.goals, boxes, lv.region(player, boxes)].into_iter().enumerate() {
        for i in 0..100 {
            x[i * 4 + ch] = on(m, i as i32) as u8 as f32;
        }
    }
    x
}

// ---- exports for JS ----

thread_local! {
    static GAME: RefCell<Option<Game>> = const { RefCell::new(None) };
}

/// f on the loaded game; R's default if none is loaded.
fn with<R: Default>(f: impl FnOnce(&mut Game) -> R) -> R {
    GAME.with_borrow_mut(|g| g.as_mut().map(f).unwrap_or_default())
}

/// n bytes for JS to write level text into; `load` frees them.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(n: usize) -> *mut u8 {
    Box::leak(vec![0u8; n].into_boxed_slice()).as_mut_ptr()
}

/// Loads the level text JS wrote at `alloc(n)`'s buffer. 1 if it parsed; 0 keeps the old game.
///
/// # Safety
/// `ptr` must come from `alloc(n)` with the same n, and is freed here.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn load(ptr: *mut u8, n: usize) -> u32 {
    let bytes = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)) };
    match std::str::from_utf8(&bytes).map_err(|e| e.to_string()).and_then(Game::new) {
        Ok(g) => GAME.set(Some(g)),
        Err(_) => return 0,
    }
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn step(dir: u32) -> u32 {
    with(|g| g.step(dir as usize & 3))
}

#[unsafe(no_mangle)]
pub extern "C" fn undo() {
    with(Game::undo)
}

#[unsafe(no_mangle)]
pub extern "C" fn restart() {
    with(Game::restart)
}

/// Bit flags of cell i: 1 wall, 2 goal, 4 box, 8 player.
#[unsafe(no_mangle)]
pub extern "C" fn cell(i: u32) -> u32 {
    let i = i as i32;
    with(|g| !on(g.lv.floor, i) as u32 | (on(g.lv.goals, i) as u32) << 1 | (on(g.boxes, i) as u32) << 2 | ((g.player == i) as u32) << 3)
}

#[unsafe(no_mangle)]
pub extern "C" fn moves() -> u32 {
    with(|g| g.history.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn won() -> u32 {
    with(|g| g.lv.win(g.boxes) as u32)
}

/// Boxes as four 32-bit words (low first) and the player's cell: the position workers need.
#[unsafe(no_mangle)]
pub extern "C" fn box_word(i: u32) -> u32 {
    with(|g| (g.boxes >> (32 * (i & 3))) as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn player() -> u32 {
    with(|g| g.player as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn set_pos(w0: u32, w1: u32, w2: u32, w3: u32, player: u32) {
    with(|g| {
        g.boxes = (w0 as u128 | (w1 as u128) << 32 | (w2 as u128) << 64 | (w3 as u128) << 96) & CELLS;
        g.player = player as i32;
    })
}

/// 1 if the quick rules (dead square, frozen 2x2, no box-goal matching) prove the position lost.
#[unsafe(no_mangle)]
pub extern "C" fn rules() -> u32 {
    with(|g| g.lv.rules_dead(g.boxes) as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn ladder() -> u32 {
    with(|g| g.ladder() as u32)
}

/// Largest group size the ladder checks: min(4, boxes - 1).
#[unsafe(no_mangle)]
pub extern "C" fn ladder_max() -> u32 {
    with(|g| 4.min(g.lv.boxes0.count_ones().saturating_sub(1)))
}

/// res64's logit for the position.
#[unsafe(no_mangle)]
pub extern "C" fn res64() -> f32 {
    with(|g| res64::logit(&planes(&g.lv, g.boxes, g.player)))
}

/// 1 lost, 0 solvable, -1 gave up after `budget` expanded states (see `searched`).
#[unsafe(no_mangle)]
pub extern "C" fn search_lost(budget: u32) -> i32 {
    with(|g| match g.search(budget as u64) {
        Some(lost) => lost as i32,
        None => -1,
    })
}

/// States the last search expanded.
#[unsafe(no_mangle)]
pub extern "C" fn searched() -> f64 {
    with(|g| g.searched as f64)
}
