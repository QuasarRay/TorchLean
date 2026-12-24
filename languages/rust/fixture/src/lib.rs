//! Pipeline smoke test: ordinary Rust of the kinds the bridge reads.

pub fn add_u32(x: u32, y: u32) -> u32 {
    x + y
}

pub fn midpoint(lo: usize, hi: usize) -> usize {
    lo + (hi - lo) / 2
}

pub fn abs_i64(x: i64) -> i64 {
    if x < 0 { -x } else { x }
}

pub fn get_or_zero(v: &[u32], i: usize) -> u32 {
    if i < v.len() { v[i] } else { 0 }
}

pub fn sum(v: &[u32]) -> u32 {
    let mut s = 0u32;
    let mut i = 0usize;
    while i < v.len() {
        s += v[i];
        i += 1;
    }
    s
}

pub fn push_twice(v: &mut Vec<u8>, x: u8) {
    v.push(x);
    v.push(x);
}

pub fn first(a: [u16; 4]) -> u16 {
    a[0]
}

pub fn dot(a: &[i32; 3], b: &[i32; 3]) -> i32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn checked(x: u8, y: u8) -> Option<u8> {
    x.checked_add(y)
}

pub fn must_be_small(x: u8) -> u8 {
    if x > 100 {
        panic!("too large");
    }
    x
}

pub struct Point {
    pub x: u32,
    pub y: u32,
}

pub fn make_point(x: u32, y: u32) -> Point {
    Point { x, y }
}

pub fn point_sum(p: &Point) -> u32 {
    p.x + p.y
}

pub fn swap_point(p: Point) -> Point {
    Point { x: p.y, y: p.x }
}

pub struct Meters(pub u64);

pub fn double_meters(m: Meters) -> Meters {
    Meters(m.0 * 2)
}

pub struct Pair<T> {
    pub first: T,
    pub second: T,
}

pub fn swap_pair<T>(p: Pair<T>) -> Pair<T> {
    Pair { first: p.second, second: p.first }
}

pub enum Shape {
    Circle(u32),
    Rect(u32, u32),
    Empty,
}

pub fn area(s: &Shape) -> u32 {
    match s {
        Shape::Circle(r) => 3 * *r * *r,
        Shape::Rect(w, h) => *w * *h,
        Shape::Empty => 0,
    }
}

pub enum Sign {
    Negative,
    Zero,
    Positive,
}

pub fn sign(x: i32) -> Sign {
    if x < 0 {
        Sign::Negative
    } else if x == 0 {
        Sign::Zero
    } else {
        Sign::Positive
    }
}

pub enum DivError {
    ByZero,
}

pub fn safe_div(a: u32, b: u32) -> Result<u32, DivError> {
    if b == 0 { Err(DivError::ByZero) } else { Ok(a / b) }
}

pub fn casts(a: u32, b: i16) -> (u8, i32, u64, i64) {
    (a as u8, a as i32, b as u64, b as i64)
}

pub fn bits(x: u32, y: u32, s: u32) -> u32 {
    ((x & y) | (x ^ !y)) >> s
}

pub fn bits_signed(x: i32, y: i32) -> i32 {
    ((x & y) ^ (x | !y)) << 2
}

pub fn checked_ops(x: i64, y: i64) -> Option<i64> {
    match x.checked_sub(y) {
        Some(d) => d.checked_mul(2),
        None => x.checked_rem(y),
    }
}

pub fn wrapping(x: u16, y: u16) -> u16 {
    x.wrapping_add(y).wrapping_mul(3).wrapping_sub(x)
}

pub fn saturating(x: u8, y: i32) -> (u8, i32) {
    (x.saturating_add(x).saturating_sub(1), y.saturating_sub(x as i32))
}

pub fn overflowing(x: u32, y: u32) -> (u32, bool) {
    x.overflowing_add(y)
}

pub fn div_rem(x: i64, y: i64) -> (i64, i64) {
    (x / y, x % y)
}

pub fn differ(x: u16, y: u16) -> bool {
    x != y
}

pub fn factorial(n: u32) -> u32 {
    if n == 0 { 1 } else { n * factorial(n - 1) }
}
