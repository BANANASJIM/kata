//! What kept the surface from a place that the curves and points pulled it to.
use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec3};
use kata_model::Sets;
use serde_json::Value;

use super::{Goal, Row, SETTLED_M, guard::TIGHT, report::list};

/// How many groups of constraints get a warning of their own, the last with the rest, and how many names one warning
/// gives.
const GROUPS: usize = 3;
const NAMED: usize = 4;

/// Controls, each with the cage faces that would turn over if it moved.
pub(super) type Tight = BTreeMap<usize, BTreeSet<usize>>;

/// What the guard against triangles that turn over did in the last step of a stage.
#[derive(Default)]
pub(super) struct Stopped {
    /// Where the controls would have gone without it.
    free: Vec<DVec3>,
    /// Those that it kept from moving at all.
    pub(super) held: Tight,
}

/// How a pull went.
#[derive(Default)]
pub(super) struct Course {
    pub(super) history: Vec<Value>,
    /// By the last stage.
    pub(super) stopped: Stopped,
    /// The cage after the pull and after each step that followed.
    pub(super) legs: Vec<(Leg, Vec<DVec3>)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Leg {
    Pull,
    /// Stiffness between 0 and 1 takes back a part of the move,
    Damp,
    /// and more of it beside such points, where a triangle would turn over.
    DampGuard,
    Separate,
}

impl Stopped {
    pub(super) fn new(x: &[DVec3], dx: &[DVec3], part: &[f64], mut because: Tight) -> Self {
        because.retain(|&i, _| part[i] == 0. && dx[i].length() > SETTLED_M);
        let free = x.iter().zip(dx).map(|(p, d)| p + d).collect();
        Self { free, held: because }
    }
}

impl Course {
    pub(super) fn holds(&self, row: &Row) -> bool {
        row.iter().any(|(i, w)| *w != 0. && self.stopped.held.contains_key(i))
    }

    /// The step that took the place that `row` moves the furthest from its goal, if all steps together make more than half
    /// of what is missing at the end. `miss` tells how much is missing for given controls.
    pub(super) fn blame(&self, row: &Row, miss: impl Fn(&[DVec3]) -> f64) -> Option<Leg> {
        let ((_, pulled), (_, last)) = (self.legs.first()?, self.legs.last()?);
        let start = miss(if self.holds(row) { &self.stopped.free } else { pulled });
        let end = miss(last);
        let mut most = (0., None);
        let mut before = start;
        for (leg, x) in &self.legs {
            let now = miss(x);
            if now - before > most.0 {
                most = (now - before, Some(*leg));
            }
            before = now;
        }
        most.1.filter(|_| end - start > end / 2.)
    }
}

/// A place that the guard kept from its curve, with the constraints that the guard is there for.
struct Stop {
    miss: f64,
    place: String,
    constraints: Vec<usize>,
}

/// The hard constraints of a fit, and the places that the guard beside them kept from their curves.
pub(super) struct Stops<'a> {
    goal: &'a Goal<'a>,
    course: &'a Course,
    names: Vec<String>,
    /// The constraints on each control.
    on: BTreeMap<usize, Vec<usize>>,
    beside: Vec<Vec<usize>>,
    found: Vec<Stop>,
}

impl Goal<'_> {
    /// The constraints that take freedom from controls, by the names a warning gives them.
    fn holders(&self) -> [(&'static str, Vec<usize>); 3] {
        let such = |is: &dyn Fn(usize) -> bool| (0..self.free.len()).filter(|&i| is(i)).collect::<Vec<_>>();
        let locked: BTreeSet<_> = self.locks.controls().flatten().copied().collect();
        let stiff = such(&|i| self.compliance[i] == 0.);
        let fixed = such(&|i| self.free[i] != DMat3::IDENTITY && self.compliance[i] > 0. && !locked.contains(&i));
        [
            ("boundary_locks", locked.into_iter().collect()),
            ("stiffness", stiff),
            ("fixed, slides or reach_m", fixed),
        ]
    }

    /// All constraints beside which no triangle may turn over, each with its controls.
    pub(super) fn constraints(&self) -> Vec<(String, Vec<usize>)> {
        let all = if self.settings.settle { self.free.len() } else { 0 };
        let chains = self.meet_chains.iter().flat_map(|(a, b)| [a, b]);
        let kinds = [
            ("settle", (0..all).collect()),
            ("meets", chains.flatten().copied().collect()),
        ];
        let points = self.point_goals.iter().map(|point| {
            let name = format!("point {}", self.cage.point_ids[point.control]);
            (name, vec![point.control])
        });
        let kinds = kinds.into_iter().chain(self.holders());
        kinds.map(|(name, on)| (name.into(), on)).chain(points).collect()
    }

    /// The constraints that hold some of these controls in place.
    pub(super) fn holding(&self, row: &Row) -> Vec<&'static str> {
        let held = |i: &usize| self.free[*i] != DMat3::IDENTITY && row.iter().any(|c| c.0 == *i && c.1 != 0.);
        let holders = self.holders().into_iter();
        holders
            .filter(|(_, on)| on.iter().any(held))
            .map(|(name, _)| name)
            .collect()
    }
}

impl<'a> Stops<'a> {
    pub(super) fn new(goal: &'a Goal<'a>, course: &'a Course) -> Self {
        let mut beside = vec![Vec::new(); goal.free.len()];
        for (a, b) in goal.cage.edges() {
            beside[a].push(b);
            beside[b].push(a);
        }
        let mut on = BTreeMap::<_, Vec<_>>::new();
        let (names, controls): (Vec<_>, Vec<_>) = goal.constraints().into_iter().unzip();
        for (k, controls) in controls.into_iter().enumerate() {
            for i in controls {
                let twin = goal.twins.as_ref().map(|twins| twins.of(i)).filter(|&twin| twin != i);
                for i in std::iter::once(i).chain(twin) {
                    on.entry(i).or_default().push(k);
                }
            }
        }
        Self {
            goal,
            course,
            names,
            on,
            beside,
            found: Vec::new(),
        }
    }

    /// Note a place that the guard kept from its curve. False where no constraint is near, for beside a target the guard
    /// watches every face.
    pub(super) fn add(&mut self, row: &Row, at: DVec3, miss: f64, place: &str) -> bool {
        let moved = row.iter().filter(|c| c.1 != 0.);
        let turned: BTreeSet<_> = moved
            .filter_map(|c| self.course.stopped.held.get(&c.0))
            .flatten()
            .collect();
        let mut near: BTreeSet<_> = turned
            .iter()
            .flat_map(|&&f| &self.goal.cage.faces[f])
            .copied()
            .collect();
        for _ in 0..TIGHT {
            near.extend(near.clone().iter().flat_map(|&i| &self.beside[i]));
        }
        let mut far = BTreeMap::<_, f64>::new();
        for i in &near {
            let d = self.goal.rest[*i].distance(at);
            for &k in self.on.get(i).into_iter().flatten() {
                far.entry(k).and_modify(|far| *far = far.min(d)).or_insert(d);
            }
        }
        let mut order: Vec<_> = far.into_iter().collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let constraints: Vec<_> = order.into_iter().map(|c| c.0).collect();
        let known = !constraints.is_empty();
        if known {
            self.found.push(Stop {
                miss,
                place: place.to_owned(),
                constraints,
            });
        }
        known
    }

    /// One warning for each group of places that share constraints, with the largest miss in it.
    pub(super) fn words(mut self) -> Vec<(f64, String)> {
        self.found.sort_by(|a, b| b.miss.total_cmp(&a.miss));
        let mut sets = Sets::new(self.found.len());
        let mut first = BTreeMap::new();
        for (i, stop) in self.found.iter().enumerate() {
            for &k in &stop.constraints {
                sets.join(i, *first.entry(k).or_insert(i));
            }
        }
        let mut groups = Vec::<(usize, Vec<Stop>)>::new();
        for (i, stop) in self.found.into_iter().enumerate() {
            let root = sets.root(i);
            let known = groups.iter().position(|group| group.0 == root);
            match known.or_else(|| (groups.len() == GROUPS).then_some(GROUPS - 1)) {
                Some(g) => groups[g].1.push(stop),
                None => groups.push((root, vec![stop])),
            }
        }
        let names = &self.names;
        groups.into_iter().map(|(_, stops)| word(names, stops)).collect()
    }
}

fn word(names: &[String], stops: Vec<Stop>) -> (f64, String) {
    // The nearest to the furthest places come first.
    let mut weight = BTreeMap::<usize, f64>::new();
    for stop in &stops {
        for (rank, &k) in stop.constraints.iter().enumerate() {
            *weight.entry(k).or_default() += stop.miss / (rank + 1) as f64;
        }
    }
    let mut order: Vec<_> = weight.into_iter().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    let count = order.len();
    let order: Vec<_> = order.into_iter().take(NAMED).map(|(k, _)| names[k].as_str()).collect();
    let more = count - order.len();
    let more = if more > 0 {
        format!(" and {more} more")
    } else {
        String::new()
    };
    let free = match (order.contains(&"settle"), count) {
        (false, 1) => "Free it",
        (true, 1) => "Set settle=False",
        (false, _) => "Free them one at a time",
        (true, _) => "Free them one at a time, settle with settle=False,",
    };
    let by = order.join(", ") + &more;
    let most = stops[0].miss;
    let places = list(stops.into_iter().map(|stop| stop.place).collect());
    (
        most,
        format!(
            "the surface does not reach {places}: held back by {by}, beside which no triangle may turn over. {free} and run again, for another constraint near there may then stop it; or correct the curve if the surface should not turn over there"
        ),
    )
}
