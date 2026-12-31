//! Named curves read back off a cage: the other way round from the pull.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use glam::DVec3;
use kata_model::Mesh;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::crossings::region;
use super::lines::{Line, Spec, TOLERANCE, checked_chain};
use super::report::{OVER, SHORT, about, list, whereabouts};
use super::{Cage, Edge, Goal, Settings, apply, float};
use crate::subd::{
    Topology,
    curve::{Curve, fit_within},
};
use crate::topology::edge_key;

/// Refinement at which a line of the cage is sampled.
const FINE: u32 = 3;
/// Distance to allow where nobody says, as a part of the one that a drawn curve gets: the lines of one surface agree.
const TIGHT: f64 = 0.5;
/// How near to its line a curve is read, as a part of the distance that the pull may stay off. Two that cross then
/// agree there.
const CLOSE: f64 = 0.5;
/// Weight of a way along the surface, where points only sit elsewhere, against one out of it, which changes the shape.
const ASIDE: f64 = 0.25;
/// Lines to add before the next pull shows what is still missing: at least, and as a part of those there.
const FEWEST: usize = 12;
const MORE: usize = 3;
/// How much sooner a line with a name is taken than one without.
const NAMED: f64 = 2.;
/// Numbers are read to a tenth of a micrometer.
const DIGITS: f64 = 1e7;
/// A line shorter than this is not cut in two.
const CUT: usize = 5;

/// A line of the cage as a chain of controls. A closed one has its first control twice.
type Chain = Vec<usize>;

/// The repeated endpoint contributes a closing edge but has only one vote in point statistics.
fn chain_points(chain: &[usize]) -> &[usize] {
    match chain {
        [first, .., last] if first == last => &chain[..chain.len() - 1],
        _ => chain,
    }
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
pub enum Tolerance {
    Uniform(f64),
    PerRegion {
        #[serde(default, deserialize_with = "given_default")]
        default: Option<f64>,
        #[serde(flatten)]
        overrides: BTreeMap<String, f64>,
    },
}

// An omitted default uses the local edge length. An explicit null is not a distance.
fn given_default<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<f64>, D::Error> {
    serde::Deserialize::deserialize(de).map(Some)
}

impl Tolerance {
    fn resolve(
        self,
        cage: &Cage,
        named: &BTreeMap<String, Chain>,
    ) -> Result<(Vec<f64>, BTreeMap<String, f64>), String> {
        let (default, overrides) = match self {
            Self::Uniform(m) => (Some(m), BTreeMap::new()),
            Self::PerRegion { default, overrides } => (default, overrides),
        };
        if default
            .iter()
            .chain(overrides.values())
            .any(|m| !m.is_finite() || *m <= 0.)
        {
            return Err("tolerance_m must be positive and finite".into());
        }
        let mut allowed = vec![f64::INFINITY; cage.positions.len()];
        let mut line_overrides = BTreeMap::new();
        for (name, m) in overrides {
            if let Some(faces) = cage.regions.get(&name) {
                for &i in faces.iter().flat_map(|&f| &cage.faces[f]) {
                    allowed[i] = allowed[i].min(m);
                }
            } else if named.contains_key(&name) {
                line_overrides.insert(name, m);
            } else {
                return Err(format!(
                    "unknown tolerance_m key {name:?}, use default, a face region {:?} or a line {:?}",
                    cage.regions.keys(),
                    named.keys()
                ));
            }
        }
        for (m, edge) in allowed.iter_mut().zip(cage.edges_at()) {
            if m.is_infinite() {
                *m = default.unwrap_or(edge * TOLERANCE * TIGHT);
            }
        }
        Ok((allowed, line_overrides))
    }
}

struct Drawing {
    name: String,
    curve: Curve,
    off: f64,
    tolerance: f64,
}

struct Reader<'a> {
    cage: &'a Cage,
    start: Option<&'a Cage>,
    /// The way of each edge over the surface.
    ways: BTreeMap<Edge, Vec<[f64; 3]>>,
    /// Distance that the pulled surface may stay off at each control.
    allowed: Vec<f64>,
    overrides: BTreeMap<String, f64>,
    curves: Map<String, Value>,
    warnings: Vec<String>,
    /// The most of `allowed` and of the tolerance that a named line there was given.
    asked: Vec<f64>,
    /// Curves that were there before.
    given: BTreeSet<String>,
    named: &'a BTreeMap<String, Chain>,
    /// Least x of the places that count. With one side of a mirrored cage read, the other says the same.
    side: f64,
}

impl Reader<'_> {
    /// Take the tolerance that a named line was given, if any, for saying what is missed.
    fn named_chain(&mut self, name: &str, vertices: &[usize]) -> Result<Chain, String> {
        let chain = checked_chain(self.cage, vertices, |edge| self.ways.contains_key(edge))
            .map_err(|why| format!("curve {name}: {why}"))?;
        if let Some(&m) = self.overrides.get(name) {
            for &i in chain_points(&chain) {
                self.asked[i] = self.asked[i].max(m);
            }
        }
        Ok(chain)
    }

    /// The curve along a chain on the surface, and its largest miss.
    fn draw(&self, name: Option<&str>, chain: &[usize]) -> Result<Drawing, String> {
        let tolerance = name
            .and_then(|key| self.overrides.get(key).copied())
            .unwrap_or_else(|| {
                let points = chain_points(chain);
                points.iter().map(|&i| self.allowed[i]).sum::<f64>() / points.len() as f64
            });
        let name = name.map_or_else(|| self.called(chain), str::to_owned);
        let mut points = Vec::new();
        for pair in chain.windows(2) {
            let way = &self.ways[&edge_key(pair[0], pair[1])];
            points.pop();
            if pair[0] < pair[1] {
                points.extend(way);
            } else {
                points.extend(way.iter().rev());
            }
        }
        let closed = chain[0] == chain[chain.len() - 1];
        if closed {
            points.pop();
        }
        let fitted = fit_within(&points, &name, closed, None, tolerance * CLOSE)?;
        let mut curve = fitted.curve;
        for p in curve.controls.values_mut().chain(curve.tangents.iter_mut().flatten()) {
            *p = p.map(short);
        }
        Ok(Drawing {
            name,
            curve,
            off: fitted.max_m,
            tolerance,
        })
    }

    /// The parts of the cage with some of these points, by their regions, each with the most that a point there is `off`.
    fn parts(&self, points: &[usize], off: &[f64]) -> String {
        let mut most = BTreeMap::<&str, usize>::new();
        for (f, face) in self.cage.faces.iter().enumerate() {
            for &i in face.iter().filter(|i| points.contains(i)) {
                let worst = most.entry(region(self.cage, f).unwrap_or("unmarked")).or_insert(i);
                if off[i] > off[*worst] {
                    *worst = i;
                }
            }
        }
        let mut most: Vec<_> = most.into_iter().collect();
        most.sort_by(|a, b| off[b.1].total_cmp(&off[a.1]));
        list(
            most.into_iter()
                .map(|(name, i)| format!("{name} by {}", about(off[i])))
                .collect(),
        )
    }

    /// The curves, and what a pull of `start` by them leaves `off` the cage, whose points lie at `own`.
    fn report(
        mut self,
        start: &Mesh,
        settings: &Settings,
        chains: &BTreeMap<String, Chain>,
        own: &[DVec3],
        off: &[f64],
    ) -> Result<Value, String> {
        let first = self.start.unwrap_or(self.cage);
        let lines = settings.curves.iter().map(|(name, spec)| Line::new(name, spec, first));
        let lines = lines.collect::<Result<Vec<_>, _>>()?;
        let astray = |line: &Line, i: usize| line.closest(own[i]).0.distance(own[i]);
        let seen: Vec<_> = (0..off.len()).filter(|&i| own[i].x >= self.side).collect();
        let most = |a: &&usize, b: &&usize| off[**a].total_cmp(&off[**b]);
        let worst = *seen.iter().max_by(most).expect("a cage has points");
        let over = |i: usize, m: f64| self.asked.get(i).is_some_and(|asked| m > OVER * asked);
        let missed: Vec<_> = seen.iter().copied().filter(|&i| over(i, off[i])).collect();
        if let Some(&at) = missed.iter().max_by(most) {
            // Curves that are right cross the wrong one, so look at how far each is off the cage itself.
            let wrong = lines
                .iter()
                .filter(|line| self.given.contains(line.name))
                .flat_map(|line| {
                    let places = chain_points(&chains[line.name])
                        .iter()
                        .map(move |&i| (line, i, astray(line, i)));
                    places.filter(|&(_, i, m)| over(i, m))
                });
            let near = |i: usize| own[i].distance(own[at]);
            let wrong = wrong.min_by(|a, b| near(a.1).total_cmp(&near(b.1)).then(b.2.total_cmp(&a.2)));
            let place = |i: usize| whereabouts(own[i], self.cage.mean_edge());
            let advice = if let Some((line, i, m)) = wrong {
                format!(
                    "{} from settings lies {} off this cage {}: correct it, or leave it out to read it off this cage",
                    line.name,
                    about(m),
                    place(i)
                )
            } else {
                let (_, pull) = super::fit(start, None, settings)?;
                let words = pull["warnings"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str);
                let why = words
                    .clone()
                    .find(|word| word.contains(SHORT))
                    .or_else(|| words.clone().next());
                why.map_or_else(
                    || "no line is left to add there; leave this part of the cage as the curves give it".into(),
                    |why| format!("no line is left to add there. That pull says: {why}"),
                )
            };
            self.warnings.push(format!(
                "a pull of start by these curves does not give this cage again: {} points stay off it, {}, the furthest {}; {advice}",
                missed.len(),
                self.parts(&missed, off),
                place(at),
            ));
        }
        // Of lines that cross there, the one that is furthest off.
        let nearest = lines
            .iter()
            .filter_map(|line| {
                let far = chains[line.name].iter().map(|&i| own[i].distance(own[worst]));
                far.min_by(f64::total_cmp).map(|far| (line, far))
            })
            .min_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| astray(b.0, worst).total_cmp(&astray(a.0, worst)))
            });
        let mut allowed = self.allowed;
        allowed.sort_by(f64::total_cmp);
        Ok(
            json!({"curves":self.curves,"warnings":self.warnings,"tolerance_m":allowed[allowed.len() / 2],
            "max_m":off[worst],"at_m":float(own[worst]),"nearest":nearest.map(|k| k.0.name),
            "mean_m":seen.iter().map(|&i| off[i]).sum::<f64>() / seen.len() as f64}),
        )
    }

    /// A name for a line without one: the region it runs through the most, and its first edge.
    fn called(&self, chain: &[usize]) -> String {
        let chain = chain_points(chain);
        let mut count = BTreeMap::<&str, usize>::new();
        for (f, face) in self.cage.faces.iter().enumerate() {
            let on = chain.iter().filter(|i| face.contains(i)).count();
            if let Some(name) = (on > 1).then(|| region(self.cage, f)).flatten() {
                *count.entry(name).or_default() += on;
            }
        }
        let [a, b] = [0, 1].map(|k| self.cage.point_ids[chain[k]]);
        let most = count.into_iter().max_by_key(|&(_, on)| on);
        let mut name = most.map_or_else(|| format!("{a}-{b}"), |(name, _)| format!("{name}/{a}-{b}"));
        while self.named.contains_key(&name) || self.given.contains(&name) || self.curves.contains_key(&name) {
            name.push('_');
        }
        name
    }

    /// Read a line of the cage, one without a name in two where it bends too much for one curve.
    fn read(&mut self, name: Option<&str>, chain: &[usize]) -> Result<Vec<(String, Spec)>, String> {
        let drawing = self.draw(name, chain)?;
        if name.is_none() && chain.len() >= CUT && drawing.off > drawing.tolerance {
            let middle = chain.len() / 2;
            let mut out = self.read(None, &chain[..=middle])?;
            out.extend(self.read(None, &chain[middle..])?);
            return Ok(out);
        }
        Ok(self.keep(chain, drawing))
    }

    fn keep(&mut self, chain: &[usize], drawing: Drawing) -> Vec<(String, Spec)> {
        let Drawing {
            name,
            curve,
            off,
            tolerance,
        } = drawing;
        if off > tolerance {
            self.warnings.push(format!(
                "{name} bends too much for one curve, which stays {:.2} mm off; name two parts of the line",
                off * f64::from(kata_model::MM_PER_M)
            ));
        }
        let ids: Vec<_> = chain.iter().map(|&i| self.cage.point_ids[i]).collect();
        let read = json!({"curve":curve,"start":ids,"tolerance_m":tolerance});
        let Some(start) = self.start else {
            self.curves.insert(name, read);
            return Vec::new();
        };
        let vertices = chain.iter().map(|&i| start.first[i]).collect();
        let spec = Spec::on(vertices, curve, tolerance);
        if let Err(why) = Line::new(&name, &spec, start) {
            self.warnings.push(format!("omitted {why}"));
            return Vec::new();
        }
        self.curves.insert(name.clone(), read);
        vec![(name, spec)]
    }
}

/// How far each point is pulled from its own place, out of the surface more than along it.
fn apart_from(own: &[DVec3], normals: &[DVec3], pulled: &[DVec3]) -> Vec<f64> {
    let gaps = own.iter().zip(normals).zip(pulled);
    gaps.map(|((own, normal), pulled)| {
        let gap = *pulled - *own;
        let up = gap.dot(*normal);
        up.hypot((gap - *normal * up).length() * ASIDE)
    })
    .collect()
}

fn short(v: f64) -> f64 {
    (v * DIGITS).round() / DIGITS
}

fn edges(chain: &[usize]) -> impl Iterator<Item = Edge> + '_ {
    chain.windows(2).map(|e| edge_key(e[0], e[1]))
}

/// The lines of the cage along edges that are not `taken`, each up to a pole, a border or a taken edge. With `half` only
/// those on the side of positive x, and in the middle.
fn rest(cage: &Cage, topology: &Topology, taken: &BTreeSet<Edge>, half: bool) -> Vec<Chain> {
    let side = -cage.mean_edge() * super::MIDDLE;
    let free = |(a, b): &Edge| {
        !(taken.contains(&edge_key(*a, *b)) || half && [*a, *b].iter().any(|&i| cage.positions[i].x < side))
    };
    let mut left: BTreeSet<_> = topology.edges.keys().copied().filter(free).collect();
    let mut out = Vec::new();
    while let Some(edge) = left.pop_first() {
        let mut chain = VecDeque::<usize>::from(<[usize; 2]>::from(edge));
        let mut go = |from: usize, at: usize| topology.next(from, at).filter(|&to| left.remove(&edge_key(at, to)));
        while let Some(to) = go(chain[chain.len() - 2], chain[chain.len() - 1]) {
            chain.push_back(to);
        }
        while let Some(to) = go(chain[1], chain[0]) {
            chain.push_front(to);
        }
        out.push(chain.into());
    }
    out
}

/// The first lines that do not run beside one before them, which may leave them nothing to do, by their numbers.
fn apart<'c>(lines: impl Iterator<Item = (usize, &'c Chain)>, topology: &Topology, most: usize) -> BTreeSet<usize> {
    let mut near = BTreeSet::<usize>::new();
    let mut picked = BTreeSet::new();
    for (k, chain) in lines {
        let chain = chain_points(chain);
        if picked.len() < most && chain.iter().filter(|i| near.contains(*i)).count() * 2 <= chain.len() {
            near.extend(chain.iter().flat_map(|&i| &topology.rings[i].neighbors));
            near.extend(chain);
            picked.insert(k);
        }
    }
    picked
}

/// Retain just the edge samples, not the full refined surface, while fitting the curves.
fn edge_samples(cage: &Cage) -> Result<BTreeMap<Edge, Vec<[f64; 3]>>, String> {
    let edges_of: Vec<_> = cage.edges().into_iter().collect();
    let fine = cage.surface(FINE, edges_of.iter().map(|&(a, b)| vec![a, b]).collect(), false)?;
    let way = |chain: &Vec<usize>| {
        chain
            .iter()
            .map(|&k| apply(&fine.rows[k], &cage.positions).to_array())
            .collect()
    };
    Ok(edges_of.into_iter().zip(fine.chains.iter().map(way)).collect())
}

/// Curves for the `named` lines of a cage. With a `start` only as many of them, and of the lines without a name, as a
/// pull of the start by them and the curves in `settings` needs to give the cage again.
pub fn read(
    mesh: &Mesh,
    start: Option<&Mesh>,
    mut settings: Settings,
    named: &BTreeMap<String, Vec<usize>>,
    tolerance: Option<Tolerance>,
) -> Result<Value, String> {
    let cage = Cage::new(mesh)?;
    let (allowed, overrides) = tolerance
        .unwrap_or(Tolerance::PerRegion {
            default: None,
            overrides: BTreeMap::new(),
        })
        .resolve(&cage, named)?;
    let ways = edge_samples(&cage)?;
    let before = start.map(Cage::new).transpose()?;
    let mut reader = Reader {
        start: before.as_ref(),
        ways,
        asked: allowed.clone(),
        allowed,
        overrides,
        cage: &cage,
        curves: Map::new(),
        warnings: Vec::new(),
        given: settings.curves.keys().cloned().collect(),
        named,
        side: f64::NEG_INFINITY,
    };
    let mut spare = Vec::new();
    for (name, vertices) in named {
        spare.push((Some(name.as_str()), reader.named_chain(name, vertices)?));
    }
    let Some((before, start)) = before.as_ref().zip(start) else {
        // Fits are independent. Keep the first error, warnings and curves in input order.
        let drawings: Vec<_> = spare
            .par_iter()
            .map(|(name, chain)| reader.draw(*name, chain))
            .collect();
        for ((_, chain), drawing) in spare.iter().zip(drawings) {
            reader.keep(chain, drawing?);
        }
        return Ok(json!({"curves":reader.curves,"warnings":reader.warnings}));
    };
    if before.point_ids != cage.point_ids {
        return Err("start must have the same cage point IDs in the same order".into());
    }
    let half = settings.mirror;
    if half {
        let side = -before.mean_edge() * super::MIDDLE;
        spare.retain(|(_, chain)| chain_points(chain).iter().map(|&i| before.positions[i].x).sum::<f64>() >= side);
        reader.side = side;
    }
    // Points that a given curve holds stay where it says, whatever is added.
    let mut held = BTreeSet::new();
    let mut taken: BTreeSet<_> = spare.iter().flat_map(|(_, chain)| edges(chain)).collect();
    let mut chains = BTreeMap::new();
    for (name, spec) in &settings.curves {
        let chain = before.controls(spec.chain.as_deref().unwrap_or_default())?;
        taken.extend(edges(&chain));
        held.extend(chain.iter().copied());
        chains.insert(name.clone(), chain);
    }
    let topology = Topology::new(&cage.base(Vec::new(), false))?;
    spare.extend(
        rest(before, &topology, &taken, half)
            .into_iter()
            .map(|chain| (None, chain)),
    );
    let surface = cage.surface(1, Vec::new(), false)?;
    let own = surface.positions(&cage.positions);
    let normals = surface.normals(&own);
    loop {
        let pulled = if settings.guided() {
            surface.positions(&Goal::new(before, None, &settings)?.pull(None)?.x)
        } else {
            surface.positions(&before.positions)
        };
        let off = apart_from(&own, &normals, &pulled);
        let lack = |(name, chain): &(Option<&str>, Chain)| {
            let points = chain_points(chain).iter().filter(|i| !held.contains(*i));
            let override_m = name.and_then(|key| reader.overrides.get(key).copied());
            let sum: f64 = points
                .map(|&i| (off[i] / override_m.unwrap_or(reader.allowed[i]) - 1.).max(0.))
                .sum();
            if name.is_some() { sum * NAMED } else { sum }
        };
        let mut wanted: Vec<_> = spare.iter().map(lack).enumerate().filter(|k| k.1 > 0.).collect();
        if wanted.is_empty() {
            return reader.report(start, &settings, &chains, &own, &off);
        }
        wanted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let most = FEWEST.max(settings.curves.len() / MORE);
        let picked = apart(wanted.into_iter().map(|k| (k.0, &spare[k.0].1)), &topology, most);
        for k in picked.into_iter().rev() {
            let (name, chain) = spare.swap_remove(k);
            for (name, spec) in reader.read(name, &chain)? {
                chains.insert(
                    name.clone(),
                    before.controls(spec.chain.as_deref().unwrap_or_default())?,
                );
                settings.curves.insert(name, spec);
            }
        }
    }
}
