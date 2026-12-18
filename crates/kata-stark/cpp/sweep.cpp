#include "sweep.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace kata
{
	namespace
	{
		// Additive CCD (Li, Kaufman and Jiang 2021): advance by steps no pair can cross, keeping a share of the
		// starting gap. `gap(t)` is the primitive distance at fraction t of the step, `speed` bounds how fast it
		// can shrink. Returns the first fraction at which the pair could meet, or 1 when it stays apart.
		constexpr double KEEP = 0.1;
		constexpr int ADVANCES = 1000;
		constexpr int32_t LEAF_BOXES = 20000;

		template<typename Gap>
		double first_contact(Gap gap, double speed)
		{
			if (speed <= 0.0) {
				return 1.0;
			}
			const double start = gap(0.0);
			const double floor = KEEP * start;
			double t = 0.0;
			double step = (1.0 - KEEP) * start / speed;
			for (int i = 0; i < ADVANCES; i++) {
				const double d = gap(t + step);
				if (d < floor) {
					return t;
				}
				t += step;
				if (t >= 1.0) {
					return 1.0;
				}
				step = 0.9 * d / speed;
			}
			return t;
		}

		tmcd::Vec3d at(const std::vector<double>& x0, const std::vector<double>& x1, int i, double t)
		{
			return tmcd::Vec3d(x0[3 * i] + t * (x1[3 * i] - x0[3 * i]), x0[3 * i + 1] + t * (x1[3 * i + 1] - x0[3 * i + 1]),
				x0[3 * i + 2] + t * (x1[3 * i + 2] - x0[3 * i + 2]));
		}

		// How fast the gap of a pair can shrink: the largest movement on each side, after removing the common one.
		double reach(std::array<Eigen::Vector3d, 4> moves, std::array<int, 4> side)
		{
			const Eigen::Vector3d mean = (moves[0] + moves[1] + moves[2] + moves[3]) / 4.0;
			std::array<double, 2> most = { 0.0, 0.0 };
			for (int k = 0; k < 4; k++) { most[side[k]] = std::max(most[side[k]], (moves[k] - mean).norm()); }
			return most[0] + most[1];
		}
	}

	Eigen::Vector3d Sweep::Surface::move(int i) const
	{
		return Eigen::Vector3d(x1[3 * i] - x0[3 * i], x1[3 * i + 1] - x0[3 * i + 1], x1[3 * i + 2] - x0[3 * i + 2]);
	}

	void Sweep::add_surface(const std::vector<int>& points, const std::vector<std::array<int, 3>>& triangles)
	{
		Surface s;
		s.points = points;
		std::set<std::pair<int, int>> edges;
		for (const auto& t : triangles) {
			for (int k = 0; k < 3; k++) {
				s.triangles.push_back(t[k]);
				const int a = t[k], b = t[(k + 1) % 3];
				edges.insert({ std::min(a, b), std::max(a, b) });
			}
		}
		for (const auto& [a, b] : edges) {
			s.edges.push_back(a);
			s.edges.push_back(b);
		}
		s.x0.resize(3 * points.size());
		s.x1.resize(3 * points.size());
		this->surfaces.push_back(std::move(s));
	}

	void Sweep::finish(const std::vector<std::array<int, 2>>& declared, int threads, double max_move)
	{
		this->max_move = max_move;
		for (auto& s : this->surfaces) {
			this->broad.add_mesh(s.x0.data(), (int32_t)s.points.size(), s.triangles.data(), (int32_t)s.triangles.size() / 3,
				s.edges.data(), (int32_t)s.edges.size() / 2);
		}
		this->broad.set_n_threads(threads);
		// Folded skin packs many enlarged boxes into one place; TMCD ends the process when an octree node still holds
		// more than this many boxes after its depth limit, so leaves are allowed to stay large.
		this->broad.set_recursion_cap(LEAF_BOXES);
		const int n = (int)this->surfaces.size();
		for (int a = 0; a < n; a++) {
			for (int b = a; b < n; b++) {
				if (std::find(declared.begin(), declared.end(), std::array<int, 2>{ a, b }) != declared.end()) {
					continue;
				}
				const auto& sa = this->surfaces[a];
				const auto& sb = this->surfaces[b];
				const int pa = (int)sa.points.size(), pb = (int)sb.points.size();
				const int ta = (int)sa.triangles.size() / 3, tb = (int)sb.triangles.size() / 3;
				this->broad.add_blacklist_range_point_triangle(a, { 0, pa }, b, { 0, tb });
				if (a != b) {
					this->broad.add_blacklist_range_point_triangle(b, { 0, pb }, a, { 0, ta });
				}
				this->broad.add_blacklist_range_edge_edge(a, { 0, (int)sa.edges.size() / 2 }, b, { 0, (int)sb.edges.size() / 2 });
			}
		}
	}

	bool Sweep::clear(const std::vector<Eigen::Vector3d>& from, const std::vector<Eigen::Vector3d>& to)
	{
		double farthest = 0.0;
		for (auto& s : this->surfaces) {
			for (std::size_t i = 0; i < s.points.size(); i++) {
				const Eigen::Vector3d& a = from[s.points[i]];
				const Eigen::Vector3d& b = to[s.points[i]];
				for (int k = 0; k < 3; k++) {
					s.x0[3 * i + k] = a[k];
					s.x1[3 * i + k] = b[k];
				}
				farthest = std::max(farthest, (b - a).norm());
			}
		}
		if (!std::isfinite(farthest)) {
			return false;
		}
		if (farthest == 0.0) {
			return true;
		}
		if (farthest > this->max_move) {
			return false;
		}
		const auto& candidates = this->broad.run(farthest);
		for (const auto& [p, t] : candidates.point_triangle) {
			const auto& sp = this->surfaces[p.set];
			const auto& st = this->surfaces[t.set];
			const int* tri = &st.triangles[3 * t.idx];
			auto gap = [&](double f) {
				tmcd::PointTriangleDistanceType type;
				return std::sqrt(tmcd::point_triangle_sq_distance(type, at(sp.x0, sp.x1, p.idx, f),
					at(st.x0, st.x1, tri[0], f), at(st.x0, st.x1, tri[1], f), at(st.x0, st.x1, tri[2], f)));
			};
			const double r = reach({ sp.move(p.idx), st.move(tri[0]), st.move(tri[1]), st.move(tri[2]) }, { 0, 1, 1, 1 });
			if (first_contact(gap, r) < 1.0) {
				return false;
			}
		}
		for (const auto& [ea, eb] : candidates.edge_edge) {
			const auto& sa = this->surfaces[ea.set];
			const auto& sb = this->surfaces[eb.set];
			const int* a = &sa.edges[2 * ea.idx];
			const int* b = &sb.edges[2 * eb.idx];
			auto gap = [&](double f) {
				tmcd::EdgeEdgeDistanceType type;
				return std::sqrt(tmcd::edge_edge_sq_distance(type, at(sa.x0, sa.x1, a[0], f), at(sa.x0, sa.x1, a[1], f),
					at(sb.x0, sb.x1, b[0], f), at(sb.x0, sb.x1, b[1], f)));
			};
			const double r = reach({ sa.move(a[0]), sa.move(a[1]), sb.move(b[0]), sb.move(b[1]) }, { 0, 0, 1, 1 });
			if (first_contact(gap, r) < 1.0) {
				return false;
			}
		}
		return true;
	}
}
