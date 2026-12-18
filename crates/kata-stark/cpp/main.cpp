// One quasi-static equilibrium solved with Stark. Reads a request on stdin and writes the reply on stdout.
// Stark ends the process on many errors, which is why Kata runs this as a separate program.
#include <chrono>
#include <cstdio>
#include <iostream>
#include <limits>
#include <unistd.h>

#include <stark>

#include "energies.h"
#include "protocol.h"

namespace
{
	struct Built
	{
		std::vector<stark::PointSetHandler> sets;
	};

	Built build(stark::Simulation& sim, kata::Energies& energies, const kata::Request& r)
	{
		auto& deformables = *sim.deformables;
		auto& contact = *sim.interactions->contact;
		stark::EnergyFrictionalContact::GlobalParams global;
		global.friction_enabled = false;
		contact.set_global_params(global);

		std::vector<bool> touches(r.bodies.size(), false);
		for (const auto& [a, b] : r.pairs) { touches[a] = touches[b] = true; }

		Built out;
		std::vector<std::pair<int, stark::EnergyFrictionalContact::Handler>> surfaces;
		for (int index = 0; index < (int)r.bodies.size(); index++) {
			const auto& body = r.bodies[index];
			auto set = deformables.point_sets->add(body.rest);
			for (int i = 0; i < (int)body.start.size(); i++) { set.set_position(i, body.start[i]); }

			stark::EnergyLumpedInertia::Params inertia;
			inertia.quasistatic = true;
			if (body.kind == kata::Kind::Solid) {
				deformables.lumped_inertia->add(set, body.tets, inertia);
				energies.add_solid(set, body.tets, body.shape, body.volume, body.mu, body.kappa);
			}
			else if (body.kind == kata::Kind::Membrane) {
				deformables.lumped_inertia->add(set, body.triangles, inertia);
				energies.add_membrane(set, body.triangles, body.mu, body.kappa);
			}

			// Targets are the positions at the time of adding, i.e. the start positions.
			if (!body.fixed.empty()) {
				stark::EnergyPrescribedPositions::Params pin;
				pin.stiffness = r.pin_stiffness;
				pin.tolerance = r.pin_tolerance;
				deformables.prescribed_positions->add(set, body.fixed, pin);
			}
			if (body.guide > 0.0) {
				std::vector<bool> fixed(body.start.size(), false);
				for (int i : body.fixed) { fixed[i] = true; }
				std::vector<int> free;
				for (int i = 0; i < (int)fixed.size(); i++) { if (!fixed[i]) { free.push_back(i); } }
				stark::EnergyPrescribedPositions::Params guide;
				guide.stiffness = body.guide;
				deformables.prescribed_positions->add(set, free, guide);
			}
			for (const auto& [i, f] : body.loads) { set.set_force(i, f); }

			if (touches[index]) {
				std::vector<int> map(body.surface_points);
				for (int i = 0; i < body.surface_points; i++) { map[i] = i; }
				stark::EnergyFrictionalContact::Params thickness;
				thickness.contact_thickness = body.thickness;
				surfaces.emplace_back(index, contact.add_triangles(set, body.triangles, map, thickness));
			}
			out.sets.push_back(set);
		}

		// Only the declared pairs collide; a pair of a body with itself turns on its self contact.
		auto declared = [&](int a, int b) {
			for (const auto& [p, q] : r.pairs) { if ((p == a && q == b) || (p == b && q == a)) { return true; } }
			return false;
		};
		for (std::size_t i = 0; i < surfaces.size(); i++) {
			for (std::size_t j = i; j < surfaces.size(); j++) {
				if (!declared(surfaces[i].first, surfaces[j].first)) {
					contact.disable_collision(surfaces[i].second, surfaces[j].second);
				}
			}
		}
		return out;
	}
}

int main()
{
	// Keep the real stdout for the reply and send everything Stark prints to stderr.
	std::FILE* reply_stream = fdopen(dup(STDOUT_FILENO), "wb");
	dup2(STDERR_FILENO, STDOUT_FILENO);

	kata::Request r;
	try {
		r = kata::read_request(stdin);
	}
	catch (const std::exception& e) {
		std::cerr << "kata-stark: " << e.what() << std::endl;
		return 2;
	}

	stark::Settings settings;
	settings.output.simulation_name = "kata";
	settings.output.output_directory = r.output_directory;
	settings.output.codegen_directory = r.codegen_directory;
	settings.output.enable_frame_writes = false;
	settings.simulation.gravity = Eigen::Vector3d::Zero();
	settings.simulation.max_time_step_size = 1.0;
	settings.simulation.use_adaptive_time_step = false;
	settings.execution.n_threads = r.threads;
	settings.newton.projection_mode = symx::ProjectionToPD::ProjectedNewton;
	settings.newton.residual_tolerance_abs = r.tolerance_n;
	settings.newton.residual_tolerance_rel = 0.0;
	settings.newton.step_tolerance = 0.0;  // Stark's default stops on a 1 mm step; let the force residual decide
	settings.newton.max_iterations = r.iterations;

	stark::Simulation sim(settings);
	kata::Energies energies(sim.stark, sim.deformables->point_sets);
	const Built built = build(sim, energies, r);

	// The unknowns are velocities over one step, so the gradient is dt times the force. Report the largest point force.
	kata::Reply reply;
	sim.stark.callbacks->newton->set_residual([&](const Eigen::VectorXd& g) {
		double worst = 0.0;
		for (Eigen::Index i = 0; i + 2 < g.size(); i += 3) { worst = std::max(worst, g.segment<3>(i).norm()); }
		reply.residual_n = worst / sim.stark.dt;
		reply.newton_iterations++;
		return reply.residual_n;
	});

	const auto start = std::chrono::steady_clock::now();
	for (int attempt = 0; attempt < r.attempts; attempt++) {
		const double before = sim.get_time();
		const bool retry = sim.stark.run_one_step();
		if (sim.get_time() > before) {
			reply.converged = true;
			break;
		}
		if (!retry) {
			break;
		}
		reply.retries++;
	}
	reply.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

	// A failed step leaves the last Newton iterate in the velocities; report where it stopped.
	const auto& dyn = *sim.deformables->point_sets;
	for (const auto& set : built.sets) {
		std::vector<Eigen::Vector3d> x(set.size());
		for (int i = 0; i < set.size(); i++) {
			x[i] = reply.converged ? set.get_position(i) : dyn.get_x1(set.get_global_index(i), sim.stark.dt);
		}
		reply.positions.push_back(std::move(x));
	}
	kata::write_reply(reply_stream, reply);
	return 0;
}
