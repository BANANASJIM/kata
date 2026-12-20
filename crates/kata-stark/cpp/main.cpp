// One quasi-static equilibrium solved with Stark. Reads a request on stdin and writes the reply on stdout.
// Stark ends the process on many errors, which is why Kata runs this as a separate program.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <unistd.h>

#include <stark>

#include "energies.h"
#include "protocol.h"
#include "sweep.h"

namespace {
struct Built {
    std::vector<stark::PointSetHandler> sets;
    kata::Sweep sweep;
};

void build(stark::Simulation& sim, kata::Energies& energies, const kata::Request& r, Built& out) {
    auto& deformables = *sim.deformables;
    auto& contact = *sim.interactions->contact;
    stark::EnergyFrictionalContact::GlobalParams global;
    global.friction_enabled =
        std::any_of(r.pair_friction.begin(), r.pair_friction.end(), [](double mu) { return mu > 0.; });
    contact.set_global_params(global);

    std::vector<int> surface_of(r.bodies.size(), -1);
    for (const auto& [a, b] : r.pairs) {
        surface_of[a] = surface_of[b] = 0;
    }

    std::vector<std::pair<int, stark::EnergyFrictionalContact::Handler>> surfaces;
    for (int index = 0; index < (int)r.bodies.size(); index++) {
        const auto& body = r.bodies[index];
        auto set = deformables.point_sets->add(body.rest);
        for (int i = 0; i < (int)body.start.size(); i++) {
            set.set_position(i, body.start[i]);
        }

        stark::EnergyLumpedInertia::Params inertia;
        inertia.quasistatic = true;
        if (body.kind == kata::Kind::Solid) {
            deformables.lumped_inertia->add(set, body.tets, inertia);
            energies.add_solid(set, body);
            if (body.surface_mu > 0.0) {
                energies.add_membrane(set, body, body.surface_mu, body.surface_kappa);
            }
        } else if (body.kind == kata::Kind::Membrane) {
            deformables.lumped_inertia->add(set, body.triangles, inertia);
            energies.add_membrane(set, body, body.mu, body.kappa);
        }
        if (body.kind != kata::Kind::Pinned) {
            energies.add_auxiliaries(set, body);
            if (body.hinges.empty() && body.bending > 0.0) {
                stark::EnergyDiscreteShells::Params shells;
                shells.stiffness = body.bending;
                deformables.discrete_shells->add(set, body.triangles, shells);
            }
        }

        // Pins start where the points start and are pulled to their targets.
        auto aim = [&](stark::EnergyPrescribedPositions::Handler pins, const std::vector<int>& points) {
            for (int j = 0; j < (int)points.size(); j++) {
                pins.set_target_position(j, body.target[points[j]]);
            }
        };
        if (!body.fixed.empty()) {
            stark::EnergyPrescribedPositions::Params pin;
            pin.stiffness = r.pin_stiffness;
            pin.tolerance = r.pin_tolerance;
            aim(deformables.prescribed_positions->add(set, body.fixed, pin), body.fixed);
        }
        if (body.guide > 0.0) {
            std::vector<bool> fixed(body.start.size(), false);
            for (int i : body.fixed) {
                fixed[i] = true;
            }
            std::vector<int> free;
            for (int i = 0; i < (int)fixed.size(); i++) {
                if (!fixed[i]) {
                    free.push_back(i);
                }
            }
            stark::EnergyPrescribedPositions::Params guide;
            guide.stiffness = body.guide;
            aim(deformables.prescribed_positions->add(set, free, guide), free);
        }
        for (const auto& [i, f] : body.loads) {
            set.set_force(i, f);
        }

        if (surface_of[index] == 0) {
            std::vector<int> map(body.surface_points);
            std::vector<int> global_points(body.surface_points);
            for (int i = 0; i < body.surface_points; i++) {
                map[i] = i;
                global_points[i] = set.get_global_index(i);
            }
            stark::EnergyFrictionalContact::Params thickness;
            thickness.contact_thickness = body.thickness;
            surface_of[index] = (int)surfaces.size();
            surfaces.emplace_back(index, contact.add_triangles(set, body.triangles, map, thickness));
            out.sweep.add_surface(global_points, body.triangles);
        }
        out.sets.push_back(set);
    }

    for (const auto& seam : r.seams) {
        stark::EnergyAttachments::Params params;
        params.stiffness = seam.stiffness;
        params.tolerance = seam.tolerance;
        std::vector<int> a, b;
        for (auto [i, j] : seam.pairs) {
            a.push_back(i);
            b.push_back(j);
        }
        sim.interactions->attachments->add(out.sets[seam.body_a], out.sets[seam.body_b], a, b, params);
    }
    for (size_t i = 0; i < r.pair_friction.size(); ++i) {
        auto [a, b] = r.pairs[i];
        if (r.pair_friction[i] > 0.)
            contact.set_friction(surfaces[surface_of[a]].second, surfaces[surface_of[b]].second, r.pair_friction[i]);
    }
    // Only the declared pairs collide; a pair of a body with itself turns on its self contact.
    std::vector<std::array<int, 2>> declared;
    for (const auto& [a, b] : r.pairs) {
        declared.push_back({std::min(surface_of[a], surface_of[b]), std::max(surface_of[a], surface_of[b])});
    }
    for (int i = 0; i < (int)surfaces.size(); i++) {
        for (int j = i; j < (int)surfaces.size(); j++) {
            if (std::find(declared.begin(), declared.end(), std::array<int, 2>{i, j}) == declared.end()) {
                contact.disable_collision(surfaces[i].second, surfaces[j].second);
            }
        }
    }
    out.sweep.finish(declared, r.threads, r.sweep_reach);
}
} // namespace

int main() {
    // Keep the real stdout for the reply and send everything Stark prints to stderr.
    std::FILE* reply_stream = fdopen(dup(STDOUT_FILENO), "wb");
    dup2(STDERR_FILENO, STDOUT_FILENO);

    kata::Request r;
    try {
        r = kata::read_request(stdin);
    } catch (const std::exception& e) {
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
    settings.newton.step_tolerance = 0.0; // Stark's default stops on a 1 mm step; let the force residual decide
    settings.newton.bailout_residual = 1e-3 * r.tolerance_n; // SymX's early success must not undercut the tolerance
    settings.newton.max_iterations = r.iterations;
    settings.newton.max_backtracking_invalid_state_iterations = r.halvings;

    stark::Simulation sim(settings);
    kata::Energies energies(sim.stark, sim.deformables->point_sets);
    Built built;
    build(sim, energies, r, built);
    const auto& dyn = *sim.deformables->point_sets;

    // Every residual is taken at the current Newton iterate; keep that state so the reply's positions and residual
    // describe the same configuration. The unknowns are velocities over one step, so the gradient is dt times the
    // force.
    kata::Reply reply;
    std::vector<Eigen::Vector3d> evaluated(dyn.size());
    std::vector<Eigen::Vector3d> trial(dyn.size());
    auto positions = [&](std::vector<Eigen::Vector3d>& x) {
        for (int i = 0; i < dyn.size(); i++) {
            x[i] = dyn.get_x1(i, sim.stark.dt);
        }
    };
    int evaluations = 0;
    sim.stark.callbacks->newton->set_residual([&](const Eigen::VectorXd& g) {
        double worst = 0.0;
        bool finite = true;
        for (Eigen::Index i = 0; i + 2 < g.size(); i += 3) {
            const double n = g.segment<3>(i).norm();
            finite = finite && std::isfinite(n);
            worst = std::max(worst, n);
        }
        positions(evaluated);
        evaluations++;
        reply.finite = finite;
        reply.residual_n = finite ? worst / sim.stark.dt : std::numeric_limits<double>::infinity();
        return reply.residual_n;
    });
    if (!built.sweep.empty()) {
        sim.stark.callbacks->newton->add_is_intermediate_state_valid([&]() {
            positions(trial);
            return built.sweep.clear(evaluated, trial);
        });
    }

    positions(evaluated);
    const auto start = std::chrono::steady_clock::now();
    for (int attempt = 0; attempt < r.attempts && reply.finite; attempt++) {
        const double before = sim.get_time();
        const int first = evaluations;
        const bool retry = sim.stark.run_one_step();
        // The first evaluation of an attempt is at its starting state; each later one follows a Newton step.
        reply.newton_steps += std::max(0, evaluations - first - 1);
        if (sim.get_time() > before) {
            reply.converged = reply.finite && reply.residual_n <= r.tolerance_n;
            break;
        }
        if (!retry) {
            break;
        }
        reply.retries++;
    }
    reply.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    for (const auto& set : built.sets) {
        std::vector<Eigen::Vector3d> x(set.size());
        for (int i = 0; i < set.size(); i++) {
            x[i] = evaluated[set.get_global_index(i)];
        }
        reply.positions.push_back(std::move(x));
    }
    kata::write_reply(reply_stream, reply);
    return 0;
}
