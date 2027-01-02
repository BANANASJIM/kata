// One quasi-static equilibrium solved with Stark. Reads a request on stdin and writes the reply on stdout.
// Stark ends the process on many errors, which is why Kata runs this as a separate program.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <set>
#include <string_view>

#include <stark>

#include "energies.h"
#include "protocol.h"
#include "slides.h"
#include "sweep.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {
#ifdef _WIN32
bool contain_compilers() {
    // The helper owns the only handle. Windows closes it even when a timeout terminates the helper.
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    return job && SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits)) &&
           AssignProcessToJobObject(job, GetCurrentProcess());
}
#endif

// Reserve stdout for the binary reply before sending Stark's logs to stderr.
std::FILE* reply_pipe() {
#ifdef _WIN32
    const int reply = _dup(_fileno(stdout));
    if (reply == -1 || _setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(reply, _O_BINARY) == -1 ||
        _dup2(_fileno(stderr), _fileno(stdout)) == -1) {
        return nullptr;
    }
    return _fdopen(reply, "wb");
#else
    const int reply = dup(STDOUT_FILENO);
    if (reply == -1 || dup2(STDERR_FILENO, STDOUT_FILENO) == -1) {
        return nullptr;
    }
    return fdopen(reply, "wb");
#endif
}

int invalid_request(const std::exception& error) {
    std::cerr << "kata-stark: " << error.what() << std::endl;
    return 2;
}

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
    global.min_contact_stiffness = r.contact.min_stiffness;
    global.max_contact_stiffness = r.contact.max_stiffness;
    global.friction_stick_slide_threshold = r.contact.friction_stick_slide_threshold;
    global.triangle_point_enabled = r.contact.triangle_point_enabled;
    global.edge_edge_enabled = r.contact.edge_edge_enabled;
    contact.set_global_params(global);

    for (int index = 0; index < (int)r.bodies.size(); index++) {
        const auto& body = r.bodies[index];
        auto set = deformables.point_sets->add(body.rest);
        for (int i = 0; i < (int)body.start.size(); i++) {
            set.set_position(i, body.start[i]);
        }

        if (body.kind != kata::Kind::Pinned) {
            // Register every point in EnergyLumpedInertia exactly once so external nodal loads apply once
            // even on composite bodies combining 3D volume density, 2D surface density, and 1D cables.
            std::vector<int> all_points(set.size());
            std::vector<double> lumped_mass(set.size(), 0.0);
            for (int i = 0; i < set.size(); i++) {
                all_points[i] = i;
            }
            if (!body.tets.empty() && body.volume_density > 0.0) {
                for (std::size_t c = 0; c < body.tets.size(); c++) {
                    const double share = body.volume_density * (body.volume[c] / 4.0);
                    for (int v : body.tets[c]) {
                        lumped_mass[v] += share;
                    }
                }
            }
            if (!body.triangles.empty() && body.surface_density > 0.0) {
                for (std::size_t t = 0; t < body.triangles.size(); t++) {
                    double area = 0.0;
                    if (!body.tri_rest.empty()) {
                        area = body.tri_rest[t].area;
                    } else {
                        const auto& tri = body.triangles[t];
                        area =
                            0.5 *
                            (body.rest[tri[1]] - body.rest[tri[0]]).cross(body.rest[tri[2]] - body.rest[tri[0]]).norm();
                    }
                    const double share = body.surface_density * (area / 3.0);
                    for (int v : body.triangles[t]) {
                        lumped_mass[v] += share;
                    }
                }
            }
            stark::EnergyLumpedInertia::Params inertia;
            inertia.quasistatic = true;
            inertia.density = 1.0;
            deformables.lumped_inertia->add(set, all_points, lumped_mass, inertia);

            if (!body.tets.empty()) {
                energies.add_solid(set, body);
            }
            if (body.membrane_mu > 0.0 || body.membrane_kappa > 0.0) {
                energies.add_membrane(set, body, body.membrane_mu, body.membrane_kappa);
            }
            energies.add_auxiliaries(set, body);
        }

        std::vector<bool> pinned_any(body.start.size(), false);
        std::vector<bool> hard_pinned(body.start.size(), false);
        for (const auto& group : body.pin_groups) {
            if (group.points.empty()) {
                continue;
            }
            stark::EnergyPrescribedPositions::Params pin;
            pin.stiffness = group.stiffness;
            pin.tolerance = group.tolerance > 0.0 ? group.tolerance : std::numeric_limits<double>::max();
            auto handler = deformables.prescribed_positions->add(set, group.points, pin);
            for (int j = 0; j < (int)group.points.size(); j++) {
                const int p = group.points[j];
                pinned_any[p] = true;
                if (group.tolerance > 0.0) {
                    hard_pinned[p] = true;
                }
                const Eigen::Vector3d& dst = group.targets.empty() ? body.target[p] : group.targets[j];
                handler.set_target_position(j, dst);
            }
        }
        if (body.guide > 0.0) {
            std::vector<int> free;
            for (int i = 0; i < (int)pinned_any.size(); i++) {
                if (!pinned_any[i]) {
                    free.push_back(i);
                }
            }
            if (!free.empty()) {
                stark::EnergyPrescribedPositions::Params guide;
                guide.stiffness = body.guide;
                guide.tolerance = std::numeric_limits<double>::max();
                auto handler = deformables.prescribed_positions->add(set, free, guide);
                for (int j = 0; j < (int)free.size(); j++) {
                    handler.set_target_position(j, body.target[free[j]]);
                }
            }
        }
        if (body.proximal > 0.0) {
            std::vector<int> free;
            for (int i = 0; i < (int)hard_pinned.size(); i++) {
                if (!hard_pinned[i]) {
                    free.push_back(i);
                }
            }
            if (!free.empty()) {
                stark::EnergyPrescribedPositions::Params prox;
                prox.stiffness = body.proximal;
                prox.tolerance = std::numeric_limits<double>::max();
                auto handler = deformables.prescribed_positions->add(set, free, prox);
                for (int j = 0; j < (int)free.size(); j++) {
                    handler.set_target_position(j, body.start[free[j]]);
                }
            }
        }
        for (const auto& [i, f] : body.loads) {
            set.set_force(i, f);
        }

        out.sets.push_back(set);
    }
    std::vector<stark::EnergyFrictionalContact::Handler> surfaces;
    for (const auto& [index, tris] : r.surfaces) {
        const auto& set = out.sets[index];
        const auto& body = r.bodies[index];
        // Compact contact triangles to referenced vertices only so excluded vertices never enter TMCD or Sweep.
        std::vector<int> remap(body.surface_points, -1);
        std::vector<int> map;
        std::vector<int> global_points;
        std::vector<std::array<int, 3>> compact_tris;
        compact_tris.reserve(tris.size());
        for (const auto& t : tris) {
            std::array<int, 3> ct;
            for (int k = 0; k < 3; k++) {
                const int v = t[k];
                if (remap[v] < 0) {
                    remap[v] = (int)map.size();
                    map.push_back(v);
                    global_points.push_back(set.get_global_index(v));
                }
                ct[k] = remap[v];
            }
            compact_tris.push_back(ct);
        }
        stark::EnergyFrictionalContact::Params thickness;
        thickness.contact_thickness = body.thickness;
        surfaces.push_back(contact.add_triangles(set, compact_tris, map, thickness));
        out.sweep.add_surface(global_points, compact_tris);
    }

    for (const auto& att : r.attachments) {
        if (att.kind == kata::AttachmentKind::Slide || att.points_a.empty()) {
            continue;
        }
        stark::EnergyAttachments::Params params;
        params.stiffness = att.stiffness;
        params.tolerance = att.tolerance > 0.0 ? att.tolerance : std::numeric_limits<double>::max();
        const auto& set_a = out.sets[att.body_a];
        const auto& set_b = out.sets[att.body_b];
        const std::size_t n = att.points_a.size();
        if (att.kind == kata::AttachmentKind::PointPoint) {
            sim.interactions->attachments->add(set_a, set_b, att.points_a, att.targets_b, params);
        } else if (att.kind == kata::AttachmentKind::PointEdge) {
            std::vector<std::array<int, 2>> edges(n);
            std::vector<std::array<double, 2>> bary(n);
            for (std::size_t i = 0; i < n; i++) {
                edges[i] = {att.targets_b[2 * i], att.targets_b[2 * i + 1]};
                bary[i] = {att.bary_b[2 * i], att.bary_b[2 * i + 1]};
            }
            sim.interactions->attachments->add(set_a, set_b, att.points_a, edges, bary, params);
        } else {
            std::vector<std::array<int, 3>> tris(n);
            std::vector<std::array<double, 3>> bary(n);
            for (std::size_t i = 0; i < n; i++) {
                tris[i] = {att.targets_b[3 * i], att.targets_b[3 * i + 1], att.targets_b[3 * i + 2]};
                bary[i] = {att.bary_b[3 * i], att.bary_b[3 * i + 1], att.bary_b[3 * i + 2]};
            }
            sim.interactions->attachments->add(set_a, set_b, att.points_a, tris, bary, params);
        }
    }
    for (const auto& link : r.links) {
        const auto& set_a = out.sets[link.body_a];
        const auto& set_b = out.sets[link.body_b];
        if (link.rest_m == 0.0) {
            stark::EnergyAttachments::Params params;
            params.stiffness = link.stiffness_n_m;
            params.tolerance = std::numeric_limits<double>::max();
            sim.interactions->attachments->add(set_a, set_b, std::vector<int>{link.node_a},
                                               std::vector<int>{link.node_b}, params);
        } else {
            energies.add_cross_link(set_a, link.node_a, set_b, link.node_b, link.rest_m, link.stiffness_n_m,
                                    link.tension_only);
        }
    }
    for (size_t i = 0; i < r.pair_friction.size(); ++i) {
        auto [a, b] = r.pairs[i];
        if (r.pair_friction[i] > 0.) {
            contact.set_friction(surfaces[a], surfaces[b], r.pair_friction[i]);
        }
    }
    // Only the declared pairs collide; a pair of a body with itself turns on its self contact.
    const std::set<std::array<int, 2>> declared(r.pairs.begin(), r.pairs.end());
    for (int i = 0; i < (int)surfaces.size(); i++) {
        for (int j = i; j < (int)surfaces.size(); j++) {
            if (!declared.contains({i, j})) {
                contact.disable_collision(surfaces[i], surfaces[j]);
            }
        }
    }
    out.sweep.finish(declared, r.threads, r.sweep_reach, r.contact.triangle_point_enabled, r.contact.edge_edge_enabled);
}
} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    if (!contain_compilers()) {
        const auto error = GetLastError();
        std::cerr << "Cannot contain the solver's compiler processes. Win32 error " << error << std::endl;
        return 1;
    }
#endif
    if (argc == 2 && std::string_view(argv[1]) == "--rebuild") {
        // SymX rebuilds a group as a unit. Windows cannot replace any DLL already loaded from that group.
        symx::enable_load_compiled(false);
    }
    std::FILE* reply_stream = reply_pipe();
    if (!reply_stream) {
        std::perror("Cannot open Stark's binary pipes");
        return 1;
    }

    kata::Request r;
    try {
        r = kata::read_request(stdin);
    } catch (const std::exception& e) {
        return invalid_request(e);
    }

    stark::Settings settings;
    settings.output.simulation_name = "kata";
    settings.output.output_directory = r.output_directory;
    settings.output.codegen_directory = r.codegen_directory;
    settings.output.enable_frame_writes = false;
    settings.simulation.gravity = r.gravity;
    settings.simulation.max_time_step_size = 1.0;
    settings.simulation.use_adaptive_time_step = false;
    settings.execution.n_threads = r.threads;
    // Projecting every local Hessian suppresses the coupled tangential motion of pressed layers.
    // SymX can retain the full curvature and project when the linear solve needs it.
    settings.newton.projection_mode = !r.pairs.empty() && !r.attachments.empty()
                                          ? symx::ProjectionToPD::ProjectOnDemand
                                          : symx::ProjectionToPD::ProjectedNewton;
    settings.newton.residual_tolerance_abs = r.tolerance_n;
    settings.newton.residual_tolerance_rel = 0.0;
    settings.newton.step_tolerance = 0.0; // Stark's default stops on a 1 mm step; let the force residual decide
    settings.newton.bailout_residual = 1e-3 * r.tolerance_n; // SymX's early success must not undercut the tolerance
    settings.newton.max_iterations = r.iterations;
    settings.newton.max_backtracking_invalid_state_iterations = r.halvings;

    stark::Simulation sim(settings);
    kata::Energies energies(sim.stark, sim.deformables->point_sets);
    Built built;
    kata::Slides slides;
    try {
        build(sim, energies, r, built);
        slides.add(sim, r, built.sets);
    } catch (const std::invalid_argument& e) {
        return invalid_request(e);
    }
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
        slides.accept();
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

    auto stalled = [&]() { reply.stalled = true; };
    sim.stark.callbacks->newton->add_on_intermediate_state_invalid(stalled);
    sim.stark.callbacks->newton->add_on_armijo_fail(stalled);
    positions(evaluated);
    const auto start = std::chrono::steady_clock::now();
    for (int attempt = 0; attempt < r.attempts && reply.finite; attempt++) {
        const double before = sim.get_time();
        const int first = evaluations;
        reply.stalled = false;
        const bool retry = sim.stark.run_one_step();
        // The first evaluation of an attempt is at its starting state; each later one follows a Newton step.
        reply.newton_steps += std::max(0, evaluations - first - 1);
        if (sim.get_time() > before) {
            reply.converged = reply.finite && reply.residual_n <= r.tolerance_n;
            break;
        }
        // Without contacts, hardening a contact penalty cannot fix an inverted trial.
        if (!retry || (reply.stalled && built.sweep.empty()) || attempt + 1 == r.attempts) {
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
    reply.slide_faces = std::move(slides.accepted);
    kata::write_reply(reply_stream, reply);
    return 0;
}
