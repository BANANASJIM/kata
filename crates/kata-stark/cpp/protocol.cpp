#include "protocol.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace kata {
namespace {
template <typename T> T take(std::FILE* in) {
    T value;
    if (std::fread(&value, sizeof(T), 1, in) != 1) {
        throw std::runtime_error("truncated request");
    }
    return value;
}

uint32_t count(std::FILE* in) { return take<uint32_t>(in); }

std::vector<Eigen::Vector3d> points(std::FILE* in, uint32_t n) {
    std::vector<Eigen::Vector3d> out(n);
    for (auto& p : out) {
        for (int k = 0; k < 3; k++) {
            p[k] = take<double>(in);
        }
    }
    return out;
}

std::vector<int> ints(std::FILE* in) {
    std::vector<int> out(count(in));
    for (auto& i : out) {
        i = (int)take<uint32_t>(in);
    }
    return out;
}

template <std::size_t N> std::vector<std::array<int, N>> cells(std::FILE* in) {
    std::vector<std::array<int, N>> out(count(in));
    for (auto& c : out) {
        for (auto& i : c) {
            i = (int)take<uint32_t>(in);
        }
    }
    return out;
}

std::vector<double> floats(std::FILE* in, std::size_t n) {
    std::vector<double> out(n);
    for (auto& v : out) {
        v = take<double>(in);
    }
    return out;
}

std::string text(std::FILE* in) {
    std::string out(count(in), '\0');
    if (!out.empty() && std::fread(out.data(), 1, out.size(), in) != out.size()) {
        throw std::runtime_error("truncated request");
    }
    return out;
}

Body body(std::FILE* in) {
    Body b;
    b.kind = (Kind)take<uint8_t>(in);
    const uint32_t n = count(in);
    b.rest = points(in, n);
    b.start = points(in, n);
    b.target = points(in, n);
    b.triangles = cells<3>(in);
    b.surface_points = (int)count(in);
    b.thickness = take<double>(in);
    b.volume_density = take<double>(in);
    b.surface_density = take<double>(in);
    b.solid_mu = take<double>(in);
    b.solid_kappa = take<double>(in);
    b.membrane_mu = take<double>(in);
    b.membrane_kappa = take<double>(in);
    b.bending = take<double>(in);
    b.bending_scale = floats(in, count(in));
    b.tets = cells<4>(in);
    b.shape = floats(in, 9 * b.tets.size());
    b.volume = floats(in, b.tets.size());
    b.cell_moduli.resize(count(in));
    for (auto& [mu, kappa] : b.cell_moduli) {
        mu = take<double>(in);
        kappa = take<double>(in);
    }
    b.pin_groups.resize(count(in));
    for (auto& g : b.pin_groups) {
        g.points = ints(in);
        g.targets = points(in, count(in));
        g.stiffness = take<double>(in);
        g.tolerance = take<double>(in);
    }
    b.guide = take<double>(in);
    b.proximal = take<double>(in);
    b.loads.resize(count(in));
    for (auto& [i, f] : b.loads) {
        i = (int)take<uint32_t>(in);
        f = points(in, 1)[0];
    }
    b.tri_rest.resize(count(in));
    for (auto& t : b.tri_rest) {
        for (auto& v : t.dm_inv) {
            v = take<double>(in);
        }
        t.area = take<double>(in);
    }
    b.segments.resize(count(in));
    for (auto& s : b.segments) {
        s.a = (int)count(in);
        s.b = (int)count(in);
        s.rest_m = take<double>(in);
        s.stiffness_n_m = take<double>(in);
        s.tension_only = take<uint8_t>(in);
    }
    b.hinges.resize(count(in));
    for (auto& h : b.hinges) {
        for (auto& i : h.verts) {
            i = (int)count(in);
        }
        h.rest_angle = take<double>(in);
        h.edge_over_height = take<double>(in);
        h.stiffness = take<double>(in);
    }
    return b;
}

template <typename T> void put(std::FILE* out, T value) { std::fwrite(&value, sizeof(T), 1, out); }
} // namespace

Request read_request(std::FILE* in) {
    if (take<uint32_t>(in) != MAGIC || take<uint32_t>(in) != VERSION) {
        throw std::runtime_error("expected kata-stark request version " + std::to_string(VERSION));
    }
    Request r;
    r.tolerance_n = take<double>(in);
    r.iterations = (int)count(in);
    r.threads = (int)count(in);
    r.attempts = (int)count(in);
    r.halvings = (int)count(in);
    r.sweep_reach = take<double>(in);
    r.gravity = points(in, 1)[0];
    r.contact.min_stiffness = take<double>(in);
    r.contact.max_stiffness = take<double>(in);
    r.contact.friction_stick_slide_threshold = take<double>(in);
    r.contact.triangle_point_enabled = take<uint8_t>(in) != 0;
    r.contact.edge_edge_enabled = take<uint8_t>(in) != 0;
    r.codegen_directory = text(in);
    r.output_directory = text(in);
    r.bodies.resize(count(in));
    for (auto& b : r.bodies) {
        b = body(in);
    }
    r.surfaces.resize(count(in));
    for (auto& [index, faces] : r.surfaces) {
        index = (int)count(in);
        faces = cells<3>(in);
    }
    r.pairs = cells<2>(in);
    r.pair_friction = floats(in, count(in));
    r.attachments.resize(count(in));
    for (auto& a : r.attachments) {
        a.body_a = (int)count(in);
        a.body_b = (int)count(in);
        a.kind = (AttachmentKind)take<uint8_t>(in);
        if (a.kind == AttachmentKind::Slide) {
            a.gaps_m = floats(in, count(in));
            a.transition_m = take<double>(in);
        }
        a.points_a = ints(in);
        a.targets_b = ints(in);
        a.bary_b = floats(in, count(in));
        a.stiffness = take<double>(in);
        a.tolerance = take<double>(in);
    }
    r.links.resize(count(in));
    for (auto& l : r.links) {
        l.body_a = (int)count(in);
        l.node_a = (int)count(in);
        l.body_b = (int)count(in);
        l.node_b = (int)count(in);
        l.rest_m = take<double>(in);
        l.stiffness_n_m = take<double>(in);
        l.tension_only = take<uint8_t>(in);
    }
    return r;
}

void write_reply(std::FILE* out, const Reply& reply) {
    put<uint32_t>(out, MAGIC);
    const std::string commit = KATA_STARK_COMMIT;
    put<uint32_t>(out, (uint32_t)commit.size());
    std::fwrite(commit.data(), 1, commit.size(), out);
    put<uint8_t>(out, reply.converged ? 1 : 0);
    put<uint8_t>(out, reply.finite ? 1 : 0);
    put<uint8_t>(out, reply.stalled ? 1 : 0);
    put<uint32_t>(out, (uint32_t)reply.newton_steps);
    put<uint32_t>(out, (uint32_t)reply.retries);
    put<double>(out, reply.residual_n);
    put<double>(out, reply.seconds);
    put<uint32_t>(out, (uint32_t)reply.positions.size());
    for (const auto& body : reply.positions) {
        put<uint32_t>(out, (uint32_t)body.size());
        for (const auto& p : body) {
            for (int k = 0; k < 3; k++) {
                put<double>(out, p[k]);
            }
        }
    }
    for (int f : reply.slide_faces)
        put<uint32_t>(out, f);
    std::fflush(out);
}
} // namespace kata
