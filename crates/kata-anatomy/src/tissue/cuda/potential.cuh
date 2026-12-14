#pragma once
#include "elements.cuh"
#include <optional>

struct Potential {
    Index n = read_one<Index>(), samples = read_one<Index>();
    double barrier = read_one<double>();
    Material material = read_one<Material>();
    Basis basis{2 * samples};
    Buffer<V> rest{read_array<V>(n)}, force{read_array<V>(n)};
    Buffer<double> scale{read_array<double>(n)};
    Buffer<Tet> cells;
    Buffer<Interface> interfaces;
    Buffer<Wedge> wedges;
    Buffer<Face> faces;
    Buffer<Spring> springs, contacts;
    Buffer<Hinge> hinges;
    Buffer<double> energies;
    Buffer<V> node_flux, skin_flux;
    std::optional<Gather> nodes, surfaces;

    template <class T> void elements(Buffer<T> &dev, std::vector<Index> &keys, Index shift) {
        auto input = read_array<T>(read_one<Index>());
        for (auto &t : input) {
            for (auto i : t.ids)
                keys.push_back(i + shift);
            if constexpr (std::is_same_v<T, Face>)
                for (auto i : t.ids)
                    keys.push_back(i + samples);
        }
        dev = input;
    }

    Potential() {
        std::vector<Index> keys;
        elements(cells, keys, 0);
        elements(interfaces, keys, 0);
        elements(wedges, keys, 0);
        thrust::host_vector<Weight> weights = basis.weights;
        for (auto w : weights)
            keys.push_back(w.i);
        nodes.emplace(n, keys);
        node_flux.resize(keys.size());
        keys.clear();
        elements(faces, keys, 0);
        elements(springs, keys, samples);
        elements(contacts, keys, samples);
        elements(hinges, keys, samples);
        surfaces.emplace(samples * 2, keys);
        skin_flux.resize(keys.size());
        energies.resize(n + cells.size() + interfaces.size() + wedges.size() + faces.size() + springs.size() +
                        contacts.size() + hinges.size());
    }

    template <class T> void interface_energy(Buffer<T> &elements, V *x, V *&flux, double *&e) {
        auto p = ptr(elements);
        constexpr auto stride = std::extent_v<decltype(T::ids)>;
        each(elements.size(), [=] __device__(Index i) { e[i] = p[i].energy(x, flux + stride * i); });
        flux += elements.size() * stride;
        e += elements.size();
    }

    double operator()(V *x, V *g, V *from, bool reactions = false) {
        basis.sample(x);
        auto t = ptr(cells);
        auto ng = ptr(node_flux);
        auto e = ptr(energies);
        double b = barrier;
        each(cells.size(), [=] __device__(Index i) { e[i] = t[i].energy(x, from, ng + 4 * i, b); });
        auto y = ptr(basis.samples), skin = y + samples, sg = ptr(skin_flux);
        auto f = ptr(faces);
        auto m = material;
        e += cells.size();
        auto adjoint = ng + 4 * cells.size();
        interface_energy(interfaces, x, adjoint, e);
        interface_energy(wedges, x, adjoint, e);
        each(faces.size(), [=] __device__(Index i) { e[i] = f[i].energy(y, skin, sg + 6 * i, m); });

        e += faces.size();
        sg += faces.size() * 6;
        for (auto *set : {&springs, &contacts}) {
            auto edge = ptr(*set);
            bool unilateral = set == &contacts;
            each(set->size(), [=] __device__(Index i) { e[i] = edge[i].energy(skin, sg + 2 * i, unilateral); });
            e += set->size();
            sg += set->size() * 2;
        }
        auto h = ptr(hinges);

        each(hinges.size(), [=] __device__(Index i) { e[i] = h[i].energy(skin, sg + 4 * i); });
        surfaces->collect(ptr(skin_flux), ptr(basis.grad));
        basis.transpose(adjoint);
        nodes->collect(ng, g);
        auto load = ptr(force), initial = ptr(rest);
        auto pre = ptr(scale);
        e += hinges.size();
        each(n, [=] __device__(Index i) {
            e[i] = (initial[i] - x[i]).dot(load[i]);
            g[i] = reactions || pre[i] > 0 ? g[i] - load[i] : V{};
            if (!isfinite(g[i].square()))
                e[i] = HUGE_VAL;
        });
        return thrust::reduce(energies.begin(), energies.end(), 0.);
    }
};
