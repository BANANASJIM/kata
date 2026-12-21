// Thin C interface to Dem Bones (Smooth Skinning Decomposition with Rigid Bones) for Kata.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <utility>
#include <vector>

#include <DemBones/DemBones.h>
#include <DemBones/MatBlocks.h>

namespace {

void copy_error(const char* text, char* error, size_t length) {
    if (length == 0 || error == nullptr) {
        return;
    }
    std::strncpy(error, text, length - 1);
    error[length - 1] = '\0';
}

} // namespace

struct KataDemBonesParams {
    int32_t iterations;
    int32_t transform_iterations;
    int32_t weight_iterations;
    int32_t nnz;
    int32_t fit_weights;
    double weights_smooth;
    double weights_smooth_step;
    double trans_affine;
    double trans_affine_norm;
};

struct KataDemBonesInput {
    size_t n_vertices;
    size_t n_bones;
    size_t n_frames;
    size_t n_triangles;
    const double* rest_positions;
    const uint32_t* triangles;
    const double* frame_positions;
    const double* init_matrices;
    const int32_t* lock_m;
    const double* lock_w;
    size_t n_weight_entries;
    const uint32_t* weight_vertices;
    const uint32_t* weight_bones;
    const double* weight_values;
};

struct KataDemBonesOutput {
    double* out_matrices;
    size_t weight_stride;
    uint32_t* out_weight_bones;
    double* out_weight_values;
    double initial_rmse;
    double final_rmse;
};

extern "C" {

int32_t kata_dembones_solve(const KataDemBonesInput* in, const KataDemBonesParams* params, KataDemBonesOutput* out,
                            char* error, size_t error_length) {
    if (in == nullptr || params == nullptr || out == nullptr) {
        copy_error("null pointer passed to kata_dembones_solve", error, error_length);
        return 1;
    }
    try {
        Dem::DemBones<double, double> model;
        model.nV = static_cast<int>(in->n_vertices);
        model.nB = static_cast<int>(in->n_bones);
        model.nS = 1;
        model.nF = static_cast<int>(in->n_frames);
        model.fStart.resize(2);
        model.fStart(0) = 0;
        model.fStart(1) = model.nF;
        model.subjectID = Eigen::VectorXi::Zero(model.nF);

        model.u.resize(3, model.nV);
        for (int i = 0; i < model.nV; ++i) {
            const double* p = in->rest_positions + static_cast<size_t>(i) * 3;
            model.u.vec3(0, i) = Eigen::Vector3d(p[0], p[1], p[2]);
        }

        model.fv.resize(in->n_triangles);
        for (size_t f = 0; f < in->n_triangles; ++f) {
            const uint32_t* tri = in->triangles + f * 3;
            model.fv[f] = {static_cast<int>(tri[0]), static_cast<int>(tri[1]), static_cast<int>(tri[2])};
        }

        model.v.resize(3 * model.nF, model.nV);
        for (int k = 0; k < model.nF; ++k) {
            for (int i = 0; i < model.nV; ++i) {
                const double* p =
                    in->frame_positions + (static_cast<size_t>(k) * in->n_vertices + static_cast<size_t>(i)) * 3;
                model.v.vec3(k, i) = Eigen::Vector3d(p[0], p[1], p[2]);
            }
        }

        model.m.resize(4 * model.nF, 4 * model.nB);
        for (int k = 0; k < model.nF; ++k) {
            for (int j = 0; j < model.nB; ++j) {
                const double* src =
                    in->init_matrices + (static_cast<size_t>(k) * in->n_bones + static_cast<size_t>(j)) * 16;
                auto blk = model.m.blk4(k, j);
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        blk(r, c) = src[r * 4 + c];
                    }
                }
            }
        }

        model.lockM.resize(model.nB);
        for (int j = 0; j < model.nB; ++j) {
            model.lockM(j) = in->lock_m[j] != 0 ? 1 : 0;
        }

        model.lockW.resize(model.nV);
        for (int i = 0; i < model.nV; ++i) {
            model.lockW(i) = in->lock_w[i];
        }

        std::vector<Eigen::Triplet<double>> triplets;
        triplets.reserve(in->n_weight_entries);
        for (size_t t = 0; t < in->n_weight_entries; ++t) {
            triplets.emplace_back(static_cast<int>(in->weight_bones[t]), static_cast<int>(in->weight_vertices[t]),
                                  in->weight_values[t]);
        }
        model.w.resize(model.nB, model.nV);
        model.w.setFromTriplets(triplets.begin(), triplets.end());

        model.nIters = params->iterations;
        model.nTransIters = params->transform_iterations;
        model.nWeightsIters = params->fit_weights != 0 ? params->weight_iterations : 0;
        model.nnz = std::min(params->nnz, model.nB);
        model.weightsSmooth = params->weights_smooth;
        model.weightsSmoothStep = params->weights_smooth_step;
        model.transAffine = params->trans_affine;
        model.transAffineNorm = params->trans_affine_norm;

        out->initial_rmse = model.rmse();
        if (params->iterations > 0) {
            model.compute();
        }
        out->final_rmse = model.rmse();

        for (int k = 0; k < model.nF; ++k) {
            for (int j = 0; j < model.nB; ++j) {
                double* dst = out->out_matrices + (static_cast<size_t>(k) * in->n_bones + static_cast<size_t>(j)) * 16;
                auto blk = model.m.blk4(k, j);
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        dst[r * 4 + c] = blk(r, c);
                    }
                }
            }
        }

        std::vector<std::pair<uint32_t, double>> row;
        const size_t stride = out->weight_stride;
        for (int i = 0; i < model.nV; ++i) {
            row.clear();
            for (Eigen::SparseMatrix<double>::InnerIterator it(model.w, i); it; ++it) {
                if (it.value() > 0.0) {
                    row.emplace_back(static_cast<uint32_t>(it.row()), it.value());
                }
            }
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                if (a.second != b.second) {
                    return a.second > b.second;
                }
                return a.first < b.first;
            });
            const size_t count = std::min(row.size(), stride);
            double sum = 0.0;
            for (size_t s = 0; s < count; ++s) {
                sum += row[s].second;
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) {
                copy_error("skinning solver produced a vertex with zero total skin weight", error, error_length);
                return 1;
            }
            uint32_t* dst_bones = out->out_weight_bones + static_cast<size_t>(i) * stride;
            double* dst_vals = out->out_weight_values + static_cast<size_t>(i) * stride;
            for (size_t s = 0; s < count; ++s) {
                dst_bones[s] = row[s].first;
                dst_vals[s] = row[s].second / sum;
            }
            for (size_t s = count; s < stride; ++s) {
                dst_bones[s] = 0;
                dst_vals[s] = 0.0;
            }
        }
        return 0;
    } catch (const std::exception& problem) {
        copy_error(problem.what(), error, error_length);
        return 1;
    } catch (...) {
        copy_error("unknown error in skinning solver", error, error_length);
        return 1;
    }
}

} // extern "C"
