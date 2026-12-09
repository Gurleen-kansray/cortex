// R-IEKF S6 stage bench: invariant camera update (issue #612, epic #444).
//
// Locks three invariants of the R-IEKF msckf_update stage:
//   (1) H matches finite differences of the world-frame retraction;
//   (2) the marginalized H annihilates the 4-DoF gauge (global yaw + 3 translations);
//   (3) P⁺ ⪯ P⁻: the update does not inflate the covariance.

#include <branes/tools/bench/s6_riekf_update_bench.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>

namespace {
namespace bn = branes::tools::bench;
using B = bn::S6RiekfUpdateBench;
}  // namespace

TEST_CASE("S6 R-IEKF: every built-in fixture passes all invariants", "[tools][bench][s6][riekf]") {
    for (const auto& nf : B::builtin_fixtures()) {
        const auto in = B::decode_input<double>(nf.fixture.input);
        const auto out = B::run<double>(in, bn::kShipped);
        const auto rs = B::invariants<double>(in, out, nf.fixture);
        for (const auto& res : rs) {
            INFO(nf.name << " / " << res.name << " = " << res.value);
            REQUIRE(res.pass);
        }
    }
}

TEST_CASE("S6 R-IEKF: H annihilates the 4-DoF gauge at the synthetic scene",
          "[tools][bench][s6][riekf][observability]") {
    const auto sc = B::make_scene();
    B::Input<double> in;
    in.clones = sc.clones;
    in.p_f = sc.feats[0];
    in.obs = B::track(sc.clones, sc.feats[0]);
    in.sigma = 0.01;
    const auto out = B::run<double>(in, bn::kShipped);
    REQUIRE(out.applied);
    const auto rs = B::invariants<double>(in, out, {});
    const auto it =
        std::find_if(rs.begin(), rs.end(), [](const auto& r) { return r.name == "jacobian.annihilates_gauge"; });
    REQUIRE(it != rs.end());
    INFO("gauge leak = " << it->value);
    REQUIRE(it->pass);
}

TEST_CASE("S6 R-IEKF: degenerate track (1 obs) is rejected -- clones unchanged", "[tools][bench][s6][riekf][reject]") {
    using B = branes::tools::bench::S6RiekfUpdateBench;
    B::Input<double> in;
    // 3 identity clones
    for (int c = 0; c < 3; ++c) {
        branes::sdk::msckf::InvariantClone<double> cl;
        cl.p = branes::math::lie::detail::Vec<double, 3>{{0.5 * c, 0.0, 0.0}};
        in.clones.push_back(cl);
    }
    in.p_f = branes::math::lie::detail::Vec<double, 3>{{0.0, 0.0, 3.0}};
    in.sigma = 0.01;
    // only 1 observation — invariant_update returns false immediately
    in.obs = {{0, 0, branes::math::lie::detail::Vec<double, 2>{{0.0, 0.0}}}};

    const auto clones_before = in.clones;
    const auto out = B::run<double>(in, branes::tools::bench::kShipped);

    REQUIRE_FALSE(out.applied);
    REQUIRE(out.clones_after.size() == clones_before.size());
    for (std::size_t i = 0; i < clones_before.size(); ++i) {
        const auto qb = clones_before[i].R.quaternion();
        const auto qa = out.clones_after[i].R.quaternion();
        for (int k = 0; k < 4; ++k)
            REQUIRE(qb[k] == qa[k]);
        for (int k = 0; k < 3; ++k)
            REQUIRE(clones_before[i].p[k] == out.clones_after[i].p[k]);
    }
}

TEST_CASE("S6 R-IEKF: every built-in fixture passes all invariants (float)", "[tools][bench][s6][riekf][float]") {
    for (const auto& nf : B::builtin_fixtures()) {
        const auto in = B::decode_input<float>(nf.fixture.input);
        const auto out = B::run<float>(in, bn::kShipped);
        const auto rs = B::invariants<float>(in, out, nf.fixture);
        for (const auto& res : rs) {
            INFO(nf.name << " / " << res.name << " = " << res.value);
            REQUIRE(res.pass);
        }
    }
}

namespace {
template <typename T>
void check_accepted_update_moves_poses() {
    using V3 = branes::math::lie::detail::Vec<T, 3>;
    using V2 = branes::math::lie::detail::Vec<T, 2>;
    B::Input<T> in;
    for (int c = 0; c < 3; ++c) {
        branes::sdk::msckf::InvariantClone<T> cl;
        cl.p = V3{{static_cast<T>(0.5 * c), T(0), T(0)}};
        in.clones.push_back(cl);
    }
    in.p_f = V3{{T(0), T(0), T(3)}};
    in.sigma = static_cast<T>(0.01);
    // Small nonzero residual on every observation.
    for (int c = 0; c < 3; ++c)
        in.obs.push_back(
            {static_cast<std::size_t>(c), 0, V2{{static_cast<T>(-0.5 * c / 3.0 + 0.02), static_cast<T>(0.02)}}});

    const auto before = in.clones;
    const auto out = B::run<T>(in, branes::tools::bench::kShipped);

    REQUIRE(out.applied);
    REQUIRE(out.clones_after.size() == before.size());
    double moved = 0.0;
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto qb = before[i].R.quaternion();
        const auto qa = out.clones_after[i].R.quaternion();
        for (int k = 0; k < 4; ++k) {
            REQUIRE(std::isfinite(static_cast<double>(qa[k])));
            moved = std::max(moved, std::abs(static_cast<double>(qa[k] - qb[k])));
        }
        for (int k = 0; k < 3; ++k) {
            REQUIRE(std::isfinite(static_cast<double>(out.clones_after[i].p[k])));
            moved = std::max(moved, std::abs(static_cast<double>(out.clones_after[i].p[k] - before[i].p[k])));
        }
    }
    INFO("max pose change = " << moved);
    REQUIRE(moved > 0.0);
}
}  // namespace

TEST_CASE("S6 R-IEKF: accepted update corrects clone poses (double)", "[tools][bench][s6][riekf][retraction]") {
    check_accepted_update_moves_poses<double>();
}

TEST_CASE("S6 R-IEKF: accepted update corrects clone poses (float)", "[tools][bench][s6][riekf][retraction][float]") {
    check_accepted_update_moves_poses<float>();
}

TEST_CASE("S6 R-IEKF: update reduces reprojection residual of a perturbed clone",
          "[tools][bench][s6][riekf][retraction]") {
    namespace ms2 = branes::sdk::msckf;
    const auto sc = B::make_scene();
    const auto pf = sc.feats[0];

    B::Input<double> in;
    in.clones = sc.clones;
    in.p_f = pf;
    in.sigma = 0.01;
    in.obs = B::track(sc.clones, pf);  // exact observations from the true poses
    in.clones[1].p[1] += 0.05;         // perturb one clone; a feature shift cannot absorb this

    auto res_norm = [&](const auto& cl) {
        const auto M = ms2::build_invariant_measurement<double>(cl, in.obs, pf);
        REQUIRE(M.ok);
        double s = 0.0;
        for (const double v : M.r)
            s += v * v;
        return s;
    };
    const double before = res_norm(in.clones);
    const auto out = B::run<double>(in, bn::kShipped);
    REQUIRE(out.applied);
    const double after = res_norm(out.clones_after);
    INFO("residual^2 before = " << before << ", after = " << after);
    REQUIRE(after < before);
}

TEST_CASE("S6 R-IEKF: Jacobian FD check tolerates large observation offsets", "[tools][bench][s6][riekf][fd]") {
    const auto sc = B::make_scene();
    B::Input<double> in;
    in.clones = sc.clones;
    in.p_f = sc.feats[0];
    in.sigma = 0.01;
    in.obs = B::track(sc.clones, sc.feats[0]);
    for (auto& o : in.obs)
        o.xy[0] += 10.0;  // large residual magnitude stresses cancellation in r+ - r-

    const auto out = B::run<double>(in, bn::kShipped);
    REQUIRE(out.applied);
    const auto rs = B::invariants<double>(in, out, B::known_answer());
    bool found = false;
    for (const auto& res : rs) {
        if (res.name == "jacobian.matches_finite_diff") {
            found = true;
            INFO("excess = " << res.value);
            REQUIRE(res.pass);
        }
    }
    REQUIRE(found);
}
