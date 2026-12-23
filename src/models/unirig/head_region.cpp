// UniRig, rigid head region (see head_region.hpp). Written with AI assistance (Claude Code), 2026-12-23.
#include "src/models/unirig/head_region.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace gufo::unirig {
namespace {

constexpr int kUp = 2;   // Blender frame

struct Edge {
    std::int32_t a, b;   // a < b
    double dual;         // length of the dual curve crossing the edge
    double length;
};

struct Graph {
    std::vector<Edge> edges;
    std::vector<std::int32_t> start;   // CSR over vertices
    std::vector<std::int32_t> nbr;     // neighbour vertex
    std::vector<std::int32_t> eid;     // edge of that neighbour
};

double dist(const Vec3& p, const Vec3& q) {
    const double x = double(p[0]) - q[0], y = double(p[1]) - q[1], z = double(p[2]) - q[2];
    return std::sqrt(x * x + y * y + z * z);
}

// Unique undirected edges with the summed dual length of their faces; faces with an index out of range or a
// repeated vertex are skipped.
Graph build_graph(const std::vector<Vec3>& v, const std::vector<Face>& f) {
    const std::int32_t V = static_cast<std::int32_t>(v.size());
    struct Half {
        std::uint64_t key;
        double dual;
    };
    std::vector<Half> half;
    half.reserve(f.size() * 3);
    for (const Face& t : f) {
        if (t[0] < 0 || t[1] < 0 || t[2] < 0 || t[0] >= V || t[1] >= V || t[2] >= V) continue;
        if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) continue;
        double c[3];
        for (int k = 0; k < 3; ++k) c[k] = (double(v[t[0]][k]) + v[t[1]][k] + v[t[2]][k]) / 3;
        for (int e = 0; e < 3; ++e) {
            const std::int32_t i = t[e], j = t[(e + 1) % 3];
            double d = 0;
            for (int k = 0; k < 3; ++k) {
                const double m = (double(v[i][k]) + v[j][k]) / 2 - c[k];
                d += m * m;
            }
            const std::uint64_t lo = static_cast<std::uint64_t>(std::min(i, j)), hi = static_cast<std::uint64_t>(std::max(i, j));
            half.push_back({(lo << 32) | hi, std::sqrt(d)});
        }
    }
    std::sort(half.begin(), half.end(), [](const Half& x, const Half& y) { return x.key < y.key; });
    Graph g;
    for (std::size_t i = 0; i < half.size();) {
        std::size_t j = i;
        double d = 0;
        for (; j < half.size() && half[j].key == half[i].key; ++j) d += half[j].dual;
        Edge e;
        e.a = static_cast<std::int32_t>(half[i].key >> 32);
        e.b = static_cast<std::int32_t>(half[i].key & 0xffffffffu);
        e.dual = d;
        e.length = dist(v[e.a], v[e.b]);
        g.edges.push_back(e);
        i = j;
    }
    g.start.assign(static_cast<std::size_t>(V) + 1, 0);
    for (const Edge& e : g.edges) {
        ++g.start[e.a + 1];
        ++g.start[e.b + 1];
    }
    for (std::int32_t i = 0; i < V; ++i) g.start[i + 1] += g.start[i];
    g.nbr.resize(g.edges.size() * 2);
    g.eid.resize(g.edges.size() * 2);
    std::vector<std::int32_t> fill(g.start.begin(), g.start.end() - 1);
    for (std::size_t k = 0; k < g.edges.size(); ++k) {
        const Edge& e = g.edges[k];
        g.nbr[fill[e.a]] = e.b;
        g.eid[fill[e.a]++] = static_cast<std::int32_t>(k);
        g.nbr[fill[e.b]] = e.a;
        g.eid[fill[e.b]++] = static_cast<std::int32_t>(k);
    }
    return g;
}

// x <- (x + mean of the neighbours) / 2, `steps` times (vertices without neighbours keep their value)
void umbrella(const Graph& g, int steps, std::vector<double>* x) {
    const std::size_t V = x->size();
    std::vector<double> y(V);
    for (int s = 0; s < steps; ++s) {
        for (std::size_t i = 0; i < V; ++i) {
            const std::int32_t a = g.start[i], b = g.start[i + 1];
            if (a == b) {
                y[i] = (*x)[i];
                continue;
            }
            double sum = 0;
            for (std::int32_t k = a; k < b; ++k) sum += (*x)[g.nbr[k]];
            y[i] = 0.5 * (*x)[i] + 0.5 * sum / (b - a);
        }
        x->swap(y);
    }
}

// Per vertex: (mean of the neighbours - vertex) . normal / mean edge length; > 0 = concave.
std::vector<double> concavity(const std::vector<Vec3>& v, const std::vector<Face>& f, const Graph& g, double mean_edge,
                              int smooth) {
    const std::size_t V = v.size();
    std::vector<std::array<double, 3>> n(V, {0, 0, 0});
    for (const Face& t : f) {
        if (t[0] < 0 || t[1] < 0 || t[2] < 0 || static_cast<std::size_t>(t[0]) >= V || static_cast<std::size_t>(t[1]) >= V ||
            static_cast<std::size_t>(t[2]) >= V)
            continue;
        double a[3], b[3];
        for (int k = 0; k < 3; ++k) {
            a[k] = double(v[t[1]][k]) - v[t[0]][k];
            b[k] = double(v[t[2]][k]) - v[t[0]][k];
        }
        const double c[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};   // area weighted
        for (int e = 0; e < 3; ++e)
            for (int k = 0; k < 3; ++k) n[t[e]][k] += c[k];
    }
    std::vector<double> c(V, 0.0);
    for (std::size_t i = 0; i < V; ++i) {
        const std::int32_t a = g.start[i], b = g.start[i + 1];
        const double len = std::sqrt(n[i][0] * n[i][0] + n[i][1] * n[i][1] + n[i][2] * n[i][2]);
        if (a == b || len <= 0) continue;
        double m[3] = {0, 0, 0};
        for (std::int32_t k = a; k < b; ++k)
            for (int d = 0; d < 3; ++d) m[d] += v[g.nbr[k]][d];
        double dot = 0;
        for (int d = 0; d < 3; ++d) dot += (m[d] / (b - a) - v[i][d]) * n[i][d] / len;
        c[i] = dot / mean_edge;
    }
    umbrella(g, smooth, &c);
    return c;
}

double border_length(const Graph& g, const std::vector<char>& mark) {
    double sum = 0;
    for (const Edge& e : g.edges)
        if ((mark[e.a] != 0) != (mark[e.b] != 0)) sum += e.dual;
    return sum;
}

std::vector<char> head_subtree(const std::vector<int>& parents, int head) {
    const int J = static_cast<int>(parents.size());
    std::vector<char> sub(J, 0);
    for (int j = 0; j < J; ++j) {
        int steps = 0;
        for (int p = j; p >= 0 && steps <= J; p = parents[p], ++steps)
            if (p == head) {
                sub[j] = 1;
                break;
            }
    }
    return sub;
}

}  // namespace

int find_head(const Skeleton& sk) {
    const int J = static_cast<int>(sk.joints.size());
    for (int j = 0; j < J; ++j)
        if (sk.names[j] == "J_Bip_C_Head") return j;
    std::vector<int> nchild(J, 0);
    for (int j = 0; j < J; ++j)
        if (sk.parents[j] >= 0) ++nchild[sk.parents[j]];
    int best = -1;
    for (int j = 0; j < J; ++j) {
        if (nchild[j] != 0 || sk.parents[j] < 0 || nchild[sk.parents[j]] != 1) continue;
        int depth = 0;
        for (int p = j; p >= 0; p = sk.parents[p]) ++depth;
        if (depth < 3) continue;
        if (best < 0 || sk.joints[j][2] > sk.joints[best][2]) best = j;
    }
    if (best < 0) return -1;
    for (int j = 0; j < J; ++j)
        if (j != best && sk.joints[j][2] >= sk.joints[best][2]) return -1;
    return best;
}

HeadJointCheck check_head_joint(const Skeleton& sk, const std::vector<Vec3>& verts) {
    HeadJointCheck c;
    const int J = static_cast<int>(sk.joints.size());
    for (int j = 0; j < J; ++j)
        if (sk.names[j] == "J_Bip_C_Head") c.head = j;
    if (c.head < 0 || verts.empty()) {
        c.head = -1;
        return c;
    }
    const int neck = sk.parents[c.head];
    if (neck < 0 || neck >= J) {
        c.head = -1;
        return c;
    }
    double crown = verts[0][kUp];
    for (const Vec3& v : verts) crown = std::max(crown, double(v[kUp]));
    const double zh = sk.joints[c.head][kUp], zn = sk.joints[neck][kUp];
    if (!(zh > zn) || !(crown > zn)) {
        c.plausible = false;
        c.position = zh > zn ? 1.0 : 0.0;
        c.warning = "head joint implausible: it does not lie above the neck joint and below the top of the mesh";
        return c;
    }
    c.position = (zh - zn) / (crown - zn);
    if (c.position > kHeadJointMaxPosition) {
        c.plausible = false;
        c.warning = "head joint implausibly high: " + std::to_string(static_cast<int>(c.position * 100 + 0.5)) +
                    " % of the way from the neck joint to the crown (expected below " +
                    std::to_string(static_cast<int>(kHeadJointMaxPosition * 100 + 0.5)) +
                    " %); the head would turn about a point inside the skull. gufo.fix_head_joint moves it down";
    }
    return c;
}

bool fix_head_joint(Skeleton* sk, const std::vector<Vec3>& verts, HeadJointCheck* check) {
    if (check == nullptr || check->head < 0 || check->plausible || check->fixed) return false;
    const int head = check->head, neck = sk->parents[head];
    if (!(check->position > kHeadJointMaxPosition) || !(check->position <= 1e6) || neck < 0) return false;
    if (!(sk->joints[head][kUp] > sk->joints[neck][kUp])) return false;
    (void)verts;
    const double s = kHeadJointFixPosition / check->position;   // along neck -> head
    const std::array<float, 3> old = sk->joints[head];
    for (int a = 0; a < 3; ++a)
        sk->joints[head][a] = static_cast<float>(sk->joints[neck][a] + s * (double(old[a]) - sk->joints[neck][a]));
    if (sk->tails.size() == sk->joints.size()) {
        sk->tails[neck] = sk->joints[head];
        sk->tails[head] = old;
    }
    check->fixed = true;
    check->warning = "head joint was implausibly high (" + std::to_string(static_cast<int>(check->position * 100 + 0.5)) +
                     " % of the way from the neck joint to the crown) and was moved down to " +
                     std::to_string(static_cast<int>(kHeadJointFixPosition * 100 + 0.5)) + " % (gufo.fix_head_joint)";
    return true;
}

std::vector<StrayBone> check_stray_bones(const Skeleton& sk, const std::vector<Vec3>& verts, const std::vector<Vec3>& joints,
                                         bool fix, std::vector<float>* rs) {
    std::vector<StrayBone> found;
    const int J = static_cast<int>(sk.joints.size());
    const std::size_t V = verts.size();
    if (J == 0 || static_cast<int>(joints.size()) != J || rs == nullptr || rs->size() != V * static_cast<std::size_t>(J)) return found;
    std::vector<char> named(J, 0), trunk(J, 0);
    int head = -1, free_bones = 0;
    for (int j = 0; j < J; ++j) {
        named[j] = sk.names[j].rfind("J_Bip_", 0) == 0;
        free_bones += named[j] ? 0 : 1;
        if (sk.names[j] == "J_Bip_C_Head") head = j;
    }
    if (head < 0 || free_bones == 0) return found;
    for (int p = head, steps = 0; p >= 0 && steps <= J; p = sk.parents[p], ++steps) trunk[p] = 1;
    // named ancestor of every free bone (-1: none)
    std::vector<int> anchor(J, -1);
    for (int j = 0; j < J; ++j) {
        if (named[j]) continue;
        int p = sk.parents[j];
        for (int steps = 0; p >= 0 && !named[p] && steps <= J; ++steps) p = sk.parents[p];
        anchor[j] = p;
    }
    // centre of the vertices each free bone is strongest on
    std::vector<std::size_t> count(J, 0);
    std::vector<std::array<double, 3>> centre(J, {0, 0, 0});
    for (std::size_t v = 0; v < V; ++v) {
        const float* row = rs->data() + v * J;
        const int top = static_cast<int>(std::max_element(row, row + J) - row);
        if (named[top] || !(row[top] > 0)) continue;
        ++count[top];
        for (int a = 0; a < 3; ++a) centre[top][a] += verts[v][a];
    }
    auto to_joint = [&](const std::array<double, 3>& c, int j) {
        const double x = c[0] - joints[j][0], y = c[1] - joints[j][1], z = c[2] - joints[j][2];
        return std::sqrt(x * x + y * y + z * z);
    };
    std::vector<char> stray(J, 0);
    for (int b = 0; b < J; ++b) {
        if (named[b] || anchor[b] < 0 || trunk[anchor[b]] || count[b] < kStrayMinVertices) continue;
        std::array<double, 3> c = centre[b];
        for (double& x : c) x /= static_cast<double>(count[b]);
        StrayBone s;
        s.bone = b;
        s.anchor = anchor[b];
        s.vertices = count[b];
        s.distance = to_joint(c, s.anchor);
        s.nearest_distance = s.distance;
        s.nearest = s.anchor;
        for (int j = 0; j < J; ++j)
            if (named[j] && to_joint(c, j) < s.nearest_distance) {
                s.nearest_distance = to_joint(c, j);
                s.nearest = j;
            }
        if (!(s.distance > kStrayMinDistance) || !(s.distance > kStrayRatio * s.nearest_distance)) continue;
        char buf[96];
        std::snprintf(buf, sizeof buf, "%.2f away from it (nearest named joint %s at %.2f)", s.distance,
                      sk.names[s.nearest].c_str(), s.nearest_distance);
        s.warning = "free bone " + sk.names[b] + " hangs on " + sk.names[s.anchor] + " but is the strongest bone of " +
                    std::to_string(s.vertices) + " vertices " + buf;
        s.fixed = fix;
        s.warning += fix ? "; its weight was given to the other bones (gufo.fix_stray_bones)"
                         : "; moving that joint drags them. gufo.fix_stray_bones gives its weight to the other bones";
        stray[b] = 1;
        found.push_back(std::move(s));
    }
    if (!fix || found.empty()) return found;
    for (std::size_t v = 0; v < V; ++v) {
        float* row = rs->data() + v * J;
        double gone = 0, rest = 0;
        for (int j = 0; j < J; ++j) (stray[j] ? gone : rest) += row[j];
        if (!(gone > 0)) continue;
        if (rest > 1e-9) {
            const double f = (gone + rest) / rest;
            for (int j = 0; j < J; ++j) row[j] = stray[j] ? 0.f : static_cast<float>(row[j] * f);
        } else {
            int best = -1;
            double bd = 0;
            const std::array<double, 3> p = {verts[v][0], verts[v][1], verts[v][2]};
            for (int j = 0; j < J; ++j)
                if (named[j] && (best < 0 || to_joint(p, j) < bd)) {
                    bd = to_joint(p, j);
                    best = j;
                }
            std::fill(row, row + J, 0.f);
            row[best] = static_cast<float>(gone);
        }
    }
    return found;
}

double border_length(const std::vector<Vec3>& verts, const std::vector<Face>& faces, const std::vector<char>& mark) {
    if (mark.size() != verts.size()) return 0;
    return border_length(build_graph(verts, faces), mark);
}

std::size_t rigid_head_height(const std::vector<int>& parents, const std::vector<Vec3>& verts,
                              const std::vector<Vec3>& joints, int head, std::vector<float>* rs,
                              std::vector<char>* is_head) {
    const int J = static_cast<int>(parents.size());
    if (is_head) is_head->assign(verts.size(), 0);
    if (head < 0 || head >= J || parents[head] < 0) return 0;
    std::vector<char> chain(J, 0);
    for (int p = head; p >= 0; p = parents[p]) chain[p] = 1;
    const int neck = parents[head];
    const float zh = joints[head][kUp], zn = joints[neck][kUp];
    std::size_t n = 0;
    for (std::size_t v = 0; v < verts.size(); ++v) {
        float* row = rs->data() + v * J;
        const int top = static_cast<int>(std::max_element(row, row + J) - row);
        const float z = verts[v][kUp];
        if (!((chain[top] && z >= zh) || (top == head && z >= zn))) continue;
        std::fill(row, row + J, 0.f);
        row[head] = 1.f;
        if (is_head) (*is_head)[v] = 1;
        ++n;
    }
    return n;
}

bool connected_head_share(const std::vector<Vec3>& verts, const std::vector<Face>& faces, const std::vector<float>& rs,
                          const std::vector<int>& parents, const std::vector<Vec3>& joints, int head,
                          const HeadRegionOptions& o, std::vector<float>* share, HeadRegionStats* stats,
                          std::string* reason, const std::vector<char>* torso_joint, const Vec3* front) {
    auto fail = [&](const std::string& why) {
        if (reason) *reason = why;
        return false;
    };
    const std::size_t V = verts.size();
    const int J = static_cast<int>(parents.size());
    if (head < 0 || head >= J || static_cast<int>(joints.size()) != J || rs.size() != V * static_cast<std::size_t>(J))
        return fail("no head joint");
    if (parents[head] < 0) return fail("the head joint has no parent");
    const Graph g = build_graph(verts, faces);
    if (g.edges.empty()) return fail("the mesh has no faces");
    double mean_edge = 0;
    for (const Edge& e : g.edges) mean_edge += e.length;
    mean_edge /= static_cast<double>(g.edges.size());
    if (!(mean_edge > 0)) return fail("the mesh has no extent");

    enum : char { kFree = 0, kHead = 1, kTorso = 2 };
    std::vector<char> seed(V, kFree);
    std::vector<std::int32_t> queue;
    queue.reserve(V);

    // skull seed: the vertices above the head joint that hang together with the highest vertex
    const float zh = joints[head][kUp];
    std::size_t topmost = V;
    for (std::size_t i = 0; i < V; ++i)
        if (verts[i][kUp] >= zh && (topmost == V || verts[i][kUp] > verts[topmost][kUp])) topmost = i;
    if (topmost == V) return fail("no vertex above the head joint");
    seed[topmost] = kHead;
    queue.push_back(static_cast<std::int32_t>(topmost));
    std::size_t n_head = 1;
    for (std::size_t q = 0; q < queue.size(); ++q) {
        const std::int32_t i = queue[q];
        for (std::int32_t k = g.start[i]; k < g.start[i + 1]; ++k) {
            const std::int32_t j = g.nbr[k];
            if (seed[j] == kFree && verts[j][kUp] >= zh) {
                seed[j] = kHead;
                queue.push_back(j);
                ++n_head;
            }
        }
    }

    // skull size: height H above the head joint, axis (mean of the skull seed) and radius R (median horizontal
    // distance from the axis in the lowest face_drop * H of the skull); rad = horizontal distance / R
    double ztop = zh, axis[2] = {0, 0};
    for (std::size_t i = 0; i < V; ++i) {
        if (seed[i] != kHead) continue;
        ztop = std::max(ztop, double(verts[i][kUp]));
        axis[0] += verts[i][0];
        axis[1] += verts[i][1];
    }
    axis[0] /= static_cast<double>(n_head);
    axis[1] /= static_cast<double>(n_head);
    const double skull = ztop - zh;
    auto radius = [&](std::size_t i) { return std::hypot(verts[i][0] - axis[0], verts[i][1] - axis[1]); };
    // skull radius by direction: 90th percentile of the horizontal distance of the skull vertices from the axis,
    // per sector together with both neighbour sectors (the widest ring of the head in that direction, without the
    // nose); rad = horizontal distance / radius of the vertex's sector
    const int B = std::max(o.sectors, 3);
    auto sector = [&](double dx, double dy) {
        const int k = static_cast<int>(std::floor((std::atan2(dy, dx) + 3.14159265358979323846) / (2 * 3.14159265358979323846) * B));
        return ((k % B) + B) % B;
    };
    std::vector<std::vector<double>> by_sector(B);
    for (std::size_t i = 0; i < V; ++i)
        if (seed[i] == kHead) by_sector[sector(verts[i][0] - axis[0], verts[i][1] - axis[1])].push_back(radius(i));
    std::vector<double> sector_radius(B, 0.0);
    double skull_radius = 0;
    int filled = 0;
    for (int k = 0; k < B; ++k) {
        std::vector<double> r = by_sector[k];
        r.insert(r.end(), by_sector[(k + 1) % B].begin(), by_sector[(k + 1) % B].end());
        r.insert(r.end(), by_sector[(k + B - 1) % B].begin(), by_sector[(k + B - 1) % B].end());
        if (r.empty()) continue;
        std::sort(r.begin(), r.end());
        const double pos = 0.9 * static_cast<double>(r.size() - 1);
        const std::size_t lo = static_cast<std::size_t>(pos), hi = std::min(lo + 1, r.size() - 1);
        sector_radius[k] = r[lo] + (pos - static_cast<double>(lo)) * (r[hi] - r[lo]);
        if (sector_radius[k] > 0) {
            skull_radius += sector_radius[k];
            ++filled;
        }
    }
    if (filled > 0) skull_radius /= filled;
    for (double& r : sector_radius)
        if (!(r > 0)) r = skull_radius;
    auto rad = [&](std::size_t i) {
        return radius(i) / sector_radius[sector(verts[i][0] - axis[0], verts[i][1] - axis[1])];
    };
    if (!(skull > 0) || !(skull_radius > 0)) return fail("no skull above the head joint");
    const double zface = zh - o.face_drop * skull;

    // torso seed: strongest bone far from the head in the tree (only joints of torso_joint), or below the third
    // ancestor of the head, but never higher than torso_drop * H below the head joint: a chest joint that sits too
    // high must not claim a beard
    const std::vector<char> sub = head_subtree(parents, head);
    std::vector<int> td(J, 1 << 20);
    for (int j = 0; j < J; ++j)
        if (sub[j]) td[j] = 0;
    for (int round = 0; round < o.near_distance; ++round)
        for (int j = 0; j < J; ++j) {
            const int p = parents[j];
            if (p < 0 || p >= J) continue;
            td[j] = std::min(td[j], td[p] + 1);
            td[p] = std::min(td[p], td[j] + 1);
        }
    int low = head;
    for (int k = 0; k < 3 && parents[low] >= 0; ++k) low = parents[low];
    const double zlow = std::min(double(joints[low][kUp]), zh - o.torso_drop * skull);
    const bool masked = torso_joint != nullptr && torso_joint->size() == static_cast<std::size_t>(J);
    std::size_t n_torso = 0;
    for (std::size_t i = 0; i < V; ++i) {
        if (seed[i] != kFree) continue;
        const float* row = rs.data() + i * J;
        const int top = static_cast<int>(std::max_element(row, row + J) - row);
        const bool far = td[top] > o.near_distance && (!masked || (*torso_joint)[top] != 0);
        if (far || verts[i][kUp] < zlow) {
            seed[i] = kTorso;
            ++n_torso;
        }
    }
    if (n_torso == 0) return fail("no torso seed: every vertex is near the head in the skeleton and above the chest joint");

    // free parts by seed contact: only skull -> 1, only torso -> 0, both -> solve, none -> one value for the
    // whole part (1 when its centroid is above the neck joint), so a loose accessory is never torn
    const float zn = joints[parents[head]][kUp];
    std::vector<double> u(V, 0.0);
    std::vector<std::int32_t> index(V, -1);   // row of a solved vertex
    std::vector<char> seen(V, 0);
    std::vector<std::int32_t> unknown;
    for (std::size_t s = 0; s < V; ++s) {
        if (seed[s] == kHead) u[s] = 1;
        if (seed[s] != kFree || seen[s]) continue;
        queue.clear();
        queue.push_back(static_cast<std::int32_t>(s));
        seen[s] = 1;
        bool touch_head = false, touch_torso = false;
        double zsum = 0;
        for (std::size_t q = 0; q < queue.size(); ++q) {
            const std::int32_t i = queue[q];
            zsum += verts[i][kUp];
            for (std::int32_t k = g.start[i]; k < g.start[i + 1]; ++k) {
                const std::int32_t j = g.nbr[k];
                if (seed[j] == kHead) touch_head = true;
                else if (seed[j] == kTorso) touch_torso = true;
                else if (!seen[j]) {
                    seen[j] = 1;
                    queue.push_back(j);
                }
            }
        }
        if (touch_head && touch_torso) {
            for (std::int32_t i : queue) {
                index[i] = static_cast<std::int32_t>(unknown.size());
                unknown.push_back(i);
            }
        } else {
            const double value = touch_head ? 1.0 : touch_torso ? 0.0 : (zsum / queue.size() >= zn ? 1.0 : 0.0);
            for (std::int32_t i : queue) u[i] = value;
        }
    }

    // per edge: is it in the face zone (above zface), and how far out (x R)
    auto edge_z = [&](const Edge& e) { return (double(verts[e.a][kUp]) + verts[e.b][kUp]) / 2; };
    auto edge_rad = [&](const Edge& e) { return (rad(e.a) + rad(e.b)) / 2; };

    // harmonic field on the unknowns: conductance = dual length / edge length * crease factor. Creases on the
    // outer surface of the head near the head joint (mouth, under the nose) do not count.
    int iterations = 0;
    if (!unknown.empty()) {
        const std::vector<double> conc = concavity(verts, faces, g, mean_edge, o.concavity_smooth);
        std::vector<double> w(g.edges.size());
        for (std::size_t k = 0; k < g.edges.size(); ++k) {
            const Edge& e = g.edges[k];
            double c = std::max((conc[e.a] + conc[e.b]) / 2, 0.0);
            if (edge_z(e) > zface)
                c *= std::clamp((o.face_radius_high - edge_rad(e)) / std::max(o.face_radius_high - o.face_radius_low, 1e-9), 0.0, 1.0);
            const double factor = std::max(std::exp(-c / o.crease_scale), o.crease_floor);
            w[k] = e.length > 0 ? e.dual / e.length * factor : 0.0;
        }
        const std::size_t n = unknown.size();
        std::vector<double> diag(n, 0.0), rhs(n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            const std::int32_t i = unknown[r];
            for (std::int32_t k = g.start[i]; k < g.start[i + 1]; ++k) {
                diag[r] += w[g.eid[k]];
                if (seed[g.nbr[k]] == kHead) rhs[r] += w[g.eid[k]];
            }
            if (!(diag[r] > 0)) diag[r] = 1;
        }
        auto multiply = [&](const std::vector<double>& x, std::vector<double>* y) {
            for (std::size_t r = 0; r < n; ++r) {
                const std::int32_t i = unknown[r];
                double sum = diag[r] * x[r];
                for (std::int32_t k = g.start[i]; k < g.start[i + 1]; ++k) {
                    const std::int32_t c = index[g.nbr[k]];
                    if (c >= 0) sum -= w[g.eid[k]] * x[c];
                }
                (*y)[r] = sum;
            }
        };
        // conjugate gradient with the diagonal as preconditioner, start 0
        std::vector<double> x(n, 0.0), res = rhs, z(n), p(n), ap(n);
        double bnorm = 0;
        for (double b : rhs) bnorm += b * b;
        bnorm = std::sqrt(bnorm);
        bool converged = bnorm == 0;
        double rz = 0;
        for (std::size_t r = 0; r < n; ++r) {
            z[r] = res[r] / diag[r];
            rz += res[r] * z[r];
        }
        p = z;
        while (!converged && iterations < o.max_iterations) {
            multiply(p, &ap);
            double pap = 0;
            for (std::size_t r = 0; r < n; ++r) pap += p[r] * ap[r];
            if (!(pap > 0)) break;
            const double alpha = rz / pap;
            double rnorm = 0;
            for (std::size_t r = 0; r < n; ++r) {
                x[r] += alpha * p[r];
                res[r] -= alpha * ap[r];
                rnorm += res[r] * res[r];
            }
            ++iterations;
            if (std::sqrt(rnorm) <= o.tolerance * bnorm) {
                converged = true;
                break;
            }
            double rz2 = 0;
            for (std::size_t r = 0; r < n; ++r) {
                z[r] = res[r] / diag[r];
                rz2 += res[r] * z[r];
            }
            const double beta = rz2 / rz;
            rz = rz2;
            for (std::size_t r = 0; r < n; ++r) p[r] = z[r] + beta * p[r];
        }
        if (!converged) return fail("the field solver did not converge in " + std::to_string(iterations) + " iterations");
        for (std::size_t r = 0; r < n; ++r) u[unknown[r]] = std::clamp(x[r], 0.0, 1.0);
    }

    // share: smoothstep of the field between share_low and share_high, then smoothed (seam of a few edges)
    const double span = std::max(o.share_high - o.share_low, 1e-9);
    for (double& x : u) {
        const double s = std::clamp((x - o.share_low) / span, 0.0, 1.0);
        x = s * s * (3 - 2 * s);
    }
    umbrella(g, o.share_smooth, &u);
    HeadRegionStats st;
    st.seed_head = n_head;
    st.seed_torso = n_torso;
    st.solved = unknown.size();
    st.iterations = iterations;
    std::vector<char> mark(V, 0);
    for (std::size_t i = 0; i < V; ++i) {
        if (u[i] >= 0.5) {
            mark[i] = 1;
            ++st.head_vertices;
        }
        if (u[i] > 0.05 && u[i] < 0.95) ++st.transition_vertices;
    }
    st.cut_length = border_length(g, mark);
    st.torso_height = zlow;
    // self-check, only where the face is: of the border in front of the skull axis (within the front cone), the
    // share that lies in the face zone as far out as the head itself. Without a front direction nothing is judged.
    st.face_cut = 0;
    if (front != nullptr) {
        const double fx = (*front)[0], fy = (*front)[1], fl = std::hypot(fx, fy);
        double on_head = 0, in_front = 0;
        if (fl > 0)
            for (const Edge& e : g.edges) {
                if (mark[e.a] == mark[e.b]) continue;
                const double mx = (double(verts[e.a][0]) + verts[e.b][0]) / 2 - axis[0], my = (double(verts[e.a][1]) + verts[e.b][1]) / 2 - axis[1];
                if (!((mx * fx + my * fy) / fl > o.front_cos * std::hypot(mx, my))) continue;
                in_front += e.dual;
                if (edge_z(e) > zface && edge_rad(e) > o.face_cut_radius) on_head += e.dual;
            }
        st.face_cut = in_front > 0 ? on_head / in_front : 0.0;
    }
    if (stats) *stats = st;
    if (static_cast<double>(st.transition_vertices) > o.max_transition * static_cast<double>(st.head_vertices))
        return fail("no clean cut: " + std::to_string(st.transition_vertices) + " vertices between head and torso for " +
                    std::to_string(st.head_vertices) + " head vertices");
    if (st.face_cut > o.max_face_cut)
        return fail("the cut runs through the face: " + std::to_string(static_cast<int>(st.face_cut * 100 + 0.5)) +
                    " % of the border in front of the head lies on the outer surface of the head near the head joint");
    share->resize(V);
    for (std::size_t i = 0; i < V; ++i) (*share)[i] = static_cast<float>(u[i]);
    return true;
}

void apply_head_share(const std::vector<int>& parents, int head, const std::vector<float>& share,
                      std::vector<float>* rs) {
    const int J = static_cast<int>(parents.size());
    if (head < 0 || head >= J) return;
    const std::vector<char> sub = head_subtree(parents, head);
    const int other = parents[head] >= 0 ? parents[head] : head;
    for (std::size_t v = 0; v < share.size(); ++v) {
        float* row = rs->data() + v * J;
        double in = 0, out = 0;
        for (int j = 0; j < J; ++j) (sub[j] ? in : out) += row[j];
        const double t = std::clamp(double(share[v]), 0.0, 1.0);
        const double total = in + out > 0 ? in + out : 1.0;
        const double fin = in > 1e-9 ? t * total / in : 0.0, fout = out > 1e-9 ? (1 - t) * total / out : 0.0;
        for (int j = 0; j < J; ++j) row[j] = static_cast<float>(row[j] * (sub[j] ? fin : fout));
        if (!(in > 1e-9)) row[head] += static_cast<float>(t * total);
        if (!(out > 1e-9)) row[other] += static_cast<float>((1 - t) * total);
    }
}

RigidHeadReport apply_rigid_head(const Skeleton& sk, const std::vector<Vec3>& verts, const std::vector<Face>& faces,
                                 const std::vector<Vec3>& joints, const std::string& mode,
                                 const HeadRegionOptions& o, std::vector<float>* rs) {
    RigidHeadReport r;
    r.requested = mode == "connected" ? "connected" : "height";
    r.used = "none";
    r.head = find_head(sk);
    if (r.head < 0 || sk.parents[r.head] < 0) {
        r.head = -1;
        r.warnings.push_back("rigid head: no head joint found, weights unchanged");
        return r;
    }
    if (r.requested == "connected") {
        // vroid names: only the named joints seed the torso by weight, spring bones ("bone_<i>") can sit anywhere
        std::vector<char> named(sk.names.size(), 0);
        bool vroid = false;
        for (std::size_t j = 0; j < sk.names.size(); ++j) {
            named[j] = sk.names[j].rfind("J_Bip_", 0) == 0;
            vroid = vroid || named[j] != 0;
        }
        std::vector<float> share;
        std::string why;
        // front of the figure: from the feet to the toes (vroid names); without them the face check is skipped
        Vec3 front = {0, 0, 0};
        int toes = 0;
        for (const auto& pair : {std::pair<const char*, const char*>{"J_Bip_L_Foot", "J_Bip_L_ToeBase"}, {"J_Bip_R_Foot", "J_Bip_R_ToeBase"}}) {
            int foot = -1, toe = -1;
            for (std::size_t j = 0; j < sk.names.size(); ++j) {
                if (sk.names[j] == pair.first) foot = static_cast<int>(j);
                if (sk.names[j] == pair.second) toe = static_cast<int>(j);
            }
            if (foot < 0 || toe < 0) continue;
            for (int a = 0; a < 3; ++a) front[a] += joints[toe][a] - joints[foot][a];
            ++toes;
        }
        const bool has_front = toes > 0 && std::hypot(front[0], front[1]) > 1e-6f;
        if (connected_head_share(verts, faces, *rs, sk.parents, joints, r.head, o, &share, &r.stats, &why,
                                 vroid ? &named : nullptr, has_front ? &front : nullptr)) {
            apply_head_share(sk.parents, r.head, share, rs);
            r.used = "connected";
            char buf[64];
            std::snprintf(buf, sizeof buf, "%.3f", r.stats.cut_length);
            r.warnings.push_back("rigid head (connected): " + std::to_string(r.stats.head_vertices) +
                                 " vertices follow the head bone, " + std::to_string(r.stats.transition_vertices) +
                                 " in the transition, cut length " + buf);
            return r;
        }
        r.warnings.push_back("rigid head: mode \"connected\" found no clean cut (" + why + "), using \"height\"");
    }
    std::vector<char> is_head;
    r.stats = HeadRegionStats();
    r.stats.head_vertices = rigid_head_height(sk.parents, verts, joints, r.head, rs, &is_head);
    r.stats.cut_length = border_length(verts, faces, is_head);
    r.used = "height";
    r.warnings.push_back("rigid head: " + std::to_string(r.stats.head_vertices) + " vertices set to the head bone");
    return r;
}

}  // namespace gufo::unirig
