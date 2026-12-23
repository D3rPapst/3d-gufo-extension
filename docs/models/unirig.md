# UniRig (automatic rigging)

Written with AI assistance (Claude Code), 2026-12-20.

Native C++/HIP port of [UniRig](https://github.com/VAST-AI-Research/UniRig) (commit 6793c66,
weights `VAST-AI/UniRig`: `skeleton/articulation-xl_quantization_256`, `skin/articulation-xl`).
A GLB goes in; the same GLB comes out with joint nodes, one skin per mesh node and
`JOINTS_0` / `WEIGHTS_0` (4 influences, normalised) on every primitive. Geometry, UVs, materials
and textures are copied unchanged.

## Request

Provider `unirig` (object_generation), model directory with `unirig_skeleton.safetensors` and
`unirig_skin.safetensors` from `tools/unirig/convert.py`:

    gufo serve object-generation --model <models>\VAST-AI\UniRig\gufo --max-request-bytes 134217728

- `POST /v1/3d/generations {"model":"unirig","seed":42,"gufo":{"mesh":"data:model/gltf-binary;base64,..."}}`
- with the host patch of the local fork: `POST /v1/3d/rig {"model":"unirig","mesh":"...","seed":42}`
- `gufo.skeleton_class`: `articulationxl` (default, any object, bones `bone_<i>`) or `vroid`
  (humanoid, VRoid bone names; the model may add hand bones).
- `gufo.rigid_head` (boolean): after the reskin the head follows the head joint as one rigid piece, so the lower face
  is not smeared between head, neck and chest when the head turns. Default **on for `vroid`** (head joint
  `J_Bip_C_Head`) and **off for `articulationxl`**: there the head is a guess (the highest leaf at depth >= 3 whose
  parent has one child and that lies above every other joint), which on a lamp, tree or crane would stiffen the top.
  Set it explicitly to override. This is an addition to the original (deliberate difference); `false` gives the raw
  network weights.
- `gufo.rigid_head_mode` (`height` | `connected`; default **`connected` for `vroid`**, `height` for
  `articulationxl`; without the option the environment variable `GUFO_UNIRIG_RIGID_HEAD_MODE` of the worker decides): how the head region is found, see "Rigid head" below. Any
  other value is rejected with 400 on `gufo.rigid_head_mode`.
- `gufo.fix_head_joint` (boolean, default **on for `vroid`**; without the option the environment variable
  `GUFO_UNIRIG_FIX_HEAD_JOINT` = `1` / `0` of the worker decides): moves a head joint that the skeleton network put implausibly
  high down to the base of the skull, see "Head joint check" below. The check itself always runs and warns.
- `gufo.fix_stray_bones` (boolean, default **on for `vroid`**; environment `GUFO_UNIRIG_FIX_STRAY_BONES` = `1` / `0`): a free bone
  in the wrong place loses its weights to the other bones, see "Free bones in the wrong place" below. The check itself
  always runs and warns.
- `gufo.retry_implausible` (integer 0..10, default **3 for `vroid`**, 0 otherwise; environment
  `GUFO_UNIRIG_RETRY_IMPLAUSIBLE`): how often an implausible skeleton is generated again with the next seeds, see
  "Skeleton check and retry" below. 0 = never; the check itself always runs and warns.
- `gufo.full_hands` (boolean, default `false`): only with `skeleton_class` `vroid`; any other class is rejected with
  400 on `gufo.full_hands`. The grammar then enforces the complete humanoid, see "Complete hands" below.

## Token sequence

`tokenizer_part` with 256 coordinate steps: `bos`, class token, then joints as three coordinate tokens (x, y, z). A
joint whose parent is not the joint written just before it starts with `branch` and the three coordinates of its
parent. Part tokens (`body`, `hand`, `spring`) stand in front of the first joint of a part; `eos` ends the sequence.

- `articulationxl`: `bos, articulationxl, spring, joints ..., eos`. The class has no parts table, so the whole skeleton
  is one `spring` part in depth-first order and the number of joints is free; bones are named `bone_<i>`. A humanoid
  shape (22 + 30 joints, five fingers) cannot be enforced here: nothing in the sequence says which joint is a wrist.
- `vroid` (and `mixamo`, which the weights were not trained for and the request check does not accept):
  `bos, vroid, body, 22 joints, hand, 30 joints, [spring, free joints ...], eos`. The joints of `body` and `hand` come
  in the fixed order of the parts table (`configs/skeleton/vroid.yaml`), not depth-first, and the bone names are that
  table handed out in sequence order. The training tokenizer writes a part token only when every bone of the part
  exists and its parents are already written, so `hand` always means all 30 finger joints: thumb, index, middle, ring,
  little of the left hand, then index, thumb, middle, ring, little of the right hand, three joints each. Every finger
  chain starts with `branch` + the coordinates of its wrist (`J_Bip_L_Hand` for the first five, `J_Bip_R_Hand` for the
  last five); inside the body there are four branches (both shoulders from the upper chest, both legs from the hips).

The grammar of the original (`next_posible_token`) only checks the shape of the sequence, not the counts: `eos` is
legal right after the body part (22 bones, no fingers), a hand part may hold any number of joints, and fingers may come
in the `spring` part, where they are named `bone_<i>`. The names do not follow the counts either: a hand part with 24
joints gets the first 24 names of the table, so every bone after the missing chain has the wrong name (a right-hand
chain is called `J_Bip_L_Little*`). It also masks `branch` directly after a part token, although the tokenizer writes
exactly that in front of the first finger (`hand, branch, wrist, thumb`), so the sequence the network was trained on
for the hand part cannot be produced under the original mask.

The telemetry `rig` shows what a run produced: `joints`, `parts` (`[{"part":"body","joints":22},{"part":"hand",
"joints":30}]`, also `spring`; `none` for joints in front of any part token), `tree` (`leaves`, `max_children`,
`fans` = joints with three or more children, e.g. a wrist with four or five finger chains) and `warnings`
(`hand part has 24 of 30 joints; bone names after the gap are shifted`, `no hand part in the sequence; ...`).

## Complete hands (`gufo.full_hands`)

An addition to the original (deliberate difference). With `full_hands` the grammar follows the sequence of a complete
`vroid` humanoid instead of the free shape:

- after the class token only `body`; after exactly 22 body joints only `hand`; `eos` or `spring` only after exactly 30
  hand joints. After `spring` the original free grammar applies (without further part tokens), so hair or accessory
  bones stay possible and are named `bone_<i>` from 52 on.
- inside `body` and `hand` the tree is fixed: `branch` exactly in front of the joints whose parent in the table is not
  the previous joint (4 in the body, 10 in the hands: one per finger chain of three), nowhere else, and the three
  parent coordinates after a `branch` are forced to the tokens of that parent joint. Each beam has its own grammar
  state (joint counter and the body joints it has written).
- `branch` is allowed directly after `hand` and `spring`, unlike the original mask (see above).

Limits: the option enforces the number of joints, the tree and the names, not the positions. Where the 30 finger
joints lie is still the network's choice; on a figure with short, thick fingers a chain can end up inside a
neighbouring finger or in the palm. Only a GPU run on the figure shows whether the fifth finger sits where it should.
The decoder sees a mask it was not sampled with in the original pipeline, so results with the option differ from
runs without it for the same seed even on figures that already gave 52 bones. Without the option the decoding is
unchanged.

## Skeleton check and retry (`gufo.retry_implausible`)

An addition to the original (deliberate difference), for skeletons with `vroid` names
(`src/models/unirig/skeleton_check.cpp`). With some seeds the skeleton network writes a skeleton that is no humanoid
for the mesh at all: on one figure seed 42 put the upper chest at 19 %, the neck joint at 6 % and the head joint at
2 % of the figure height (in a foot), with 73 bones, while seeds 7, 123 and 2024 gave a sound skeleton with 58 bones
on the same mesh. Nothing can repair such a skeleton, but another seed can replace it.

After decoding (and after the head joint fix) the pipeline checks, with heights as shares of the figure height
(lowest to highest vertex):

- the chain hips, spine, chest, upper chest, neck, head rises strictly;
- hips above 15 %, neck joint above 40 %, head joint not above the top of the mesh;
- both feet below 30 % and below the hips;
- left and right upper arm, and left and right upper leg, on different sides of the hips, and the left arm on the
  side of the left leg (the figure may face either way).

The limits come from the sound runs: hips 30 to 42 %, neck joint 51 to 67 %, feet 7 to 10 % on large-headed
figures; a figure of adult proportions has hips near 53 % and the neck joint near 84 %. They leave about half of the
smallest sound value as margin. A head joint that is only too high inside the head is not judged here; that is the
head joint check below.

When the skeleton is implausible and `gufo.retry_implausible` is above 0, the skeleton is generated again (point
sampling, encoder, decoder) with seed + 1, then seed + 2, ..., until it is plausible or the number of retries is
used up. The rest of the run uses the seed of the skeleton that is kept, so the result equals a request with that
seed. One more attempt costs the encoder and the token decoding again (`rig.seconds.encode` and `.tokens` are sums
over the attempts), and the progress of the job goes back to the `encode` phase for it. If the last attempt is still implausible, its result comes back all the
same, with the warning `SKELETON IMPLAUSIBLE after N attempts (seeds a to b): ... The result is not usable as a
humanoid rig; try another seed` and without an error status.

Telemetry `rig`: `seed_used`, `attempts`, `skeleton_check` = `{"plausible", "reasons": [...]}` (absent without the
`vroid` body chain), `rejected` = `[{"seed", "reasons": [...]}, ...]` for the attempts before the one that is used.
`rig.warnings` and the worker log name every rejected seed with its reasons.

## Head joint check (`gufo.fix_head_joint`)

An addition to the original (deliberate difference), for skeletons with `vroid` names. On some figures the skeleton
network writes `J_Bip_C_Head` near the crown instead of at the base of the skull, while the neck joint sits where it
always does. Seen on large-headed figures with a full beard, with `full_hands`, the same for every seed. The head
then turns about a point inside the skull, almost no vertex lies above the head joint, and the skin network puts the
face on the neck bone. On figures with a sound skeleton the plain `vroid` run and the `full_hands` run give the same
body joints, and the names follow the fixed table of the class, so this is not a shift in the names; whether the
network writes the joint there by itself or only under the `full_hands` mask needs a GPU run on such a figure
(the token sequence with and without the option).

The pipeline measures `position = (head joint - neck joint) / (highest vertex of the mesh - neck joint)` along the
up axis, right after the skeleton is decoded. Sound skeletons: 0.08 to 0.17 (four figures, plain `vroid` and `full_hands`; five
more measured by height shares). Faulty ones: 0.41 to 0.86 (four figures). Above **0.3** the head joint counts as
implausible: `rig.warnings` and the worker log get `head joint implausibly high: N % of the way from the neck joint
to the crown (expected below 30 %) ...`. For a figure whose head is the top of the mesh that is a head joint above
about 72 % of the figure height with the neck joint at 60 %. A head joint that is not above the neck joint is
reported too.

With `gufo.fix_head_joint` the joint is moved down the line neck joint -> head joint to position 0.1 before the
voxel prior and the skin network run, so the weights are predicted for the corrected skeleton; the warning then
reads `head joint was implausibly high (N % ...) and was moved down to 10 % (gufo.fix_head_joint)`. Spring bones
that hang on the head joint keep their own positions. Default on for `vroid` since the GPU check of 2026-12-23: two
faulty figures (positions 0.85 and 0.86) turn and nod as one piece about the neck with the fix, five sound figures
give the same numbers with and without the option.

Telemetry `rig.head_joint` = `{"index", "position", "plausible", "fixed"}` (absent without a `vroid` head joint).

Without the fix the rigid head cannot repair such a skeleton: `height` finds almost nothing above the joint, and
`connected` may still find the head (the skull seed is then only a cap, a beard follows partly), but the head turns
about the joint at the crown. A raised hand above the head makes the highest vertex too high and the position too
small; the check then stays silent.

## Free bones in the wrong place (`gufo.fix_stray_bones`)

An addition to the original (deliberate difference), for skeletons with `vroid` names. After the named joints the
network may write free bones (`bone_<i>`, the `spring` part). Usually they hang on the trunk or the head and carry
hair, a coat or a skirt. On one figure a free bone hung on the right little finger tip (`J_Bip_R_Little3`) and was
the strongest bone of several thousand vertices of the right chest and shoulder and of the lower beard: bending
that finger pulls a strip out of the upper body. It was also the cause of a
cut through the mouth in the first version of the rigid head mode `connected`: the bone counted as "far from the
head", so the lower beard seeded the torso and the border ran straight under the moustache. Since then free bones
seed nothing there.

After the reskin the pipeline looks at every free bone whose named ancestor is not on the chain hips ... head: when
at least 50 vertices have it as their strongest bone and their centre lies more than 0.25 (normalised frame, largest
box edge = 2) from that ancestor and more than twice as far as from the nearest named joint, `rig.warnings` and the
worker log get `free bone bone_52 hangs on J_Bip_R_Little3 but is the strongest bone of N vertices D away from it
(nearest named joint ... at d) ...`, and the telemetry lists it in `rig.stray_bones` (`bone`, `anchor`, `nearest`,
`vertices`, `distance`, `nearest_distance`, `fixed`). Free bones on the trunk and the head are never reported: they
reach far from their anchor by design (measured: up to 0.68, up to five times the distance to the nearest named
joint, on sound hair and coat bones).

With `gufo.fix_stray_bones` the weight of such a bone is removed from every vertex and the rest of each row is scaled
back to its old sum, so the vertex follows the bones the network named next; a row that had nothing else goes to the
named joint nearest to the vertex. The bone itself stays in the skeleton without weights. Default on for `vroid` since
the GPU check of 2026-12-23: on that figure the far vertices on the stray bone went from 2 948 to 0; their weight
went to the upper chest (34 %), the right shoulder (30 %), the right upper arm (25 %) and the chest (8 %), 2 % to
the hips and 1 % to the spine as small shares on vertices of the lower chest. Raising the arm and turning the head
stay clean; five other figures have no stray bone and are unchanged.

## Rigid head (`gufo.rigid_head`, `gufo.rigid_head_mode`)

An addition to the original (deliberate difference), `src/models/unirig/head_region.cpp`. Both modes work on the
welded mesh and the reskinned weights, before the top-4 selection.

**`height`** (default for `articulationxl`): a vertex gets weight 1 on the head joint when its strongest bone is the head or one of its
ancestors and it lies above the head joint, or when its strongest bone is the head and it lies above the neck joint.
The border is a horizontal line at the height of the head joint. On a figure whose head joint sits at mouth height
(short-necked, large-headed figures) everything below that line keeps the network weights: a full beard is cut
straight across under the moustache, the upper part turns with the head and the lower part stays with the chest.

**`connected`** (default for `vroid`): the region is what hangs together with the skull on the surface, not what lies above a height.

1. Seeds. Skull: the vertices above the head joint that are connected to the highest vertex. From them come the
   skull height `H` (highest vertex minus head joint) and the skull radius `R` by direction (90th percentile of the
   horizontal distance of the skull vertices from the skull axis, in 16 sectors, each with its two neighbours). Torso: every vertex below the third ancestor of the head (the chest
   joint of a `vroid` skeleton), but never higher than `0.5 H` below the head joint, and every vertex whose
   strongest bone is more than four tree steps away from the head (lower arms, hands, hips, legs). In a skeleton
   with `vroid` names only the named joints seed by weight; the free spring bones (`bone_<i>`) can sit anywhere, also
   in a beard, and seed nothing. Everything between is open: lower face, beard, neck, collar, shoulders, hair.
2. A harmonic field `u` on the open vertices (1 at the skull seed, 0 at the torso seed; conjugate gradient with the
   diagonal as preconditioner). The conductance of an edge is its cotangent-like weight (length of the dual curve /
   edge length) times `exp(-c / 0.01)`, at least 0.002, where `c` is the concavity of its two vertices (distance of
   a vertex below the mean of its neighbours along the normal, in mean edge lengths, smoothed twice). The field
   therefore changes little across a convex bulge that grows out of the face and drops at a concave crease: the
   collar, the groove where a beard lies on the chest, the fold under the chin. Creases on the outer surface of the
   head near the head joint do not count (mouth, the furrow between moustache and chin beard, under the nose): above
   `0.15 H` below the head joint the concavity is faded out between `0.5 R` and `0.62 R` from the skull axis.
3. Head share `t = smoothstep((u - 0.3) / 0.4)`, smoothed five times over the neighbours. Where the border is a
   crease the seam is a few edges wide; where the surface runs smoothly from head to torso (long hair lying on the
   back, a bare neck) the share falls off over a longer stretch, so a turn of the head is spread over it instead of
   tearing at one line.
4. Weights. In every row the head joint and its descendants (spring bones in the hair) get the share `t`, the other
   joints `1 - t`; inside each group the distribution of the network stays (all of it goes to the head joint, or to
   the parent of the head, when a group was empty). Unlike `height` this also removes head weight outside the region:
   collar and shoulders do not follow the head.
5. Parts of the open surface that touch only one seed take its value; a part that touches no seed (a loose accessory)
   gets one value as a whole, 1 when its centroid is above the neck joint.

No clean cut, then `height` is used and the warning says why (`rigid head: mode "connected" found no clean cut (...),
using "height"`): no vertex above the head joint, nothing that seeds the torso (a bust), the solver does not converge
in 5 000 iterations, the transition (`0.05 < t < 0.95`) has more than 35 % as many vertices as the head (a shape without a neck or
crease, where the border would be arbitrary), or the cut runs through the face: of the border in front of the head
(within 45 degrees of the direction the figure faces, taken from foot -> toe base) more than 25 % lies in the face
zone (above `0.15 H` below the head joint) farther than `0.8 R` from the skull axis, i.e. on the outer surface of the
head and not at a neck or collar. That happens when the torso seed is wrong (weights of a limb on the beard); the
result would be a head whose mouth turns and whose chin stays. Measured: 0 % on nine sound figures, 100 % on three
reproduced wrong cuts. Only the front is judged: long hair that lies on the shoulders puts a sound border as far out
as the head at the sides and the back, and a neck that is thin compared with the head puts the collar "far out"
when the radius is taken at the head joint (both were refused by the first version of this check, which then left
those figures with `height`). Without the two foot joints there is no front and the face is not judged.

Telemetry `rig`: `rigid_head` (the option), `rigid_head_mode` (the mode that was used: `height`, `connected`, or
`none` when the option is off or no head joint was found), `rigid_head_region` = `{"requested": mode asked for,
"head_joint": index, "head_vertices": vertices with share >= 0.5 (`height`: set to 1), "transition_vertices",
"cut_length": length of the border on the surface in the normalised frame (largest box edge = 2), "face_cut": share
of the front border on the outer surface of the head (0 on a good cut; `connected` is refused above 0.25)}`. The worker log
and `warnings` carry `rigid head: N vertices set to the head bone` (`height`) or `rigid head (connected): N vertices
follow the head bone, M in the transition, cut length L`.

Limits of `connected`:

- It needs the crease. A beard that runs into the chest without any groove is, for the mesh, a bump on the chest;
  the field then falls off through it and its lower part only follows partly. The same holds for a thick scarf or a
  high collar that merges smoothly with the chin: it may be counted to the head.
- Long hair that lies on the shoulders and the back is welded to them in the mesh. `connected` takes it with the head
  down to the shoulders and lets the share fall off below; at a 40 degree turn the strip where the hair meets the
  shoulder stretches visibly. That is far better than `height` on such a figure (there the sleeves can follow the
  head through free bones) but it is not hair that swings. Detecting the contact and cutting the hair loose there was
  tried on paper and dropped: the two surfaces are one in the mesh, a rigid hair mass would stretch the weld along
  its whole length instead of in one strip. A wider mapping of the field (0.15 to 0.85) did not remove the strip.
- Long hair that reaches below the chest joint is cut: above the shoulders it follows the head, in between the share
  falls off, below it belongs to the torso (also its spring-bone weights, which are removed there). Hair that hangs
  free of the body below that height does not swing with the head.
- The seam between a beard and the chest it was welded to still stretches when the head turns: the two were one
  surface. It is hidden under the beard for moderate angles.
- For `articulationxl` it works when the head guess finds a joint; the tree distance and the third ancestor are then
  taken from that tree, which is not a named humanoid, and every joint may seed the torso.
- A beard or hair longer than half a skull height below the head joint can still be claimed by a chest joint that
  sits above its lower end; the check above then refuses the cut when it would run across the face, not when it
  runs through hair at the back.
- Cost: 0.10 to 0.21 s on one core for figures of 100 000 vertices (11 000 to 28 000 open vertices, 190 to 270
  solver iterations).

## Stages

| Stage | Where | Notes |
|---|---|---|
| GLB read, glTF Y up -> Blender Z up, exact weld, [-1, 1] box, angle-weighted normals | CPU | |
| SamplerMix 65 536 (8 192 vertices + area-squared surface samples) | CPU | own RNG |
| Michelangelo encoder (fixed `default_rng(0)` subset of 4 096, FPS -> 1 024 queries, 1 cross + 16 self blocks) | HIP | rocBLAS F32 |
| OPT-350m decoder, 24 layers, vocabulary 267, grammar mask | HIP + CPU | KV cache shared by the beams (token tree, index lists) |
| HF beam sampling (15 beams, top-k 5, top-p 0.95, T 1.5, repetition penalty 3 on log-softmax) | CPU | multinomial without replacement as top-k of p / Exp(1) |
| voxel skin prior: 196^3 inside cells (own rasteriser, 2 of 3 axes), graph, Dijkstra per joint | CPU | OpenMP |
| PTv3Object: SubMConv3d k5 stem + 31 blocks (SubMConv3d k3 CPE, serialised 1024-point patch attention, QK norm) | HIP | gather + GEMM, z / z-trans / hilbert / hilbert-trans fixed |
| bone encoder, 16 mesh-bone cross-attention blocks, per-(point, bone) MLP, voxel mask ^3 | HIP | |
| reskin (median of 7 nearest samples, one diffusion step, threshold 0.03), top 4 | CPU | numpy's buffered `+=` reproduced |

Deliberate differences to the original pipeline: no `fast_simplification` to 50 000 faces (samples
come from the full mesh), voxelisation by a rasteriser instead of pyrender, FP32 instead of the
bf16 autocast, own random numbers, PTv3 orders fixed (the original shuffles them with `randperm`),
stable sort of the serialisation codes, head joint check with a fix (`gufo.fix_head_joint`, above), check of free bones (`gufo.fix_stray_bones`, above), rigid head (`gufo.rigid_head`, `gufo.rigid_head_mode`, above), optional grammar of the
complete humanoid (`gufo.full_hands`, above).

## Checks (gfx1151, Lars 99 824 vertices, `unirig_gpu_test parity`)

Against the original code on the CPU (`tools/unirig/ref/run_ref.py`, shims for spconv, flash-attn,
torch_cluster, torch_scatter, pyrender):

| Stage | rel. L2 | max abs |
|---|---|---|
| Michelangelo condition | 1.5e-6 | 1.3e-4 |
| OPT logits (teacher forcing, 112 positions) | 7.4e-7 | 2.9e-5 (argmax 112 / 112) |
| greedy decoding | identical sequence (114 tokens) | |
| voxel cells / voxel skin | 478 201 = reference / 1.8e-7 | 9.5e-7 |
| PTv3 features (reference with stable sort) | 2.8e-5 | 0.020 (max 251) |
| skin weights on the samples | 9.9e-6 | 1.4e-4 |
| reskin | 4.4e-8 | 3e-7 |

With pointcept's unstable `torch.argsort` the PTv3 features differ by 0.4 % (rel. L2) around
duplicate cells at patch borders; the original on CUDA is not deterministic there either.

Tests: `gufo3d_unirig_cpu_test` (serialisation codes against pointcept, grammar against the original state machine,
`full_hands` grammar and beam decoding on a decoder without a network, detokenise with part counts and warnings, FPS,
voxelisation, voxel skin, GLB round trip), `gufo3d_unirig_head_region_test` (rigid head on synthetic figures: a beard lobe
below the head joint follows the head in mode `connected` and is cut off in mode `height`, the torso stays, a groove
across the face, a chest joint above the end of the beard, wrong torso weights in the beard, loose parts, the
fallback without a clean cut or with a cut through the head, the head joint check and its fix, free bones in the wrong place and their fix, the defaults by class; with
`<dump> <out>` it writes the head share for a mesh from a file), `gufo3d_unirig_skeleton_check_test` (skeleton
plausibility on synthetic skeletons: sound proportions, the spine chain in a foot, swapped sides, feet too high; the
retry with a generator that gives nonsense for the first seed),
`gufo3d_unirig_gpu_test parity|rig`.
